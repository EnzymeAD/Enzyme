//===- CallSites.cpp - calls of __poseidon_optimize -----------------------===//
//
//                             Enzyme Project
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "CallSites.h"

#include "Annotations.h"
#include "Markers.h"
#include "Site.h"
#include "SiteIdentity.h"
#include "Support/Diagnostics.h"
#include "Support/Options.h"
#include "Support/Utils.h"
#include "Targets/OffloadRuntime.h"
#include "Targets/Target.h"
#include "Utils.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallSet.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/bit.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Transforms/Utils/Cloning.h"
#include "llvm/Transforms/Utils/Local.h"
#include "llvm/Transforms/Utils/ModuleUtils.h"

#include <optional>

using namespace llvm;

namespace poseidon {

/// The name of a caller with the accuracy targets of its per-call sites left
/// out. A target the caller takes as a template argument gives it one
/// instantiation, and one name, per target, while the profile of a call does
/// not depend on its target. In an Itanium name a target is a literal, L, the
/// type, the value, E: a floating-point literal spells the hex of its bits, and
/// a 64-bit unsigned integer that carries the bits of the double, the form a
/// C++17 program uses, spells them in decimal. A spelling runs from its L to
/// its E, so it matches whole literals only; it becomes the external name
/// `tau`.
static std::string targetFreeName(StringRef name, ArrayRef<double> targets) {
  std::string out = name.str();
  for (double t : targets) {
    const uint64_t bits = bit_cast<uint64_t>(t);
    SmallVector<std::string, 4> spellings{
        "Ld" + utohexstr(bits, /*LowerCase=*/true, 16) + "E",
        "Lm" + utostr(bits) + "E", "Ly" + utostr(bits) + "E"};
    if (float f = (float)t; (double)f == t)
      spellings.push_back(
          "Lf" + utohexstr(bit_cast<uint32_t>(f), /*LowerCase=*/true, 8) + "E");
    for (const std::string &s : spellings)
      for (size_t at; (at = out.find(s)) != std::string::npos;)
        out.replace(at, s.size(), "L_Z3tauE");
  }
  return out;
}

/// `call` made the marker call over `fn` with `tau`, unless 0, as its
/// poseidon_tau, then enzyme_primal_return for a value, then `list`. The call's
/// value is fn's, in the profiling run as well.
static void emitMarkerCall(CallBase *call, Function *fn, double tau,
                           ArrayRef<Value *> list) {
  LLVMContext &C = call->getContext();
  SmallVector<Value *, 16> args{fn};
  if (tau > 0.0) {
    args.push_back(activityArg(C, "poseidon_tau"));
    args.push_back(ConstantFP::get(Type::getDoubleTy(C), tau));
  }
  if (!call->getType()->isVoidTy())
    args.push_back(activityArg(C, "enzyme_primal_return"));
  append_range(args, list);
  auto *FT = FunctionType::get(call->getType(), {getInt8PtrTy(C)},
                               /*isVarArg=*/true);
  FunctionCallee marker =
      call->getModule()->getOrInsertFunction(kMarkerName, FT);
  IRBuilder<> Builder(call);
  CallInst *CI = Builder.CreateCall(FT, marker.getCallee(), args);
  CI->setDebugLoc(call->getDebugLoc());
  AttributeList old = call->getAttributes();
  CI->setAttributes(
      AttributeList::get(C, old.getFnAttrs(), old.getRetAttrs(), {}));
  call->replaceAllUsesWith(CI);
  call->eraseFromParent();
}

/// The marker call `CI` made a call of `callee`, the function it names or the
/// copy made for it, with the primal values `args` gives.
static void callAsWritten(CallInst *CI, Function *callee,
                          const MarkerArgs &args) {
  CallInst *direct = IRBuilder<>(CI).CreateCall(callee, args.primalArgs);
  direct->setAttributes(
      callee->getAttributes().removeFnAttributes(CI->getContext()));
  direct->setCallingConv(callee->getCallingConv());
  direct->setDebugLoc(CI->getDebugLoc());
  if (!CI->use_empty())
    CI->replaceAllUsesWith(direct);
  CI->eraseFromParent();
}

/// Makes each invoke of a marker a call, as Enzyme does with its requests.
static void callInvokedMarkers(Module &M) {
  SmallVector<InvokeInst *, 4> invokes;
  for (Function &F : M)
    for (Instruction &I : instructions(F))
      if (auto *II = dyn_cast<InvokeInst>(&I))
        if (Function *callee = getFunctionFromCall(II);
            callee && isMarkerCall(callee->getName()))
          invokes.push_back(II);
  for (InvokeInst *II : invokes)
    changeToCall(II);
}

/// The copy of `fn` made for its `k`-th call in `caller`, whose name without
/// accuracy targets is `callerKey`: a host body with the call's accuracy
/// target `tau`, recorded in `T` with the identity of that call.
static Function *makePerCallCopy(SiteRecords &T, Function &fn, Function &caller,
                                 StringRef callerKey, unsigned k, double tau) {
  ValueToValueMapTy VMap;
  Function *B = CloneFunction(&fn, VMap);
  B->setName(fn.getName() + kPerCallInfix + callerKey + "." + Twine(k));
  B->setLinkage(GlobalValue::InternalLinkage);
  B->setVisibility(GlobalValue::DefaultVisibility);
  B->setComdat(nullptr);
  B->removeFnAttr(Attribute::AlwaysInline);
  B->removeFnAttr(Attribute::InlineHint);
  B->addFnAttr(Attribute::NoInline);
  B->addFnAttr(kSiteBody, tau > 0.0 ? exactDouble(tau) : "");
  resetClonedGUID(B);
  noteSiteIdentity(T, *B,
                   (functionIdentity(fn) + kPerCallInfix +
                    functionIdentity(caller, callerKey) + "." + Twine(k))
                       .str());
  appendToCompilerUsed(*fn.getParent(), {B});
  return B;
}

/// Why a marker call of `F` cannot be a site; none if it can. An `automatic`
/// list leaves the activity of the parameters to their types.
static std::optional<std::string> callRefusal(Function &F, bool automatic,
                                              bool stays) {
  if (F.isDeclaration())
    return "has no body in this translation unit";
  if (!automatic) {
    if (F.hasStructRetAttr())
      return "returns its value through memory (sret)";
    // Enzyme returns neither next to a gradient.
    Type *R = F.getReturnType();
    if (R->isPointerTy() || R->isAggregateType())
      return "returns a pointer or a struct";
    return std::nullopt;
  }
  return stays ? hostSignatureRefusal(F) : hostSiteRefusal(F);
}

/// __poseidon_optimize: a marker call that passes a pointer among the
/// function's own arguments becomes a call of a copy of the function made for
/// that call alone, which is then a host site like an outlined body, so that
/// the pass makes its shadows. The copy is named after the caller, without the
/// targets (targetFreeName), and the call's position among the caller's
/// per-call sites, taken before inlining, so that the generate and use compiles
/// name it alike at any -O level and for any target. Every marker call runs its
/// function as written without a profile action, and in the host half of a CUDA
/// or HIP compilation, which holds no site. Every other marker call stays one,
/// and is read here as well as where it is lowered: a mistake among the other
/// calls stops the compile before then.
Expected<bool> lowerPerCallSites(const Options &O, SiteRecords &T, Module &M) {
  callInvokedMarkers(M);
  SmallVector<CallInst *, 4> markers;
  collectMarkerCalls(M, markers);
  const bool hostHalf = isOffloadHostHalf(M);
  const bool active = O.Profiling.profileAction();
  struct PerCall {
    CallInst *CI;
    Function *fn;
    MarkerArgs args;
    bool stays;
  };
  SmallVector<PerCall, 4> calls;
  // The accuracy targets the calls of each function give, which its per-call
  // copies leave out of their names.
  DenseMap<Function *, SmallVector<double, 2>> targets;
  Error errors = Error::success();
  for (CallInst *CI : markers) {
    Function *fn = markerTargetOrNull(CI);
    if (!fn)
      continue;
    Expected<MarkerArgs> args = parseMarker(CI, fn);
    if (!args) {
      errors = joinErrors(std::move(errors), args.takeError());
      continue;
    }
    if (args->tau)
      targets[CI->getFunction()].push_back(*args->tau);
    // With scalars alone no shadow is needed, and with an explicit list the
    // shadows are the caller's.
    const bool stays =
        active && !hostHalf &&
        (!args->automatic || llvm::none_of(args->primalArgs, [](Value *A) {
          return A->getType()->isPointerTy();
        }));
    // Profile generation returns the gradient where a marker's type asks for
    // it, which of an automatic list only a struct does.
    const bool givesGradient = stays && O.Profiling.generatesProfile() &&
                               (!args->automatic || CI->hasStructRetAttr() ||
                                CI->getType()->isStructTy());
    if (!args->returnsPrimal && !givesGradient) {
      errors = joinErrors(std::move(errors), otherValueError(*CI, *fn));
      continue;
    }
    calls.push_back({CI, fn, std::move(*args), stays});
  }

  MapVector<Function *, std::optional<double>> annotated =
      annotatedFunctions(M);
  // Two callers whose names differ in targets alone number their calls on
  // from each other, so that they stay two sites.
  StringMap<unsigned> ordinal;
  for (auto &[CI, fn, args, stays] : calls) {
    if (hostHalf) {
      callAsWritten(CI, fn, args);
      continue;
    }
    Function *caller = CI->getFunction();
    const std::string callerKey =
        targetFreeName(caller->getName(), targets.lookup(caller));
    const unsigned k = stays ? 0 : ordinal[callerKey]++;
    const std::string name = displayName(*fn);
    if (annotated.count(fn)) {
      errors = joinErrors(std::move(errors), annotatedCallError(*CI, name));
      continue;
    }
    std::optional<std::string> why = callRefusal(*fn, args.automatic, stays);
    if (why && active) {
      errors = joinErrors(
          std::move(errors),
          userError(*CI, name + " " + *why +
                             ", so this call cannot be a Poseidon site"));
      continue;
    }
    if (!active) {
      diagnose(*CI,
               why ? name + " " + *why +
                         ", so this call is not a Poseidon site and runs as "
                         "written"
                   : std::string(kNoProfileAction),
               DS_Warning);
      callAsWritten(CI, fn, args);
      continue;
    }
    if (stays)
      continue;
    const double tau = args.tau.value_or(0.0);
    callAsWritten(CI, makePerCallCopy(T, *fn, *caller, callerKey, k, tau),
                  args);
    if (O.Diagnostics.Print && tau > 0.0)
      llvm::errs() << "[poseidon] site " << name << " at its call in "
                   << displayName(*caller) << ": accuracy target "
                   << shortDouble(tau) << '\n';
  }
  if (errors)
    return std::move(errors);
  return !markers.empty();
}

Value *localObject(Value *p, const Function *caller) {
  Value *obj = getUnderlyingObject(p, /*MaxLookup=*/0);
  if (auto *AI = dyn_cast<AllocaInst>(obj))
    return AI->getFunction() == caller && AI->isStaticAlloca() ? AI : nullptr;
  if (auto *A = dyn_cast<Argument>(obj))
    return A->getParent() == caller && A->hasByValAttr() ? A : nullptr;
  return nullptr;
}

bool pointsNowhere(Value *p) {
  return isa<ConstantPointerNull>(p) || isa<UndefValue>(p);
}

namespace {

/// accessedExtent: every use of the pointer, through constant address
/// arithmetic and into the functions it is passed to.
struct ExtentWalk {
  const DataLayout &DL;
  PointerExtent ext;
  bool anyAccess = false, anyWrite = false;
  std::string why;
  SmallSet<std::pair<const Argument *, int64_t>, 4> entered;
  /// The parameters the pointer is in on the way down.
  SmallPtrSet<const Argument *, 4> active;

  bool fail(const Twine &reason) {
    why = reason.str();
    return false;
  }

  void claim(int64_t off, MaybeAlign align) {
    if (align && align->value() > ext.align) {
      ext.align = align->value();
      ext.alignedAt = off;
    }
  }

  void access(int64_t off, uint64_t bytes, bool write) {
    if (!bytes)
      return;
    const int64_t end = off + (int64_t)bytes;
    ext.lo = anyAccess ? std::min(ext.lo, off) : off;
    ext.hi = anyAccess ? std::max(ext.hi, end) : end;
    anyAccess = true;
    if (!write)
      return;
    ext.writeLo = anyWrite ? std::min(ext.writeLo, off) : off;
    ext.writeHi = anyWrite ? std::max(ext.writeHi, end) : end;
    anyWrite = true;
  }

  bool memoryAccess(int64_t off, Type *T, Align align, bool write) {
    TypeSize bytes = DL.getTypeStoreSize(T);
    if (bytes.isScalable())
      return fail("accesses a scalable vector through");
    access(off, bytes.getFixedValue(), write);
    claim(off, align);
    return true;
  }

  /// An optimizer may load anywhere a parameter's attributes call
  /// dereferenceable, also after the extent is taken, so the extent covers it.
  /// A function that receives the pointer again at another offset while it is
  /// being walked reaches no constant range through it.
  bool enter(Argument &A, int64_t off) {
    if (!entered.insert({&A, off}).second)
      return true;
    if (!active.insert(&A).second)
      return fail("passes to " + displayName(*A.getParent()) +
                  ", which passes it on to itself at another offset");
    access(off,
           std::max(A.getDereferenceableBytes(),
                    A.getDereferenceableOrNullBytes()),
           false);
    claim(off, A.getParamAlign());
    const bool ok = walk(&A, off);
    active.erase(&A);
    return ok;
  }

  bool walk(Value *P, int64_t off) {
    for (Use &U : P->uses()) {
      auto *I = dyn_cast<Instruction>(U.getUser());
      if (!I)
        return fail("uses otherwise than to load and store through");
      if (auto *GEP = dyn_cast<GetElementPtrInst>(I)) {
        APInt delta(DL.getIndexTypeSizeInBits(GEP->getType()), 0);
        if (!GEP->accumulateConstantOffset(DL, delta))
          return fail("indexes with a value that is not a constant");
        if (!walk(GEP, off + delta.getSExtValue()))
          return false;
      } else if (isa<BitCastInst, AddrSpaceCastInst>(I)) {
        if (!walk(I, off))
          return false;
      } else if (auto *LI = dyn_cast<LoadInst>(I)) {
        if (!memoryAccess(off, LI->getType(), LI->getAlign(), false))
          return false;
      } else if (auto *SI = dyn_cast<StoreInst>(I)) {
        if (U.getOperandNo() != SI->getPointerOperandIndex())
          return fail("stores to memory");
        if (!memoryAccess(off, SI->getValueOperand()->getType(), SI->getAlign(),
                          true))
          return false;
      } else if (auto *RMW = dyn_cast<AtomicRMWInst>(I)) {
        if (U.getOperandNo() != RMW->getPointerOperandIndex())
          return fail("stores to memory");
        if (!memoryAccess(off, RMW->getValOperand()->getType(), RMW->getAlign(),
                          true))
          return false;
      } else if (auto *CX = dyn_cast<AtomicCmpXchgInst>(I)) {
        if (U.getOperandNo() != CX->getPointerOperandIndex())
          return fail("stores to memory");
        if (!memoryAccess(off, CX->getNewValOperand()->getType(),
                          CX->getAlign(), true))
          return false;
      } else if (isa<MemTransferInst, MemSetInst>(I)) {
        auto *MI = cast<MemIntrinsic>(I);
        auto *len = dyn_cast<ConstantInt>(MI->getLength());
        if (!len)
          return fail("copies or sets through with a length that is not a "
                      "constant");
        const bool dest = U.getOperandNo() == 0;
        access(off, len->getZExtValue(), dest);
        claim(off, dest ? MI->getDestAlign()
                        : cast<MemTransferInst>(MI)->getSourceAlign());
      } else if (auto *II = dyn_cast<IntrinsicInst>(I);
                 II && II->isAssumeLikeIntrinsic()) {
        continue;
      } else if (isa<ICmpInst>(I)) {
        continue;
      } else if (auto *CB = dyn_cast<CallBase>(I)) {
        if (!CB->isArgOperand(&U))
          return fail("calls as a function");
        const unsigned no = CB->getArgOperandNo(&U);
        if (isReadNone(CB, no) && isNoCapture(CB, no))
          continue;
        if (Type *T = CB->getParamByValType(no)) {
          if (!memoryAccess(off, T, CB->getParamAlign(no).valueOrOne(), false))
            return false;
          continue;
        }
        Function *callee = CB->getCalledFunction();
        if (!callee || callee->isDeclaration() || no >= callee->arg_size())
          return fail("passes to " +
                      (callee ? displayName(*callee)
                              : std::string("an indirect call")) +
                      ", whose body the pass cannot see");
        if (!enter(*callee->getArg(no), off))
          return false;
      } else if (isa<PHINode, SelectInst>(I)) {
        return fail("merges with another pointer");
      } else if (isa<PtrToIntInst>(I)) {
        return fail("converts to an integer");
      } else if (isa<ReturnInst>(I)) {
        return fail("returns");
      } else {
        return fail("uses otherwise than to load and store through");
      }
    }
    return true;
  }
};

} // namespace

Expected<PointerExtent> accessedExtent(Argument &A) {
  ExtentWalk W{A.getParent()->getParent()->getDataLayout(), {}};
  if (!W.enter(A, 0))
    return createStringError(inconvertibleErrorCode(), W.why);
  return W.ext;
}

/// __poseidon_optimize in device code: every call of the copy lowerPerCallSites
/// made becomes a marker over that copy, so that profiling, deferral and the
/// solve are the marker's. Its pointers are marked poseidon_shadow for
/// profileSite, which makes the shadow of a pointer into an object of the
/// caller whose extent it knows (localObject; inlining has put the objects a
/// call passes there by now) or else of the constant range the call reaches
/// through it (accessedExtent).
Expected<bool> lowerDeviceCallSites(const Options &O, Module &M) {
  if (!Target::of(M).isDevice())
    return false;
  SmallVector<Site, 4> bodies = collectSites(O, M, {Site::Form::HostBody});
  if (bodies.empty())
    return false;
  LLVMContext &C = M.getContext();
  Error errors = Error::success();
  for (Site &site : bodies) {
    Function *B = site.fn;
    double tau = site.target.value_or(0.0);
    releaseHostBody(*B);
    for (CallBase *CB : callsOf(*B)) {
      if (!isa<CallInst>(CB)) {
        errors = joinErrors(
            std::move(errors),
            userError(*CB, perCallSiteName(B->getName()) +
                               " is reached through an invoke, so this call "
                               "cannot be a Poseidon site"));
        markOutlineTransparent(B);
        continue;
      }
      std::string why;
      for (Use &U : CB->args()) {
        if (!U->getType()->isPointerTy() || pointsNowhere(U.get()) ||
            localObject(U.get(), CB->getFunction()))
          continue;
        Expected<PointerExtent> ext =
            accessedExtent(*B->getArg(U.getOperandNo()));
        if (ext)
          continue;
        why += (Twine(why.empty() ? "" : "; ") + "argument " +
                Twine(U.getOperandNo() + 1) + " is a pointer the call " +
                toString(ext.takeError()))
                   .str();
      }
      if (!why.empty()) {
        errors = joinErrors(
            std::move(errors),
            userError(*CB,
                      perCallSiteName(B->getName()) +
                          " cannot be a Poseidon site: " + why +
                          "; copy the argument into a local object, or pass "
                          "its shadow in the call (enzyme_dup before the "
                          "pointer, the shadow after it)"));
        markOutlineTransparent(B);
        continue;
      }
      SmallVector<Value *, 16> list;
      for (Value *a : CB->args()) {
        Type *T = a->getType();
        list.push_back(activityArg(C, T->isPointerTy() ? "poseidon_shadow"
                                      : T->isFloatingPointTy()
                                          ? "enzyme_out"
                                          : "enzyme_const"));
        list.push_back(a);
      }
      emitMarkerCall(CB, B, tau, list);
    }
  }
  if (errors)
    return std::move(errors);
  return true;
}

int traceToArgIndex(const Value *v) {
  const auto *A = dyn_cast<Argument>(getUnderlyingObject(v, /*MaxLookup=*/0));
  return A ? (int)A->getArgNo() : -1;
}

bool isByValueParam(const Argument &A) {
  return A.hasByValAttr() || A.getParent()->getAttributes().hasParamAttr(
                                 A.getArgNo(), kByValueParam);
}

/// Whether nothing the body does writes the memory `A` points to. The readonly
/// attribute is not enough: under -fgpu-rdc a kernel is weak_odr and nothing
/// infers it.
static bool onlyRead(const Argument &A) {
  if (isReadOnly(A.getParent(), A.getArgNo()))
    return true;
  SmallVector<const Value *, 8> work{&A};
  SmallPtrSet<const Value *, 8> seen{&A};
  while (!work.empty()) {
    const Value *v = work.pop_back_val();
    for (const Use &U : v->uses()) {
      const User *user = U.getUser();
      if (isa<GetElementPtrInst>(user) || isa<BitCastInst>(user) ||
          isa<AddrSpaceCastInst>(user)) {
        if (seen.insert(user).second)
          work.push_back(user);
        continue;
      }
      if (auto *L = dyn_cast<LoadInst>(user)) {
        if (!L->isVolatile())
          continue;
        return false;
      }
      if (auto *CB = dyn_cast<CallBase>(user))
        if (CB->isArgOperand(&U) && isReadOnly(CB, CB->getArgOperandNo(&U)) &&
            isNoCapture(CB, CB->getArgOperandNo(&U)))
          continue;
      return false;
    }
  }
  return true;
}

std::string launchRefString(const LaunchRef &r, StringRef prefix) {
  std::string s = (prefix + Twine(r.param)).str();
  if (r.isField())
    s += "[+" + std::to_string(r.offset) + "]";
  return s;
}

LaunchRef launchFieldOf(const Value *v) {
  if (auto *L = dyn_cast<LoadInst>(v)) {
    if (!L->isSimple())
      return {};
    const DataLayout &DL = L->getModule()->getDataLayout();
    APInt off(DL.getIndexTypeSizeInBits(L->getPointerOperandType()), 0);
    const Value *base =
        L->getPointerOperand()->stripAndAccumulateConstantOffsets(
            DL, off, /*AllowNonInbounds=*/true);
    // A field the body may overwrite is not the value the launch passed.
    auto *A = dyn_cast<Argument>(base);
    if (!A || !isByValueParam(*A) || !onlyRead(*A) || off.isNegative())
      return {};
    return {(int)A->getArgNo(), off.getSExtValue()};
  }
  if (auto *EV = dyn_cast<ExtractValueInst>(v)) {
    auto *A = dyn_cast<Argument>(EV->getAggregateOperand());
    if (!A)
      return {};
    uint64_t off = getAggregateElementOffset(EV->getModule()->getDataLayout(),
                                             A->getType(), EV->getIndices());
    return {(int)A->getArgNo(), (int64_t)off};
  }
  return {};
}

LaunchRef tracePointerRoot(const Value *v) {
  const Value *root = getUnderlyingObject(v, /*MaxLookup=*/0);
  if (const auto *A = dyn_cast<Argument>(root))
    return isByValueParam(*A) ? LaunchRef{} : LaunchRef{(int)A->getArgNo(), -1};
  return root->getType()->isPointerTy() ? launchFieldOf(root) : LaunchRef{};
}

} // namespace poseidon
