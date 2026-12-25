//===- InstrumentSite.cpp - profile generation for a site -----------------===//
//
//                             Enzyme Project
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Instrument.h"

#include "Core/Session.h"
#include "Core/Technique.h"
#include "LibraryFuncs.h"
#include "Sites/Annotations.h"
#include "Sites/CallSites.h"
#include "Sites/Canonicalize.h"
#include "Sites/LaunchManifest.h"
#include "Sites/Markers.h"
#include "Sites/Site.h"
#include "Sites/SiteIdentity.h"
#include "Support/Diagnostics.h"
#include "Support/Utils.h"
#include "Targets/Target.h"
#include "Utils.h"
#include "runtime/profile/DeviceProfiler.h"
#include "runtime/profile/ProfileFormat.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/Twine.h"
#include "llvm/Analysis/TargetLibraryInfo.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/CFG.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/DebugInfoMetadata.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/ValueHandle.h"
#include "llvm/Support/MD5.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"
#include "llvm/Transforms/Utils/Cloning.h"
#include "llvm/Transforms/Utils/EscapeEnumerator.h"
#include "llvm/Transforms/Utils/Local.h"
#include "llvm/Transforms/Utils/ModuleUtils.h"

#include <limits>
#include <map>
#include <optional>
#include <string>

using namespace llvm;

namespace poseidon {

namespace {

/// The instrumented clone of a site body, null if the body holds nothing
/// profilable, with the id of the site and the name and header of its profile.
struct InstrumentedSite {
  Function *clone = nullptr;
  unsigned id = 0;
  std::string profileName, header;
};

/// A body that markers name, and whether each of them lets a run seed any one
/// output of it alone.
struct MarkedBody {
  InstrumentedSite site;
  bool seedsApart = true;
};

} // namespace

/// The id of the site whose profile is `profileName`. The runtimes tell the
/// sites of a whole program apart by it, so it depends on nothing a module
/// numbers for itself.
static unsigned siteIdOf(StringRef profileName) {
  return MD5Hash(profileName) & std::numeric_limits<int>::max();
}

/// Enzyme declares every call of what it differentiates to return, after which
/// the optimizer moves code above a call that ends the program, or drops the
/// call. It does neither past a volatile access, so one follows each call that
/// may not return; one that never does is hidden in a function that does not
/// say so, since nothing would be left behind it.
static void keepCallsThatMayNotReturn(Function &clone) {
  // Enzyme takes the unwind edges away as well.
  for (BasicBlock &BB : clone)
    if (auto *II = dyn_cast<InvokeInst>(BB.getTerminator()))
      changeToCall(II);
  removeUnreachableBlocks(clone);

  SmallVector<CallInst *, 8> calls;
  for (Instruction &I : instructions(clone))
    if (auto *CI = dyn_cast<CallInst>(&I);
        CI && !CI->willReturn() && !CI->isMustTailCall())
      calls.push_back(CI);
  if (calls.empty())
    return;
  IRBuilder<> B(&*clone.getEntryBlock().getFirstInsertionPt());
  Value *fence = B.CreateAlloca(B.getInt8Ty(), nullptr, "poseidon.fence");
  for (CallInst *CI : calls) {
    B.SetInsertPoint(CI->getNextNode());
    B.CreateStore(B.getInt8(0), fence, /*isVolatile=*/true);
    if (!CI->doesNotReturn() || !CI->getCalledFunction())
      continue;
    SmallVector<Value *, 4> args;
    SmallVector<Type *, 4> types;
    for (Value *A : CI->args())
      if (!isa<Constant>(A)) {
        args.push_back(A);
        types.push_back(A->getType());
      }
    Function *leave = Function::Create(
        FunctionType::get(B.getVoidTy(), types, false),
        GlobalValue::InternalLinkage, "poseidon.leave", clone.getParent());
    leave->addFnAttr(Attribute::NoInline);
    leave->addFnAttr(Attribute::OptimizeNone);
    B.SetInsertPoint(CI);
    B.CreateCall(leave, args)->setDebugLoc(CI->getDebugLoc());
    B.SetInsertPoint(BasicBlock::Create(B.getContext(), "entry", leave));
    if (!CI->use_empty())
      CI->replaceAllUsesWith(PoisonValue::get(CI->getType()));
    CI->removeFromParent();
    B.Insert(CI);
    CI->setDebugLoc(DebugLoc());
    for (auto [value, param] : zip(args, leave->args()))
      CI->replaceUsesOfWith(value, &param);
    B.CreateUnreachable();
  }
}

/// Canonicalize, slot-number and instrument a clone of the site body `F`
/// exactly as profile use canonicalizes and slot-numbers it, with its memory
/// traffic when `traffic` is set. publishHeader completes the site.
static InstrumentedSite instrumentSite(Session &S, Function &F,
                                       bool traffic = false) {
  Function *clone = canonicalize(F);
  S.SiteClones.push_back(clone);
  setSlotMetadata(*clone);
  // Before the probes, which break the shapes a technique reads.
  std::string techniqueHeader;
  raw_string_ostream techniqueOS(techniqueHeader);
  for (const Technique *T : techniques())
    if (T->enabled(S.Opts))
      T->writeProfileHeader(S.Opts, *clone, techniqueOS);
  // The probes take the place of the operands the digest names.
  const std::string hash = canonicalFormHash(*clone);
  if (!Target::of(*F.getParent()).isDevice())
    keepCallsThatMayNotReturn(*clone);
  InstrumentedSite site;
  site.profileName = bodyProfileStem(S.get<SiteRecords>(), F);
  site.id = siteIdOf(site.profileName);
  if (!instrumentForProfiling(*clone, site.id, site.profileName)) {
    clone->eraseFromParent();
    return site;
  }
  site.clone = clone;
  {
    raw_string_ostream os(site.header);
    os << kProfileKeySiteId << " = " << site.id << '\n' << techniqueHeader;
    os << kProfileKeyCanonicalHash << " = " << hash << '\n';
    if (traffic)
      os << instrumentTraffic(*clone, site.profileName);
  }
  return site;
}

/// Completes the header of `site`, `outputs` of whose outputs a run can seed
/// alone, and gives it to the profiles.
static void publishHeader(InstrumentedSite &site, unsigned outputs) {
  if (outputs > 1)
    raw_string_ostream(site.header)
        << kProfileKeyOutputs << " = " << outputs << '\n';
  emitProfileStaticData(*site.clone, site.profileName, site.header);
}

static Expected<CallInst *> withShadows(CallInst *CI, MarkedBody &body,
                                        const MarkerArgs &marker, bool print);

/// The reverse-mode request over `args`, whose first is the instrumented clone,
/// of type `FT`, or taking exactly `args` and returning `ret` when FT is null.
static CallInst *emitAutodiffRequest(IRBuilder<> &B, Type *ret,
                                     ArrayRef<Value *> args,
                                     FunctionType *FT = nullptr) {
  if (!FT) {
    SmallVector<Type *, 32> argTys;
    for (Value *a : args)
      argTys.push_back(a->getType());
    FT = FunctionType::get(ret, argTys, false);
  }
  Function *autodiff =
      Function::Create(FT, GlobalValue::ExternalLinkage, kAutodiffRequest,
                       B.GetInsertBlock()->getModule());
  return B.CreateCall(FT, autodiff, args);
}

/// Puts `request`, emitted in front of the site's call `CB`, in the place of CB
/// and returns what stands there. Enzyme makes an invoke of a request a call,
/// so an invoke invokes a function that holds the request.
static CallBase *replaceByRequest(CallBase *CB, CallInst *request) {
  request->setDebugLoc(CB->getDebugLoc());
  if (!isa<InvokeInst>(CB)) {
    CB->replaceAllUsesWith(request);
    CB->eraseFromParent();
    return request;
  }
  SmallVector<Value *, 16> args;
  SmallVector<Type *, 16> types;
  for (Value *A : request->args())
    if (!isActivityMarker(A) && !isa<Constant>(A)) {
      args.push_back(A);
      types.push_back(A->getType());
    }
  Function *caller = CB->getFunction();
  Function *holder = Function::Create(
      FunctionType::get(request->getType(), types, false),
      GlobalValue::InternalLinkage, "poseidon.request", caller->getParent());
  // What decides how a vector is passed.
  for (StringRef target : {"target-cpu", "target-features"})
    if (Attribute A = caller->getFnAttribute(target); A.isValid())
      holder->addFnAttr(A);
  IRBuilder<> B(BasicBlock::Create(holder->getContext(), "entry", holder));
  for (Use &U : request->args())
    if (auto *read = dyn_cast<Instruction>(U.get());
        read && isActivityMarker(read))
      U.set(B.Insert(read->clone()));
  request->removeFromParent();
  B.Insert(request);
  for (auto [value, param] : zip(args, holder->args()))
    request->replaceUsesOfWith(value, &param);
  if (request->getType()->isVoidTy())
    B.CreateRetVoid();
  else
    B.CreateRet(request);
  return replaceCall(CB, *holder, args);
}

/// Profile generation. The marker becomes an ordinary reverse-mode derivative
/// request over the instrumented clone: the custom derivative on each probe is
/// what puts the gradient record inside the reverse pass, so the host's AD
/// needs no profiling mode of its own.
static Expected<bool> profileMarker(Session &S, CallBase *CI,
                                    MapVector<Function *, MarkedBody> &bodies) {
  Expected<Function *> target = markerTarget(CI);
  if (!target)
    return target.takeError();
  Function *F = *target;
  Expected<MarkerArgs> marker = parseMarker(CI, F);
  if (!marker)
    return marker.takeError();

  // Two annotations on the same body share one instrumented clone, so their
  // executions accumulate into one profile record.
  MarkedBody &body = bodies[F];
  if (!body.site.clone) {
    body.site = instrumentSite(S, *F);
    if (!body.site.clone) {
      diagnose(*CI, Twine("no profilable operation in ") + F->getName(),
               DS_Warning);
      return false;
    }
  }
  Function *clone = body.site.clone;
  if (!marker->madeShadows.empty()) {
    auto *call = dyn_cast<CallInst>(CI);
    if (!call)
      return userError(*CI, perCallSiteName(F->getName()) +
                                " is reached through an invoke, so this call "
                                "cannot be a Poseidon site");
    Expected<CallInst *> shadowed =
        withShadows(call, body, *marker, S.Opts.Diagnostics.Print);
    if (!shadowed)
      return shadowed.takeError();
    CI = *shadowed;
    marker = parseMarker(CI, F);
    if (!marker)
      return marker.takeError();
  } else {
    body.seedsApart = false;
  }

  Module &M = *CI->getModule();
  // A request returns the gradient unless asked for the primal, and the
  // program goes on computing with the value of a marker call of F's type.
  const bool returnPrimal =
      !CI->use_empty() && marker->returnsPrimal &&
      llvm::none_of(CI->args(), [](Value *A) {
        return isActivityMarker(A, "enzyme_primal_return");
      });
  LLVMContext &C = M.getContext();
  AttributeList old = CI->getAttributes();
  SmallVector<Value *, 16> args;
  SmallVector<AttributeSet, 16> argAttrs;
  for (size_t i = 0; i < CI->arg_size(); ++i) {
    if (!marker->forward[i])
      continue;
    args.push_back(i == marker->function ? clone : CI->getArgOperand(i));
    argAttrs.push_back(old.getParamAttrs(i));
    if (i == marker->function && returnPrimal) {
      args.push_back(activityArg(C, "enzyme_primal_return"));
      argAttrs.emplace_back();
    }
  }

  // The request takes the marker's type when its arguments are that type's
  // parameters. A marker with a fixed list of parameters (a C++
  // instantiation) has none for enzyme_primal_return, and has two for a
  // poseidon_tau and its target, which the request leaves out; the request
  // then takes a variadic type.
  FunctionType *FT = CI->getFunctionType();
  if (!FT->isVarArg() && args.size() != FT->getNumParams())
    FT = FunctionType::get(CI->getType(), {clone->getType()},
                           /*isVarArg=*/true);
  IRBuilder<> Builder(CI);
  CallInst *adCall = emitAutodiffRequest(Builder, CI->getType(), args, FT);
  adCall->getCalledFunction()->setCallingConv(CI->getCallingConv());
  adCall->setCallingConv(CI->getCallingConv());
  adCall->setAttributes(
      AttributeList::get(C, old.getFnAttrs(), old.getRetAttrs(), argAttrs));
  replaceByRequest(CI, adCall);
  return true;
}

/// The first type `isLeaf` accepts among `T` and, through struct fields in
/// order and array elements, the types `T` is made of; null if there is none.
static Type *findLeafType(Type *T, function_ref<bool(Type *)> isLeaf) {
  if (isLeaf(T))
    return T;
  if (auto *ST = dyn_cast<StructType>(T))
    for (Type *E : ST->elements())
      if (Type *L = findLeafType(E, isLeaf))
        return L;
  if (auto *AT = dyn_cast<ArrayType>(T))
    return findLeafType(AT->getElementType(), isLeaf);
  return nullptr;
}

static bool isFPLeaf(Type *T) { return T->isFPOrFPVectorTy(); }

static bool isPointerLeaf(Type *T) { return T->isPointerTy(); }

namespace {

/// `p` as a root pointer, the variable index terms of its address arithmetic
/// (value and scale, in value order) and a constant byte offset, through every
/// GEP and pointer cast. Two pointers with the same root and terms lie a
/// constant distance apart, however the frontend ordered the casts and GEPs.
struct Address {
  const Value *root = nullptr;
  SmallVector<std::pair<const Value *, int64_t>, 2> terms;
  int64_t offset = 0;
};

} // namespace

static Address addressOf(const Value *p, const DataLayout &DL) {
  Address a;
  MapVector<const Value *, int64_t> terms;
  for (;;) {
    if (auto *GEP = dyn_cast<GEPOperator>(p)) {
      unsigned bits = DL.getIndexTypeSizeInBits(GEP->getType());
      SmallMapVector<Value *, APInt, 4> variable;
      APInt constant(bits, 0);
      if (!GEP->collectOffset(DL, bits, variable, constant))
        break;
      a.offset += constant.getSExtValue();
      for (auto &[v, scale] : variable)
        terms[v] += scale.getSExtValue();
      p = GEP->getPointerOperand();
    } else if (auto *O = dyn_cast<Operator>(p);
               O && (O->getOpcode() == Instruction::BitCast ||
                     O->getOpcode() == Instruction::AddrSpaceCast)) {
      p = O->getOperand(0);
    } else {
      break;
    }
  }
  a.root = p;
  for (auto &[v, scale] : terms)
    if (scale)
      a.terms.push_back({v, scale});
  llvm::sort(a.terms);
  return a;
}

/// Each floating-point scalar of a `T` at byte `at`, by its own byte.
static void forEachFPScalar(Type *T, int64_t at, const DataLayout &DL,
                            function_ref<void(int64_t at, Type *scalar)> mark) {
  if (T->isFloatingPointTy()) {
    mark(at, T);
  } else if (auto *ST = dyn_cast<StructType>(T)) {
    const StructLayout *SL = DL.getStructLayout(ST);
    for (auto [i, E] : enumerate(ST->elements()))
      forEachFPScalar(E, at + SL->getElementOffset(i), DL, mark);
  } else if (isa<ArrayType, FixedVectorType>(T) && findLeafType(T, isFPLeaf)) {
    auto *AT = dyn_cast<ArrayType>(T);
    const uint64_t n =
        AT ? AT->getNumElements() : cast<FixedVectorType>(T)->getNumElements();
    Type *E = T->getContainedType(0);
    for (uint64_t i = 0; i < n; ++i)
      forEachFPScalar(E, at + i * DL.getTypeAllocSize(E), DL, mark);
  }
}

/// Every floating-point scalar a store or atomicrmw of `clone` writes, or a
/// copy out of an object of its own, with each object the pointer it writes
/// through may point into and the constant part of its distance from there. The
/// pointer may choose between objects, or between an object and null: a view
/// that holds null when it is empty writes into the object it was made from.
static void forEachWrite(
    Function &clone,
    function_ref<void(const Value *obj, int64_t at, Type *scalar)> mark) {
  const DataLayout &DL = clone.getParent()->getDataLayout();
  // Writes `bytes` bytes of a `T`, from its byte `from` on.
  auto write = [&](Value *ptr, Type *T, int64_t from = 0,
                   uint64_t bytes = UINT64_MAX) {
    SmallVector<const Value *, 4> objs;
    getUnderlyingObjects(ptr, objs, /*LI=*/nullptr, /*MaxLookup=*/0);
    const int64_t start = addressOf(ptr, DL).offset;
    for (const Value *obj : objs)
      if (!isa<ConstantPointerNull>(obj))
        forEachFPScalar(T, -from, DL, [&](int64_t at, Type *scalar) {
          if (at >= 0 && at + DL.getTypeStoreSize(scalar) <= bytes)
            mark(obj, start + at, scalar);
        });
  };
  for (Instruction &I : instructions(clone)) {
    if (auto *SI = dyn_cast<StoreInst>(&I)) {
      write(SI->getPointerOperand(), SI->getValueOperand()->getType());
    } else if (auto *RMW = dyn_cast<AtomicRMWInst>(&I)) {
      write(RMW->getPointerOperand(), RMW->getValOperand()->getType());
    } else if (auto *MT = dyn_cast<AnyMemTransferInst>(&I)) {
      const Address source = addressOf(MT->getRawSource(), DL);
      const auto *length = dyn_cast<ConstantInt>(MT->getLength());
      if (auto *AI = dyn_cast<AllocaInst>(source.root))
        write(MT->getRawDest(), AI->getAllocatedType(), source.offset,
              length ? length->getZExtValue() : UINT64_MAX);
    }
  }
}

/// Which parameters the site writes through, and in what element width. An
/// application does not say which of its buffers are outputs, and reverse mode
/// needs to know: the output shadows are the ones the seed goes into.
static void collectOutputParams(Function &clone,
                                SmallVectorImpl<unsigned> &seedWidth) {
  seedWidth.assign(clone.arg_size(), 0);
  forEachWrite(clone, [&](const Value *obj, int64_t, Type *scalar) {
    if (const auto *A = dyn_cast<Argument>(obj))
      seedWidth[A->getArgNo()] =
          std::max(seedWidth[A->getArgNo()], scalar->getScalarSizeInBits() / 8);
  });
}

static bool holdsPointer(Type *T) { return findLeafType(T, isPointerLeaf); }

namespace {

/// Where an aggregate of type `T` holds pointers: the byte offset of each from
/// the aggregate's start and the insertvalue path that reaches it, in layout
/// order.
struct PointerField {
  uint64_t offset;
  SmallVector<unsigned, 4> path;
};

} // namespace

static void pointerFields(const DataLayout &DL, Type *T, uint64_t offset,
                          SmallVectorImpl<unsigned> &path,
                          SmallVectorImpl<PointerField> &out) {
  if (T->isPointerTy()) {
    out.push_back({offset, SmallVector<unsigned, 4>(path.begin(), path.end())});
    return;
  }
  if (!holdsPointer(T))
    return;
  if (auto *ST = dyn_cast<StructType>(T)) {
    const StructLayout *SL = DL.getStructLayout(ST);
    for (unsigned i = 0; i < ST->getNumElements(); ++i) {
      path.push_back(i);
      pointerFields(DL, ST->getElementType(i), offset + SL->getElementOffset(i),
                    path, out);
      path.pop_back();
    }
  } else if (auto *AT = dyn_cast<ArrayType>(T)) {
    uint64_t size = DL.getTypeAllocSize(AT->getElementType());
    for (uint64_t i = 0; i < AT->getNumElements(); ++i) {
      path.push_back((unsigned)i);
      pointerFields(DL, AT->getElementType(), offset + i * size, path, out);
      path.pop_back();
    }
  }
}

/// The pointer fields of by-value aggregate parameters the site writes through,
/// in the element width it writes: collectOutputParams for the pointers a
/// kernel's lambda captured.
static void collectOutputFields(Function &clone,
                                std::map<LaunchRef, unsigned> &seedWidth) {
  forEachWrite(clone, [&](const Value *obj, int64_t, Type *scalar) {
    LaunchRef r = tracePointerRoot(obj);
    if (r.isField())
      seedWidth[r] = std::max(seedWidth[r], scalar->getScalarSizeInBits() / 8);
  });
}

/// How many outputs of the site instrumented as `clone` runs can seed one at a
/// time: the pointers it writes floating-point values through, parameters
/// first. One if it returns such a value, which every run seeds.
static unsigned countOutputs(Function &clone) {
  if (clone.getReturnType()->isFPOrFPVectorTy())
    return 1;
  SmallVector<unsigned, 8> seedWidth;
  collectOutputParams(clone, seedWidth);
  std::map<LaunchRef, unsigned> fieldSeedWidth;
  collectOutputFields(clone, fieldSeedWidth);
  return llvm::count_if(seedWidth, [](unsigned width) { return width != 0; }) +
         fieldSeedWidth.size();
}

namespace {
/// A pointer the profiled kernel takes a shadow of: parameter `param` itself
/// (offset -1), or the pointer field at byte `offset` and member `path` of
/// the aggregate it takes; `seed` is the width the shadow is seeded at, 0 for
/// an input.
struct Shadowed {
  unsigned param;
  int64_t offset;
  SmallVector<unsigned, 4> path;
  unsigned seed;
};
} // namespace

/// The pointers of kernel `K` whose shadows its profiled form takes, in
/// parameter order, seeded as the outputs of the instrumented `clone`; none
/// for a parameter the clone does not use, whose argument may be anything.
static SmallVector<Shadowed, 8> shadowedPointers(Function &K, Function &clone) {
  const DataLayout &DL = K.getParent()->getDataLayout();
  SmallVector<unsigned, 8> seedWidth;
  collectOutputParams(clone, seedWidth);
  std::map<LaunchRef, unsigned> fieldSeedWidth;
  collectOutputFields(clone, fieldSeedWidth);

  // The aggregate a parameter passes by value or as a value, if it holds a
  // pointer.
  auto aggregateOf = [&](unsigned i) -> Type * {
    Type *T = K.getArg(i)->hasByValAttr()   ? K.getParamByValType(i)
              : K.getArg(i)->hasByRefAttr() ? K.getParamByRefType(i)
                                            : K.getArg(i)->getType();
    return T->isAggregateType() && holdsPointer(T) ? T : nullptr;
  };
  SmallVector<Shadowed, 8> shadowed;
  for (unsigned i = 0; i < K.arg_size(); ++i) {
    if (clone.getArg(i)->use_empty())
      continue;
    if (Type *T = aggregateOf(i)) {
      SmallVector<unsigned, 4> path;
      SmallVector<PointerField, 8> fields;
      pointerFields(DL, T, 0, path, fields);
      for (PointerField &f : fields) {
        LaunchRef r{(int)i, (int64_t)f.offset};
        auto it = fieldSeedWidth.find(r);
        shadowed.push_back(
            {i, r.offset, f.path, it == fieldSeedWidth.end() ? 0 : it->second});
      }
    } else if (K.getArg(i)->getType()->isPointerTy() &&
               !K.getArg(i)->hasByValAttr() && !K.getArg(i)->hasByRefAttr()) {
      shadowed.push_back({i, -1, {}, seedWidth[i]});
    }
  }
  return shadowed;
}

/// A kernel with the parameters of `K` and one pointer parameter per entry of
/// `shadowed`, launched as `K` is.
static Function *createProfiledKernel(Function &K,
                                      ArrayRef<Shadowed> shadowed) {
  LLVMContext &C = K.getContext();
  SmallVector<Type *, 16> params(K.getFunctionType()->params());
  Type *PtrTy = getInt8PtrTy(C);
  for (size_t k = 0; k < shadowed.size(); ++k)
    params.push_back(PtrTy);

  Function *P = Function::Create(
      FunctionType::get(Type::getVoidTy(C), params, false), K.getLinkage(),
      K.getName() + ".poseidon.profile", K.getParent());
  P->setCallingConv(K.getCallingConv());
  // Function attributes only: the parameter attributes describe the primal
  // kernel's accesses, which say nothing about the shadows or about what the
  // reverse pass touches. A by-value aggregate keeps the byval that makes it
  // one, which is how the launch passes it.
  P->setAttributes(AttributeList::get(C, K.getAttributes().getFnAttrs(),
                                      AttributeSet(), {}));
  for (unsigned i = 0; i < K.arg_size(); ++i)
    if (K.getArg(i)->hasByValAttr() || K.getArg(i)->hasByRefAttr()) {
      P->addParamAttr(
          i, K.getArg(i)->hasByValAttr()
                 ? Attribute::getWithByValType(C, K.getParamByValType(i))
                 : Attribute::getWithByRefType(C, K.getParamByRefType(i)));
      if (MaybeAlign align = K.getParamAlign(i))
        P->addParamAttr(i, Attribute::getWithAlignment(C, *align));
    }
  P->setMemoryEffects(MemoryEffects::unknown());
  // The profiled kernel is launched with the original's block shape. The
  // probes it calls are linked into this module and compiled under the same
  // bound.
  Target::of(*K.getParent()).boundProfiledLaunch(*P);
  return P;
}

/// The body of the profiled kernel `P` of `K`: a reverse-mode request over the
/// instrumented `clone` that passes each pointer of `shadowed` with the shadow
/// P takes for it.
static void emitProfiledBody(Function &P, Function &K, Function &clone,
                             ArrayRef<Shadowed> shadowed) {
  LLVMContext &C = K.getContext();
  const DataLayout &DL = K.getParent()->getDataLayout();
  IRBuilder<> B(BasicBlock::Create(C, "entry", &P));
  SmallVector<Value *, 32> args{&clone};
  unsigned shadow = K.arg_size();
  const Shadowed *next = shadowed.begin();
  for (unsigned i = 0; i < K.arg_size(); ++i) {
    Value *a = P.getArg(i);
    if (a->getType() != clone.getArg(i)->getType())
      a = B.CreateAddrSpaceCast(a, clone.getArg(i)->getType());
    const Shadowed *first = next;
    while (next != shadowed.end() && next->param == i)
      ++next;
    if (first == next) {
      args.push_back(activityArg(C, "enzyme_const"));
      args.push_back(a);
      continue;
    }
    // Every pointer is duplicated, inputs included: with a constant input the
    // computation reading it has no active argument and Enzyme drops the
    // reverse pass the profile is recorded from. An aggregate's shadow is the
    // aggregate with each pointer replaced by its shadow.
    Value *sh = nullptr;
    if (first->offset < 0) {
      sh = B.CreatePointerBitCastOrAddrSpaceCast(P.getArg(shadow++),
                                                 a->getType());
    } else if (Type *T = K.getArg(i)->hasByValAttr()
                             ? K.getParamByValType(i)
                             : K.getArg(i)->getParamByRefType()) {
      Align align = K.getParamAlign(i).valueOrOne();
      AllocaInst *copy = B.CreateAlloca(T);
      copy->setAlignment(std::max(align, copy->getAlign()));
      B.CreateMemCpy(copy, copy->getAlign(), a, align, DL.getTypeAllocSize(T));
      for (const Shadowed *f = first; f != next; ++f)
        B.CreateStore(P.getArg(shadow++),
                      B.CreateConstInBoundsGEP1_64(B.getInt8Ty(), copy,
                                                   (uint64_t)f->offset));
      sh = B.CreatePointerBitCastOrAddrSpaceCast(copy, a->getType());
    } else {
      sh = a;
      for (const Shadowed *f = first; f != next; ++f)
        sh = B.CreateInsertValue(sh, P.getArg(shadow++), f->path);
    }
    args.push_back(activityArg(C, "enzyme_dup"));
    args.push_back(a);
    args.push_back(sh);
  }

  emitAutodiffRequest(B, Type::getVoidTy(C), args);
  B.CreateRetVoid();
}

/// Records for the host half how a launch of the profiled kernel
/// `kernelName`, of `numArgs` original arguments, fills in `shadowed`, and the
/// header of its profile `profileName`.
static void recordProfiledLaunch(Session &S, StringRef kernelName,
                                 unsigned siteId, unsigned numArgs,
                                 ArrayRef<Shadowed> shadowed,
                                 StringRef profileName, StringRef header) {
  bool anyField =
      llvm::any_of(shadowed, [](const Shadowed &s) { return s.offset >= 0; });
  std::string message;
  if (S.Opts.Diagnostics.Print) {
    raw_string_ostream msg(message);
    msg << "[poseidon] " << kernelName << ": site " << siteId << ", "
        << shadowed.size() << " shadow buffer(s), output(s)";
    for (const Shadowed &s : shadowed)
      if (s.seed) {
        msg << ' ' << s.param;
        if (s.offset >= 0)
          msg << "[+" << s.offset << ']';
      }
    msg << '\n';
  }
  recordDescriptor(
      S.get<LaunchManifest>(), LaunchKind::Profiling, kernelName,
      [&](raw_ostream &os) {
        os << ' ' << siteId << ' ' << numArgs << ' ' << shadowed.size();
        for (const Shadowed &s : shadowed)
          os << ' ' << s.param;
        for (const Shadowed &s : shadowed)
          os << ' ' << s.seed;
        if (anyField) {
          os << " off";
          for (const Shadowed &s : shadowed)
            os << ' ' << std::max<int64_t>(s.offset, 0);
        }
      },
      std::move(message));
  // The host half registers it with the profiling runtime, so that a kernel
  // that never launches still gets a profile, one saying so.
  recordProfileHeader(S.get<LaunchManifest>(), kernelName, profileName, header);
}

/// Profile generation for an attribute site. The kernel keeps its name, its
/// launch handle and its original parameters and gains one shadow parameter per
/// pointer the launch passes: a pointer parameter, or a pointer field of an
/// aggregate it takes by value (the captures of a lambda). Its body becomes the
/// derivative request over the instrumented clone. The host half of the same
/// compilation reads the descriptor recorded here and fills those shadows in at
/// every launch.
static Expected<bool> profileKernel(Session &S, Function &K) {
  // The derivative keeps a shadow next to every shared buffer that holds
  // floating-point data.
  const Target &T = Target::of(K);
  const DataLayout &DL = K.getParent()->getDataLayout();
  uint64_t sharedBytes = 0;
  for (const GlobalVariable *G : T.staticSharedOf(K)) {
    const uint64_t size = DL.getTypeAllocSize(G->getValueType());
    sharedBytes += findLeafType(G->getValueType(), isFPLeaf) ? 2 * size : size;
  }
  if (const uint64_t limit = T.maxStaticSharedBytes(); sharedBytes > limit) {
    diagnose(K,
             displayName(K) + " would declare " + Twine(sharedBytes) +
                 " bytes of static shared memory once profiled, with a shadow "
                 "next to each floating-point shared buffer, above the " +
                 Twine(limit) +
                 " a kernel can declare; the kernel is not profiled and stays "
                 "as written",
             DS_Warning);
    return false;
  }

  Function *body = nullptr;
  Expected<CallInst *> outlined =
      outlineKernelBody(S.get<SiteRecords>(), K, body);
  if (!outlined)
    return outlined.takeError();
  CallInst *call = *outlined;

  InstrumentedSite site = instrumentSite(S, *body, /*traffic=*/true);
  if (!site.clone) {
    diagnose(K, body->getSubprogram(),
             displayName(K) +
                 " holds no floating-point operation the pass profiles; the "
                 "kernel is not profiled and stays as written",
             DS_Warning);
    inlineKernelBody(call, body);
    // Outlined and folded back, the kernel is new code to the analyses.
    return true;
  }

  publishHeader(site, countOutputs(*site.clone));
  SmallVector<Shadowed, 8> shadowed = shadowedPointers(K, *site.clone);
  Function *P = createProfiledKernel(K, shadowed);
  emitProfiledBody(*P, K, *site.clone, shadowed);

  const std::string kernelName = K.getName().str();
  const unsigned numArgs = K.arg_size();
  P->addFnAttr(kSiteLowered);
  K.replaceAllUsesWith(P);
  K.eraseFromParent();
  if (body->use_empty())
    body->eraseFromParent();
  P->setName(kernelName);
  recordProfiledLaunch(S, kernelName, site.id, numArgs, shadowed,
                       site.profileName, site.header);
  return true;
}

static Constant *constantArray(Module &M, Type *T, ArrayRef<Constant *> elts) {
  return privateConstant(
      M, ConstantArray::get(ArrayType::get(T, elts.size()), elts),
      "poseidon.site");
}

/// The source name of a parameter, for the runtime's diagnostics.
static std::string paramName(Function &B, Argument &A) {
  if (A.hasName())
    return A.getName().str();
  if (DISubprogram *SP = B.getSubprogram())
    for (auto *N : SP->getRetainedNodes())
      if (auto *V = dyn_cast<DILocalVariable>(N))
        if (V->getArg() == A.getArgNo() + 1)
          return V->getName().str();
  return "";
}

/// The stack objects of `F` that a call in it is passed; a site may be reached
/// through any call.
static SmallSetVector<AllocaInst *, 8> passedStackObjects(Function &F) {
  SmallSetVector<AllocaInst *, 8> objects;
  for (Instruction &I : instructions(F)) {
    auto *CB = dyn_cast<CallBase>(&I);
    if (!CB || isa<IntrinsicInst>(CB) || CB->isInlineAsm())
      continue;
    if (Function *callee = CB->getCalledFunction()) {
      StringRef name = callee->getName();
      if (name.starts_with("__poseidon") || name.starts_with("poseidon") ||
          name.starts_with("__enzyme"))
        continue;
    }
    for (Value *arg : CB->args())
      if (arg->getType()->isPointerTy())
        if (auto *AI = dyn_cast<AllocaInst>(getUnderlyingObject(arg)))
          objects.insert(AI);
  }
  return objects;
}

/// Tells the runtime, which cannot size a stack object itself, of each of
/// `objects` where its life begins, and drops them wherever `F` is left, by an
/// exception too.
static void registerStackObjects(Function &F, ArrayRef<AllocaInst *> objects) {
  Module &M = *F.getParent();
  const DataLayout &DL = M.getDataLayout();
  LLVMContext &C = M.getContext();
  Type *Void = Type::getVoidTy(C), *I32 = Type::getInt32Ty(C),
       *I64 = Type::getInt64Ty(C);
  auto entry = [&](StringRef name, Type *ret, ArrayRef<Type *> params) {
    FunctionCallee hook =
        getProfilerHook(M, name, FunctionType::get(ret, params, false));
    cast<Function>(hook.getCallee())->setDoesNotThrow();
    return hook;
  };
  FunctionCallee depthOf =
      entry(POSEIDON_ENTRY_NAME(POSEIDON_STACK_DEPTH), I32, {});
  FunctionCallee push = entry(POSEIDON_ENTRY_NAME(POSEIDON_STACK_PUSH), Void,
                              {getInt8PtrTy(C), I64, I32});
  FunctionCallee pop =
      entry(POSEIDON_ENTRY_NAME(POSEIDON_STACK_POP), Void, I32);

  BasicBlock &top = F.getEntryBlock();
  CallInst *depth =
      IRBuilder<>(&*top.getFirstInsertionPt()).CreateCall(depthOf);
  for (AllocaInst *AI : objects) {
    // An object of an inner scope begins its life each time that is entered.
    SmallVector<Instruction *, 2> births;
    for (User *U : AI->users())
      if (auto *II = dyn_cast<IntrinsicInst>(U);
          II && II->getIntrinsicID() == Intrinsic::lifetime_start)
        births.push_back(II);
    if (births.empty())
      births.push_back(AI);
    for (Instruction *birth : births) {
      IRBuilder<> B(birth->getNextNode());
      Value *bytes =
          B.CreateMul(B.CreateZExtOrTrunc(AI->getArraySize(), I64),
                      B.getInt64(DL.getTypeAllocSize(AI->getAllocatedType())));
      B.CreateCall(push, {AI, bytes, depth});
    }
  }
  EscapeEnumerator exits(F, "poseidon.stack.pop");
  while (IRBuilder<> *B = exits.Next())
    B->CreateCall(pop, depth);
}

void registerStackArrays(Session &S, Module &M) {
  SmallPtrSet<Function *, 8> clones;
  for (WeakVH &handle : S.SiteClones)
    if (auto *F = dyn_cast_or_null<Function>(handle))
      clones.insert(F);
  for (Function &F : M) {
    // The objects of a coroutine move to a frame on the heap.
    if (F.isDeclaration() || clones.count(&F) || F.isPresplitCoroutine())
      continue;
    const SmallSetVector<AllocaInst *, 8> objects = passedStackObjects(F);
    if (!objects.empty())
      registerStackObjects(F, objects.getArrayRef());
  }
}

/// The extent of every global this module defines, registered before main.
void registerGlobals(Module &M) {
  LLVMContext &C = M.getContext();
  const DataLayout &DL = M.getDataLayout();
  Type *PtrTy = getInt8PtrTy(C);
  Type *I64 = Type::getInt64Ty(C);
  StructType *entryTy = StructType::get(C, {PtrTy, I64});
  SmallVector<Constant *, 32> entries;
  for (GlobalVariable &GV : M.globals()) {
    StringRef name = GV.getName();
    if (GV.isDeclaration() || GV.isThreadLocal() || GV.getAddressSpace() ||
        GV.hasAvailableExternallyLinkage() || name.starts_with("llvm.") ||
        GV.getSection() == "llvm.metadata" || name.starts_with("poseidon"))
      continue;
    uint64_t bytes = DL.getTypeAllocSize(GV.getValueType());
    if (bytes)
      entries.push_back(
          ConstantStruct::get(entryTy, {&GV, ConstantInt::get(I64, bytes)}));
  }
  if (entries.empty())
    return;
  Constant *table = constantArray(M, entryTy, entries);
  FunctionCallee reg = M.getOrInsertFunction(
      POSEIDON_ENTRY_NAME(POSEIDON_REGISTER_GLOBALS),
      FunctionType::get(Type::getVoidTy(C), {PtrTy, I64}, false));
  Function *ctor =
      Function::Create(FunctionType::get(Type::getVoidTy(C), {}, false),
                       GlobalValue::InternalLinkage, "poseidon.globals", &M);
  ctor->addFnAttr(Attribute::NoUnwind);
  IRBuilder<> B(BasicBlock::Create(C, "entry", ctor));
  B.CreateCall(reg, {table, ConstantInt::get(I64, entries.size())});
  B.CreateRetVoid();
  appendToGlobalCtors(M, ctor, 0);
}

namespace {

struct HostSiteData {
  Function *clone;
  unsigned siteId;
  // The pointer parameters the clone uses, in order.
  SmallVector<unsigned, 8> ptrParams;
  Constant *name, *param, *seed, *paramNames;
};

} // namespace

/// Makes the body `F` of a host site the reverse-mode request over its
/// instrumented clone: the runtime finds the allocation each pointer argument
/// points into and hands back its shadow, and a floating-point return is seeded
/// by the request itself. The request stands in a function of its own because
/// Enzyme lets no handler catch what it throws.
static void emitProfiledHostBody(Function &F, const HostSiteData &D) {
  Module &M = *F.getParent();
  LLVMContext &C = M.getContext();
  Type *PtrTy = getInt8PtrTy(C);
  const unsigned nptr = D.ptrParams.size();
  ArrayType *arrTy = ArrayType::get(PtrTy, nptr);

  // The parameter attributes describe the body's accesses, not the request's.
  F.deleteBody();
  F.setLinkage(GlobalValue::InternalLinkage);
  F.setAttributes(AttributeList::get(C, F.getAttributes().getFnAttrs(),
                                     AttributeSet(), {}));
  F.setMemoryEffects(MemoryEffects::unknown());
  for (CallBase *CB : callsOf(F))
    CB->setAttributes(AttributeList());

  IRBuilder<> B(BasicBlock::Create(C, "entry", &F));
  Value *shadows = nullptr;
  if (nptr) {
    Value *ptrs = B.CreateAlloca(arrTy, nullptr, "poseidon.ptrs");
    shadows = B.CreateAlloca(arrTy, nullptr, "poseidon.shadows");
    for (unsigned k = 0; k < nptr; ++k)
      B.CreateStore(F.getArg(D.ptrParams[k]),
                    B.CreateConstInBoundsGEP2_32(arrTy, ptrs, 0, k));
    FunctionCallee request = M.getOrInsertFunction(
        POSEIDON_ENTRY_NAME(POSEIDON_HOST_SHADOWS),
        FunctionType::get(B.getVoidTy(),
                          {PtrTy, B.getInt32Ty(), B.getInt32Ty(), PtrTy, PtrTy,
                           PtrTy, PtrTy, PtrTy},
                          false));
    B.CreateCall(request, {D.name, B.getInt32(D.siteId), B.getInt32(nptr), ptrs,
                           D.param, D.seed, D.paramNames, shadows});
  }

  SmallVector<Value *, 32> args{D.clone};
  if (!F.getReturnType()->isVoidTy())
    args.push_back(activityArg(C, "enzyme_primal_return"));
  unsigned k = 0;
  for (Argument &A : F.args()) {
    if (k < nptr && D.ptrParams[k] == A.getArgNo()) {
      args.push_back(activityArg(C, "enzyme_dup"));
      args.push_back(&A);
      args.push_back(B.CreateLoad(
          PtrTy, B.CreateConstInBoundsGEP2_32(arrTy, shadows, 0, k++)));
    } else {
      args.push_back(activityArg(
          C, A.getType()->isFloatingPointTy() ? "enzyme_out" : "enzyme_const"));
      args.push_back(&A);
    }
  }
  CallInst *result = emitAutodiffRequest(B, F.getReturnType(), args);
  if (F.getReturnType()->isVoidTy())
    B.CreateRetVoid();
  else
    B.CreateRet(result);
}

static bool profileHostBody(Session &S, Function &B) {
  Module &M = *B.getParent();
  LLVMContext &C = M.getContext();
  releaseHostBody(B);
  const std::string name = perCallSiteName(siteKeyOfBody(B));
  InstrumentedSite site = instrumentSite(S, B);
  if (!site.clone) {
    diagnose(B,
             name + " holds no floating-point operation the pass profiles; the "
                    "function is not profiled and stays as written",
             DS_Warning);
    markOutlineTransparent(&B);
    return false;
  }
  publishHeader(site, countOutputs(*site.clone));
  HostSiteData D{site.clone, site.id, {}, nullptr, nullptr, nullptr, nullptr};

  SmallVector<unsigned, 8> seedWidth;
  collectOutputParams(*site.clone, seedWidth);
  SmallVector<Constant *, 8> param, seed, names;
  Type *I32 = Type::getInt32Ty(C);
  for (Argument &A : B.args()) {
    // LLVM makes the argument of an unused parameter poison.
    if (!A.getType()->isPointerTy() ||
        site.clone->getArg(A.getArgNo())->use_empty())
      continue;
    D.ptrParams.push_back(A.getArgNo());
    param.push_back(ConstantInt::get(I32, A.getArgNo() + 1));
    seed.push_back(ConstantInt::get(I32, seedWidth[A.getArgNo()]));
    names.push_back(getStringPointer(M, "", paramName(B, A)));
  }
  if (!D.ptrParams.empty()) {
    D.name = getStringPointer(M, "", name);
    D.param = constantArray(M, I32, param);
    D.seed = constantArray(M, I32, seed);
    D.paramNames = constantArray(M, getInt8PtrTy(C), names);
  }

  emitProfiledHostBody(B, D);

  if (!S.Opts.Diagnostics.Print)
    return true;
  errs() << "[poseidon] " << name << ": site " << D.siteId << ", "
         << D.ptrParams.size() << " shadow buffer(s), output(s)";
  for (unsigned p : D.ptrParams)
    if (seedWidth[p])
      errs() << ' ' << p;
  if (!B.getReturnType()->isVoidTy())
    errs() << " return";
  errs() << ", " << callsOf(B).size() << " call(s)\n";
  return true;
}

/// `p` with the object it points into replaced by `shadow`.
static Value *intoShadow(Value *p, Value *obj, AllocaInst *shadow,
                         IRBuilder<> &B) {
  if (p == obj)
    return shadow;
  auto *I = cast<Instruction>(p);
  Value *base = intoShadow(I->getOperand(0), obj, shadow, B);
  Instruction *copy = I->clone();
  copy->setOperand(0, base);
  return B.Insert(copy, p->getName() + ".shadow");
}

/// The type a local object (localObject) is declared with; an alloca may hold
/// several of them.
static Type *objectType(Value *obj) {
  if (auto *AI = dyn_cast<AllocaInst>(obj))
    return AI->getAllocatedType();
  return cast<Argument>(obj)->getPointeeInMemoryValueType();
}

/// A local object like `obj` (localObject), for its shadow: next to an alloca,
/// in the entry block for an aggregate the function takes by value, which is
/// in the stack's address space as the parameter is.
static AllocaInst *shadowObject(Value *obj) {
  if (auto *AI = dyn_cast<AllocaInst>(obj))
    return new AllocaInst(AI->getAllocatedType(), AI->getAddressSpace(),
                          AI->getArraySize(), AI->getAlign(),
                          AI->getName() + ".shadow",
                          std::next(AI->getIterator()));
  auto *A = cast<Argument>(obj);
  Function &F = *A->getParent();
  const DataLayout &DL = F.getParent()->getDataLayout();
  Type *T = objectType(A);
  Align align =
      std::max(A->getParamAlign().valueOrOne(), DL.getABITypeAlign(T));
  return new AllocaInst(T, DL.getAllocaAddrSpace(), nullptr, align,
                        A->getName() + ".shadow",
                        F.getEntryBlock().getFirstInsertionPt());
}

static uint64_t objectBytes(Value *obj, const DataLayout &DL) {
  if (auto *AI = dyn_cast<AllocaInst>(obj))
    return AI->getAllocationSize(DL)->getFixedValue();
  return DL.getTypeAllocSize(objectType(obj));
}

/// The parameters the site reads a pointer through. A shadow of such an object
/// would have to hold shadows of those pointers, and one of zeros hands the
/// reverse pass null ones, so the object is passed as a constant instead.
static void collectPointerHolders(Function &clone,
                                  SmallVectorImpl<bool> &holds) {
  holds.assign(clone.arg_size(), false);
  for (Instruction &I : instructions(clone))
    if (auto *LI = dyn_cast<LoadInst>(&I))
      if (LI->getType()->isPtrOrPtrVectorTy())
        if (int idx = traceToArgIndex(LI->getPointerOperand()); idx >= 0)
          holds[idx] = true;
}

/// Whether the program may read what `call` leaves in `obj`, a local object
/// (localObject): an instruction the call reaches before the object's lifetime
/// ends, the call itself when it runs again, or whatever the object's address
/// escapes to. A by-value parameter's lifetime ends with the function. What the
/// site writes and nothing reads reaches no result of the program (a JVP that
/// writes the primal outputs next to the tangents it is called for), so it is
/// no output to seed.
static bool readAfterCall(Value *obj, CallInst *call) {
  SmallPtrSet<const Instruction *, 16> readers{call}, ends;
  SmallPtrSet<const Value *, 16> seen{obj};
  SmallVector<const Value *, 8> work{obj};
  while (!work.empty()) {
    const Value *V = work.pop_back_val();
    for (const User *U : V->users()) {
      const auto *I = dyn_cast<Instruction>(U);
      if (!I)
        return true;
      if (isa<GetElementPtrInst, BitCastInst, AddrSpaceCastInst>(I)) {
        if (seen.insert(I).second)
          work.push_back(I);
      } else if (I->isLifetimeStartOrEnd()) {
        ends.insert(I);
      } else if (isa<LoadInst>(I)) {
        readers.insert(I);
      } else if (auto *SI = dyn_cast<StoreInst>(I)) {
        if (SI->getValueOperand() == V)
          return true;
      } else if (auto *MI = dyn_cast<MemIntrinsic>(I)) {
        if (auto *MT = dyn_cast<MemTransferInst>(MI);
            MT && MT->getRawSource() == V)
          readers.insert(I);
      } else if (I != call) {
        return true;
      }
    }
  }

  SmallPtrSet<const BasicBlock *, 16> visited;
  SmallVector<const BasicBlock *, 16> blocks;
  auto reads = [&](BasicBlock::const_iterator it, const BasicBlock *BB) {
    for (; it != BB->end(); ++it) {
      if (readers.count(&*it))
        return true;
      if (ends.count(&*it))
        return false;
    }
    for (const BasicBlock *S : successors(BB))
      if (visited.insert(S).second)
        blocks.push_back(S);
    return false;
  };
  if (reads(std::next(call->getIterator()), call->getParent()))
    return true;
  while (!blocks.empty()) {
    const BasicBlock *BB = blocks.pop_back_val();
    if (reads(BB->begin(), BB))
      return true;
  }
  return false;
}

/// Floating-point scalars that do not overlap, by the byte each starts at.
using FPScalars = std::map<int64_t, Type *>;

/// Adds the scalar `T` at byte `at` to `scalars`, unless it overlaps another
/// one there; whether `scalars` holds it.
static bool insertScalar(FPScalars &scalars, int64_t at, Type *T,
                         const DataLayout &DL) {
  auto end = [&](int64_t start, Type *type) {
    return start + (int64_t)DL.getTypeStoreSize(type);
  };
  auto next = scalars.lower_bound(at);
  if (next != scalars.end() && next->first < end(at, T))
    return next->first == at && next->second == T;
  if (next != scalars.begin()) {
    auto [before, type] = *std::prev(next);
    if (end(before, type) > at)
      return false;
  }
  scalars.emplace_hint(next, at, T);
  return true;
}

/// The floating-point scalars of the local object `obj`, into which a call
/// writes scalars of the types `written`: those `obj` is declared with, or, if
/// it is declared without them, an array of the one type written. None if
/// neither tells what lies where.
static std::optional<FPScalars>
objectScalars(Value *obj, const SmallSetVector<Type *, 2> &written,
              const DataLayout &DL) {
  const uint64_t bytes = objectBytes(obj, DL);
  auto arrayOf = [&](Type *T) {
    FPScalars scalars;
    const uint64_t size = DL.getTypeAllocSize(T);
    for (uint64_t at = 0; size && at + size <= bytes; at += size)
      forEachFPScalar(T, at, DL, [&](int64_t start, Type *scalar) {
        scalars.emplace(start, scalar);
      });
    return scalars;
  };
  FPScalars declared = arrayOf(objectType(obj));
  if (llvm::all_of(written, [&](Type *T) {
        return is_contained(make_second_range(declared), T);
      }))
    return declared;
  if (written.size() == 1)
    return arrayOf(written.front());
  return std::nullopt;
}

namespace {

/// The memory a call reaches through pointers of no object the pass knows
/// (accessedExtent) that lie at constant distances from one another
/// (addressOf), in bytes from their common root and terms: one shadow covers
/// it, so that their shadows lie as far apart as they do and overlap where they
/// do. Its byte `start` mirrors the byte `lo`, chosen so that the shadow keeps
/// the strictest alignment an access claims. `outputs` is what the call writes,
/// `writers` the parameters it writes it through.
struct Region {
  const Value *root = nullptr;
  SmallVector<std::pair<const Value *, int64_t>, 2> terms;
  Value *pointer = nullptr;
  unsigned param = 0;
  int64_t pointerAt = 0, lo = 0, hi = 0, alignedAt = 0, start = 0;
  uint64_t align = 1;
  FPScalars outputs;
  SmallSetVector<unsigned, 1> writers;
  AllocaInst *shadow = nullptr;
};

/// A local object the call reaches first through `param`: the types of the
/// floating-point scalars the call writes into it, the parameters it writes
/// them through, and those of its scalars that are outputs.
struct ShadowedObject {
  unsigned param = 0;
  SmallSetVector<Type *, 2> written;
  SmallSetVector<unsigned, 1> writers;
  FPScalars outputs;
  AllocaInst *shadow = nullptr;
};

/// What withShadows makes for the pointers marked poseidon_shadow: a shadow
/// per local object; a shadow over an extent, per region; which marker argument
/// takes which; and the pointers that need none (constant) or whose object the
/// program does not read afterwards (unread).
struct ShadowPlan {
  MapVector<Value *, ShadowedObject> objects;
  DenseMap<unsigned, Value *> objectOf;
  SmallVector<Region, 4> regions;
  DenseMap<unsigned, std::pair<unsigned, int64_t>> regionOf;
  DenseSet<unsigned> constant;
  SmallPtrSet<Value *, 4> unread;
};

/// The memory a shadow stands for: bytes from a pointer, the first parameter
/// that reaches it, and whether the call writes floating-point data into it,
/// for the overlap check.
struct Reach {
  Value *pointer;
  int64_t lo, hi;
  unsigned param;
  bool written, fromExtent;
};
} // namespace

/// The floating-point scalars a call writes through a pointer parameter, each
/// with the constant part of its distance from the pointer.
using ParameterWrites = SmallVector<std::pair<int64_t, Type *>, 4>;

/// Sorts each pointer `marker` marks into `plan`: one the call needs no
/// shadow for, one into a local object of the caller, or one into the
/// constant range the call reaches through it. An error if a pointer is none
/// of these, or if the call writes scalars of several types through one and
/// nothing tells which of them lies where. `writes` holds what the call writes
/// through each parameter.
static Error planShadows(CallInst *CI, Function &clone,
                         const MarkerArgs &marker,
                         ArrayRef<ParameterWrites> writes, StringRef site,
                         ShadowPlan &plan) {
  SmallVector<bool, 8> holdsPointers;
  collectPointerHolders(clone, holdsPointers);
  Function &caller = *CI->getFunction();
  const DataLayout &DL = CI->getModule()->getDataLayout();
  auto mixedTypes = [&](unsigned param) {
    return userError(
        *CI, site +
                 " cannot be a Poseidon site: it writes floating-point values "
                 "of different types into the same memory through argument " +
                 Twine(param + 1) +
                 ", so what it leaves there has no one type to seed the "
                 "adjoint in; declare that memory as a struct of what the call "
                 "writes");
  };
  for (const MarkerArgs::MadeShadow &S : marker.madeShadows) {
    Value *p = CI->getArgOperand(S.arg);
    if (pointsNowhere(p) || holdsPointers[S.param]) {
      plan.constant.insert(S.activity);
      continue;
    }
    if (Value *obj = localObject(p, &caller)) {
      auto [it, fresh] = plan.objects.try_emplace(obj);
      if (fresh)
        it->second.param = S.param;
      for (Type *T : make_second_range(writes[S.param])) {
        it->second.written.insert(T);
        it->second.writers.insert(S.param);
      }
      plan.objectOf[S.arg] = obj;
      continue;
    }
    Expected<PointerExtent> ext = accessedExtent(*clone.getArg(S.param));
    if (!ext)
      return userError(
          *CI, site +
                   " cannot be a Poseidon site: it no longer reaches a "
                   "constant range of memory through argument " +
                   Twine(S.param + 1) + " (a pointer the call " +
                   toString(ext.takeError()) +
                   "); copy the argument into a local object, or pass its "
                   "shadow in the call (enzyme_dup before the pointer, the "
                   "shadow after it)");
    if (!ext->accessed()) {
      plan.constant.insert(S.activity);
      continue;
    }
    Address addr = addressOf(p, DL);
    const int64_t at = addr.offset;
    SmallVector<Region, 4> &regions = plan.regions;
    unsigned k =
        llvm::find_if(regions,
                      [&](const Region &R) {
                        return R.root == addr.root && R.terms == addr.terms;
                      }) -
        regions.begin();
    if (k == regions.size()) {
      Region &R = regions.emplace_back();
      R.root = addr.root;
      R.terms = addr.terms;
      R.pointer = p;
      R.param = S.param;
      R.pointerAt = at;
      R.lo = at + ext->lo;
      R.hi = at + ext->hi;
    }
    Region &R = regions[k];
    R.lo = std::min(R.lo, at + ext->lo);
    R.hi = std::max(R.hi, at + ext->hi);
    if (ext->align > R.align) {
      R.align = ext->align;
      R.alignedAt = at + ext->alignedAt;
    }
    for (auto [offset, T] : writes[S.param]) {
      if (!insertScalar(R.outputs, at + offset, T, DL))
        return mixedTypes(S.param);
      R.writers.insert(S.param);
    }
    plan.regionOf[S.arg] = {k, at};
  }
  for (auto &[obj, O] : plan.objects) {
    if (O.written.empty())
      continue;
    // An object the program does not read after the call is no output of it.
    if (!readAfterCall(obj, CI)) {
      plan.unread.insert(obj);
      continue;
    }
    std::optional<FPScalars> outputs = objectScalars(obj, O.written, DL);
    if (!outputs)
      return mixedTypes(O.param);
    O.outputs = std::move(*outputs);
  }
  return Error::success();
}

/// The memory each shadow of `plan` stands for.
static SmallVector<Reach, 8> reachesOf(const ShadowPlan &plan,
                                       const DataLayout &DL) {
  SmallVector<Reach, 8> reaches;
  for (auto &[obj, O] : plan.objects)
    reaches.push_back({obj, 0, (int64_t)objectBytes(obj, DL), O.param,
                       !O.written.empty(), false});
  for (const Region &R : plan.regions)
    reaches.push_back({R.pointer, R.lo - R.pointerAt, R.hi - R.pointerAt,
                       R.param, !R.outputs.empty(), true});
  return reaches;
}

/// Initializes the `bytes` bytes of `shadow` before `CI`, at every execution:
/// `outputs`, each `start` bytes further on, to adjoint seeds numbered from
/// `seed`, the rest to zero; all to zero in a run that seeds another output
/// than the one numbered `output`, if given.
static void initializeShadow(CallInst *CI, AllocaInst *shadow, uint64_t bytes,
                             const FPScalars &outputs, int64_t start,
                             uint64_t &seed, std::optional<unsigned> output) {
  IRBuilder<> B(CI);
  if (outputs.empty()) {
    B.CreateMemSet(shadow, B.getInt8(0), bytes, shadow->getAlign());
    return;
  }
  Module &M = *CI->getModule();
  SmallVector<Constant *, 16> fields;
  uint64_t end = 0;
  auto zeroUpTo = [&](uint64_t at) {
    if (at > end)
      fields.push_back(
          Constant::getNullValue(ArrayType::get(B.getInt8Ty(), at - end)));
  };
  for (auto [offset, T] : outputs) {
    const uint64_t at = start + offset;
    zeroUpTo(at);
    fields.push_back(ConstantFP::get(T, outputSeed(seed++)));
    end = at + M.getDataLayout().getTypeStoreSize(T);
  }
  zeroUpTo(bytes);
  GlobalVariable *seeds = privateConstant(
      M, ConstantStruct::getAnon(B.getContext(), fields, /*Packed=*/true),
      "poseidon.seeds");
  seeds->setAlignment(shadow->getAlign());
  Value *from = seeds;
  if (output) {
    GlobalVariable *zeros = privateConstant(
        M, Constant::getNullValue(ArrayType::get(B.getInt8Ty(), bytes)),
        "poseidon.unseeded");
    zeros->setAlignment(shadow->getAlign());
    FunctionCallee seedsOutput = getProfilerHook(
        M, Target::of(M).probes().SeedsOutput,
        FunctionType::get(B.getInt32Ty(), {B.getInt32Ty()}, false));
    from = B.CreateSelect(
        B.CreateIsNotNull(B.CreateCall(seedsOutput, {B.getInt32(*output)})),
        seeds, zeros);
  }
  B.CreateMemCpy(shadow, shadow->getAlign(), from, shadow->getAlign(), bytes);
}

/// Makes the shadows of `plan` before `CI`, a call of the instrumented `clone`.
/// The seeds are numbered over the whole call, so that no two of its outputs
/// are weighed alike.
static void emitShadows(CallInst *CI, Function &clone, ShadowPlan &plan) {
  const DataLayout &DL = CI->getModule()->getDataLayout();
  uint64_t seed = 0;
  SmallVector<unsigned, 8> seedWidth;
  collectOutputParams(clone, seedWidth);
  const bool several = countOutputs(clone) > 1;
  // The number of an output as countOutputs counts them.
  auto numberOf = [&](const auto &made) -> std::optional<unsigned> {
    if (!several || made.outputs.empty())
      return std::nullopt;
    return llvm::count_if(ArrayRef(seedWidth).take_front(made.writers.front()),
                          [](unsigned width) { return width != 0; });
  };
  for (auto &[obj, O] : plan.objects) {
    O.shadow = shadowObject(obj);
    initializeShadow(CI, O.shadow, objectBytes(obj, DL), O.outputs, 0, seed,
                     numberOf(O));
  }

  Function &caller = *CI->getFunction();
  IRBuilder<> entry(&*caller.getEntryBlock().getFirstInsertionPt());
  for (Region &R : plan.regions) {
    const int64_t align = R.align;
    R.start = ((R.lo - R.alignedAt) % align + align) % align;
    const uint64_t bytes = R.start + (R.hi - R.lo);
    R.shadow =
        entry.CreateAlloca(ArrayType::get(entry.getInt8Ty(), bytes),
                           DL.getAllocaAddrSpace(), nullptr, "poseidon.shadow");
    R.shadow->setAlignment(Align(align));
    initializeShadow(CI, R.shadow, bytes, R.outputs, R.start - R.lo, seed,
                     numberOf(R));
  }
}

/// A shadow made from an extent is an object of its own, which stands for the
/// memory its pointers reach only where no other shadow's memory overlaps it:
/// the reverse pass would miss what the call writes through one pointer and
/// reads through the other. Stops the profiling run, before `CI`, where such
/// memory overlaps and the call writes into one of the two.
static void emitOverlapChecks(CallInst *CI, ArrayRef<Reach> reaches,
                              StringRef site) {
  Module &M = *CI->getModule();
  for (auto g = reaches.begin(); g != reaches.end(); ++g)
    for (auto h = std::next(g); h != reaches.end(); ++h) {
      if (!(g->fromExtent || h->fromExtent) || !(g->written || h->written))
        continue;
      IRBuilder<> B(CI);
      auto bounds = [&](const Reach &R) {
        Value *addr = B.CreatePtrToInt(
            B.CreatePointerBitCastOrAddrSpaceCast(R.pointer, B.getPtrTy()),
            B.getInt64Ty());
        Value *lo = B.CreateAdd(addr, B.getInt64(R.lo));
        Value *hi = B.CreateAdd(addr, B.getInt64(R.hi));
        return std::make_pair(lo, hi);
      };
      auto [glo, ghi] = bounds(*g);
      auto [hlo, hhi] = bounds(*h);
      Value *gBeforeH = B.CreateICmpULT(glo, hhi);
      Value *hBeforeG = B.CreateICmpULT(hlo, ghi);
      Value *overlap = B.CreateAnd(gBeforeH, hBeforeG);
      Instruction *stop = SplitBlockAndInsertIfThen(overlap, CI->getIterator(),
                                                    /*Unreachable=*/true);
      IRBuilder<> S(stop);
      FunctionCallee report = M.getOrInsertFunction(
          Target::of(M).probes().OverlappingArguments,
          FunctionType::get(S.getVoidTy(),
                            {S.getPtrTy(), S.getInt32Ty(), S.getInt32Ty()},
                            false));
      S.CreateCall(report, {getStringPointer(M, "", site),
                            S.getInt32(std::min(g->param, h->param) + 1),
                            S.getInt32(std::max(g->param, h->param) + 1)});
    }
}

/// `CI` again, with each pointer `marker` marks followed by its shadow from
/// `plan` and its activity marker made explicit; replaces `CI`.
static CallInst *emitShadowedCall(CallInst *CI, const MarkerArgs &marker,
                                  ShadowPlan &plan) {
  LLVMContext &C = CI->getContext();
  IRBuilder<> B(CI);
  SmallVector<Value *, 32> args;
  for (unsigned i = 0; i < CI->arg_size(); ++i) {
    Value *a = CI->getArgOperand(i);
    if (llvm::any_of(marker.madeShadows,
                     [&](const auto &S) { return S.activity == i; }))
      a = activityArg(C,
                      plan.constant.count(i) ? "enzyme_const" : "enzyme_dup");
    args.push_back(a);
    if (Value *obj = plan.objectOf.lookup(i))
      args.push_back(intoShadow(a, obj, plan.objects[obj].shadow, B));
    if (auto it = plan.regionOf.find(i); it != plan.regionOf.end()) {
      auto [k, at] = it->second;
      const Region &R = plan.regions[k];
      args.push_back(B.CreatePointerBitCastOrAddrSpaceCast(
          B.CreateConstInBoundsGEP1_64(B.getInt8Ty(), R.shadow,
                                       R.start + (at - R.lo)),
          a->getType()));
    }
  }
  CallInst *NC =
      B.CreateCall(CI->getFunctionType(), CI->getCalledOperand(), args);
  NC->setCallingConv(CI->getCallingConv());
  NC->setDebugLoc(CI->getDebugLoc());
  AttributeList old = CI->getAttributes();
  NC->setAttributes(
      AttributeList::get(C, old.getFnAttrs(), old.getRetAttrs(), {}));
  CI->replaceAllUsesWith(NC);
  CI->eraseFromParent();
  return NC;
}

/// Prints, under -poseidon-print, the shadows `plan` made for the site `site`.
static void printShadows(StringRef site, const MarkerArgs &marker,
                         const ShadowPlan &plan,
                         ArrayRef<ParameterWrites> writes) {
  errs() << "[poseidon] " << site << ": "
         << plan.objects.size() + plan.regions.size()
         << " shadow object(s), output(s)";
  for (const MarkerArgs::MadeShadow &S : marker.madeShadows)
    if (!plan.constant.count(S.activity) && !writes[S.param].empty() &&
        !plan.unread.count(plan.objectOf.lookup(S.arg)))
      errs() << ' ' << S.param;
  if (!plan.unread.empty()) {
    errs() << ", not read after the call:";
    for (const MarkerArgs::MadeShadow &S : marker.madeShadows)
      if (plan.unread.count(plan.objectOf.lookup(S.arg)))
        errs() << ' ' << S.param;
  }
  errs() << '\n';
}

/// The marker in the explicit form, with a shadow for every pointer marked
/// poseidon_shadow: a local object like the one the pointer points into, zero,
/// and seeded (outputSeed) when the site writes into it and the program reads
/// it afterwards (readAfterCall). A pointer into no object the pass knows has a
/// local object as its shadow that covers what the call reaches through it,
/// zero and seeded wherever the call writes, since what it writes outlives the
/// caller. Either is made at every execution of the call, because the object
/// the call sees is a new one each time: its storage is reused, its value is
/// not. `body`, which `CI` calls, learns whether a run can seed each output of
/// this call alone: each needs a shadow made here to itself.
static Expected<CallInst *> withShadows(CallInst *CI, MarkedBody &body,
                                        const MarkerArgs &marker, bool print) {
  Function &clone = *body.site.clone;
  SmallVector<ParameterWrites, 8> writes(clone.arg_size());
  forEachWrite(clone, [&](const Value *obj, int64_t at, Type *scalar) {
    if (const auto *A = dyn_cast<Argument>(obj))
      writes[A->getArgNo()].push_back({at, scalar});
  });
  const std::string site = perCallSiteName(markerTargetOrNull(CI)->getName());

  ShadowPlan plan;
  if (Error E = planShadows(CI, clone, marker, writes, site, plan))
    return std::move(E);
  auto written = [&](unsigned param) { return !writes[param].empty(); };
  auto shared = [](const auto &made) { return made.writers.size() > 1; };
  if (llvm::count_if(seq<unsigned>(0, writes.size()), written) !=
          llvm::count_if(marker.madeShadows,
                         [&](const auto &S) { return written(S.param); }) ||
      llvm::any_of(make_second_range(plan.objects), shared) ||
      llvm::any_of(plan.regions, shared))
    body.seedsApart = false;
  emitShadows(CI, clone, plan);
  emitOverlapChecks(CI, reachesOf(plan, CI->getModule()->getDataLayout()),
                    site);
  CallInst *NC = emitShadowedCall(CI, marker, plan);
  if (print)
    printShadows(site, marker, plan, writes);
  return NC;
}

/// Whether an exception runs code of `F` besides code that frees memory. Enzyme
/// drops the unwind edges of a function it differentiates.
static bool handlesExceptions(Function &F) {
  const TargetLibraryInfoImpl Impl{Triple(F.getParent()->getTargetTriple())};
  const TargetLibraryInfo TLI(Impl);
  SmallSetVector<BasicBlock *, 8> blocks;
  for (BasicBlock &BB : F)
    if (BB.isEHPad())
      blocks.insert(&BB);
  for (unsigned i = 0; i < blocks.size(); ++i) {
    BasicBlock *BB = blocks[i];
    for (Instruction &I : *BB) {
      auto *II = dyn_cast<IntrinsicInst>(&I);
      auto *CB = dyn_cast<CallBase>(&I);
      const bool onlyFrees =
          isa<ResumeInst>(I) || (II && II->isAssumeLikeIntrinsic()) ||
          (CB && isDeallocationFunction(getFuncNameFromCall(CB), TLI));
      if (!onlyFrees && I.mayHaveSideEffects())
        return true;
    }
    for (BasicBlock *Succ : successors(BB))
      blocks.insert(Succ);
  }
  return false;
}

/// Instruments the site and makes the call that reaches it a derivative
/// request; whether it did. Markers of one body share the instrumented clone in
/// `bodies`.
static Expected<bool> profileSite(Session &S, const Site &site,
                                  MapVector<Function *, MarkedBody> &bodies) {
  CallBase *at = site.marker;
  if (site.form == Site::Form::HostBody)
    if (SmallVector<CallBase *, 4> calls = callsOf(*site.fn); !calls.empty())
      at = calls.front();
  if (at && site.fn && handlesExceptions(*site.fn))
    return userError(*at,
                     perCallSiteName(siteKeyOfBody(*site.fn)) +
                         " catches exceptions or runs destructors when one is "
                         "thrown, which its profiling run cannot, so it cannot "
                         "be a Poseidon site; declare the functions it calls "
                         "noexcept or handle the exception in its caller");
  switch (site.form) {
  case Site::Form::Marker:
    return profileMarker(S, site.marker, bodies);
  case Site::Form::Kernel:
    return profileKernel(S, *site.fn);
  case Site::Form::HostBody:
    return profileHostBody(S, *site.fn);
  }
  llvm_unreachable("every site form is profiled");
}

Expected<bool> profileSites(Session &S, Module &M, ArrayRef<Site> sites) {
  MapVector<Function *, MarkedBody> bodies;
  bool instrumented = false;
  for (const Site &site : sites) {
    Expected<bool> profiled = profileSite(S, site, bodies);
    if (!profiled)
      return profiled.takeError();
    instrumented |= *profiled;
  }
  for (MarkedBody &body : make_second_range(bodies))
    if (body.site.clone)
      publishHeader(body.site,
                    body.seedsApart ? countOutputs(*body.site.clone) : 1);
  // The probe is keyed by the same poseidon.site.<name> global the value probes
  // carry, so it has to be placed after they exist.
  if (instrumented)
    injectEntryProbes(M, S.Opts.Diagnostics.Print);
  return instrumented;
}

} // namespace poseidon
