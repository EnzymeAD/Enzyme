//===- RealizeLibraryCall.cpp - host-side GEMM library call ---------------===//
//
//                             Enzyme Project
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// A raised GEMM materialized as a host library call: the device sub-compilation
// records a descriptor in the manifest of its translation unit in the Poseidon
// cache dir, and the host sub-compilation (a separate cc1 process) reads it and
// rewrites the kernel launch into a call to the runtime helper.
//
//===----------------------------------------------------------------------===//

#include "Core/Session.h"
#include "MatmulInternal.h"
#include "Sites/CallSites.h"
#include "Sites/LaunchManifest.h"
#include "Sites/SiteIdentity.h"
#include "Support/Diagnostics.h"
#include "Targets/OffloadRuntime.h"
#include "Targets/Target.h"
#include "Utils.h"
#include "runtime/gemm/LibraryCalls.def"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/Argument.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/DerivedTypes.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"

#include <map>
#include <optional>
#include <string>

using namespace llvm;

namespace poseidon {

std::string runtimeDimString(const RuntimeDim &d) {
  if (d.isConst())
    return std::to_string(d.add);
  std::string s;
  if (d.mul != 1)
    s += std::to_string(d.mul) + "*";
  for (const LaunchRef &f : d.factors) {
    if (&f != &d.factors.front())
      s += "*";
    s += launchRefString(f, "arg");
  }
  if (d.add)
    s += (d.add > 0 ? "+" : "") + std::to_string(d.add);
  return s;
}

// Replaces the product, where the body's other work uses it, with a load from
// the output that the prepended library call fills, so the reduction loop
// dies. F's constant-shape note is not standalone.
static void fissionGemmForLibraryCall(const Options &O, Function &F,
                                      const RecognizedMatmul &m,
                                      const GemmBodyNote &note) {
  StoreInst *cStore = productStore(F, m);
  assert(cStore &&
         "a body with a fused note stores the product to an argument");

  Value *resultVal = cStore->getValueOperand();
  Value *outAddr = cStore->getPointerOperand();
  IRBuilder<> B(cStore);
  LoadInst *loaded = B.CreateAlignedLoad(resultVal->getType(), outAddr,
                                         cStore->getAlign(), "library.gemm");
  SmallVector<Use *, 8> repl;
  for (Use &U : resultVal->uses()) {
    User *user = U.getUser();
    if (user == cStore)
      continue;
    if (auto *I = dyn_cast<Instruction>(user))
      if (m.footprint.count(I))
        continue; // in-loop recurrence, keep
    repl.push_back(&U);
  }
  for (Use *U : repl)
    U->set(loaded);
  cStore->eraseFromParent(); // dispatch already wrote the output buffer
  // The body did not read its output before.
  F.setMemoryEffects(F.getMemoryEffects() | MemoryEffects::readOnly());
  F.removeParamAttr(note.cParam, Attribute::WriteOnly);
  if (O.Diagnostics.Print)
    errs() << "[poseidon] fissioned the product in " << F.getName()
           << ": the epilogue reads the library call's output and the "
              "reduction loop is left to dead-code elimination\n";
}

// The launch argument each caller value is, -1 for one that is not: the host
// reads the argument itself, so a pointer may differ from it only by casts.
static std::vector<int> launchArgsOf(ArrayRef<Value *> primalArgs) {
  std::vector<int> paramToArg(primalArgs.size(), -1);
  for (size_t i = 0; i < primalArgs.size(); ++i) {
    Value *v = primalArgs[i];
    if (v && v->getType()->isPointerTy())
      v = v->stripPointerCasts();
    if (auto *A = dyn_cast_or_null<Argument>(v))
      paramToArg[i] = (int)A->getArgNo();
  }
  return paramToArg;
}

// Whether `wrapper` does nothing with an effect but call its site, so that a
// library call can take the place of its whole launch.
static bool onlyCallsItsSite(const Function &wrapper) {
  return llvm::count_if(instructions(wrapper), hasEffect) <= 1;
}

const CallBase *siteCallOf(const Session &S, const Function &F) {
  SmallVector<Value *, 8> callerArgs;
  const Function *kernel = nullptr;
  for (unsigned i = 0, e = F.arg_size(); i < e; ++i) {
    Value *v = siteArg(S.get<SiteRecords>(), &F, i);
    callerArgs.push_back(v);
    if (auto *A = dyn_cast_or_null<Argument>(v))
      kernel = A->getParent();
    else if (auto *I = dyn_cast_or_null<Instruction>(v))
      kernel = I->getFunction();
  }
  if (!kernel)
    return nullptr;
  for (const Instruction &I : instructions(*kernel))
    if (const auto *CB = dyn_cast<CallBase>(&I);
        CB && llvm::all_of(callerArgs, [&](Value *v) {
          return !v || llvm::is_contained(CB->args(), v);
        }))
      return CB;
  return nullptr;
}

Expected<std::optional<GemmBodyNote>>
libraryCallNote(const Session &S, const RecognizedMatmul &m) {
  Function *F = const_cast<Function *>(anchorOf(m).getFunction());
  GemmBodyNote note;
  if (m.isConstantShape()) {
    Expected<std::optional<GemmBodyNote>> n =
        constantShapeLibraryNote(S.Opts, *F, m);
    if (!n)
      return n.takeError();
    if (!*n)
      return std::nullopt;
    note = **n;
  } else {
    note = m.runtimeGemm().library;
  }
  auto refuse = [&](const Twine &why) -> std::optional<GemmBodyNote> {
    if (S.Opts.Diagnostics.Print)
      llvm::errs() << "[poseidon] " << F->getName() << ": " << why << '\n';
    return std::nullopt;
  };
  // The host replaces or precedes the whole launch of the kernel with the
  // library call, reading every operand and dimension from that launch.
  const CallBase *site = siteCallOf(S, *F);
  if (!site)
    return refuse("the kernel the site is called from is not known");
  const Function *kernel = site->getFunction();
  if (!onlyCallsItsSite(*kernel))
    return refuse("its kernel " + kernel->getName() +
                  " does more than call this site, and the library call takes "
                  "the place of the whole launch");
  SmallVector<Value *, 8> callerArgs;
  for (unsigned i = 0, e = F->arg_size(); i < e; ++i)
    callerArgs.push_back(siteArg(S.get<SiteRecords>(), F, i));
  const std::vector<int> paramToArg = launchArgsOf(callerArgs);
  auto mapped = [&](int param) {
    return param >= 0 && (size_t)param < paramToArg.size() &&
           paramToArg[param] >= 0;
  };
  SmallVector<int, 16> params = {note.cParam, note.aParam, note.bParam};
  for (const RuntimeDim &d : note.dims)
    for (const LaunchRef &f : d.factors)
      params.push_back(f.param);
  for (const auto &[x, y] : note.assumedEqual)
    params.append({x.param, y.param});
  for (const auto &[x, c] : note.assumedConstant)
    params.push_back(x.param);
  if (!llvm::all_of(params, mapped))
    return refuse("an operand or dimension of the product is not an argument "
                  "of the kernel " +
                  kernel->getName() + ", from which the host reads it");

  return note;
}

Error applyLibraryCall(Session &S, const RecognizedMatmul &m,
                       const GemmBodyNote &note, const SchemeVariant &v) {
  assert(
      S.Opts.Matmul.LibraryCalls &&
      "library calls are proposed only under -poseidon-matmul-library-calls");
  Function *F = const_cast<Function *>(anchorOf(m).getFunction());
  // One descriptor per body: the host replaces or precedes its kernel's launch
  // with one library call, and the solve chooses for the body's products
  // independently.
  MatmulState &M = S.get<MatmulState>();
  if (M.GemmBodies.count(F))
    return userError(anchorOf(m),
                     "a second matrix product of " + F->getName() +
                         " was selected to run as a library call, and a "
                         "kernel's launch takes one; leave out "
                         "-poseidon-matmul-library-calls for this body");
  M.GemmBodies[F] = {note, v};
  if (!note.standalone)
    fissionGemmForLibraryCall(S.Opts, *F, m, note);
  return Error::success();
}

static void emitDescriptor(Session &S, StringRef wrapperName, int cArg,
                           int aArg, int bArg, const GemmBodyNote &n,
                           const SchemeVariant &v) {
  const unsigned modulusField = descriptorModulusField(v);
  std::string message;
  raw_string_ostream msg(message);
  msg << "[poseidon] wrote descriptor for " << wrapperName
      << ": C=" << launchRefString({cArg, n.cOffset}, "arg")
      << " A=" << launchRefString({aArg, n.aOffset}, "arg")
      << " B=" << launchRefString({bArg, n.bOffset}, "arg") << ' '
      << runtimeDimString(n.dims[DimM]) << 'x'
      << runtimeDimString(n.dims[DimNcols]) << 'x'
      << runtimeDimString(n.dims[DimK]) << " nm=" << modulusField
      << (n.standalone ? " (standalone)" : " (fused)");
  for (const auto &[x, y] : n.assumedEqual)
    msg << ", if " << launchRefString(x, "arg")
        << " == " << launchRefString(y, "arg");
  for (const auto &[x, c] : n.assumedConstant)
    msg << ", if " << launchRefString(x, "arg") << " == " << c;
  msg << '\n';
  recordDescriptor(
      S.get<LaunchManifest>(), LaunchKind::LibraryCall, wrapperName,
      [&](raw_ostream &os) {
        os << ' ' << cArg << ' ' << aArg << ' ' << bArg << ' '
           << (n.standalone ? 1 : 0) << ' ' << modulusField << ' '
           << (n.aColMajor ? 1 : 0) << ' ' << (n.bColMajor ? 1 : 0) << ' '
           << (n.cColMajor ? 1 : 0) << ' ' << (unsigned)v.scheme;
        // A dimension is its factor count, each factor's argument and offset,
        // mul and add; an extent of the launch the axes of its block and its
        // thread index and the bound.
        auto dim = [&](const RuntimeDim &x) {
          os << ' ' << x.factors.size();
          for (const LaunchRef &f : x.factors)
            os << ' ' << f.param << ' ' << f.offset;
          os << ' ' << x.mul << ' ' << x.add;
        };
        auto launchedExtent = [&](const LaunchedExtent &e) {
          os << ' ' << e.index.block << ' ' << e.index.thread;
          dim(e.bound);
        };
        os << " rd";
        llvm::for_each(n.dims, dim);
        os << ' ' << n.beta;
        if (n.launched) {
          os << " lc";
          llvm::for_each(*n.launched, launchedExtent);
        }
        if (!n.covered.empty()) {
          os << " cv " << n.covered.size();
          llvm::for_each(n.covered, launchedExtent);
        }
        if (n.cOffset >= 0 || n.aOffset >= 0 || n.bOffset >= 0)
          os << " pf " << n.cOffset << ' ' << n.aOffset << ' ' << n.bOffset;
        if (!n.assumedEqual.empty()) {
          os << " eq " << n.assumedEqual.size();
          for (const auto &[x, y] : n.assumedEqual)
            os << ' ' << x.param << ' ' << x.offset << ' ' << y.param << ' '
               << y.offset;
        }
        if (!n.assumedConstant.empty()) {
          os << " ec " << n.assumedConstant.size();
          for (const auto &[x, c] : n.assumedConstant)
            os << ' ' << x.param << ' ' << x.offset << ' ' << c;
        }
      },
      std::move(message));
}

// Shared descriptor emit for the per-site path and the joint solve: map C/A/B
// and the dimensions through `paramToArg` (body parameter to wrapper launch
// argument), which libraryCallNote checked.
static void emitMappedDescriptor(Session &S, Function &wrapper,
                                 const ChosenLibraryCall &call,
                                 ArrayRef<int> paramToArg) {
  const GemmBodyNote &n = call.note;
  auto mapParam = [&](int bp) -> int {
    if (bp < 0 || (size_t)bp >= paramToArg.size())
      return -1;
    return paramToArg[bp];
  };
  int cArg = mapParam(n.cParam);
  int aArg = mapParam(n.aParam);
  int bArg = mapParam(n.bParam);
  assert(cArg >= 0 && aArg >= 0 && bArg >= 0 &&
         "a library call is proposed only with its operands kernel arguments");
  // Runtime dimensions name body parameters too, and the host side only sees
  // the wrapper's launch arguments, so they go through the same mapping.
  GemmBodyNote mapped = n;
  auto mapDim = [&](RuntimeDim &x) {
    for (LaunchRef &f : x.factors)
      f.param = mapParam(f.param);
  };
  llvm::for_each(mapped.dims, mapDim);
  for (LaunchedExtent &e : mapped.covered)
    mapDim(e.bound);
  for (auto &[x, y] : mapped.assumedEqual) {
    x.param = mapParam(x.param);
    y.param = mapParam(y.param);
  }
  for (auto &[x, c] : mapped.assumedConstant)
    x.param = mapParam(x.param);
  assert(onlyCallsItsSite(wrapper) &&
         "a library call is proposed only for a kernel that does nothing else");
  emitDescriptor(S, wrapper.getName(), cArg, aArg, bArg, mapped, call.variant);
}

void noteLibraryCallLaunch(Session &S, const Function &body, Function &wrapper,
                           ArrayRef<Value *> primalArgs) {
  if (!S.Opts.Matmul.LibraryCalls)
    return;
  MatmulState &M = S.get<MatmulState>();
  if (S.Opts.Solver.SolveJointly) {
    M.PendingGemms[&body] = {wrapper.getName().str(), launchArgsOf(primalArgs)};
    return;
  }
  if (auto call = M.GemmBodies.find(&body); call != M.GemmBodies.end())
    emitMappedDescriptor(S, wrapper, call->second, launchArgsOf(primalArgs));
}

void writePendingLibraryCall(Session &S, Function &body) {
  MatmulState &M = S.get<MatmulState>();
  auto pending = M.PendingGemms.find(&body);
  if (pending == M.PendingGemms.end())
    return;
  // A site not materialized as a library call has no call.
  if (auto call = M.GemmBodies.find(&body); call != M.GemmBodies.end())
    emitMappedDescriptor(
        S, *body.getParent()->getFunction(pending->second.wrapperName),
        call->second, pending->second.paramToArg);
  M.PendingGemms.erase(pending);
}

namespace {
// A descriptor read back on the host side, its operand roles and dimension
// factors naming launch arguments of `kernel`.
struct LaunchDesc : GemmBodyNote {
  std::string kernel;
  /// The runtime entry and its last argument, as the descriptor records them.
  Scheme scheme;
  unsigned modulusField;
};
} // namespace

// The entry points of runtime/gemm/LibraryCalls.def.
static const char *libraryCallSymbol(Scheme s) {
  switch (s) {
#define POSEIDON_GEMM_ENTRY(Entry, Symbol)                                     \
  case Scheme::Entry:                                                          \
    return #Symbol;
#define POSEIDON_GEMM_ENTRY_MODE(Entry, Symbol, Mode)                          \
  POSEIDON_GEMM_ENTRY(Entry, Symbol)
#include "runtime/gemm/LibraryCalls.def"
  }
  llvm_unreachable("unknown Scheme");
}

// Whether the entry takes a last Mode parameter, the descriptor's modulus
// field.
static bool libraryCallHasMode(Scheme s) {
  switch (s) {
#define POSEIDON_GEMM_ENTRY(Entry, Symbol)                                     \
  case Scheme::Entry:                                                          \
    return false;
#define POSEIDON_GEMM_ENTRY_MODE(Entry, Symbol, Mode)                          \
  case Scheme::Entry:                                                          \
    return true;
#include "runtime/gemm/LibraryCalls.def"
  }
  llvm_unreachable("unknown Scheme");
}

static FunctionCallee getLibraryCallee(Module &M, Scheme scheme) {
  LLVMContext &C = M.getContext();
  Type *Ptr = getInt8PtrTy(C);
  Type *I32 = Type::getInt32Ty(C);
  Type *Double = Type::getDoubleTy(C);
#define POSEIDON_GEMM_TYPE(CType, IRType, Name) IRType,
  SmallVector<Type *, 16> params = {
      POSEIDON_GEMM_PARAMS(POSEIDON_GEMM_TYPE, POSEIDON_GEMM_TYPE)};
#undef POSEIDON_GEMM_TYPE
  if (libraryCallHasMode(scheme))
    params.push_back(I32);
  return M.getOrInsertFunction(
      libraryCallSymbol(scheme),
      FunctionType::get(Type::getVoidTy(C), params, false));
}

namespace {
// The arguments of an entry by the names of LibraryCalls.def, which values()
// puts in its order: a parameter the table renames does not compile here.
struct LibraryCallArgs {
#define POSEIDON_GEMM_FIELD(CType, IRType, Name) Value *Name = nullptr;
  POSEIDON_GEMM_PARAMS(POSEIDON_GEMM_FIELD, POSEIDON_GEMM_FIELD)
#undef POSEIDON_GEMM_FIELD

  SmallVector<Value *, 16> values() const {
#define POSEIDON_GEMM_VALUE(CType, IRType, Name) Name,
    SmallVector<Value *, 16> v = {
        POSEIDON_GEMM_PARAMS(POSEIDON_GEMM_VALUE, POSEIDON_GEMM_VALUE)};
#undef POSEIDON_GEMM_VALUE
    assert(!is_contained(v, nullptr) && "a library-call argument is not set");
    return v;
  }
};
} // namespace

static Error
readLibraryCallDescriptors(const Options &O, Module &M,
                           std::map<std::string, LaunchDesc> &descs) {
  return readDescriptors(
      O, M, LaunchKind::LibraryCall, [&](ArrayRef<StringRef> toks) -> Error {
        DescriptorCursor Cursor(toks);
        LaunchDesc d;
        d.kernel = toks[0].str();
        d.cParam = Cursor.integer<int>("C argument");
        d.aParam = Cursor.integer<int>("A argument");
        d.bParam = Cursor.integer<int>("B argument");
        d.standalone = Cursor.integer<int>("standalone flag") != 0;
        d.modulusField = Cursor.integer<unsigned>("modulus field");
        if (d.modulusField > kOzakiIIMaxModuli)
          Cursor.fail("its modulus field " + Twine(d.modulusField) +
                      " is above " + Twine(kOzakiIIMaxModuli));
        d.aColMajor = Cursor.integer<int>("A layout") != 0;
        d.bColMajor = Cursor.integer<int>("B layout") != 0;
        d.cColMajor = Cursor.integer<int>("C layout") != 0;
        unsigned scheme = Cursor.integer<unsigned>("scheme");
        if (scheme > (unsigned)Scheme::Native)
          Cursor.fail("its scheme " + Twine(scheme) + " is above " +
                      Twine((unsigned)Scheme::Native));
        d.scheme = (Scheme)scheme;
        auto readDim = [&](RuntimeDim &x) {
          unsigned nf = Cursor.integer<unsigned>("factor count");
          if (nf > kMaxDimFactors)
            Cursor.fail("its factor count " + Twine(nf) + " is above " +
                        Twine(kMaxDimFactors));
          for (unsigned f = 0; f < nf && Cursor.ok(); ++f) {
            LaunchRef r;
            r.param = Cursor.integer<int>("factor argument");
            r.offset = Cursor.integer<int64_t>("factor offset");
            x.factors.push_back(r);
          }
          x.mul = Cursor.integer<int64_t>("dimension factor");
          x.add = Cursor.integer<int64_t>("dimension term");
          for (int64_t c : {x.mul, x.add})
            if (c < -kMaxDimConstant || c > kMaxDimConstant)
              Cursor.fail("its dimension constant " + Twine(c) +
                          " is out of the int range");
          if (!x.isConst() && !d.standalone)
            Cursor.fail("it is fused and has a runtime dimension");
        };
        auto readLaunched = [&] {
          LaunchedExtent e;
          e.index.block = Cursor.integer<int>("block axis");
          e.index.thread = Cursor.integer<int>("thread axis");
          for (int axis : {e.index.block, e.index.thread})
            if (axis < -1 || axis > 2)
              Cursor.fail("its launch axis " + Twine(axis) +
                          " is not one of x, y, z");
          if (e.index == LaunchIndex())
            Cursor.fail("an extent of its launch has no axis");
          readDim(e.bound);
          return e;
        };
        // Keyword blocks (see emitDescriptor), of which rd is required.
        bool haveDims = false;
        while (!Cursor.atEnd()) {
          if (Cursor.consume("rd")) {
            llvm::for_each(d.dims, readDim);
            d.beta = Cursor.real("beta");
            haveDims = true;
          } else if (Cursor.consume("pf")) {
            d.cOffset = Cursor.integer<int64_t>("C offset");
            d.aOffset = Cursor.integer<int64_t>("A offset");
            d.bOffset = Cursor.integer<int64_t>("B offset");
          } else if (Cursor.consume("eq")) {
            unsigned ne = Cursor.integer<unsigned>("equality count");
            if (ne > kMaxAssumedEqual)
              Cursor.fail("its equality count " + Twine(ne) + " is above " +
                          Twine(kMaxAssumedEqual));
            for (unsigned e = 0; e < ne && Cursor.ok(); ++e) {
              LaunchRef x, y;
              x.param = Cursor.integer<int>("equality argument");
              x.offset = Cursor.integer<int64_t>("equality offset");
              y.param = Cursor.integer<int>("equality argument");
              y.offset = Cursor.integer<int64_t>("equality offset");
              d.assumedEqual.push_back({x, y});
            }
          } else if (Cursor.consume("ec")) {
            unsigned ne = Cursor.integer<unsigned>("constant equality count");
            if (ne > kMaxAssumedEqual)
              Cursor.fail("its constant equality count " + Twine(ne) +
                          " is above " + Twine(kMaxAssumedEqual));
            for (unsigned e = 0; e < ne && Cursor.ok(); ++e) {
              LaunchRef x;
              x.param = Cursor.integer<int>("equality argument");
              x.offset = Cursor.integer<int64_t>("equality offset");
              int64_t c = Cursor.integer<int64_t>("equality constant");
              if (c < -kMaxDimConstant || c > kMaxDimConstant)
                Cursor.fail("its equality constant " + Twine(c) +
                            " is out of the int range");
              d.assumedConstant.push_back({x, c});
            }
          } else if (Cursor.consume("lc")) {
            LaunchedExtent rows = readLaunched(), columns = readLaunched();
            if (!rows.bound.isConst() || !columns.bound.isConst())
              Cursor.fail("a guard of its rows or columns is not a constant");
            d.launched = {rows, columns};
          } else if (Cursor.consume("cv")) {
            unsigned n = Cursor.integer<unsigned>("guarded index count");
            if (n > kMaxLaunchIndices)
              Cursor.fail("its guarded index count " + Twine(n) + " is above " +
                          Twine(kMaxLaunchIndices));
            for (unsigned i = 0; i < n && Cursor.ok(); ++i)
              d.covered.push_back(readLaunched());
          } else {
            break;
          }
        }
        if (!haveDims)
          Cursor.fail("it has no rd block");
        if (Error E = Cursor.takeError())
          return E;
        descs[d.kernel] = d;
        return Error::success();
      });
}

// Kernel argument `r.param` lives where entry r.param of the launch's argument
// array points, as the CUDA runtime reads it; a field of an aggregate argument
// is at its offset from there in every host ABI, which the stub's own
// parameters are not (a small aggregate arrives split into registers).
// Recognition admits no integer but an i32.
static Value *loadLaunchValue(IRBuilder<> &B, Value *argArray,
                              const LaunchRef &r, Type *T) {
  Type *ptr = B.getPtrTy();
  Value *at = B.CreateLoad(
      ptr, B.CreateConstInBoundsGEP1_32(ptr, argArray, (unsigned)r.param));
  if (r.offset > 0)
    at = B.CreateConstInBoundsGEP1_64(B.getInt8Ty(), at, (uint64_t)r.offset);
  return B.CreateLoad(T, at);
}

// Builds the dispatch in front of the stub's launch, from the launch's own
// argument array and grid and block. The launch is removed (standalone) or kept
// (fused); a standalone one runs instead of the dispatch when an assumed
// equality does not hold, a guarded index does not reach its bound or the
// library takes no such dimensions. A fused body's stub without that launch is
// an error: the device compile already fissioned its kernel, which computes
// nothing without the dispatch.
static Expected<bool> rewriteStub(const Options &O, Module &M, Function &F,
                                  const LaunchDesc &d) {
  CallInst *launch = findLaunchCall(F);
  CallInst *pop = findPopConfig(F);
  const bool hasLaunch = launch && (pop || !(d.launched || !d.covered.empty()));
  if (!d.standalone && (!hasLaunch || !d.assumedEqual.empty() ||
                        !d.assumedConstant.empty() || !d.covered.empty()))
    return userError(F, Twine("the stub ") + F.getName() +
                            " of a fused library-call GEMM has no launch to "
                            "read the operands from, or a condition to check "
                            "first, and its kernel was fissioned device-side");
  if (!hasLaunch) {
    diagnose(F,
             "the library call of stub " + F.getName() +
                 " has no launch to read the kernel's arguments from; the "
                 "kernel is launched as written",
             DS_Warning);
    return false;
  }
  LLVMContext &C = M.getContext();
  Type *ptr = getInt8PtrTy(C);
  Type *i32 = Type::getInt32Ty(C);
  Type *i64 = Type::getInt64Ty(C);
  Type *dbl = Type::getDoubleTy(C);
  auto I32 = [&](int64_t v) { return ConstantInt::get(i32, (uint64_t)v); };
  auto I64 = [&](int64_t v) { return ConstantInt::get(i64, (uint64_t)v); };
  Value *argArray = launchArguments(*launch);
  // Resolved per descriptor: the scheme is a per-site solver decision.
  FunctionCallee callee = getLibraryCallee(M, d.scheme);

  IRBuilder<> B(launch);
  auto value = [&](const LaunchRef &r, Type *T) {
    return loadLaunchValue(B, argArray, r, T);
  };
  // Whether every runtime dimension fits the int the dispatch takes it as, no
  // leading dimension is below the extent it spans, and the launch has a thread
  // for every value of the guarded indices. The dimensions are evaluated in i64
  // and every intermediate value is checked: while all checks pass, each
  // operand is below 2^31 and nothing wraps.
  Value *inRange = nullptr;
  auto require = [&](Value *cond) {
    inRange = inRange ? B.CreateAnd(inRange, cond) : cond;
  };
  auto checked = [&](Value *v) {
    require(B.CreateICmpULE(v, I64(kMaxDimConstant)));
    return v;
  };
  auto dim = [&](const RuntimeDim &r) -> Value * {
    if (r.isConst())
      return I32(r.add);
    Value *v = nullptr;
    for (const LaunchRef &f : r.factors) {
      Value *x = checked(B.CreateSExt(value(f, i32), i64));
      v = v ? checked(B.CreateMul(v, x)) : x;
    }
    if (r.mul != 1)
      v = checked(B.CreateMul(v, I64(r.mul)));
    if (r.add)
      v = checked(B.CreateAdd(v, I64(r.add)));
    return B.CreateTrunc(v, i32);
  };
  // How many values `idx` takes in the launch.
  auto launched = [&](const LaunchIndex &idx) {
    Value *n = nullptr;
    auto times = [&](Value *dim3, int axis) {
      if (axis < 0)
        return;
      Value *x = B.CreateZExt(
          B.CreateLoad(i32, B.CreateConstInBoundsGEP1_32(i32, dim3, axis)),
          i64);
      n = n ? B.CreateMul(n, x) : x;
    };
    times(poppedGrid(*pop), idx.block);
    times(poppedBlock(*pop), idx.thread);
    return n;
  };

  Value *Cp = value({d.cParam, d.cOffset}, ptr);
  Value *Ap = value({d.aParam, d.aOffset}, ptr);
  Value *Bp = value({d.bParam, d.bOffset}, ptr);
  LibraryCallArgs a;
  a.C = Cp;
  a.A = Ap;
  a.B = Bp;
  // Each dimension and the largest value it can have.
  Value *dims[kNumGemmDims];
  int64_t atMost[kNumGemmDims];
  for (unsigned i = 0; i < kNumGemmDims; ++i) {
    if (!d.launched || (i != DimM && i != DimNcols)) {
      dims[i] = dim(d.dims[i]);
      atMost[i] = d.dims[i].isConst() ? d.dims[i].add : kMaxDimConstant;
      continue;
    }
    const LaunchedExtent &e = (*d.launched)[i];
    Value *n = launched(e.index);
    if (const int64_t bound = e.bound.add) {
      n = B.CreateSelect(B.CreateICmpULT(n, I64(bound)), n, I64(bound));
      atMost[i] = bound;
    } else {
      if (d.standalone)
        checked(n);
      atMost[i] = kMaxDimConstant;
    }
    dims[i] = B.CreateTrunc(n, i32);
  }
  // The library stops the program at a leading dimension below the extent it
  // spans, which the kernel takes. A fused kernel cannot run in place of the
  // call, so recognition admits only one whose launches have none.
  if (d.standalone)
    for (GemmDim ld : {DimLda, DimLdb, DimLdc}) {
      const GemmDim extent = d.spannedBy(ld);
      const RuntimeDim &l = d.dims[ld];
      if ((l.isConst() && atMost[extent] <= l.add) ||
          (!d.launched && l == d.dims[extent]))
        continue;
      require(B.CreateICmpSGE(dims[ld], dims[extent]));
    }
  for (const LaunchedExtent &e : d.covered)
    require(
        B.CreateICmpUGE(launched(e.index), B.CreateZExt(dim(e.bound), i64)));
  a.M = dims[DimM];
  a.Ncols = dims[DimNcols];
  a.K = dims[DimK];
  a.lda = dims[DimLda];
  a.ldb = dims[DimLdb];
  a.ldc = dims[DimLdc];
  a.aColMajor = I32(d.aColMajor ? 1 : 0);
  a.bColMajor = I32(d.bColMajor ? 1 : 0);
  a.cColMajor = I32(d.cColMajor ? 1 : 0);
  a.alpha = ConstantFP::get(dbl, 1.0);
  a.beta = ConstantFP::get(dbl, d.beta);
  a.stream = launchStreamHandle(B, *launch);
  SmallVector<Value *, 16> args = a.values();
  if (libraryCallHasMode(d.scheme))
    args.push_back(I32(d.modulusField));
  Value *holds = nullptr;
  for (const auto &[x, y] : d.assumedEqual) {
    Value *lhs = value(x, i32);
    Value *rhs = value(y, i32);
    Value *eq = B.CreateICmpEQ(lhs, rhs);
    holds = holds ? B.CreateAnd(holds, eq) : eq;
  }
  for (const auto &[x, c] : d.assumedConstant) {
    Value *eq = B.CreateICmpEQ(value(x, i32), I32(c));
    holds = holds ? B.CreateAnd(holds, eq) : eq;
  }
  assert((d.standalone || !inRange) &&
         "a fused launch has no condition to fall back on");
  if (inRange)
    holds = holds ? B.CreateAnd(holds, inRange) : inRange;

  Value *success = Constant::getNullValue(launch->getType());
  if (!holds) {
    B.CreateCall(callee, args);
    if (d.standalone) {
      launch->replaceAllUsesWith(success);
      launch->eraseFromParent();
    }
  } else {
    Instruction *thenTerm = nullptr, *elseTerm = nullptr;
    SplitBlockAndInsertIfThenElse(holds, launch->getIterator(), &thenTerm,
                                  &elseTerm);
    IRBuilder<>(thenTerm).CreateCall(callee, args);
    BasicBlock *join = launch->getParent();
    launch->moveBefore(elseTerm->getIterator());
    if (!launch->use_empty()) {
      PHINode *phi = PHINode::Create(launch->getType(), 2, "", join->begin());
      launch->replaceAllUsesWith(phi);
      phi->addIncoming(success, thenTerm->getParent());
      phi->addIncoming(launch, elseTerm->getParent());
    }
  }
  if (!O.Diagnostics.Print)
    return true;
  errs() << "[poseidon] " << (d.standalone ? "replaced" : "prepended")
         << " the launch in stub " << F.getName() << " with "
         << libraryCallSymbol(d.scheme)
         << " (C=" << launchRefString({d.cParam, d.cOffset}, "arg")
         << " A=" << launchRefString({d.aParam, d.aOffset}, "arg")
         << " B=" << launchRefString({d.bParam, d.bOffset}, "arg") << ')';
  for (const auto &[x, y] : d.assumedEqual)
    errs() << ", if " << launchRefString(x, "arg")
           << " == " << launchRefString(y, "arg");
  for (const auto &[x, c] : d.assumedConstant)
    errs() << ", if " << launchRefString(x, "arg") << " == " << c;
  errs() << '\n';
  return true;
}

// Runs before inlining (PipelineStart), while `__device_stub__K` is still a
// function of its own that ends in the kernel's launch.
Expected<bool> rewriteGemmStubBodies(const Options &O, Module &M) {
  std::map<std::string, LaunchDesc> descs;
  if (Error E = readLibraryCallDescriptors(O, M, descs))
    return std::move(E);

  bool changed = false;
  for (Function &F : M) {
    if (F.isDeclaration() || !F.getReturnType()->isVoidTy())
      continue;
    auto dIt = llvm::find_if(
        descs, [&](const auto &kv) { return isLaunchStubFor(F, kv.first); });
    if (dIt == descs.end())
      continue;
    Expected<bool> rewritten = rewriteStub(O, M, F, dIt->second);
    if (!rewritten)
      return rewritten.takeError();
    changed |= *rewritten;
  }
  return changed;
}

} // namespace poseidon
