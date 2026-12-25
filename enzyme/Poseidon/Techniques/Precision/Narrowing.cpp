//===- Narrowing.cpp - shared staging after a precision change ------------===//
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Narrowing.h"
#include "Core/FPNode.h"
#include "Core/Session.h"
#include "Expansion.h"
#include "Sites/Markers.h"
#include "Sites/SiteIdentity.h"
#include "Support/Options.h"
#include "Targets/Target.h"

#include "llvm/ADT/IntEqClasses.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/GlobalVariable.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/ReplaceConstant.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/raw_ostream.h"

#include <optional>

using namespace llvm;

namespace poseidon {

//===----------------------------------------------------------------------===//
// Which buffers may be narrowed
//===----------------------------------------------------------------------===//

namespace {

// A site whose body Proxy is solved in F, Proxy itself or a pricing clone of
// it, and the functions that can run in the same launch: those that make the
// site call, those that call them, and everything any of them or F calls. The
// body the site was cut from and the site a clone copies never run with F.
class SiteLaunch {
public:
  SiteLaunch(const Session &S, const Function &F, const Function &Proxy);

  // Narrowing a shared buffer changes the layout every access to it in the
  // launch reads, and the narrowings rewrite F's accesses alone. So G may be
  // narrowed only if F reaches it through a generic pointer and no other
  // function of the launch reads or writes it, except by handing it to the
  // site.
  bool onlySiteAccesses(const GlobalVariable &G) const;

  // Whether all calls of the site pass the same buffers and target. The
  // arguments are recorded for one call; another buffer would be narrowed
  // unchecked, and another target can choose another layout.
  bool callsAgree() const;

private:
  // Whether I hands what it is given to the site: a call of a site function,
  // or the marker call naming one.
  bool callsSite(const Instruction &I) const;

  const Function &F;
  SmallPtrSet<const Function *, 4> site;
  SmallPtrSet<const Function *, 16> mates;
  SmallVector<const CallBase *, 2> calls;
};

} // namespace

// Calls `visit(I, viaCast)` on each instruction that uses `V`, directly or
// through constants, depth first, with whether its path passes an
// addrspacecast expression; stops at the first `visit` that returns false and
// returns whether none did.
template <typename ValueT, typename Visit>
static bool allInstructionUsers(ValueT &V, Visit visit) {
  using UserPtr = decltype(*V.user_begin());
  SmallVector<std::pair<UserPtr, bool>> users;
  for (UserPtr U : V.users())
    users.push_back({U, false});
  SmallPtrSet<UserPtr, 16> seen;
  while (!users.empty()) {
    auto [U, viaCast] = users.pop_back_val();
    if (!seen.insert(U).second)
      continue;
    if (auto *I = dyn_cast<Instruction>(U)) {
      if (!visit(*I, viaCast))
        return false;
      continue;
    }
    auto *CE = dyn_cast<ConstantExpr>(U);
    const bool cast =
        viaCast || (CE && CE->getOpcode() == Instruction::AddrSpaceCast);
    for (UserPtr CU : U->users())
      users.push_back({CU, cast});
  }
  return true;
}

SiteLaunch::SiteLaunch(const Session &S, const Function &F,
                       const Function &Proxy)
    : F(F) {
  site.insert(&F);
  site.insert(&Proxy);
  if (const Function *source = siteOriginOf(S.get<SiteRecords>(), Proxy))
    site.insert(source);

  SmallVector<const Function *> callers;
  auto addCallersOf = [&](const Function &Callee) {
    allInstructionUsers(Callee, [&](const Instruction &I, bool) {
      const Function *Caller = I.getFunction();
      if (callsSite(I))
        calls.push_back(cast<CallBase>(&I));
      if (!site.contains(Caller) && mates.insert(Caller).second)
        callers.push_back(Caller);
      return true;
    });
  };
  for (const Function *SiteFunction : site)
    addCallersOf(*SiteFunction);
  for (size_t i = 0; i < callers.size(); ++i)
    addCallersOf(*callers[i]);

  SmallVector<const Function *> todo(callers.begin(), callers.end());
  todo.push_back(&F);
  while (!todo.empty()) {
    const Function *Caller = todo.pop_back_val();
    for (const Instruction &I : instructions(*Caller))
      if (auto *CB = dyn_cast<CallBase>(&I))
        if (const Function *Callee = CB->getCalledFunction();
            Callee && !Callee->isDeclaration() && !site.contains(Callee) &&
            mates.insert(Callee).second)
          todo.push_back(Callee);
  }
}

bool SiteLaunch::callsSite(const Instruction &I) const {
  auto *CB = dyn_cast<CallBase>(&I);
  const Function *Callee = CB ? CB->getCalledFunction() : nullptr;
  if (!Callee)
    return false;
  if (site.contains(Callee))
    return true;
  return isMarkerCall(Callee->getName()) &&
         any_of(CB->args(), [&](const Use &A) {
           return site.contains(dyn_cast<Function>(A->stripPointerCasts()));
         });
}

bool SiteLaunch::callsAgree() const {
  auto plain = [](const Value *V) {
    return !isa<Constant>(V) || isa<ConstantInt>(V);
  };
  return all_of(calls, [&](const CallBase *CB) {
    return equal(CB->args(), calls.front()->args(),
                 [&](const Value *A, const Value *B) {
                   return A == B || (plain(A) && plain(B));
                 });
  });
}

bool SiteLaunch::onlySiteAccesses(const GlobalVariable &G) const {
  return allInstructionUsers(G, [&](const Instruction &I, bool generic) {
    const Function *Accessor = I.getFunction();
    if (Accessor == &F)
      return generic || isa<AddrSpaceCastInst>(I);
    return !mates.contains(Accessor) || callsSite(I);
  });
}

// The first reader of the staged load L that neither rounds it to FP32 nor
// compares it: narrowing L to FP32 preserves what the others read. Null when
// there is none.
static User *firstWiderReader(LoadInst &L) {
  for (User *U : L.users()) {
    if (auto *FT = dyn_cast<FPTruncInst>(U))
      if (FT->getType()->isFloatTy())
        continue;
    if (isa<FCmpInst>(U))
      continue;
    return U;
  }
  return nullptr;
}

//===----------------------------------------------------------------------===//
// Rewriting one access
//===----------------------------------------------------------------------===//

// The alignment of a float in a slot whose double was accessed at `A`.
static Align floatAlign(Align A) { return std::min(A, Align(4)); }

// Stores `val` at `p` as the {hi, lo} float pair of the df64 layout: hi at
// +0, lo at +4.
static void emitSplitStore(IRBuilder<> &B, Value *val, Value *p, Align A) {
  Value *hi = B.CreateFPTrunc(val, B.getFloatTy());
  Value *lo = B.CreateFPTrunc(
      B.CreateFSub(val, B.CreateFPExt(hi, B.getDoubleTy())), B.getFloatTy());
  B.CreateAlignedStore(hi, p, A);
  B.CreateAlignedStore(lo, B.CreateGEP(B.getInt8Ty(), p, B.getInt64(4)), A);
}

// The staged load L as a load of the float at its narrowed slot, extended back.
static void narrowLoadToF32(LoadInst *L) {
  IRBuilder<> B(L);
  Value *nl = B.CreateAlignedLoad(B.getFloatTy(), L->getPointerOperand(),
                                  floatAlign(L->getAlign()), L->getName());
  Value *back = B.CreateFPExt(nl, B.getDoubleTy());
  L->replaceAllUsesWith(back);
  L->eraseFromParent();
}

// The staging store S as a store of the float its value rounds to.
static void narrowStoreToF32(StoreInst *S) {
  IRBuilder<> B(S);
  Value *vf = B.CreateFPTrunc(S->getValueOperand(), B.getFloatTy());
  B.CreateAlignedStore(vf, S->getPointerOperand(), floatAlign(S->getAlign()));
  S->eraseFromParent();
}

// The staged load L, read by Dekker splits and fcmps, as the load of the pair
// its slot holds: each split reads the pair, an fcmp the exact hi + lo. An
// fcmp against zero reads hi alone: lo is zero when hi is and smaller than hi
// in magnitude otherwise, so hi + lo and hi order the same against zero, and
// the fpext folds into an FP32 compare.
static void narrowLoadToPair(LoadInst *L) {
  SmallVector<DekkerSplit> splits;
  matchDekkerSplits(L, /*allowFCmp=*/true, splits);
  IRBuilder<> B(L);
  Value *p = L->getPointerOperand();
  const Align A = floatAlign(L->getAlign());
  Value *nhi = B.CreateAlignedLoad(B.getFloatTy(), p, A);
  Value *loPtr = B.CreateGEP(B.getInt8Ty(), p, B.getInt64(4));
  Value *nlo = B.CreateAlignedLoad(B.getFloatTy(), loPtr, A);
  for (DekkerSplit &d : splits)
    d.replaceWith(nhi, nlo);
  if (!L->use_empty()) {
    Value *hi64 = B.CreateFPExt(nhi, B.getDoubleTy());
    for (Use &U : make_early_inc_range(L->uses()))
      if (auto *C = dyn_cast<FCmpInst>(U.getUser()))
        if (auto *Z = dyn_cast<ConstantFP>(C->getOperand(1 - U.getOperandNo())))
          if (Z->isZero())
            U.set(hi64);
    if (!L->use_empty()) {
      Value *lo64 = B.CreateFPExt(nlo, B.getDoubleTy());
      L->replaceAllUsesWith(B.CreateFAdd(hi64, lo64));
    }
  }
  L->eraseFromParent();
}

// The staging store S as the store of its value's {hi, lo} pair.
static void narrowStoreToPair(StoreInst *S) {
  IRBuilder<> B(S);
  emitSplitStore(B, S->getValueOperand(), S->getPointerOperand(),
                 floatAlign(S->getAlign()));
  S->eraseFromParent();
}

// The tile copy MC into the buffer as a copy of each slot, loaded as a double
// and stored narrowed.
static void narrowTileCopy(MemCpyInst *MC, bool ds) {
  IRBuilder<> B(MC);
  Type *I8Ty = B.getInt8Ty();
  Value *dst = MC->getRawDest(), *src = MC->getRawSource();
  const Align srcAlign = MC->getSourceAlign().valueOrOne();
  const Align dstAlign = floatAlign(MC->getDestAlign().valueOrOne());
  const uint64_t slots = cast<ConstantInt>(MC->getLength())->getZExtValue() / 8;
  for (uint64_t k = 0; k < slots; ++k) {
    Value *sp = k ? B.CreateGEP(I8Ty, src, B.getInt64(8 * k)) : src;
    Value *dp = k ? B.CreateGEP(I8Ty, dst, B.getInt64((ds ? 8 : 4) * k)) : dst;
    Value *d = B.CreateAlignedLoad(B.getDoubleTy(), sp,
                                   commonAlignment(srcAlign, 8 * k));
    if (ds)
      emitSplitStore(B, d, dp, dstAlign);
    else
      B.CreateAlignedStore(B.CreateFPTrunc(d, B.getFloatTy()), dp, dstAlign);
  }
  MC->eraseFromParent();
}

// GEP into a buffer of doubles as the same GEP into the buffer of floats: an
// [N x i8] element of N/2 bytes, an i8 offset halved, a double index over
// floats. The GEP is left for its users' rewrite to empty.
static void halveOffset(GetElementPtrInst *GEP) {
  IRBuilder<> B(GEP);
  Type *I8Ty = B.getInt8Ty();
  SmallVector<Value *, 2> idx(GEP->idx_begin(), GEP->idx_end());
  Type *Source = GEP->getSourceElementType();
  Value *halved = nullptr;
  if (auto *AT = dyn_cast<ArrayType>(Source)) {
    halved = B.CreateGEP(ArrayType::get(I8Ty, AT->getNumElements() / 2),
                         GEP->getPointerOperand(), idx, GEP->getName(),
                         GEP->isInBounds());
  } else if (Source->isIntegerTy(8)) {
    Value *half = B.CreateAShr(idx[0], 1, "", /*isExact=*/true);
    halved = B.CreateGEP(I8Ty, GEP->getPointerOperand(), half, GEP->getName(),
                         GEP->isInBounds());
  } else {
    assert(Source->isDoubleTy() && "a staged view is of bytes or doubles");
    halved = B.CreateGEP(B.getFloatTy(), GEP->getPointerOperand(), idx,
                         GEP->getName(), GEP->isInBounds());
  }
  GEP->replaceAllUsesWith(halved);
}

//===----------------------------------------------------------------------===//
// The accesses of a buffer
//
// The FP32 transform halves every byte offset from the base and loads and
// stores float. The df64 transform keeps the layout, a double slot holding the
// {hi, lo} pair, and moves only the accesses.
//===----------------------------------------------------------------------===//

namespace {

struct StagedAccess {
  // The views of the buffer, parents first.
  SmallVector<GetElementPtrInst *> views;
  SmallVector<LoadInst *> loads;
  SmallVector<StoreInst *> stores;
  // The copies of whole slots into the buffer, struct assignments as written.
  SmallVector<MemCpyInst *> tileCopies;
  // Whether the site binds a parameter of F to the buffer.
  bool viaParam = false;
};

} // namespace

// Whether V is G or a constant built from it.
static bool refersTo(const Value *V, const GlobalVariable &G) {
  return V == &G || (isa<ConstantExpr, ConstantAggregate>(V) &&
                     any_of(cast<Constant>(V)->operands(), [&](const Use &U) {
                       return refersTo(U.get(), G);
                     }));
}

// The instructions of F that use G, through constant expressions or not.
static SmallVector<Instruction *> usersIn(Function &F, GlobalVariable &G) {
  SmallVector<Instruction *> found;
  allInstructionUsers(G, [&](Instruction &I, bool) {
    if (I.getFunction() == &F)
      found.push_back(&I);
    return true;
  });
  return found;
}

// Says why a buffer is left alone; always false.
static bool leftAlone(const Options &O, StringRef why, const Value &V) {
  if (O.Diagnostics.Print)
    llvm::errs() << "[poseidon] not narrowing a shared buffer: " << why << ": "
                 << V << '\n';
  return false;
}

// Whether GEP, a view of the staged pointer, has an offset the FP32 transform
// halves to a whole number of floats: elements of whole doubles, or bytes at a
// multiple of 8.
static bool viewFits(const DataLayout &DL, const GetElementPtrInst &GEP) {
  if (GEP.getNumIndices() != 1)
    return false;
  Type *Source = GEP.getSourceElementType();
  if (auto *AT = dyn_cast<ArrayType>(Source))
    return AT->getElementType()->isIntegerTy(8) &&
           AT->getNumElements() % 8 == 0;
  // clang emits `gep i8, p, idx << 3`.
  if (Source->isIntegerTy(8))
    return computeKnownBits(GEP.getOperand(1), DL).countMinTrailingZeros() >= 3;
  return Source->isDoubleTy();
}

// Whether the readers of the staged load L are what the narrowing keeps exact:
// Dekker splits for df64; for FP32, roundings to FP32 and comparisons, and no
// Dekker split, since narrowing its slot to one float makes `lo` identically
// zero and prices the expansion as free.
static bool loadFits(const Options &O, LoadInst *L, bool ds) {
  // A load the expansion converted once per use it read the value at has one
  // split per use.
  SmallVector<DekkerSplit, 2> splits;
  const bool split = matchDekkerSplits(L, /*allowFCmp=*/true, splits);
  if (ds)
    return split || leftAlone(O, "a load is not read as a pair", *L);
  if (split && splits.size() == 1)
    return leftAlone(O, "a load is read as a pair", *L);
  if (User *wider = firstWiderReader(*L))
    return leftAlone(O, "a load has an FP64 reader", *wider);
  return true;
}

// Whether MC copies whole slots into the buffer at P, as an assignment of a
// struct of doubles does.
static bool tileCopyFits(const MemCpyInst &MC, const Value *P) {
  auto *length = dyn_cast<ConstantInt>(MC.getLength());
  return !MC.isVolatile() && length && length->getZExtValue() % 8 == 0 &&
         MC.getRawDest() == P && MC.getRawSource() != P;
}

// Collects in `out` the accesses through `roots`; false if one is outside the
// modelled shapes or there is none.
static bool walkStaged(const Options &O, const DataLayout &DL,
                       ArrayRef<Value *> roots, bool ds, StagedAccess &out) {
  SmallVector<Value *> worklist(roots.begin(), roots.end());
  while (!worklist.empty()) {
    Value *P = worklist.pop_back_val();
    for (User *U : P->users()) {
      if (auto *GEP = dyn_cast<GetElementPtrInst>(U)) {
        if (!viewFits(DL, *GEP))
          return leftAlone(O, "a view is not of whole doubles", *GEP);
        out.views.push_back(GEP);
        worklist.push_back(GEP);
        continue;
      }
      if (auto *L = dyn_cast<LoadInst>(U);
          L && L->isSimple() && L->getType()->isDoubleTy()) {
        if (!loadFits(O, L, ds))
          return false;
        out.loads.push_back(L);
        continue;
      }
      if (auto *S = dyn_cast<StoreInst>(U);
          S && S->isSimple() && S->getValueOperand()->getType()->isDoubleTy()) {
        out.stores.push_back(S);
        continue;
      }
      if (auto *MC = dyn_cast<MemCpyInst>(U); MC && tileCopyFits(*MC, P)) {
        out.tileCopies.push_back(MC);
        continue;
      }
      return leftAlone(O, "an access is of another kind", *U);
    }
  }
  return !(out.loads.empty() && out.stores.empty() && out.tileCopies.empty());
}

// The accesses of G in F, through the parameters the site binds to G and
// through F's own casts of G. None if any is outside the modelled shapes: the
// buffer is then left alone.
static std::optional<StagedAccess> collectStaged(const Session &S, Function &F,
                                                 Function &Proxy,
                                                 GlobalVariable &G, bool ds) {
  StagedAccess acc;
  SmallVector<Value *> roots;
  for (Argument &A : F.args()) {
    Value *bound = siteArg(S.get<SiteRecords>(), &Proxy, A.getArgNo());
    if (!bound || !refersTo(bound, G))
      continue;
    if (bound->stripPointerCasts() != &G) {
      leftAlone(S.Opts, "the site is passed a part of it", *bound);
      return std::nullopt;
    }
    roots.push_back(&A);
  }
  acc.viaParam = !roots.empty();
  for (Instruction *I : usersIn(F, G)) {
    if (!isa<AddrSpaceCastInst>(I)) {
      leftAlone(S.Opts,
                "it is reached other than through a cast of its address", *I);
      return std::nullopt;
    }
    roots.push_back(I);
  }
  if (!walkStaged(S.Opts, F.getParent()->getDataLayout(), roots, ds, acc))
    return std::nullopt;
  return acc;
}

// Rewrites `acc` to FP32 or to df64 pairs.
static void rewriteStaged(StagedAccess &acc, bool ds) {
  if (ds) {
    // A double slot holds the pair, so the views stay as they are; only the
    // accesses move.
    for (LoadInst *L : acc.loads)
      narrowLoadToPair(L);
    for (StoreInst *S : acc.stores)
      narrowStoreToPair(S);
    for (MemCpyInst *MC : acc.tileCopies)
      narrowTileCopy(MC, ds);
    return;
  }
  for (GetElementPtrInst *GEP : acc.views)
    halveOffset(GEP);
  for (LoadInst *L : acc.loads)
    narrowLoadToF32(L);
  for (StoreInst *S : acc.stores)
    narrowStoreToF32(S);
  for (MemCpyInst *MC : acc.tileCopies)
    narrowTileCopy(MC, ds);
  for (GetElementPtrInst *GEP : reverse(acc.views))
    if (GEP->use_empty())
      GEP->eraseFromParent();
}

void narrowSharedStaging(Session &S, Function &F, Function &Proxy,
                         ParamNarrowing param) {
  const Options &O = S.Opts;
  const Target &target = Target::of(*F.getParent());
  std::optional<SiteLaunch> launch;
  for (GlobalVariable &G : F.getParent()->globals()) {
    if (!target.isShared(G))
      continue;
    if (!launch) {
      launch.emplace(S, F, Proxy);
      if (!launch->callsAgree()) {
        leftAlone(O, "calls of the site differ in buffer or target", G);
        return;
      }
    }
    if (!launch->onlySiteAccesses(G)) {
      leftAlone(O, "the launch reads or writes it beside the site", G);
      continue;
    }
    // The constant expressions F reaches G through become instructions, which
    // the rewrite can change.
    convertUsersOfConstantsToInstructions({&G}, &F,
                                          /*RemoveDeadConstants=*/false);
    for (bool ds : {false, true}) {
      std::optional<StagedAccess> acc = collectStaged(S, F, Proxy, G, ds);
      if (!acc || (acc->viaParam && param == (ds ? ParamNarrowing::FP32
                                                 : ParamNarrowing::Pairs)))
        continue;
      rewriteStaged(*acc, ds);
      if (O.Diagnostics.Print)
        llvm::errs() << "[poseidon] narrowed shared buffer @" << G.getName()
                     << " to " << (ds ? "df64" : "fp32") << " ("
                     << acc->loads.size() << " loads, " << acc->stores.size()
                     << " stores, " << acc->tileCopies.size()
                     << " tile copies) in " << F.getName() << '\n';
      break;
    }
  }
}

//===----------------------------------------------------------------------===//
// Subgraphs that share a staging buffer
//===----------------------------------------------------------------------===//

// The memory object a value is loaded from / stored to when that object is a
// staging buffer (pointer argument or addrspace(3) global), else nullptr.
static const Value *stagingObjectOf(const Value *Ptr) {
  const Value *Obj = getUnderlyingObject(Ptr);
  if (!Obj)
    return nullptr;
  if (isa<Argument>(Obj) && Obj->getType()->isPointerTy())
    return Obj;
  if (auto *GV = dyn_cast<GlobalVariable>(Obj))
    if (Target::of(*GV->getParent()).isShared(*GV))
      return Obj;
  return nullptr;
}

// The staging buffers a subgraph reads through the loads feeding it and writes
// through the stores of its outputs.
static SmallPtrSet<const Value *, 4> touchedObjects(const Subgraph &subgraph) {
  SmallPtrSet<const Value *, 4> touched;
  auto add = [&](const Value *Ptr) {
    if (const Value *O = stagingObjectOf(Ptr))
      touched.insert(O);
  };
  for (Value *In : subgraph.inputs)
    if (auto *LI = dyn_cast<LoadInst>(In))
      add(LI->getPointerOperand());
  for (Instruction *Op : subgraph.operations)
    for (Value *V : Op->operands())
      if (auto *LI = dyn_cast<LoadInst>(V))
        add(LI->getPointerOperand());
  for (Instruction *Out : subgraph.outputs)
    for (User *U : Out->users())
      if (auto *SI = dyn_cast<StoreInst>(U))
        if (SI->getValueOperand() == Out)
          add(SI->getPointerOperand());
  return touched;
}

void mergeSharedStagingSubgraphs(const Options &O, Function &F,
                                 SmallVectorImpl<Subgraph> &subgraphs) {
  if (!O.Candidates.SubgraphMergeStaging || subgraphs.size() < 2)
    return;

  SmallVector<SmallPtrSet<const Value *, 4>, 8> touched;
  for (const Subgraph &subgraph : subgraphs)
    touched.push_back(touchedObjects(subgraph));

  IntEqClasses classes(subgraphs.size());
  for (size_t i = 0; i < subgraphs.size(); ++i)
    for (size_t j = i + 1; j < subgraphs.size(); ++j)
      if (llvm::any_of(touched[i],
                       [&](const Value *O) { return touched[j].count(O); }))
        classes.join(i, j);
  classes.compress();
  if (classes.getNumClasses() == subgraphs.size())
    return; // nothing shares a buffer
  SmallVector<SmallVector<unsigned, 8>, 8> groups(classes.getNumClasses());
  for (unsigned i = 0; i < subgraphs.size(); ++i)
    groups[classes[i]].push_back(i);

  SmallVector<Subgraph, 8> merged;
  for (ArrayRef<unsigned> group : groups) {
    if (group.size() == 1) {
      merged.push_back(subgraphs[group.front()]);
      continue;
    }
    Subgraph M;
    for (unsigned idx : group) {
      for (Instruction *Op : subgraphs[idx].operations)
        M.operations.insert(Op);
      for (Instruction *Out : subgraphs[idx].outputs)
        M.outputs.insert(Out);
    }
    // An input of one member may be produced by another member; those edges
    // are internal to the merged unit and must not be re-declared as inputs.
    for (unsigned idx : group)
      for (Value *In : subgraphs[idx].inputs) {
        auto *I = dyn_cast<Instruction>(In);
        if (I && (M.operations.contains(I) || M.outputs.contains(I)))
          continue;
        M.inputs.insert(In);
      }
    if (O.Diagnostics.Print) {
      SmallPtrSet<const Value *, 4> objs;
      for (unsigned idx : group)
        for (const Value *O : touched[idx])
          objs.insert(O);
      llvm::errs() << "[poseidon] merged " << group.size()
                   << " FP subgraphs sharing " << objs.size()
                   << " staging buffer(s) into one optimization unit ("
                   << M.operations.size() << " operations, " << M.inputs.size()
                   << " inputs, " << M.outputs.size() << " outputs) in "
                   << F.getName() << '\n';
    }
    merged.push_back(std::move(M));
  }

  subgraphs = std::move(merged);
}

} // namespace poseidon
