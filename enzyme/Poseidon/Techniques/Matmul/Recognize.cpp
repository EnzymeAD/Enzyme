//===- Recognize.cpp - what both product recognizers use ------------------===//
//
//                             Enzyme Project
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Recognize.h"

#include "Core/NumberFormat.h"
#include "MatmulInternal.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/Twine.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/PostDominators.h"
#include "llvm/Analysis/ScalarEvolution.h"
#include "llvm/Analysis/ScalarEvolutionExpressions.h"
#include "llvm/IR/BasicBlock.h"
#include "llvm/IR/ConstantRange.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/Instruction.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Intrinsics.h"
#include "llvm/IR/PatternMatch.h"
#include "llvm/IR/Value.h"
#include "llvm/Support/Error.h"

#include <optional>
#include <string>

using namespace llvm;
using namespace llvm::PatternMatch;

namespace poseidon {

Error refuse(const Twine &why) {
  return createStringError(inconvertibleErrorCode(), why);
}

// Whether every thread of a block computes the same `V`: it is computed from
// constants, parameters and the launch geometry other than the thread index
// alone. Memory a parameter points to is taken not to change in between.
static bool isBlockUniform(const Value *V) {
  SmallVector<const Value *, 8> work{V};
  SmallPtrSet<const Value *, 8> seen;
  while (!work.empty()) {
    const Value *cur = work.pop_back_val();
    if (isa<Constant>(cur) || isa<Argument>(cur) || !seen.insert(cur).second)
      continue;
    LaunchValue kind = launchGeometryOf(cur).Kind;
    if (kind == LaunchValue::ThreadIndex)
      return false;
    if (kind != LaunchValue::None)
      continue;
    const auto *I = dyn_cast<Instruction>(cur);
    if (!I)
      return false;
    const auto *L = dyn_cast<LoadInst>(I);
    if (!(L && L->isSimple()) &&
        !isa<CastInst, BinaryOperator, CmpInst, SelectInst, GetElementPtrInst,
             ExtractValueInst, FreezeInst>(I))
      return false;
    append_range(work, I->operand_values());
  }
  return true;
}

unsigned AtomTable::id(const SCEV *S) {
  auto it = idOf.find(S);
  if (it != idOf.end())
    return it->second;
  const unsigned n = byId.size();
  unsigned atom = n;
  if (const auto *U = dyn_cast<SCEVUnknown>(S)) {
    const LaunchGeometry g = launchGeometryOf(U->getValue());
    if (g.Kind != LaunchValue::None)
      atom = idOfGeometry.try_emplace({g.Kind, g.Axis}, n).first->second;
    else if (LaunchRef field = launchFieldOf(U->getValue()); field.param >= 0)
      atom = idOfField.try_emplace(field, n).first->second;
  }
  if (atom == n)
    byId.push_back(S);
  idOf[S] = atom;
  return atom;
}

unsigned AtomTable::counter(const Loop *L) {
  auto [it, isNew] = counterOf.try_emplace(L, byId.size());
  if (isNew)
    byId.push_back(nullptr);
  return it->second;
}

const Value *AtomTable::valueOf(unsigned a) const {
  const auto *U = dyn_cast_or_null<SCEVUnknown>(byId[a]);
  return U ? U->getValue() : nullptr;
}

LaunchGeometry AtomTable::geometryOf(unsigned a) const {
  const Value *V = valueOf(a);
  return V ? launchGeometryOf(V) : LaunchGeometry();
}

// Whether `S` loses bits its operands have: a truncation of a value that does
// not fit, as the one ScalarEvolution writes a mask `x & 15` with, or
// arithmetic narrower than an int that may wrap. Arithmetic of 32 bits or more
// is index arithmetic, taken not to wrap.
static bool mayDropBits(ScalarEvolution &SE, const SCEV *S) {
  const unsigned width = SE.getTypeSizeInBits(S->getType());
  if (const auto *Trunc = dyn_cast<SCEVTruncateExpr>(S)) {
    const SCEV *Op = Trunc->getOperand();
    return SE.getUnsignedRange(Op).getActiveBits() > width &&
           SE.getSignedRange(Op).getMinSignedBits() > width;
  }
  const auto *NAry = dyn_cast<SCEVNAryExpr>(S);
  return NAry && width < 32 && !NAry->hasNoUnsignedWrap() &&
         !NAry->hasNoSignedWrap();
}

Expected<Polynomial> AtomTable::expand(ScalarEvolution &SE, const SCEV *S) {
  if (auto *C = dyn_cast<SCEVConstant>(S)) {
    if (C->getAPInt().getSignificantBits() > 64)
      return refuse("a constant wider than 64 bits");
    return Polynomial::constant(C->getAPInt().getSExtValue());
  }
  if (!mayDropBits(SE, S)) {
    // An extension keeps the value of an index, which is not negative where
    // it is zero-extended.
    if (auto *Cast = dyn_cast<SCEVCastExpr>(S))
      return expand(SE, Cast->getOperand());
    if (isa<SCEVAddExpr>(S) || isa<SCEVMulExpr>(S)) {
      const bool isAdd = isa<SCEVAddExpr>(S);
      Polynomial out = Polynomial::constant(isAdd ? 0 : 1);
      for (const SCEV *Op : cast<SCEVNAryExpr>(S)->operands()) {
        Expected<Polynomial> p = expand(SE, Op);
        if (!p)
          return p.takeError();
        out = isAdd ? out + *p : out * *p;
      }
      return out;
    }
    if (auto *Rec = dyn_cast<SCEVAddRecExpr>(S); Rec && Rec->isAffine()) {
      Expected<Polynomial> start = expand(SE, Rec->getStart());
      if (!start)
        return start.takeError();
      Expected<Polynomial> step = expand(SE, Rec->getStepRecurrence(SE));
      if (!step)
        return step.takeError();
      return *start + *step * Polynomial::atom(counter(Rec->getLoop()));
    }
  }
  if (auto *U = dyn_cast<SCEVUnknown>(S);
      U && launchGeometryOf(U->getValue()).Kind == LaunchValue::ThreadIndex)
    return Polynomial::atom(id(S));
  if (SCEVExprContains(S, [](const SCEV *Op) {
        auto *U = dyn_cast<SCEVUnknown>(Op);
        return isa<SCEVAddRecExpr>(Op) || (U && !isBlockUniform(U->getValue()));
      }))
    return refuse("it depends on the thread or the iteration in a way that is "
                  "no sum of multiples of indices");
  return Polynomial::atom(id(S));
}

Polynomial AtomTable::geometry(LaunchValue kind, int axis) const {
  auto it = idOfGeometry.find({kind, axis});
  return it == idOfGeometry.end() ? Polynomial() : Polynomial::atom(it->second);
}

Polynomial AtomTable::formOf(const LaunchIndex &idx) const {
  const Polynomial block = geometry(LaunchValue::BlockIndex, idx.block);
  if (idx.thread < 0)
    return block;
  return block * geometry(LaunchValue::BlockDim, idx.thread) +
         geometry(LaunchValue::ThreadIndex, idx.thread);
}

std::optional<LaunchIndex> AtomTable::launchIndexOf(const Polynomial &p) const {
  LaunchIndex idx;
  for (const auto &term : p.t)
    for (unsigned a : term.first) {
      const LaunchGeometry g = geometryOf(a);
      if (g.Kind == LaunchValue::ThreadIndex)
        idx.thread = g.Axis;
      else if (g.Kind == LaunchValue::BlockIndex)
        idx.block = g.Axis;
    }
  if (p.isZero() || !(formOf(idx) == p))
    return std::nullopt;
  return idx;
}

std::optional<LaunchRef> AtomTable::basePointer(const Polynomial &p) const {
  if (p.t.size() != 1 || p.t.begin()->first.size() != 1 ||
      p.t.begin()->second != 1)
    return std::nullopt;
  const Value *V = valueOf(p.t.begin()->first[0]);
  if (!V || !V->getType()->isPointerTy())
    return std::nullopt;
  LaunchRef ref = tracePointerRoot(V);
  if (ref.param < 0)
    return std::nullopt;
  return ref;
}

bool reachedThroughGates(const BasicBlock *target, const DominatorTree &DT,
                         const PostDominatorTree &PDT,
                         function_ref<bool(Value *cond, bool holds)> accept) {
  const BasicBlock *BB = &target->getParent()->getEntryBlock();
  while (!PDT.dominates(target, BB)) {
    // What happens before the paths from BB meet again decides nothing.
    const DomTreeNode *join = PDT.getNode(BB)->getIDom();
    if (join && join->getBlock() &&
        DT.properlyDominates(BB, join->getBlock()) &&
        DT.dominates(join->getBlock(), target)) {
      BB = join->getBlock();
      continue;
    }
    Value *cond = nullptr;
    BasicBlock *onTrue = nullptr, *onFalse = nullptr;
    if (!match(BB->getTerminator(), m_Br(m_Value(cond), m_BasicBlock(onTrue),
                                         m_BasicBlock(onFalse))))
      return false;
    const bool holds = DT.dominates(BasicBlockEdge(BB, onTrue), target);
    if (holds == DT.dominates(BasicBlockEdge(BB, onFalse), target) ||
        !accept(cond, holds))
      return false;
    BB = holds ? onTrue : onFalse;
  }
  return true;
}

bool holdsValue(const Value *V, const Instruction *I, const DominatorTree &DT,
                function_ref<bool(const PHINode &, unsigned)> skipped) {
  bool reached = false;
  SmallVector<const Value *, 4> work{V};
  SmallPtrSet<const Value *, 8> seen;
  while (!work.empty()) {
    const Value *cur = work.pop_back_val();
    if (cur == I) {
      reached = true;
      continue;
    }
    if (!seen.insert(cur).second)
      continue;
    // A phi above `I` holds what an earlier iteration computed.
    const auto *P = dyn_cast<PHINode>(cur);
    if (!P || DT.dominates(P, I))
      return false;
    for (unsigned i = 0, e = P->getNumIncomingValues(); i < e; ++i)
      if (!skipped(*P, i))
        work.push_back(P->getIncomingValue(i));
  }
  return reached;
}

namespace {
// A multiply-add: llvm.fma / llvm.fmuladd (`fmul` null), or a contractable
// fadd of a contractable fmul; `acc` is the addend.
struct FMAMatch {
  Instruction *fma;
  Instruction *fmul;
  Value *a, *b, *acc;
};
} // namespace

static std::optional<FMAMatch> matchFMA(Value *V) {
  auto *I = dyn_cast<Instruction>(V);
  if (!I)
    return std::nullopt;
  if (auto *II = dyn_cast<IntrinsicInst>(I)) {
    Intrinsic::ID id = II->getIntrinsicID();
    if (id == Intrinsic::fma || id == Intrinsic::fmuladd)
      return FMAMatch{II, nullptr, II->getArgOperand(0), II->getArgOperand(1),
                      II->getArgOperand(2)};
  }
  auto *fadd = dyn_cast<BinaryOperator>(I);
  if (!fadd || fadd->getOpcode() != Instruction::FAdd)
    return std::nullopt;
  if (!fadd->getFastMathFlags().allowContract())
    return std::nullopt;
  for (unsigned side = 0; side < 2; ++side) {
    auto *fmulI = dyn_cast<BinaryOperator>(fadd->getOperand(side));
    if (!fmulI || fmulI->getOpcode() != Instruction::FMul)
      continue;
    if (!fmulI->getFastMathFlags().allowContract())
      continue;
    return FMAMatch{fadd, fmulI, fmulI->getOperand(0), fmulI->getOperand(1),
                    fadd->getOperand(1 - side)};
  }
  return std::nullopt;
}

// Whether every user of `v` inside `L` is `expected`.
static bool hasOnlyInLoopUser(const Loop *L, Value *v, Instruction *expected) {
  for (User *U : v->users()) {
    auto *uI = dyn_cast<Instruction>(U);
    if (!uI || !L->contains(uI))
      continue;
    if (uI != expected)
      return false;
  }
  return true;
}

static bool isClosedFmaPhiCycle(const Loop *L, Instruction *fma, PHINode *phi) {
  return hasOnlyInLoopUser(L, fma, phi) && hasOnlyInLoopUser(L, phi, fma);
}

Expected<ReductionCycle> matchReductionCycle(const Loop *L, PHINode &phi,
                                             BasicBlock *latch) {
  std::optional<FMAMatch> fm = matchFMA(phi.getIncomingValueForBlock(latch));
  if (!fm || fm->acc != &phi)
    return refuse("backedge value is not an accumulating fma");
  // Otherwise a per-iteration partial sum is live and the loop is not a pure
  // reduction.
  if (!isClosedFmaPhiCycle(L, fm->fma, &phi))
    return refuse("fma/phi cycle is not closed");
  auto *aLoad = dyn_cast<LoadInst>(fm->a);
  auto *bLoad = dyn_cast<LoadInst>(fm->b);
  if (!aLoad || !bLoad)
    return refuse("an fma multiplicand is not a load");
  if (aLoad->getType() != phi.getType() || bLoad->getType() != phi.getType())
    return refuse("mixed-precision operands");
  return ReductionCycle{fm->fma, fm->fmul, aLoad, bLoad};
}

bool isPositiveZeroSeed(const Value *V) {
  SmallVector<const Value *, 4> work{V};
  SmallPtrSet<const Value *, 4> seen;
  while (!work.empty()) {
    const Value *cur = work.pop_back_val();
    if (!seen.insert(cur).second)
      continue;
    if (const auto *C = dyn_cast<ConstantFP>(cur)) {
      if (!C->isZero() || C->isNegative())
        return false;
      continue;
    }
    const auto *P = dyn_cast<PHINode>(cur);
    if (!P)
      return false;
    append_range(work, P->incoming_values());
  }
  return true;
}

std::optional<StringRef> reductionLoopShapeRefusal(const Loop &L) {
  BasicBlock *latch = L.getLoopLatch();
  if (!latch)
    return "the loop has no unique latch";
  if (L.getExitingBlock() != latch)
    return "the loop exits from a block other than its latch";
  if (!L.getExitBlock())
    return "the loop has no unique exit block";
  if (!L.getLoopPreheader())
    return "the loop has no preheader";
  return std::nullopt;
}

void forEachInnermostLoop(LoopInfo &LI, function_ref<void(Loop *)> fn) {
  SmallVector<Loop *, 8> worklist(LI.begin(), LI.end());
  while (!worklist.empty()) {
    Loop *L = worklist.pop_back_val();
    if (L->getSubLoops().empty())
      fn(L);
    else
      append_range(worklist, L->getSubLoops());
  }
}

bool hasEffect(const Instruction &I) {
  if (const auto *II = dyn_cast<IntrinsicInst>(&I);
      II && II->isAssumeLikeIntrinsic())
    return false;
  return I.mayHaveSideEffects();
}

std::optional<std::string> leadingDimRefusal(const GemmBodyNote &note,
                                             int64_t M, int64_t Ncols,
                                             int64_t K) {
  const std::pair<int64_t, const char *> extents[] = {
      {M, "rows"}, {Ncols, "columns"}, {K, "elements of the reduction"}};
  for (GemmDim ld : {DimLda, DimLdb, DimLdc}) {
    const RuntimeDim &l = note.dims[ld];
    const auto &[extent, what] = extents[note.spannedBy(ld)];
    if (l.isConst() && l.add < extent)
      return (Twine("the leading dimension ") + Twine(l.add) + " of " +
              Twine("ABC"[ld - DimLda]) + " is below the " + Twine(extent) +
              " " + what + " it spans")
          .str();
  }
  return std::nullopt;
}

std::optional<std::string> libraryElementRefusal(NumberFormat elem) {
  if (elem == NumberFormat::FP64)
    return std::nullopt;
  return "the product's elements are " + std::string(dtypeName(elem)) +
         ", and every library-call entry is a GEMM of doubles";
}

} // namespace poseidon
