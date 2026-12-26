//=- SkipZeroAdjointLoops.cpp - Skip loops that only add zero adjoints =======//
//
//                             Enzyme Project
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// If using this code in an academic setting, please cite the following:
// @incollection{enzymeNeurips,
// title = {Instead of Rewriting Foreign Code for Machine Learning,
//          Automatically Synthesize Fast Gradients},
// author = {Moses, William S. and Churavy, Valentin},
// booktitle = {Advances in Neural Information Processing Systems 33},
// year = {2020},
// note = {To appear in},
// }
//
//===----------------------------------------------------------------------===//
//
// A loop qualifies if
//  * every instruction in it that writes memory is an accumulation
//    `store (fadd (load p), t), p`, `store (fsub (load p), t), p` or an
//    `atomicrmw fadd/fsub p, t`,
//  * nothing else in it has side effects, may throw, or may not return,
//  * no value defined in it is used outside of it,
//  * it is known to terminate (or the function or loop must make progress),
//  * and there is one guard under which every accumulated `t` is a zero that
//    leaves the accumulator unchanged.
//
// A guard is either `c == b` for a loop-invariant `i1 c`, or `z == 0.0` for a
// loop-invariant floating-point `z`. When the guard holds, every store writes
// back the value it loaded and every atomicrmw adds zero, so the loop leaves
// memory unchanged and can be skipped.
//
// `0 * x` is only zero if `x` is finite, so a multiplication propagates a zero
// only if it carries the `nnan` and `ninf` flags (Enzyme sets both on the
// derivative code it emits). Without them the loop is not changed. Adding
// `+0.0` turns `-0.0` into `+0.0`, so an accumulation of a zero of unknown
// sign also needs `nsz`.
//
//===----------------------------------------------------------------------===//

#include "SkipZeroAdjointLoops.h"

#include "Utils.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/ScalarEvolution.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Operator.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/Debug.h"
#include "llvm/Transforms/Utils/LoopUtils.h"

#include <optional>

using namespace llvm;

#define DEBUG_TYPE "enzyme-skip-zero-adjoint-loops"

llvm::cl::opt<bool> EnzymeSkipZeroAdjointLoops(
    "enzyme-skip-zero-adjoint-loops", cl::init(false), cl::Hidden,
    cl::desc("Skip loops in derivative code that only accumulate zero when a "
             "loop-invariant condition holds"));

namespace {

/// What is known about a value under a guard: not known to be zero, a zero of
/// a known sign, or a zero of unknown sign.
enum class ZeroKind { None, Pos, Neg, Any };

ZeroKind join(ZeroKind A, ZeroKind B) {
  if (A == ZeroKind::None || B == ZeroKind::None)
    return ZeroKind::None;
  return A == B ? A : ZeroKind::Any;
}

ZeroKind negate(ZeroKind K) {
  if (K == ZeroKind::Pos)
    return ZeroKind::Neg;
  if (K == ZeroKind::Neg)
    return ZeroKind::Pos;
  return K;
}

/// The sign of `A + B` for zeros `A` and `B` (`+0 + -0` is `+0`).
ZeroKind add(ZeroKind A, ZeroKind B) {
  if (A == ZeroKind::None || B == ZeroKind::None)
    return ZeroKind::None;
  if (A == ZeroKind::Any || B == ZeroKind::Any)
    return ZeroKind::Any;
  if (A == ZeroKind::Neg && B == ZeroKind::Neg)
    return ZeroKind::Neg;
  return ZeroKind::Pos;
}

bool isFiniteMath(const Instruction &I) {
  auto *FP = dyn_cast<FPMathOperator>(&I);
  return FP && FP->hasNoNaNs() && FP->hasNoInfs();
}

/// The loop is skipped when `Cond == SkipValue`, or when `Zero == 0.0`.
struct Guard {
  Value *Cond = nullptr;
  bool SkipValue = false;
  Value *Zero = nullptr;
  bool operator==(const Guard &O) const {
    return Cond == O.Cond && SkipValue == O.SkipValue && Zero == O.Zero;
  }
};

/// Computes which values are zero when a guard holds.
class ZeroUnderGuard {
public:
  explicit ZeroUnderGuard(Guard G) : G(G) {}

  ZeroKind get(Value *V, unsigned Depth = 0) {
    auto Found = Cache.find(V);
    if (Found != Cache.end())
      return Found->second;
    ZeroKind K = compute(V, Depth);
    Cache[V] = K;
    return K;
  }

private:
  Guard G;
  DenseMap<Value *, ZeroKind> Cache;

  ZeroKind compute(Value *V, unsigned Depth) {
    if (auto *C = dyn_cast<Constant>(V)) {
      if (C->isNegativeZeroValue())
        return ZeroKind::Neg;
      if (C->isNullValue())
        return ZeroKind::Pos;
      return ZeroKind::None;
    }
    if (V == G.Zero)
      return ZeroKind::Any;
    auto *I = dyn_cast<Instruction>(V);
    if (!I || Depth > 16)
      return ZeroKind::None;
    ++Depth;

    if (auto *SI = dyn_cast<SelectInst>(I)) {
      if (G.Cond && SI->getCondition() == G.Cond)
        return get(G.SkipValue ? SI->getTrueValue() : SI->getFalseValue(),
                   Depth);
      return join(get(SI->getTrueValue(), Depth),
                  get(SI->getFalseValue(), Depth));
    }

    switch (I->getOpcode()) {
    case Instruction::FNeg:
      return negate(get(I->getOperand(0), Depth));
    case Instruction::FPExt:
    case Instruction::FPTrunc:
      return get(I->getOperand(0), Depth);
    case Instruction::FMul:
      if (!isFiniteMath(*I))
        return ZeroKind::None;
      if (get(I->getOperand(0), Depth) != ZeroKind::None ||
          get(I->getOperand(1), Depth) != ZeroKind::None)
        return ZeroKind::Any;
      return ZeroKind::None;
    case Instruction::FDiv:
      if (!isFiniteMath(*I))
        return ZeroKind::None;
      return get(I->getOperand(0), Depth) != ZeroKind::None ? ZeroKind::Any
                                                            : ZeroKind::None;
    case Instruction::FAdd:
      return add(get(I->getOperand(0), Depth), get(I->getOperand(1), Depth));
    case Instruction::FSub:
      return add(get(I->getOperand(0), Depth),
                 negate(get(I->getOperand(1), Depth)));
    default:
      break;
    }

    if (auto *II = dyn_cast<IntrinsicInst>(I)) {
      switch (II->getIntrinsicID()) {
      case Intrinsic::fmuladd:
      case Intrinsic::fma:
        if (!isFiniteMath(*II))
          return ZeroKind::None;
        if (get(II->getArgOperand(0), Depth) == ZeroKind::None &&
            get(II->getArgOperand(1), Depth) == ZeroKind::None)
          return ZeroKind::None;
        return add(ZeroKind::Any, get(II->getArgOperand(2), Depth));
      default:
        break;
      }
    }
    return ZeroKind::None;
  }
};

/// An accumulation `*Ptr = *Ptr + Term` (or `- Term`).
struct Accumulation {
  Value *Term;
  bool Subtract;
  /// Whether a zero of either sign leaves the accumulator unchanged.
  bool SignIrrelevant;
};

bool isLoadOf(Value *V, Value *Ptr, const Loop &L) {
  auto *LI = dyn_cast<LoadInst>(V);
  return LI && LI->isSimple() && LI->getPointerOperand() == Ptr &&
         L.contains(LI);
}

std::optional<Accumulation> getAccumulation(Instruction &I, const Loop &L) {
  if (auto *SI = dyn_cast<StoreInst>(&I)) {
    if (!SI->isSimple())
      return std::nullopt;
    auto *BO = dyn_cast<BinaryOperator>(SI->getValueOperand());
    if (!BO)
      return std::nullopt;
    Value *Ptr = SI->getPointerOperand();
    bool NSZ = BO->hasNoSignedZeros();
    if (BO->getOpcode() == Instruction::FAdd) {
      if (isLoadOf(BO->getOperand(0), Ptr, L))
        return Accumulation{BO->getOperand(1), false, NSZ};
      if (isLoadOf(BO->getOperand(1), Ptr, L))
        return Accumulation{BO->getOperand(0), false, NSZ};
    }
    if (BO->getOpcode() == Instruction::FSub &&
        isLoadOf(BO->getOperand(0), Ptr, L))
      return Accumulation{BO->getOperand(1), true, NSZ};
    return std::nullopt;
  }
  if (auto *RMW = dyn_cast<AtomicRMWInst>(&I)) {
    if (RMW->isVolatile())
      return std::nullopt;
    if (RMW->getOperation() == AtomicRMWInst::FAdd)
      return Accumulation{RMW->getValOperand(), false, false};
    if (RMW->getOperation() == AtomicRMWInst::FSub)
      return Accumulation{RMW->getValOperand(), true, false};
  }
  return std::nullopt;
}

bool leavesUnchanged(const Accumulation &A, ZeroKind K) {
  if (K == ZeroKind::None)
    return false;
  if (A.SignIrrelevant)
    return true;
  // x + -0 == x and x - +0 == x for every x, including -0.
  return K == (A.Subtract ? ZeroKind::Pos : ZeroKind::Neg);
}

bool isInvariant(Value *V, const Loop &L) {
  auto *I = dyn_cast<Instruction>(V);
  return !I || !L.contains(I);
}

/// Collect the guards that may make \p V zero: selects on a loop-invariant
/// condition with a zero operand, and loop-invariant factors of products.
void collectGuards(Value *V, const Loop &L, SetVector<Value *> &Visited,
                   SmallVectorImpl<Guard> &CondGuards,
                   SmallVectorImpl<Guard> &ZeroGuards, unsigned Depth = 0) {
  if (isa<Constant>(V) || Depth > 16 || !Visited.insert(V))
    return;
  if (isInvariant(V, L) && V->getType()->isFloatingPointTy())
    ZeroGuards.push_back(Guard{nullptr, false, V});
  auto *I = dyn_cast<Instruction>(V);
  if (!I)
    return;
  ++Depth;
  if (auto *SI = dyn_cast<SelectInst>(I)) {
    Value *C = SI->getCondition();
    if (C->getType()->isIntegerTy(1) && isInvariant(C, L)) {
      auto isZero = [](Value *V) {
        auto *C = dyn_cast<Constant>(V);
        return C && (C->isNullValue() || C->isNegativeZeroValue());
      };
      if (isZero(SI->getFalseValue()))
        CondGuards.push_back(Guard{C, false, nullptr});
      if (isZero(SI->getTrueValue()))
        CondGuards.push_back(Guard{C, true, nullptr});
    }
    collectGuards(SI->getTrueValue(), L, Visited, CondGuards, ZeroGuards,
                  Depth);
    collectGuards(SI->getFalseValue(), L, Visited, CondGuards, ZeroGuards,
                  Depth);
    return;
  }
  switch (I->getOpcode()) {
  case Instruction::FNeg:
  case Instruction::FPExt:
  case Instruction::FPTrunc:
  case Instruction::FMul:
  case Instruction::FDiv:
  case Instruction::FAdd:
  case Instruction::FSub:
    for (Value *Op : I->operands())
      collectGuards(Op, L, Visited, CondGuards, ZeroGuards, Depth);
    return;
  default:
    break;
  }
  if (auto *II = dyn_cast<IntrinsicInst>(I))
    if (II->getIntrinsicID() == Intrinsic::fmuladd ||
        II->getIntrinsicID() == Intrinsic::fma)
      for (unsigned Idx = 0; Idx < 3; ++Idx)
        collectGuards(II->getArgOperand(Idx), L, Visited, CondGuards,
                      ZeroGuards, Depth);
}

bool isHarmlessIntrinsic(Instruction &I) {
  auto *II = dyn_cast<IntrinsicInst>(&I);
  if (!II)
    return false;
  if (II->isAssumeLikeIntrinsic())
    return true;
  switch (II->getIntrinsicID()) {
  case Intrinsic::lifetime_start:
  case Intrinsic::lifetime_end:
    return true;
  default:
    return false;
  }
}

/// A loop that may be skipped and the guard under which to skip it.
struct Candidate {
  Loop *L;
  Guard G;
  /// The value each phi of the exit block takes when the loop is skipped.
  SmallVector<std::pair<PHINode *, Value *>, 2> ExitValues;
};

std::optional<Candidate> analyzeLoop(Loop &L, ScalarEvolution &SE) {
  BasicBlock *Preheader = L.getLoopPreheader();
  BasicBlock *Exit = L.getUniqueExitBlock();
  if (!Preheader || !Exit)
    return std::nullopt;
  Instruction *Term = Preheader->getTerminator();
  if (!isAnyBranch(Term) || Term->getNumSuccessors() != 1)
    return std::nullopt;

  Function &F = *Preheader->getParent();
  if (!F.mustProgress() && !isMustProgress(&L) &&
      isa<SCEVCouldNotCompute>(SE.getSymbolicMaxBackedgeTakenCount(&L)))
    return std::nullopt;

  SmallVector<Accumulation, 4> Accs;
  for (BasicBlock *BB : L.blocks()) {
    for (Instruction &I : *BB) {
      for (User *U : I.users())
        if (!L.contains(cast<Instruction>(U)))
          return std::nullopt;
      if (I.mayThrow() || !I.willReturn())
        return std::nullopt;
      if (isHarmlessIntrinsic(I))
        continue;
      if (auto A = getAccumulation(I, L)) {
        Accs.push_back(*A);
        continue;
      }
      if (I.mayWriteToMemory() || I.mayHaveSideEffects())
        return std::nullopt;
    }
  }
  if (Accs.empty())
    return std::nullopt;

  Candidate C{&L, Guard(), {}};
  for (PHINode &PN : Exit->phis()) {
    Value *Incoming = nullptr;
    for (unsigned Idx = 0; Idx < PN.getNumIncomingValues(); ++Idx) {
      if (!L.contains(PN.getIncomingBlock(Idx)))
        continue;
      Value *V = PN.getIncomingValue(Idx);
      if (!isInvariant(V, L) || (Incoming && Incoming != V))
        return std::nullopt;
      Incoming = V;
    }
    C.ExitValues.emplace_back(&PN, Incoming);
  }

  SetVector<Value *> Visited;
  SmallVector<Guard, 4> Guards, ZeroGuards;
  for (const Accumulation &A : Accs)
    collectGuards(A.Term, L, Visited, Guards, ZeroGuards);
  // Prefer a branch on an existing condition over a floating-point compare.
  Guards.append(ZeroGuards.begin(), ZeroGuards.end());

  for (const Guard &G : Guards) {
    ZeroUnderGuard Zero(G);
    if (llvm::all_of(Accs, [&](const Accumulation &A) {
          return leavesUnchanged(A, Zero.get(A.Term));
        })) {
      C.G = G;
      return C;
    }
  }
  return std::nullopt;
}

void guardLoop(const Candidate &C) {
  BasicBlock *Preheader = C.L->getLoopPreheader();
  BasicBlock *Header = C.L->getHeader();
  BasicBlock *Exit = C.L->getUniqueExitBlock();
  Instruction *Term = Preheader->getTerminator();

  IRBuilder<> B(Term);
  if (C.G.Cond) {
    if (C.G.SkipValue)
      B.CreateCondBr(C.G.Cond, Exit, Header);
    else
      B.CreateCondBr(C.G.Cond, Header, Exit);
  } else {
    Value *NonZero = B.CreateFCmpUNE(
        C.G.Zero, ConstantFP::getZero(C.G.Zero->getType()), "nonzero.adjoint");
    B.CreateCondBr(NonZero, Header, Exit);
  }
  Term->eraseFromParent();

  for (auto &[PN, V] : C.ExitValues)
    PN->addIncoming(V, Preheader);
}

} // namespace

bool skipZeroAdjointLoops(Function &F, LoopInfo &LI, ScalarEvolution &SE) {
  SmallVector<Candidate, 4> Candidates;
  SmallPtrSet<Loop *, 4> Guarded;
  for (Loop *L : LI.getLoopsInPreorder()) {
    // A loop inside a guarded loop is skipped with it.
    bool Inside = false;
    for (Loop *P = L->getParentLoop(); P && !Inside; P = P->getParentLoop())
      Inside = Guarded.count(P);
    if (Inside)
      continue;
    if (auto C = analyzeLoop(*L, SE)) {
      LLVM_DEBUG(dbgs() << "Skipping zero-adjoint loop " << L->getName()
                        << " in " << F.getName() << "\n");
      Guarded.insert(L);
      Candidates.push_back(std::move(*C));
    }
  }
  for (const Candidate &C : Candidates)
    guardLoop(C);
  return !Candidates.empty();
}

PreservedAnalyses SkipZeroAdjointLoopsNewPM::run(Function &F,
                                                 FunctionAnalysisManager &FAM) {
  auto &LI = FAM.getResult<LoopAnalysis>(F);
  auto &SE = FAM.getResult<ScalarEvolutionAnalysis>(F);
  if (!skipZeroAdjointLoops(F, LI, SE))
    return PreservedAnalyses::all();
  return PreservedAnalyses::none();
}

llvm::AnalysisKey SkipZeroAdjointLoopsNewPM::Key;
