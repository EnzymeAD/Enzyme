//===- Canonicalize.cpp - the canonical form of a site --------------------===//
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Canonicalize.h"

#include "Core/FPCore.h"
#include "Core/FPNode.h"
#include "Enzyme/FunctionUtils.h"
#include "Enzyme/Utils.h"
#include "SiteIdentity.h"
#include "Support/Utils.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Analysis/BasicAliasAnalysis.h"
#include "llvm/Analysis/CallGraph.h"
#include "llvm/Analysis/GlobalsModRef.h"
#include "llvm/Analysis/ScopedNoAliasAA.h"
#include "llvm/Analysis/TypeBasedAliasAnalysis.h"
#include "llvm/CodeGen/UnreachableBlockElim.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/PatternMatch.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Transforms/InstCombine/InstCombine.h"
#include "llvm/Transforms/Scalar/EarlyCSE.h"
#include "llvm/Transforms/Scalar/Float2Int.h"
#include "llvm/Transforms/Scalar/GVN.h"
#include "llvm/Transforms/Scalar/LoopDeletion.h"
#include "llvm/Transforms/Scalar/LoopPassManager.h"
#include "llvm/Transforms/Scalar/LoopRotation.h"
#include "llvm/Transforms/Scalar/LoopUnrollPass.h"
#include "llvm/Transforms/Scalar/LowerConstantIntrinsics.h"
#include "llvm/Transforms/Scalar/SROA.h"
#include "llvm/Transforms/Scalar/SimplifyCFG.h"
#include "llvm/Transforms/Utils/Cloning.h"
#include "llvm/Transforms/Utils/LoopSimplify.h"
#include "llvm/Transforms/Utils/LowerInvoke.h"
#include "llvm/Transforms/Utils/Mem2Reg.h"

using namespace llvm;

namespace poseidon {

std::optional<size_t> slotOf(const Instruction *I) {
  MDNode *md = I ? I->getMetadata(kSlotMD) : nullptr;
  if (!md)
    return std::nullopt;
  return mdconst::extract<ConstantInt>(md->getOperand(0))->getZExtValue();
}

size_t requireSlot(const Instruction *I) {
  std::optional<size_t> slot = slotOf(I);
  if (!slot)
    report_fatal_error("Poseidon: an instruction of a canonical clone has no "
                       "slot");
  return *slot;
}

/// Whether the derivative of `I` is zero wherever it is defined. Enzyme has no
/// rule for such a function: only its value may be marked active.
static bool roundsToInteger(const Instruction &I) {
  return is_contained({"ceil", "floor", "rint", "round", "trunc"},
                      fpcoreName(I));
}

void setSlotMetadata(Function &F) {
  // A slot is the rank among optimizable instructions, which the
  // profile-generate and profile-use compiles share; the instrumentation shifts
  // absolute positions.
  size_t slotIdx = 0;
  for (Instruction &I : instructions(F)) {
    if (isOptimizable(I)) {
      I.setMetadata(roundsToInteger(I) ? "enzyme_active_val" : "enzyme_active",
                    MDNode::get(I.getContext(), {}));
      I.setMetadata(
          kSlotMD,
          MDNode::get(I.getContext(),
                      {ConstantAsMetadata::get(ConstantInt::get(
                          Type::getInt64Ty(I.getContext()), slotIdx))}));
      ++slotIdx;
    }
  }
}

void addCanonicalPreInline(FunctionPassManager &FPM, OptimizationLevel Level) {
  if (Level == OptimizationLevel::O0)
    return;
  FPM.addPass(Float2IntPass());
  FPM.addPass(LowerConstantIntrinsicsPass());
  LoopPassManager LPM;
  LPM.addPass(LoopRotatePass(/*EnableHeaderDuplication=*/true, false));
  LPM.addPass(LoopDeletionPass());
  LPM.addPass(LoopFullUnrollPass());
  FPM.addPass(createFunctionToLoopPassAdaptor(std::move(LPM)));
}

void addCanonicalPostInline(FunctionPassManager &FPM) {
  FPM.addPass(GVNPass());
  FPM.addPass(SROAPass(SROAOptions::PreserveCFG));
}

std::string canonicalFormHash(const Function &F) {
  std::string form;
  raw_string_ostream os(form);
  size_t slot = 0;
  for (const Instruction &I : instructions(F)) {
    if (!isOptimizable(I))
      continue;
    os << slot++ << '|' << I.getOpcodeName() << '|';
    I.getType()->print(os);
    for (const Use &op : fpOperands(I)) {
      os << '|';
      op->getType()->print(os);
    }
    if (const auto *CI = dyn_cast<CallInst>(&I)) {
      const Function *callee = CI->getCalledFunction();
      os << '|' << (callee ? callee->getName() : StringRef("<indirect>"));
    }
    os << '\n';
  }
  // FNV-1a, 64 bits.
  uint64_t h = 14695981039346656037ULL;
  for (unsigned char c : form) {
    h ^= c;
    h *= 1099511628211ULL;
  }
  return utohexstr(h, /*LowerCase=*/true, /*Width=*/16);
}

/// A noreturn call marked willreturn is UB, which turns the guard in front of
/// an exit() into an assume in the clone that ships.
static void setFullWillReturn(Function *NewF) {
  for (auto &BB : *NewF) {
    for (auto &I : BB) {
      auto *CB = dyn_cast<CallBase>(&I);
      if (!CB || !isa<CallInst, InvokeInst>(CB) || CB->doesNotReturn())
        continue;
      CB->addFnAttr(Attribute::WillReturn);
      CB->addFnAttr(Attribute::MustProgress);
    }
  }
}

namespace {

/// The operand of a fused multiply-add that is negated before the fusion.
enum class Negate { None, X, Z };

} // namespace

/// Replaces `I` by fmuladd(X, Y, Z), with the operand `N` names negated first;
/// the negation and the fmuladd carry the fast-math flags of `I`.
static void fuseMulAdd(BinaryOperator *I, Value *X, Value *Y, Value *Z,
                       Negate N) {
  IRBuilder<> B(I);
  B.setFastMathFlags(I->getFastMathFlags());
  if (N == Negate::X)
    X = B.CreateFNeg(X);
  if (N == Negate::Z)
    Z = B.CreateFNeg(Z);
  Value *FMulAdd =
      B.CreateIntrinsic(Intrinsic::fmuladd, I->getType(), {X, Y, Z});
  I->replaceAllUsesWith(FMulAdd);
  I->eraseFromParent();
}

/// Whether maxnum or minnum may replace `Select`, which picks the larger or the
/// smaller operand of `Cmp`. The intrinsic drops a NaN operand and may return
/// either of two zeros; the select returns its false value for both, which is
/// the same only for a bound that is neither or under the fast-math flags.
static bool isMinMaxNum(const SelectInst &Select, const FCmpInst &Cmp) {
  const auto *Bound = dyn_cast<ConstantFP>(Select.getFalseValue());
  return (Cmp.hasNoNaNs() || Select.hasNoNaNs() ||
          (Bound && !Bound->isNaN())) &&
         (Select.hasNoSignedZeros() || (Bound && !Bound->isZero()));
}

/// fmul+fadd and fmul+fsub where contraction is allowed become fmuladd, and an
/// fcmp+select that picks the larger or the smaller operand becomes
/// maxnum/minnum.
static void preprocess(Function *F) {
  using namespace llvm::PatternMatch;

  for (auto &BB : *F) {
    for (auto &I : make_early_inc_range(BB)) {
      Value *X, *Y, *Z;
      if (auto *BO = dyn_cast<BinaryOperator>(&I)) {
        // `contract` alone licenses fusing a*b+c into one rounded fmuladd;
        // `reassoc` is about regrouping across additions and is not needed.
        // CUDA-default -ffp-contract=fast sets contract but not reassoc.
        if (!isa<FPMathOperator>(BO) || !BO->hasAllowContract())
          continue;
        if (match(BO, m_FAdd(m_OneUse(m_FMul(m_Value(X), m_Value(Y))),
                             m_Value(Z))) ||
            match(BO,
                  m_FAdd(m_Value(Z), m_OneUse(m_FMul(m_Value(X), m_Value(Y))))))
          fuseMulAdd(BO, X, Y, Z, Negate::None);
        else if (match(BO, m_FSub(m_OneUse(m_FMul(m_Value(X), m_Value(Y))),
                                  m_Value(Z))))
          fuseMulAdd(BO, X, Y, Z, Negate::Z);
        else if (match(BO, m_FSub(m_Value(Z),
                                  m_OneUse(m_FMul(m_Value(X), m_Value(Y))))))
          fuseMulAdd(BO, X, Y, Z, Negate::X);
        continue;
      }

      auto *Select = dyn_cast<SelectInst>(&I);
      if (!Select || !Select->getType()->isFloatingPointTy())
        continue;
      Value *Cond = Select->getCondition();
      Value *TrueVal = Select->getTrueValue();
      Value *FalseVal = Select->getFalseValue();
      CmpPredicate Pred;
      Value *CmpLHS, *CmpRHS;
      if (!match(Cond, m_FCmp(Pred, m_Value(CmpLHS), m_Value(CmpRHS))) ||
          !isMinMaxNum(*Select, *cast<FCmpInst>(Cond)))
        continue;
      IRBuilder<> B(Select);
      Value *Result = nullptr;
      if ((Pred == FCmpInst::FCMP_OGT && match(CmpRHS, m_AnyZeroFP()) &&
           CmpLHS == TrueVal && match(FalseVal, m_AnyZeroFP())) ||
          (Pred == FCmpInst::FCMP_OLT && match(CmpRHS, m_AnyZeroFP()) &&
           CmpLHS == FalseVal && match(TrueVal, m_AnyZeroFP()))) {
        Result = B.CreateIntrinsic(
            Intrinsic::maxnum, CmpLHS->getType(),
            {CmpLHS, ConstantFP::get(CmpLHS->getType(), 0.0)});
      } else if (Pred == FCmpInst::FCMP_OGT && CmpLHS == TrueVal &&
                 CmpRHS == FalseVal) {
        Result = B.CreateIntrinsic(Intrinsic::maxnum, CmpLHS->getType(),
                                   {CmpLHS, CmpRHS});
      } else if (Pred == FCmpInst::FCMP_OLT && CmpLHS == TrueVal &&
                 CmpRHS == FalseVal) {
        Result = B.CreateIntrinsic(Intrinsic::minnum, CmpLHS->getType(),
                                   {CmpLHS, CmpRHS});
      }
      if (!Result)
        continue;
      Select->replaceAllUsesWith(Result);
      Select->eraseFromParent();
      if (auto *FCmp = dyn_cast<FCmpInst>(Cond); FCmp && FCmp->use_empty())
        FCmp->eraseFromParent();
    }
  }
}

Function *canonicalize(Function &F) {
  Function *NewF =
      Function::Create(F.getFunctionType(), F.getLinkage(),
                       kCanonicalPrefix + F.getName(), F.getParent());

  ValueToValueMapTy VMap;
  for (auto i = F.arg_begin(), j = NewF->arg_begin(); i != F.arg_end();) {
    VMap[i] = j;
    j->setName(i->getName());
    ++i;
    ++j;
  }

  SmallVector<ReturnInst *, 4> Returns;
  if (!F.empty())
    CloneFunctionInto(NewF, &F, VMap, CloneFunctionChangeType::LocalChangesOnly,
                      Returns, "", nullptr);

  // The clone ships, so it may promise no more than the original: a body that
  // can call exit() or spin forever is neither willreturn nor mustprogress.
  NewF->setAttributes(F.getAttributes());
  setFullWillReturn(NewF);
  resetClonedGUID(NewF);

  // The analyses Enzyme canonicalizes a function under.
  PreProcessCache Analyses;
  FunctionAnalysisManager &FAM = Analyses.FAM;

  // Enzyme's simplifications of a function ahead of differentiation, in the
  // order of PreProcessCache::preprocessForClone.
  auto run = [&](auto &&Pass) { FAM.invalidate(*NewF, Pass.run(*NewF, FAM)); };
  SimplifyMPIQueries(*NewF, FAM);
  LowerDesulAtomicFetchOper(*NewF);
  run(PromotePass());
  run(LowerInvokePass());
  run(UnreachableBlockElimPass());
  run(PromotePass());
  run(SROAPass(SROAOptions::ModifyCFG));
  run(SROAPass(SROAOptions::PreserveCFG));
  run(SimplifyCFGPass(SimplifyCFGOptions()));
  SplitPHIs(*NewF);
  FAM.invalidate(*NewF, PreservedAnalyses::none());

  preprocess(NewF);
  run(InstCombinePass());
  run(EarlyCSEPass());
  run(GVNPass());

  CanonicalizeLoops(NewF, FAM);
  RemoveRedundantPHI(NewF, FAM);
  run(LoopSimplifyPass());

  for (auto &BB : *NewF) {
    for (auto &I : make_early_inc_range(BB)) {
      auto *MTI = dyn_cast<MemTransferInst>(&I);
      if (!MTI)
        continue;
      if (auto *CI = dyn_cast<ConstantInt>(MTI->getOperand(2)))
        if (CI->getValue() == 0)
          MTI->eraseFromParent();
    }
  }

  if (verifyFunction(*NewF, &llvm::errs())) {
    llvm::errs() << *NewF << '\n';
    reportFatalInternalError("Poseidon: a canonical clone does not verify");
  }
  return NewF;
}

} // namespace poseidon
