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
#include "FunctionUtils.h"
#include "SiteIdentity.h"
#include "Support/Utils.h"
#include "Utils.h"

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

static bool isRounding(const Instruction &I) {
  return isa<CallInst>(I) && is_contained({"ceil", "floor", "nearbyint", "rint",
                                           "round", "roundeven", "trunc"},
                                          fpcoreName(I));
}

void setSlotMetadata(Function &F) {
  // A slot is the rank among optimizable instructions, which the
  // profile-generate and profile-use compiles share; the instrumentation shifts
  // absolute positions.
  size_t slotIdx = 0;
  for (Instruction &I : instructions(F)) {
    if (isOptimizable(I)) {
      // A rounding passes no gradient to its operand, and Enzyme has no rule
      // for it, but its value takes the gradient the profile records.
      I.setMetadata(isRounding(I) ? "enzyme_active_val" : "enzyme_active",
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

/// fmul+fadd and fmul+fsub where contraction is allowed become fmuladd.
static void fuseMulAdds(Function &F) {
  using namespace llvm::PatternMatch;

  for (Instruction &I : make_early_inc_range(instructions(F))) {
    // `contract` alone licenses fusing a*b+c into one rounded fmuladd.
    auto *BO = dyn_cast<BinaryOperator>(&I);
    if (!BO || !isa<FPMathOperator>(BO) || !BO->hasAllowContract())
      continue;
    Value *X, *Y, *Z;
    auto product = m_OneUse(m_FMul(m_Value(X), m_Value(Y)));
    if (match(BO, m_FAdd(product, m_Value(Z))) ||
        match(BO, m_FAdd(m_Value(Z), product)))
      fuseMulAdd(BO, X, Y, Z, Negate::None);
    else if (match(BO, m_FSub(product, m_Value(Z))))
      fuseMulAdd(BO, X, Y, Z, Negate::Z);
    else if (match(BO, m_FSub(m_Value(Z), product)))
      fuseMulAdd(BO, X, Y, Z, Negate::X);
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
  run(UnreachableBlockElimPass());
  run(PromotePass());
  run(SROAPass(SROAOptions::ModifyCFG));
  run(SROAPass(SROAOptions::PreserveCFG));
  run(SimplifyCFGPass(SimplifyCFGOptions()));
  SplitPHIs(*NewF);
  FAM.invalidate(*NewF, PreservedAnalyses::none());

  fuseMulAdds(*NewF);
  run(InstCombinePass());
  run(EarlyCSEPass());
  run(GVNPass());

  CanonicalizeLoops(NewF, FAM);
  RemoveRedundantPHI(NewF, FAM);
  run(LoopSimplifyPass());

  if (verifyFunction(*NewF, &llvm::errs())) {
    llvm::errs() << *NewF << '\n';
    reportFatalInternalError("Poseidon: a canonical clone does not verify");
  }
  return NewF;
}

} // namespace poseidon
