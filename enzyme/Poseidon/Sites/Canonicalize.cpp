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

#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Analysis/BasicAliasAnalysis.h"
#include "llvm/Analysis/CallGraph.h"
#include "llvm/Analysis/GlobalsModRef.h"
#include "llvm/Analysis/ScopedNoAliasAA.h"
#include "llvm/Analysis/TypeBasedAliasAnalysis.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/CodeGen/UnreachableBlockElim.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Operator.h"
#include "llvm/IR/PatternMatch.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/MD5.h"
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

/// Prints where the operand `V` comes from: a slot or an argument by number, a
/// numeric constant by value, a load by the object and constant offset it
/// reads, a cast by its operand, and any other instruction by its opcode.
static void printOperand(raw_ostream &os, const Value *V,
                         const DataLayout &DL) {
  int64_t offset = 0;
  while (const auto *O = dyn_cast<Operator>(V)) {
    if (const auto *GEP = dyn_cast<GEPOperator>(O)) {
      const unsigned bits = DL.getIndexTypeSizeInBits(GEP->getType());
      SmallMapVector<Value *, APInt, 4> variable;
      APInt constant(bits, 0);
      if (GEP->collectOffset(DL, bits, variable, constant))
        offset += constant.getSExtValue();
    } else if (!Instruction::isCast(O->getOpcode())) {
      break;
    } else if (!O->getType()->isPointerTy() &&
               !O->getOperand(0)->getType()->isPointerTy()) {
      os << Instruction::getOpcodeName(O->getOpcode()) << ' ';
    }
    V = O->getOperand(0);
  }

  if (std::optional<size_t> slot = slotOf(dyn_cast<Instruction>(V))) {
    os << '%' << *slot;
  } else if (const auto *A = dyn_cast<Argument>(V)) {
    os << "arg" << A->getArgNo();
  } else if (const auto *C = dyn_cast<ConstantFP>(V)) {
    os << C->getValueAPF().bitcastToAPInt();
  } else if (const auto *C = dyn_cast<ConstantInt>(V)) {
    os << C->getValue();
  } else if (const auto *LI = dyn_cast<LoadInst>(V)) {
    os << "load ";
    printOperand(os, LI->getPointerOperand(), DL);
  } else if (const auto *I = dyn_cast<Instruction>(V)) {
    os << I->getOpcodeName();
  } else {
    os << "constant";
  }
  if (offset)
    os << '+' << offset;
}

/// The type and source (printOperand) of each operand of `I`.
static SmallVector<std::string, 3> describeOperands(const Instruction &I) {
  const DataLayout &DL = I.getModule()->getDataLayout();
  SmallVector<std::string, 3> operands;
  for (const Use &op : fpOperands(I)) {
    raw_string_ostream os(operands.emplace_back());
    op->getType()->print(os);
    os << ' ';
    printOperand(os, op, DL);
  }
  return operands;
}

bool profileSwapsOperands(const Instruction &I) {
  if (!I.isCommutative())
    return false;
  SmallVector<std::string, 3> operands = describeOperands(I);
  return operands[1] < operands[0];
}

std::string canonicalFormHash(const Function &F) {
  std::string form;
  raw_string_ostream os(form);
  for (const Instruction &I : instructions(F)) {
    if (!isOptimizable(I))
      continue;
    os << requireSlot(&I) << '|' << I.getOpcodeName() << '|';
    I.getType()->print(os);
    SmallVector<std::string, 3> operands = describeOperands(I);
    if (profileSwapsOperands(I))
      std::swap(operands[0], operands[1]);
    for (const std::string &operand : operands)
      os << '|' << operand;
    if (const auto *CI = dyn_cast<CallInst>(&I)) {
      const Function *callee = CI->getCalledFunction();
      os << '|' << (callee ? callee->getName() : StringRef("<indirect>"));
    }
    os << '\n';
  }
  return utohexstr(MD5Hash(form), /*LowerCase=*/true, /*Width=*/16);
}

/// Whether `V` is a product that may be fused into its one user.
static bool isFusableProduct(const Value *V) {
  auto *Mul = dyn_cast<BinaryOperator>(V);
  return Mul && Mul->getOpcode() == Instruction::FMul && Mul->hasOneUse() &&
         Mul->hasAllowContract();
}

/// fmul+fadd and fmul+fsub where both allow contraction become fmuladd, which
/// takes the fast-math flags of the sum.
static void fuseMulAdds(Function &F) {
  for (Instruction &I : make_early_inc_range(instructions(F))) {
    const bool sub = I.getOpcode() == Instruction::FSub;
    if ((!sub && I.getOpcode() != Instruction::FAdd) || !I.hasAllowContract())
      continue;
    const bool first = isFusableProduct(I.getOperand(0));
    if (!first && !isFusableProduct(I.getOperand(1)))
      continue;
    auto *Mul = cast<BinaryOperator>(I.getOperand(first ? 0 : 1));
    Value *X = Mul->getOperand(0), *Y = Mul->getOperand(1);
    Value *Z = I.getOperand(first ? 1 : 0);
    IRBuilder<> B(&I);
    B.setFastMathFlags(I.getFastMathFlags());
    if (sub) {
      Value *&subtracted = first ? Z : X;
      subtracted = B.CreateFNeg(subtracted);
    }
    I.replaceAllUsesWith(
        B.CreateIntrinsic(Intrinsic::fmuladd, I.getType(), {X, Y, Z}));
    I.eraseFromParent();
  }
}

/// An fcmp and select of the larger or the smaller operand becomes maxnum or
/// minnum where the two agree on a NaN and on zeros. InstCombine asks for
/// fast-math flags, which a constant bound does not need.
static void formMinMax(Function &F) {
  using namespace PatternMatch;
  for (Instruction &I : make_early_inc_range(instructions(F))) {
    if (!isa<SelectInst>(I) || !I.getType()->isFloatingPointTy())
      continue;
    Value *X, *Y;
    SelectPatternResult Pattern = matchSelectPattern(&I, X, Y);
    if ((Pattern.Flavor != SPF_FMAXNUM && Pattern.Flavor != SPF_FMINNUM) ||
        Pattern.NaNBehavior == SPNB_RETURNS_NAN)
      continue;
    // Up to LLVM 22 the match overlooks two zeros under a strict comparison.
    if (!I.hasNoSignedZeros() && !match(X, m_NonZeroFP()) &&
        !match(Y, m_NonZeroFP()))
      continue;
    IRBuilder<> B(&I);
    B.setFastMathFlags(I.getFastMathFlags());
    I.replaceAllUsesWith(B.CreateBinaryIntrinsic(
        Pattern.Flavor == SPF_FMAXNUM ? Intrinsic::maxnum : Intrinsic::minnum,
        X, Y));
    I.eraseFromParent();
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
  formMinMax(*NewF);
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
