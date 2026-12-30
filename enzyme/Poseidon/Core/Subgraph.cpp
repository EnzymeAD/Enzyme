//===- Subgraph.cpp - Connected floating-point operations -----------------===//
//
//                             Enzyme Project
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Core/Subgraph.h"
#include "TypeAnalysis/TypeAnalysis.h"
#include "Utils.h"

#include "llvm/ADT/EquivalenceClasses.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/IR/Constant.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/InstrTypes.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Intrinsics.h"
#include "llvm/Support/raw_ostream.h"

#include <utility>

using namespace llvm;

/// Returns whether `CI` calls a math function, by its name in the math library
/// or as an intrinsic.
static bool isMathCall(const CallInst &CI) {
  Intrinsic::ID ID = CI.getIntrinsicID();
  if (ID == Intrinsic::not_intrinsic)
    return isMemFreeLibMFunction(getFuncNameFromCall(&CI));
  if (ID == Intrinsic::fmuladd || ID == Intrinsic::maxnum ||
      ID == Intrinsic::minnum)
    return true;
  // The other intrinsics are named like the functions of the math library.
  StringRef Name = Intrinsic::getBaseName(ID);
  Name.consume_front("llvm.");
  return isMemFreeLibMFunction(Name);
}

/// Returns whether `V` is an operation that belongs to a subgraph.
static bool isOperation(const Value *V) {
  if (!V->getType()->isFloatTy() && !V->getType()->isDoubleTy())
    return false;
  if (auto *CI = dyn_cast<CallInst>(V))
    return isMathCall(*CI);
  return isa<UnaryOperator, BinaryOperator>(V);
}

SmallVector<poseidon::Subgraph> poseidon::findSubgraphs(Function &F) {
  EquivalenceClasses<Instruction *> Connected;
  for (Instruction &I : instructions(F)) {
    if (!isOperation(&I))
      continue;
    Connected.insert(&I);
    for (Value *Op : I.operands())
      if (isOperation(Op))
        Connected.unionSets(&I, cast<Instruction>(Op));
  }

  MapVector<Instruction *, Subgraph> Subgraphs;
  for (Instruction &I : instructions(F)) {
    if (!isOperation(&I))
      continue;
    Subgraph &S = Subgraphs[Connected.getLeaderValue(&I)];
    S.Operations.push_back(&I);
    for (Value *Op : I.operands())
      if (!isa<Constant>(Op) && !isOperation(Op))
        S.Inputs.insert(Op);
    if (!all_of(I.users(), isOperation))
      S.Outputs.push_back(&I);
  }

  SmallVector<Subgraph> Result;
  for (auto &[Leader, S] : Subgraphs)
    Result.push_back(std::move(S));
  return Result;
}

void poseidon::Subgraph::print(raw_ostream &OS) const {
  auto PrintOperand = [&](const Value *V) { V->printAsOperand(OS); };
  OS << "subgraph\n  inputs: ";
  interleaveComma(Inputs, OS, PrintOperand);
  OS << "\n  operations:\n";
  for (const Instruction *I : Operations)
    OS << "  " << *I << '\n';
  OS << "  outputs: ";
  interleaveComma(Outputs, OS, PrintOperand);
  OS << '\n';
}
