//===- CallSites.cpp - Calls marked for Poseidon --------------------------===//
//
//                             Enzyme Project
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Sites/CallSites.h"
#include "Utils.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/IR/DerivedTypes.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/InstrTypes.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Module.h"

using namespace llvm;

/// Converts an argument that C promoted, because it is passed to `...`, back to
/// the type `Ty` of its parameter.
static Value *demoteArgument(IRBuilder<> &Builder, Value *Arg, Type *Ty) {
  if (Arg->getType()->isDoubleTy() && Ty->isFloatTy())
    return Builder.CreateFPTrunc(Arg, Ty);
  if (Arg->getType()->isIntegerTy(32) && Ty->isIntegerTy() &&
      Ty->getIntegerBitWidth() < 32)
    return Builder.CreateTrunc(Arg, Ty);
  return Arg;
}

/// Replaces the marked call `CB` by a call of the function it names. Returns
/// null after an error.
static CallBase *lowerMarkedCall(CallBase *CB) {
  // The memory for a returned struct comes before the function.
  unsigned FnIdx = CB->hasStructRetAttr() ? 1 : 0;
  Function *F = nullptr;
  if (FnIdx < CB->arg_size())
    F = GetFunctionFromValue(CB->getArgOperand(FnIdx));
  if (!F) {
    EmitFailure("NoFunctionToOptimize", CB->getDebugLoc(), CB,
                "failed to find fn to optimize in ", *CB);
    return nullptr;
  }

  FunctionType *FT = F->getFunctionType();
  IRBuilder<> Builder(CB);
  SmallVector<Value *> Args;
  SmallVector<Type *> ArgTypes;
  for (unsigned I = 0; I < CB->arg_size(); ++I) {
    if (I == FnIdx)
      continue;
    Value *Arg = CB->getArgOperand(I);
    if (I >= CB->getFunctionType()->getNumParams() &&
        Args.size() < FT->getNumParams())
      Arg = demoteArgument(Builder, Arg, FT->getParamType(Args.size()));
    Args.push_back(Arg);
    ArgTypes.push_back(Arg->getType());
  }
  if (FT->params() != ArrayRef<Type *>(ArgTypes)) {
    EmitFailure("IllegalArgs", CB->getDebugLoc(), CB,
                "arguments do not match the parameters of the function to "
                "optimize, of type ",
                *FT, ", in ", *CB);
    return nullptr;
  }
  if (!CB->use_empty() && CB->getType() != FT->getReturnType()) {
    EmitFailure("IllegalReturn", CB->getDebugLoc(), CB,
                "return type does not match the function to optimize, of type ",
                *FT, ", in ", *CB);
    return nullptr;
  }

  CallBase *Call;
  if (auto *II = dyn_cast<InvokeInst>(CB))
    Call =
        Builder.CreateInvoke(F, II->getNormalDest(), II->getUnwindDest(), Args);
  else
    Call = Builder.CreateCall(F, Args);
  // Attributes such as byval have to agree between a call and its function.
  Call->setCallingConv(F->getCallingConv());
  Call->setAttributes(F->getAttributes().removeFnAttributes(F->getContext()));
  if (!CB->use_empty())
    CB->replaceAllUsesWith(Call);
  CB->eraseFromParent();
  return Call;
}

SmallVector<CallBase *> poseidon::lowerMarkedCalls(Module &M) {
  SmallVector<CallBase *> Marked;
  for (Function &F : M) {
    for (Instruction &I : instructions(F)) {
      auto *CB = dyn_cast<CallBase>(&I);
      if (!CB)
        continue;
      // C++ mangles the name.
      Function *Callee = getFunctionFromCall(CB);
      if (Callee && Callee->getName().contains("__poseidon_optimize"))
        Marked.push_back(CB);
    }
  }

  SmallVector<CallBase *> Calls;
  for (CallBase *CB : Marked)
    if (CallBase *Call = lowerMarkedCall(CB))
      Calls.push_back(Call);
  return Calls;
}
