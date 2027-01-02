//===- DeferVectorization.cpp - Keep full LTO pre-link loops scalar -------===//
//
//                             Enzyme Project
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// See DeferVectorization.h.
//
//===----------------------------------------------------------------------===//

#include "DeferVectorization.h"

#if LLVM_VERSION_MAJOR >= 20

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Module.h"
#include "llvm/Transforms/Utils/LoopUtils.h"

using namespace llvm;

// Marks a function whose noimplicitfloat attribute Hold added.
static constexpr StringLiteral FunctionMarker = "enzyme-deferred-vectorization";
// Marks a loop whose llvm.loop.unroll.disable Hold added.
static constexpr StringLiteral LoopMarker = "enzyme.deferred.unroll";
static constexpr StringLiteral UnrollDisable = "llvm.loop.unroll.disable";

static bool isMarkedLoopID(const MDNode *LoopID) {
  for (const MDOperand &Op : drop_begin(LoopID->operands())) {
    auto *Option = dyn_cast<MDNode>(Op);
    if (!Option || Option->getNumOperands() == 0)
      continue;
    if (auto *Name = dyn_cast<MDString>(Option->getOperand(0)))
      if (Name->getString() == LoopMarker)
        return true;
  }
  return false;
}

static bool hold(Module &M, ModuleAnalysisManager &MAM) {
  LLVMContext &Context = M.getContext();
  MDNode *UnrollDisableAttr =
      MDNode::get(Context, MDString::get(Context, UnrollDisable));
  MDNode *LoopMarkerAttr =
      MDNode::get(Context, MDString::get(Context, LoopMarker));
  FunctionAnalysisManager &FAM =
      MAM.getResult<FunctionAnalysisManagerModuleProxy>(M).getManager();

  bool Changed = false;
  for (Function &F : M) {
    if (F.isDeclaration())
      continue;
    if (!F.hasFnAttribute(Attribute::NoImplicitFloat)) {
      F.addFnAttr(Attribute::NoImplicitFloat);
      F.addFnAttr(FunctionMarker);
      Changed = true;
    }
    LoopInfo &LI = FAM.getResult<LoopAnalysis>(F);
    for (Loop *L : LI.getLoopsInPreorder()) {
      // A loop the user asked to unroll, or not to, keeps that request.
      if (hasUnrollTransformation(L) != TM_Unspecified)
        continue;
      L->setLoopID(makePostTransformationMetadata(
          Context, L->getLoopID(), {}, {UnrollDisableAttr, LoopMarkerAttr}));
      Changed = true;
    }
  }
  return Changed;
}

static bool release(Module &M) {
  LLVMContext &Context = M.getContext();
  // Loops share a loop ID after a transformation copied them.
  DenseMap<MDNode *, MDNode *> Released;
  bool Changed = false;
  for (Function &F : M) {
    if (F.hasFnAttribute(FunctionMarker)) {
      F.removeFnAttr(FunctionMarker);
      F.removeFnAttr(Attribute::NoImplicitFloat);
      Changed = true;
    }
    for (Instruction &I : instructions(F)) {
      MDNode *LoopID = I.getMetadata(LLVMContext::MD_loop);
      if (!LoopID)
        continue;
      auto [It, Inserted] = Released.try_emplace(LoopID, LoopID);
      if (Inserted && isMarkedLoopID(LoopID)) {
        MDNode *NewLoopID = makePostTransformationMetadata(
            Context, LoopID, {UnrollDisable, LoopMarker}, {});
        // Only the self reference is left.
        It->second = NewLoopID->getNumOperands() == 1 ? nullptr : NewLoopID;
      }
      if (It->second == LoopID)
        continue;
      I.setMetadata(LLVMContext::MD_loop, It->second);
      Changed = true;
    }
  }
  return Changed;
}

llvm::AnalysisKey EnzymeDeferVectorizationPass::Key;

PreservedAnalyses
EnzymeDeferVectorizationPass::run(Module &M, ModuleAnalysisManager &MAM) {
  bool Changed = S == Step::Hold ? hold(M, MAM) : release(M);
  return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
}

#endif // LLVM_VERSION_MAJOR >= 20
