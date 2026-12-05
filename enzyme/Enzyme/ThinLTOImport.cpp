//===- ThinLTOImport.cpp - Bring functions to differentiate into ThinLTO --===//
//
//                             Enzyme Project
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// See ThinLTOImport.h.
//
//===----------------------------------------------------------------------===//

#include "ThinLTOImport.h"
#include "Utils.h"

#if LLVM_VERSION_MAJOR >= 20

#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/MDBuilder.h"
#include "llvm/IR/Module.h"
#include "llvm/Transforms/Utils/ModuleUtils.h"

using namespace llvm;

// Internal, kept alive by llvm.compiler.used, and never called: it exists only
// for the import GUIDs on its !prof.
static constexpr const char *AnchorName = "enzyme.thinlto.imports";
static constexpr const char *LocalSuffix = ".enzyme.thinlto";

/// Whether \p F is one of the __enzyme_* markers that Enzyme lowers calls to.
static bool isEnzymeMarker(const Function &F) {
  return F.isDeclaration() && F.getName().contains("__enzyme_");
}

static bool isEnzymeCall(const CallBase &CB) {
  Function *F = getFunctionFromCall(&CB);
  return F && isEnzymeMarker(*F);
}

/// The functions that the __enzyme_* calls of \p M take, whether to
/// differentiate or as a function pointer argument, which needs a shadow, and
/// the functions those call, through the bodies \p M has.
static SmallSetVector<Function *, 8> functionsToDifferentiate(Module &M) {
  SmallSetVector<Function *, 8> Fns;
  for (Function &Marker : M) {
    if (!isEnzymeMarker(Marker))
      continue;
    for (User *U : Marker.users())
      if (auto *CB = dyn_cast<CallBase>(U); CB && isEnzymeCall(*CB))
        for (Value *A : CB->args())
          if (auto *F = dyn_cast<Function>(A->stripPointerCasts()))
            Fns.insert(F);
  }
  // Fns grows while it is walked.
  for (size_t I = 0; I < Fns.size(); ++I)
    for (Instruction &Inst : instructions(*Fns[I]))
      if (auto *CB = dyn_cast<CallBase>(&Inst))
        if (Function *Callee = getFunctionFromCall(CB))
          Fns.insert(Callee);
  return Fns;
}

static GlobalValue::GUID guidOf(const Function &F) {
#if LLVM_VERSION_MAJOR >= 24
  if (auto G = F.getGUIDIfAssigned())
    return *G;
  return GlobalValue::getGUIDAssumingExternalLinkage(
      GlobalValue::getGlobalIdentifier(F.getName(), F.getLinkage(),
                                       F.getParent()->getSourceFileName()));
#else
  return F.getGUID();
#endif
}

/// Requests the import of the functions to differentiate that \p M only
/// declares. The importer follows the call edges of an imported function on
/// its own, with a size threshold that decays per level.
static bool requestImports(Module &M) {
  DenseSet<GlobalValue::GUID> GUIDs;
  for (Function *F : functionsToDifferentiate(M))
    if (F->isDeclaration() && !F->isIntrinsic() && !isEnzymeMarker(*F))
      GUIDs.insert(guidOf(*F));
  if (GUIDs.empty())
    return false;

  LLVMContext &Ctx = M.getContext();
  Function *Anchor = M.getFunction(AnchorName);
  if (Anchor) {
    for (GlobalValue::GUID G : Anchor->getImportGUIDs())
      GUIDs.insert(G);
  } else {
    Anchor = Function::Create(FunctionType::get(Type::getVoidTy(Ctx), false),
                              GlobalValue::InternalLinkage, AnchorName, M);
    Anchor->addFnAttr(Attribute::NoInline);
    Anchor->addFnAttr(Attribute::OptimizeNone);
    ReturnInst::Create(Ctx, BasicBlock::Create(Ctx, "", Anchor));
    appendToCompilerUsed(M, {Anchor});
  }
  // The module summary gives these GUIDs call edges of hotness Critical, which
  // raises the size threshold for importing them.
#if LLVM_VERSION_MAJOR >= 24
  Anchor->setMetadata(LLVMContext::MD_prof,
                      MDBuilder(Ctx).createFunctionEntryCount(1, &GUIDs));
#else
  Anchor->setMetadata(
      LLVMContext::MD_prof,
      MDBuilder(Ctx).createFunctionEntryCount(1, /*Synthetic=*/false, &GUIDs));
#endif
  return true;
}

/// Makes the imported function \p F internal, so that its body is not dropped
/// before Enzyme runs.
static void makeLocal(Function &F) {
  std::string Name = F.getName().str();
  F.setName(Name + LocalSuffix);
  F.setLinkage(GlobalValue::InternalLinkage);
  // A use that is neither a call nor the operand of an __enzyme_* call, such
  // as the address being stored or compared, still has to mean the function
  // that the rest of the program sees.
  Function *Decl =
      Function::Create(F.getFunctionType(), GlobalValue::ExternalLinkage,
                       F.getAddressSpace(), Name, F.getParent());
  F.replaceUsesWithIf(Decl, [](Use &U) {
    auto *CB = dyn_cast<CallBase>(U.getUser());
    return !CB || !(CB->isCallee(&U) || isEnzymeCall(*CB));
  });
  if (Decl->use_empty())
    Decl->eraseFromParent();
}

static bool localizeImports(Module &M) {
  bool Changed = false;
  if (Function *Anchor = M.getFunction(AnchorName)) {
    removeFromUsedLists(M, [&](Constant *C) { return C == Anchor; });
    Anchor->eraseFromParent();
    Changed = true;
  }
  for (Function *F : functionsToDifferentiate(M))
    if (F->hasAvailableExternallyLinkage() && !F->isDeclaration()) {
      makeLocal(*F);
      Changed = true;
    }
  return Changed;
}

llvm::AnalysisKey EnzymeThinLTOImportPass::Key;

PreservedAnalyses EnzymeThinLTOImportPass::run(Module &M,
                                               ModuleAnalysisManager &) {
  bool Changed = PostLink ? localizeImports(M) : requestImports(M);
  return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
}

#endif // LLVM_VERSION_MAJOR >= 20
