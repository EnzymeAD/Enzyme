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
#include "PreserveNVVM.h"
#include "Utils.h"

#if LLVM_VERSION_MAJOR >= 20

#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/IRBuilder.h"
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

// The registry of a module: a weak_odr function that calls the carriers of the
// registrations of symbols the module only declares. The thin link keeps one
// registry per link, from whichever object file prevails.
static constexpr const char *RegistryName = "__enzyme_thinlto_registry";
// A carrier holds the registrations of one kind for one symbol, under the name
// `<CarrierPrefix><kind>.<symbol>`. It is linkonce_odr, so the object files
// that register the same symbol share it.
static constexpr const char *CarrierPrefix = "__enzyme_thinlto_registry.";
static constexpr const char *HelperPrefix = "__enzyme_thinlto_";
// Called with the initializer of the registration global named by the suffix.
static constexpr const char *GlobalMarkerPrefix = "__enzyme_thinlto_global.";

/// Whether \p F is one of the __enzyme_* markers that Enzyme lowers calls to.
static bool isEnzymeMarker(const Function &F) {
  return F.isDeclaration() && F.getName().contains("__enzyme_") &&
         !F.getName().starts_with(HelperPrefix);
}

static bool isEnzymeCall(const CallBase &CB) {
  Function *F = getFunctionFromCall(&CB);
  return F && isEnzymeMarker(*F);
}

/// The functions that the __enzyme_* calls of \p M take, whether to
/// differentiate or as a function pointer argument, which needs a shadow, and
/// the functions those call, through the bodies \p M has.
static SmallSetVector<Function *, 8>
functionsToDifferentiate(Module &M, ArrayRef<Function *> Extra = {}) {
  SmallSetVector<Function *, 8> Fns;
  Fns.insert(Extra.begin(), Extra.end());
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

/// The function or global at the root of \p V, a registration's initializer.
static GlobalValue *rootGlobal(Value *V) {
  while (isa<ConstantExpr, ConstantAggregate>(V))
    V = cast<Constant>(V)->getOperand(0);
  return dyn_cast<GlobalValue>(V);
}

/// The functions that the registration initializer \p Init names: the
/// function a rule is for and the rules.
static SmallSetVector<Function *, 4> functionsIn(const Constant *Init) {
  SmallSetVector<Function *, 4> Fns;
  SmallVector<const Constant *, 8> Worklist = {Init};
  while (!Worklist.empty()) {
    const Constant *C = Worklist.pop_back_val();
    if (auto *F = dyn_cast<Function>(C)) {
      if (!F->isIntrinsic() && !isEnzymeMarker(*F))
        Fns.insert(const_cast<Function *>(F));
    } else if (!isa<GlobalValue>(C)) {
      // In reverse, so that they come out in order.
      for (const Use &Op : llvm::reverse(C->operands()))
        Worklist.push_back(cast<Constant>(Op));
    }
  }
  return Fns;
}

/// The kinds of registration globals PreserveNVVM handles that name a
/// function, and those that name a global variable.
static constexpr StringLiteral FunctionRegistrationKinds[] = {
    "__enzyme_register_gradient",        "__enzyme_register_derivative",
    "__enzyme_register_splitderivative", "__enzyme_inactivefn",
    "__enzyme_inactivenoblockfn",        "__enzyme_nofree",
    "__enzyme_no_escaping_allocation",   "__enzyme_function_like",
    "__enzyme_allocation_like",          "__enzyme_sparse_accumulate"};
static constexpr StringLiteral GlobalRegistrationKinds[] = {
    "__enzyme_inactive_global", "__enzyme_nofree"};

/// The kind of the registration global named \p Name, or the empty string if
/// it is not one PreserveNVVM handles.
static StringRef registrationKind(StringRef Name) {
  // TODO: also pack the shadow table global of #3330.
  for (StringRef Kind : FunctionRegistrationKinds)
    if (Name.contains(Kind))
      return Kind;
  for (StringRef Kind : GlobalRegistrationKinds)
    if (Name.contains(Kind))
      return Kind;
  return "";
}

/// The name of the carrier of the registrations of kind \p Kind for \p Target.
static std::string carrierName(StringRef Kind, const GlobalValue &Target) {
  return (CarrierPrefix + Kind + "." + Target.getName()).str();
}

/// The GUID of the external symbol named \p Name.
static GlobalValue::GUID externalGUID(StringRef Name) {
#if LLVM_VERSION_MAJOR >= 21
  return GlobalValue::getGUIDAssumingExternalLinkage(Name);
#else
  return GlobalValue::getGUID(Name);
#endif
}

/// Whether \p F is the registry or a carrier (see packRegistry).
static bool isCarrierOrRegistry(const Function &F) {
  return F.getName() == RegistryName || F.getName().starts_with(CarrierPrefix);
}

/// Whether every use of \p GV is, through constants, in a carrier.
static bool onlyUsedInCarriers(GlobalValue &GV) {
  SmallVector<const User *, 8> Worklist(GV.users());
  while (!Worklist.empty()) {
    const User *U = Worklist.pop_back_val();
    if (auto *I = dyn_cast<Instruction>(U)) {
      if (!I->getFunction()->getName().starts_with(CarrierPrefix))
        return false;
    } else if (isa<Constant>(U) && !isa<GlobalValue>(U)) {
      Worklist.append(U->user_begin(), U->user_end());
    } else {
      return false;
    }
  }
  return true;
}

/// Moves the registrations of symbols \p M only declares, which PreserveNVVM
/// leaves in place, into carriers, and defines the registry of \p M, which
/// calls them. The module importing a carrier unpacks it (see unpackRegistry).
/// The thin link would otherwise drop a registration global that nothing
/// references.
static bool packRegistry(Module &M) {
  // The registration globals of each carrier, in the order of the globals.
  SmallVector<std::pair<std::string, SmallVector<GlobalVariable *, 1>>, 4>
      Groups;
  StringMap<unsigned> GroupIndex;
  for (GlobalVariable &GV : M.globals()) {
    if (!GV.hasInitializer())
      continue;
    StringRef Kind = registrationKind(GV.getName());
    if (Kind.empty())
      continue;
    GlobalValue *Target = rootGlobal(GV.getInitializer());
    if (!Target || !Target->isDeclaration())
      continue;
    std::string Name = carrierName(Kind, *Target);
    auto [It, Inserted] = GroupIndex.try_emplace(Name, Groups.size());
    if (Inserted)
      Groups.push_back({Name, {}});
    Groups[It->second].second.push_back(&GV);
  }
  if (Groups.empty())
    return false;

  LLVMContext &Ctx = M.getContext();
  Type *VoidTy = Type::getVoidTy(Ctx);
  auto *MarkerTy = FunctionType::get(VoidTy, /*isVarArg=*/true);
  auto *CarrierTy = FunctionType::get(VoidTy, false);
  // weak_odr, not weak: the thin link does not import an interposable
  // function. Any copy of the registry is a valid one.
  Function *Registry = M.getFunction(RegistryName);
  if (!Registry)
    Registry = Function::Create(CarrierTy, GlobalValue::WeakODRLinkage,
                                RegistryName, M);
  if (Registry->isDeclaration()) {
    Registry->setLinkage(GlobalValue::WeakODRLinkage);
    ReturnInst::Create(Ctx, BasicBlock::Create(Ctx, "", Registry));
    appendToUsed(M, {Registry});
  }
  // A carrier and the registry never run. Their calls give them call edges,
  // so a module that imports the registry also imports the carriers, and a
  // module that imports a carrier also imports the bodies of the declared
  // functions it names (and, through their calls, their callees). Enzyme
  // needs the body of a rule to know what memory it writes. Both must stay
  // inlinable: the thin link does not import a noinline function.
  SmallVector<GlobalValue *, 4> Carriers;
  for (auto &[Name, Registrations] : Groups) {
    Function *Carrier = M.getFunction(Name);
    if (Carrier && !Carrier->isDeclaration())
      continue;
    if (!Carrier)
      Carrier =
          Function::Create(CarrierTy, GlobalValue::LinkOnceODRLinkage, Name, M);
    Carrier->setLinkage(GlobalValue::LinkOnceODRLinkage);
    IRBuilder<> B(BasicBlock::Create(Ctx, "", Carrier));
    SmallSetVector<Function *, 8> Named;
    for (GlobalVariable *GV : Registrations) {
      auto Fns = functionsIn(GV->getInitializer());
      Named.insert(Fns.begin(), Fns.end());
    }
    for (Function *F : Named) {
      if (!F->isDeclaration())
        continue;
      SmallVector<Value *, 8> Args;
      for (Type *T : F->getFunctionType()->params())
        Args.push_back(Constant::getNullValue(T));
      B.CreateCall(F, Args)->addFnAttr(Attribute::NoInline);
    }
    for (GlobalVariable *GV : Registrations) {
      B.CreateCall(M.getOrInsertFunction(
                       (GlobalMarkerPrefix + GV->getName()).str(), MarkerTy),
                   GV->getInitializer());
      removeFromUsedLists(M, [&](Constant *C) { return C == GV; });
      GV->replaceAllUsesWith(ConstantPointerNull::get(GV->getType()));
      GV->eraseFromParent();
    }
    B.CreateRetVoid();
    IRBuilder<>(Registry->getEntryBlock().getTerminator()).CreateCall(Carrier);
    Carriers.push_back(Carrier);
  }
  appendToUsed(M, Carriers);

  // The alignment of a declaration is only an assumption about the definition,
  // and the declaration a carrier brings into another module would impose it
  // there.
  for (GlobalVariable &GV : M.globals())
    if (GV.isDeclaration() && !GV.getName().starts_with(HelperPrefix) &&
        onlyUsedInCarriers(GV))
      GV.setAlignment(MaybeAlign());
  return true;
}

/// Defines `<name>_shadow` for the globals \p M defines whose shadow has a
/// nonzero initializer (integer data keeps its value in the shadow). The other
/// object files give such a global a zero-initialized common shadow, which this
/// definition prevails over, so all of them see the initialized shadow even
/// when no module that differentiates through the global defines it.
static bool defineInitializedShadows(Module &M) {
  bool Changed = false;
  for (GlobalVariable &GV : M.globals()) {
    if (M.getNamedValue((GV.getName() + "_shadow").str()))
      continue;
    Constant *Init = getInitializedGlobalShadowInit(GV);
    if (!Init)
      continue;
    auto *Shadow = new GlobalVariable(
        M, GV.getValueType(), /*isConstant=*/false,
        GlobalValue::ExternalLinkage, Init, GV.getName() + "_shadow", &GV,
        GlobalValue::NotThreadLocal, GV.getAddressSpace());
    Shadow->setAlignment(std::max(GV.getAlign().valueOrOne(),
                                  M.getDataLayout().getPreferredAlign(&GV)));
    Shadow->setVisibility(GV.getVisibility());
    Shadow->setDSOLocal(GV.isDSOLocal());
    Changed = true;
  }
  return Changed;
}

/// Keeps the shadows that \p M defines for other object files external. Enzyme
/// gives a global visible to other object files the common shadow
/// `<name>_shadow` (see getOrCreateCommonGlobalShadow), and a program may
/// define that symbol itself to read or seed derivatives. The thin link does
/// not see the accesses Enzyme adds later, and would otherwise internalize a
/// shadow that the program only writes (its seed) or only reads (its result)
/// into a separate copy per module.
static bool keepShadowDefinitions(Module &M) {
  SmallVector<GlobalValue *, 4> Shadows;
  for (GlobalVariable &GV : M.globals())
    if (!GV.isDeclaration() && !GV.hasLocalLinkage() && !GV.isConstant() &&
        GV.getName().ends_with("_shadow"))
      Shadows.push_back(&GV);
  if (Shadows.empty())
    return false;
  appendToCompilerUsed(M, Shadows);
  return true;
}

/// Named metadata that pairs interposable global definitions with their
/// !enzyme_type.
static constexpr const char *GlobalTypesName = "enzyme.thinlto.global_types";

/// Records the !enzyme_type of the interposable global definitions of \p M,
/// such as Fortran COMMON blocks. A ThinLTO backend turns the copies of such a
/// global that do not prevail into declarations, which keep no metadata but
/// !guid; restoreGlobalTypes gives the type back.
static bool recordGlobalTypes(Module &M) {
  if (M.getNamedMetadata(GlobalTypesName))
    return false;
  SmallVector<MDNode *, 8> Entries;
  for (GlobalVariable &GV : M.globals())
    if (!GV.isDeclaration() && GV.isInterposable())
      if (MDNode *T = GV.getMetadata("enzyme_type"))
        Entries.push_back(
            MDNode::get(M.getContext(), {ValueAsMetadata::get(&GV), T}));
  if (Entries.empty())
    return false;
  NamedMDNode *NMD = M.getOrInsertNamedMetadata(GlobalTypesName);
  for (MDNode *E : Entries)
    NMD->addOperand(E);
  return true;
}

/// Gives each global of \p M that recordGlobalTypes recorded and that has no
/// !enzyme_type the recorded one, and drops the record.
static bool restoreGlobalTypes(Module &M) {
  NamedMDNode *NMD = M.getNamedMetadata(GlobalTypesName);
  if (!NMD)
    return false;
  for (MDNode *E : NMD->operands()) {
    // The entry of a global that was deleted holds null.
    auto *VAM = dyn_cast_or_null<ValueAsMetadata>(E->getOperand(0).get());
    auto *GV = VAM ? dyn_cast<GlobalVariable>(VAM->getValue()) : nullptr;
    if (GV && !GV->getMetadata("enzyme_type"))
      GV->setMetadata("enzyme_type", cast<MDNode>(E->getOperand(1)));
  }
  NMD->eraseFromParent();
  return true;
}

/// Requests the import of the functions to differentiate that \p M only
/// declares, and of the registry of another module. The importer follows the
/// call edges of an imported function on its own, with a size threshold that
/// decays per level.
static bool requestImports(Module &M) {
  // Normally done already, unless the pipeline skipped that step.
  bool Changed = packRegistry(M);
  Changed |= defineInitializedShadows(M);
  Changed |= keepShadowDefinitions(M);
  Changed |= recordGlobalTypes(M);
  DenseSet<GlobalValue::GUID> GUIDs;
  for (Function *F : functionsToDifferentiate(M))
    if (F->isDeclaration() && !F->isIntrinsic() && !isEnzymeMarker(*F))
      GUIDs.insert(guidOf(*F));
  // The rules this module registers (see packRegistry).
  for (Function &Carrier : M)
    if (Carrier.getName().starts_with(CarrierPrefix))
      for (Instruction &I : instructions(Carrier))
        if (auto *CB = dyn_cast<CallBase>(&I))
          if (Function *F = CB->getCalledFunction();
              F && F->isDeclaration() &&
              !F->getName().starts_with(HelperPrefix))
            GUIDs.insert(guidOf(*F));
  bool HasEnzymeCalls = llvm::any_of(M, [](Function &F) {
    return isEnzymeMarker(F) && llvm::any_of(F.users(), [](User *U) {
             auto *CB = dyn_cast<CallBase>(U);
             return CB && isEnzymeCall(*CB);
           });
  });
  if (HasEnzymeCalls) {
    // The registry of the prevailing object file brings its carriers. Those of
    // the other object files are found by the functions and globals this
    // module knows of.
    if (!M.getFunction(RegistryName))
      GUIDs.insert(externalGUID(RegistryName));
    for (Function *F : functionsToDifferentiate(M))
      if (!F->isIntrinsic() && !isEnzymeMarker(*F) && !F->hasLocalLinkage())
        for (StringRef Kind : FunctionRegistrationKinds)
          GUIDs.insert(externalGUID(carrierName(Kind, *F)));
    for (GlobalVariable &GV : M.globals())
      if (!GV.hasLocalLinkage() && !GV.getName().starts_with("llvm.") &&
          !GV.getName().starts_with(HelperPrefix))
        for (StringRef Kind : GlobalRegistrationKinds)
          GUIDs.insert(externalGUID(carrierName(Kind, GV)));
  }
  if (GUIDs.empty())
    return Changed;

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

/// Undoes packRegistry for the carriers of this module and those imported into
/// it: recreates the registration globals, and drops the carriers and the
/// registry.
static bool unpackRegistry(Module &M,
                           SmallSetVector<Function *, 8> &ImportedRules) {
  SmallVector<Function *, 4> Packed;
  for (Function &F : M)
    if (isCarrierOrRegistry(F) && !F.isDeclaration())
      Packed.push_back(&F);
  if (Packed.empty())
    return false;
  SmallVector<GlobalValue *, 4> Recreated;
  // The pre-link may have inlined carriers into the registry.
  for (Function *Carrier : Packed) {
    for (Instruction &I : instructions(*Carrier)) {
      auto *CB = dyn_cast<CallBase>(&I);
      Function *Marker = CB ? CB->getCalledFunction() : nullptr;
      if (!Marker)
        continue;
      StringRef Name = Marker->getName();
      if (!Name.consume_front(GlobalMarkerPrefix))
        continue;
      // A module that kept the registration keeps its own copy.
      if (M.getNamedValue(Name))
        continue;
      auto *Init = cast<Constant>(CB->getArgOperand(0));
      for (Function *F : functionsIn(Init))
        if (F->hasAvailableExternallyLinkage() && !F->isDeclaration())
          ImportedRules.insert(F);
      Recreated.push_back(new GlobalVariable(
          M, Init->getType(),
          /*isConstant=*/false, GlobalValue::InternalLinkage, Init, Name));
    }
  }
  SmallPtrSet<Constant *, 4> PackedSet(Packed.begin(), Packed.end());
  removeFromUsedLists(M, [&](Constant *C) { return PackedSet.count(C); });
  // The registry calls the carriers.
  for (Function *F : Packed)
    F->dropAllReferences();
  for (Function *F : Packed) {
    F->replaceAllUsesWith(PoisonValue::get(F->getType()));
    F->eraseFromParent();
  }
  SmallVector<GlobalValue *, 8> Unused;
  for (GlobalValue &GV : M.global_values())
    if (GV.getName().starts_with(HelperPrefix) && GV.isDeclaration() &&
        GV.use_empty())
      Unused.push_back(&GV);
  for (GlobalValue *GV : Unused)
    GV->eraseFromParent();

  if (Recreated.empty())
    return true;
  appendToUsed(M, Recreated);

  // Once a registration is lowered onto an imported function, only metadata
  // refers to the rules this module declares, which would let them be dropped
  // before Enzyme runs.
  SmallSetVector<GlobalValue *, 4> Declared;
  for (GlobalValue *GV : Recreated) {
    SmallVector<const Constant *, 8> Worklist = {
        cast<GlobalVariable>(GV)->getInitializer()};
    while (!Worklist.empty()) {
      const Constant *C = Worklist.pop_back_val();
      if (auto *F = dyn_cast<Function>(C)) {
        if (F->isDeclaration())
          Declared.insert(const_cast<Function *>(F));
      } else if (!isa<GlobalValue>(C)) {
        for (const Use &Op : C->operands())
          Worklist.push_back(cast<Constant>(Op));
      }
    }
  }
  appendToCompilerUsed(M, Declared.getArrayRef());

  // Lower the recreated registrations before the imported functions they name
  // become internal copies below, so the copies are the ones that get them.
  preserveNVVM(/*Begin=*/true, M);
  return true;
}

/// Restores the global types, unpacks the registries and drops the anchor
/// requestImports added. Adds the custom rules an imported registry names to
/// \p ImportedRules.
static bool unpackImports(Module &M,
                          SmallSetVector<Function *, 8> &ImportedRules) {
  bool Changed = restoreGlobalTypes(M);
  Changed |= unpackRegistry(M, ImportedRules);
  if (Function *Anchor = M.getFunction(AnchorName)) {
    removeFromUsedLists(M, [&](Constant *C) { return C == Anchor; });
    Anchor->eraseFromParent();
    Changed = true;
  }
  return Changed;
}

/// Drops the bodies of the imported functions that call __enzyme_*. The module
/// that defines such a function lowers those calls itself, and this module need
/// not have imported the functions they differentiate.
static bool dropImportedCallers(Module &M) {
  SmallVector<Function *, 4> Callers;
  for (Function &F : M)
    if (F.hasAvailableExternallyLinkage() && !F.isDeclaration() &&
        llvm::any_of(instructions(F), [](Instruction &I) {
          auto *CB = dyn_cast<CallBase>(&I);
          return CB && isEnzymeCall(*CB);
        }))
      Callers.push_back(&F);
  for (Function *F : Callers)
    F->deleteBody();
  return !Callers.empty();
}

static bool localizeImports(Module &M) {
  SmallSetVector<Function *, 8> ImportedRules;
  bool Changed = unpackImports(M, ImportedRules);
  // The callees of the imported rules too, which Enzyme analyzes to know what
  // a rule writes. (PreserveNVVM already keeps the rules themselves.)
  for (Function *F : functionsToDifferentiate(M, ImportedRules.getArrayRef()))
    if (F->hasAvailableExternallyLinkage() && !F->isDeclaration()) {
      makeLocal(*F);
      Changed = true;
    }
  return Changed;
}

llvm::AnalysisKey EnzymeThinLTOImportPass::Key;

PreservedAnalyses EnzymeThinLTOImportPass::run(Module &M,
                                               ModuleAnalysisManager &) {
  bool Changed = false;
  switch (S) {
  case Step::PackRegistry:
    Changed = packRegistry(M);
    Changed |= defineInitializedShadows(M);
    Changed |= keepShadowDefinitions(M);
    Changed |= recordGlobalTypes(M);
    break;
  case Step::RequestImports:
    Changed = requestImports(M);
    break;
  case Step::LocalizeImports:
    Changed = localizeImports(M);
    break;
  case Step::UnpackRegistry: {
    // Imported bodies are still available here, so nothing needs localizing.
    SmallSetVector<Function *, 8> ImportedRules;
    Changed = unpackImports(M, ImportedRules);
    Changed |= dropImportedCallers(M);
    break;
  }
  }
  return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
}

#endif // LLVM_VERSION_MAJOR >= 20
