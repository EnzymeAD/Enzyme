//===- AsWritten.cpp - the module as written, beside the rewritten one ----===//
//
//                             Enzyme Project
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "PassInternal.h"

#include "Support/Utils.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/DiagnosticHandler.h"
#include "llvm/IR/DiagnosticInfo.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/GlobalAlias.h"
#include "llvm/IR/GlobalIFunc.h"
#include "llvm/IR/InstrTypes.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Metadata.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/ValueHandle.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Transforms/Utils/Cloning.h"

#include <memory>
#include <string>

using namespace llvm;

namespace poseidon {

// Runs the default pipeline of `Phase` on `asWrittenModule` as a build without
// a profile, the diagnostics already given for the module's sites silenced.
// False if it reported an error.
static bool compileAsWritten(Module &asWrittenModule, const Session &parent,
                             PassBuilder &PB, OptimizationLevel Level,
                             ThinOrFullLTOPhase Phase,
                             FunctionAnalysisManager &Outer) {
  struct Quiet : DiagnosticHandler {
    bool failed = false;
    bool handleDiagnostics(const DiagnosticInfo &DI) override {
      failed |= DI.getSeverity() == DS_Error;
      return true;
    }
  };
  LLVMContext &C = asWrittenModule.getContext();
  std::unique_ptr<DiagnosticHandler> handler = C.getDiagnosticHandler();
  auto quiet = std::make_unique<Quiet>();
  Quiet *q = quiet.get();
  C.setDiagnosticHandler(std::move(quiet));
  Options asWritten = parent.Opts;
  asWritten.Profiling.ProfileUse.clear();
  asWritten.Diagnostics.Print = false;
  Session S(std::move(asWritten), PB, /*IsAsWritten=*/true);
  {
    LocalAnalysisManagers AMs(PB, S, Outer);
    ModulePassManager MPM =
        Phase == ThinOrFullLTOPhase::ThinLTOPreLink
            ? PB.buildThinLTOPreLinkDefaultPipeline(Level)
            : PB.buildPerModuleDefaultPipeline(Level, Phase);
    MPM.run(asWrittenModule, AMs.MAM);
  }
  const bool failed = q->failed;
  C.setDiagnosticHandler(std::move(handler));
  return !failed;
}

// Whether `C` holds the address of a block, which goes with one version of the
// function the block is in.
static bool holdsBlockAddress(const Constant &C) {
  return isa<BlockAddress>(C) ||
         (!isa<GlobalValue>(C) && any_of(C.operands(), [](const Use &U) {
           return holdsBlockAddress(*cast<Constant>(U));
         }));
}

// Whether `holds` for each use of `C` in an instruction, and no variable holds
// `C` but the compiler's own lists, such as llvm.used.
static bool usedOnlyWhere(const Constant &C,
                          function_ref<bool(const Use &)> holds) {
  return all_of(C.uses(), [&](const Use &U) {
    const User *user = U.getUser();
    if (isa<Instruction>(user))
      return holds(U);
    if (auto *G = dyn_cast<GlobalValue>(user))
      return G->getName().starts_with("llvm.");
    return usedOnlyWhere(*cast<Constant>(user), holds);
  });
}

// Puts `to` in the COMDAT group of its module that has the name of `from`'s.
static void copyComdat(const GlobalObject &from, GlobalObject &to) {
  if (const Comdat *C = from.getComdat()) {
    Comdat *own = to.getParent()->getOrInsertComdat(C->getName());
    own->setSelectionKind(C->getSelectionKind());
    to.setComdat(own);
  }
}

namespace {

// What a function taken from the rewritten module refers to, in the module as
// written, T: T's own object where another function, another module or an
// address comparison can tell which one it is, and a copy otherwise. An object
// that is neither is a mismatch.
struct RewrittenReferences final : ValueMaterializer {
  Module &T;
  ArrayRef<Function *> rewritten;
  // The copy the snapshot took of each global of the rewritten module.
  DenseMap<const GlobalValue *, GlobalValue *> snapshot;
  SmallVector<GlobalValue *, 8> pending;
  // The functions copied, each with T's own.
  SmallVector<std::pair<Function *, Function *>, 8> copied;
  const GlobalValue *mismatch = nullptr;

  RewrittenReferences(Module &T, const AsWrittenModule &asWritten,
                      ArrayRef<Function *> rewritten)
      : T(T), rewritten(rewritten) {
    for (const auto &[original, copy] : asWritten.Globals)
      if (auto *G = dyn_cast_or_null<GlobalValue>(original))
        if (auto *own = dyn_cast_or_null<GlobalValue>(copy))
          snapshot.try_emplace(G, own);
  }

  // T's object of the identity `G` has; null if T holds none any more.
  GlobalValue *counterpart(const GlobalValue &G) const {
    if (GlobalValue *own = snapshot.lookup(&G); own || G.hasLocalLinkage())
      return own;
    GlobalValue *own = T.getNamedValue(G.getName());
    return own && !own->hasLocalLinkage() ? own : nullptr;
  }

  // Whether what a function does with `G` it can do with `own`.
  static bool alike(const GlobalValue &G, const GlobalValue &own) {
    if (own.getValueID() != G.getValueID() ||
        own.getValueType() != G.getValueType() ||
        own.getAddressSpace() != G.getAddressSpace())
      return false;
    if (auto *F = dyn_cast<Function>(&G))
      return cast<Function>(own).getCallingConv() == F->getCallingConv();
    auto *var = dyn_cast<GlobalVariable>(&G);
    return !var || var->isConstant() || !cast<GlobalVariable>(own).isConstant();
  }

  // Whether the rewritten functions alone can have accessed `var`: no other
  // calls one that does, whose body a pass can have inlined there.
  bool isTheirs(const GlobalVariable &var) const {
    return usedOnlyWhere(var, [&](const Use &access) {
      const Function &F = *cast<Instruction>(access.getUser())->getFunction();
      return (F.hasLocalLinkage() || is_contained(rewritten, &F)) &&
             usedOnlyWhere(F, [&](const Use &call) {
               auto *CB = dyn_cast<CallBase>(call.getUser());
               return CB && CB->isCallee(&call) &&
                      is_contained(rewritten, CB->getFunction());
             });
    });
  }

  GlobalValue *copy(GlobalValue &G) {
    // T's own keeps the name another module knows it by.
    const GlobalValue::LinkageTypes linkage =
        G.hasLocalLinkage() || !T.getNamedValue(G.getName())
            ? G.getLinkage()
            : GlobalValue::InternalLinkage;
    GlobalObject *NG;
    if (auto *F = dyn_cast<Function>(&G)) {
      auto *NF = Function::Create(F->getFunctionType(), linkage,
                                  F->getAddressSpace(), F->getName(), &T);
      NF->copyAttributesFrom(F);
      NG = NF;
    } else {
      auto &var = cast<GlobalVariable>(G);
      auto *NV = new GlobalVariable(
          T, var.getValueType(), var.isConstant(), linkage, nullptr,
          var.getName(), nullptr, var.getThreadLocalMode(),
          var.getAddressSpace(), var.isExternallyInitialized());
      NV->copyAttributesFrom(&var);
      NG = NV;
    }
    // The attributes include a visibility, which a local object cannot have.
    NG->setLinkage(linkage);
    if (!NG->hasLocalLinkage())
      copyComdat(cast<GlobalObject>(G), *NG);
    if (!G.isDeclaration())
      pending.push_back(&G);
    return NG;
  }

  Value *materialize(Value *V) override {
    auto *G = dyn_cast<GlobalValue>(V);
    if (!G || G->getParent() == &T)
      return nullptr;
    GlobalValue *own = counterpart(*G);
    // A caller may rest on what the exact definition of its callee does, down
    // to the arguments it does not read, and T's version need not do the same.
    if (auto *F = dyn_cast<Function>(G); F && F->hasExactDefinition()) {
      GlobalValue *NF = copy(*F);
      if (own && alike(*F, *own))
        copied.push_back({cast<Function>(NF), cast<Function>(own)});
      return NF;
    }
    auto *var = dyn_cast<GlobalVariable>(G);
    const bool holdsBlocks = var && var->hasInitializer() &&
                             holdsBlockAddress(*var->getInitializer());
    if (own && alike(*G, *own) && !holdsBlocks) {
      // The rewritten module may have aligned it further for an access.
      if (MaybeAlign A = var ? var->getAlign() : MaybeAlign())
        if (auto *V = cast<GlobalVariable>(own);
            V->getAlign().valueOrOne() < *A)
          V->setAlignment(A);
      return own;
    }
    bool copyable = false;
    if (!G->hasLocalLinkage())
      copyable = isa<GlobalObject>(G) && !T.getNamedValue(G->getName());
    else if (var)
      copyable = var->isConstant() ? !own || var->hasGlobalUnnamedAddr()
                                   : isTheirs(*var);
    if (copyable)
      return copy(*G);
    mismatch = G;
    return PoisonValue::get(G->getType());
  }
};

} // namespace

// Into `T`, the module as written compiled, the functions in `rewritten`, each
// in place of T's own, with what they refer to. Returns the first global they
// refer to that has no counterpart in T, which is then unusable; null if every
// one has.
static const GlobalValue *takeRewritten(Module &T,
                                        const AsWrittenModule &asWritten,
                                        ArrayRef<Function *> rewritten) {
  ValueToValueMapTy VMap;
  RewrittenReferences refs(T, asWritten, rewritten);
  SmallVector<std::pair<Function *, Function *>, 4> replaced;
  for (Function *F : rewritten) {
    Function *NF = Function::Create(F->getFunctionType(), F->getLinkage(),
                                    F->getAddressSpace(), F->getName());
    // A pass may have given a local function another signature in one of the
    // modules; T's own version then stays.
    if (GlobalValue *own = refs.counterpart(*F); own && refs.alike(*F, *own)) {
      T.getFunctionList().insert(cast<Function>(own)->getIterator(), NF);
      replaced.push_back({cast<Function>(own), NF});
    } else {
      T.getFunctionList().push_back(NF);
    }
    copyComdat(*F, *NF);
    VMap[F] = NF;
    refs.pending.push_back(F);
  }
  while (!refs.pending.empty()) {
    GlobalValue *G = refs.pending.pop_back_val();
    if (auto *F = dyn_cast<Function>(G)) {
      auto *NF = cast<Function>(VMap[F]);
      for (auto [from, to] : zip(F->args(), NF->args()))
        VMap[&from] = &to;
      // Cloning copies the visibility, which a local copy cannot keep.
      const GlobalValue::LinkageTypes linkage = NF->getLinkage();
      NF->setLinkage(F->getLinkage());
      SmallVector<ReturnInst *, 4> returns;
      CloneFunctionInto(NF, F, VMap, CloneFunctionChangeType::DifferentModule,
                        returns, "", nullptr, nullptr, &refs);
      NF->setLinkage(linkage);
    } else {
      auto *V = cast<GlobalVariable>(G);
      cast<GlobalVariable>(VMap[V])->setInitializer(
          MapValue(V->getInitializer(), VMap, RF_None, nullptr, &refs));
    }
  }
  if (refs.mismatch)
    return refs.mismatch;
  // Cloning into another module adds llvm.dbg.cu even when no compile unit
  // comes along. Bitcode with an empty one and no debug-info version is
  // stripped of its debug info, with a warning, wherever it is read again.
  if (NamedMDNode *units = T.getNamedMetadata("llvm.dbg.cu");
      units && !units->getNumOperands())
    T.eraseNamedMetadata(units);

  SmallVector<WeakVH, 16> maybeDead;
  // A copy stands for T's own in calls alone: an address can be compared.
  for (auto [copy, own] : refs.copied) {
    copy->replaceUsesWithIf(own, [](Use &U) {
      auto *CB = dyn_cast<CallBase>(U.getUser());
      return !(CB && CB->isCallee(&U)) && !isa<BlockAddress>(U.getUser());
    });
    maybeDead.push_back(copy);
  }
  for (auto [own, NF] : replaced) {
    collectReferences(*own, maybeDead);
    own->replaceAllUsesWith(NF);
    std::string name = own->getName().str();
    own->eraseFromParent();
    NF->setName(name);
  }
  // What only T's own versions of them referred to.
  eraseDeadGlobals(maybeDead, /*declarations=*/false);
  return nullptr;
}

// The contents of `M` replaced by those of `from`, which is left empty.
static void adoptModule(Module &M, Module &from) {
  M.dropAllReferences();
  for (GlobalValue &GV : make_early_inc_range(M.global_values()))
    GV.removeDeadConstantUsers();
  for (Function &F : make_early_inc_range(M))
    F.eraseFromParent();
  for (GlobalVariable &GV : make_early_inc_range(M.globals()))
    GV.eraseFromParent();
  for (GlobalAlias &GA : make_early_inc_range(M.aliases()))
    GA.eraseFromParent();
  for (GlobalIFunc &GI : make_early_inc_range(M.ifuncs()))
    GI.eraseFromParent();
  for (NamedMDNode &N : make_early_inc_range(M.named_metadata()))
    M.eraseNamedMetadata(&N);

  auto comdat = [&](GlobalObject &GO) {
    if (const Comdat *C = GO.getComdat()) {
      Comdat *own = M.getOrInsertComdat(C->getName());
      own->setSelectionKind(C->getSelectionKind());
      GO.setComdat(own);
    }
  };
  for (GlobalVariable &GV : make_early_inc_range(from.globals())) {
    GV.removeFromParent();
    M.insertGlobalVariable(&GV);
    comdat(GV);
  }
  for (Function &F : make_early_inc_range(from)) {
    F.removeFromParent();
    M.getFunctionList().push_back(&F);
    comdat(F);
  }
  for (GlobalAlias &GA : make_early_inc_range(from.aliases())) {
    GA.removeFromParent();
    M.insertAlias(&GA);
  }
  for (GlobalIFunc &GI : make_early_inc_range(from.ifuncs())) {
    GI.removeFromParent();
    M.insertIFunc(&GI);
  }
  for (NamedMDNode &N : from.named_metadata()) {
    NamedMDNode *own = M.getOrInsertNamedMetadata(N.getName());
    for (MDNode *op : N.operands())
      own->addOperand(op);
  }
  M.setModuleInlineAsm(from.getModuleInlineAsm());
}

AsWrittenModule snapshotAsWritten(Module &M) {
  AsWrittenModule S;
  ValueToValueMapTy VMap;
  S.Copy = CloneModule(M, VMap);
  for (GlobalValue &G : M.global_values())
    S.Globals.emplace_back(&G, VMap.lookup(&G));
  // CloneModule orders each copy's uses as it creates them; a value the
  // bitcode reader gave its module, such as a function of libdevice, may have
  // its uses in another order, and a pass that visits predecessors or users in
  // order can then decide otherwise on the copy.
  for (const auto &[original, mapped] : VMap) {
    Value *copy = mapped;
    if (!copy || copy == original || original->hasOneUse() ||
        original->use_empty())
      continue;
    DenseMap<std::pair<const User *, unsigned>, unsigned> position;
    for (const Use &U : original->uses())
      if (Value *user = VMap.lookup(U.getUser()))
        position.try_emplace({cast<User>(user), U.getOperandNo()},
                             position.size());
    auto rank = [&](const Use &U) {
      auto it = position.find({U.getUser(), U.getOperandNo()});
      return it == position.end() ? position.size() : it->second;
    };
    copy->sortUseList(
        [&](const Use &L, const Use &R) { return rank(L) < rank(R); });
  }
  return S;
}

void replaceWithAsWritten(Module &M, AsWrittenModule asWritten,
                          const Session &parent, PassBuilder &PB,
                          OptimizationLevel Level, ThinOrFullLTOPhase Phase,
                          FunctionAnalysisManager &FAM,
                          ArrayRef<Function *> rewritten) {
  if (!compileAsWritten(*asWritten.Copy, parent, PB, Level, Phase, FAM))
    return;
  if (const GlobalValue *mismatch =
          takeRewritten(*asWritten.Copy, asWritten, rewritten)) {
    if (parent.Opts.Diagnostics.Print)
      llvm::errs() << "[poseidon] " << M.getName()
                   << ": a rewritten function refers to " << mismatch->getName()
                   << ", which the module as written does not hold alike; "
                      "emitting the rewritten module\n";
    return;
  }
  adoptModule(M, *asWritten.Copy);
  if (!parent.Opts.Diagnostics.Print)
    return;
  if (rewritten.empty())
    llvm::errs() << "[poseidon] every site of " << M.getName()
                 << " was left alone; emitting the module as written\n";
  else
    llvm::errs() << "[poseidon] " << M.getName() << ": " << rewritten.size()
                 << " function(s) a rewrite reached; every other function as "
                    "written\n";
}

} // namespace poseidon
