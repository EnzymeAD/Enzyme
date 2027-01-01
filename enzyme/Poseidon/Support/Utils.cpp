//===- Utils.cpp - IR helpers of the Poseidon pass ------------------------===//
//
//                             Enzyme Project
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Utils.h"

#include "FunctionUtils.h"

#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Analysis/ScalarEvolution.h"
#include "llvm/Demangle/Demangle.h"
#include "llvm/IR/DebugInfoMetadata.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Transforms/Scalar/IndVarSimplify.h"
#include "llvm/Transforms/Scalar/LICM.h"
#include "llvm/Transforms/Scalar/LoopPassManager.h"
#include "llvm/Transforms/Scalar/SimpleLoopUnswitch.h"
#include "llvm/Transforms/Utils/Cloning.h"
#include "llvm/Transforms/Utils/ScalarEvolutionExpander.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <string>

using namespace llvm;

namespace poseidon {

unsigned inlineCallsWhile(Function &F, function_ref<bool(CallBase &)> pick) {
  // The calls to inline, each with the entry of `history` for the call whose
  // inlining brought it in, -1 for a call of F's own.
  SmallVector<std::pair<CallBase *, int>, 16> calls;
  // The functions inlined, each with the entry of the call that brought in its
  // call.
  SmallVector<std::pair<const Value *, int>, 16> history;
  auto add = [&](CallBase &CB, int from) {
    const Value *callee = CB.getCalledOperand()->stripPointerCasts();
    if (callee == &F)
      return;
    for (int at = from; at >= 0; at = history[at].second)
      if (history[at].first == callee)
        return;
    if (pick(CB))
      calls.push_back({&CB, from});
  };
  for (Instruction &I : instructions(F))
    if (auto *CB = dyn_cast<CallBase>(&I))
      add(*CB, -1);
  unsigned inlined = 0;
  for (size_t k = 0; k < calls.size(); ++k) {
    auto [CB, from] = calls[k];
    const Value *callee = CB->getCalledOperand()->stripPointerCasts();
    InlineFunctionInfo IFI;
    if (!InlineFunction(*CB, IFI).isSuccess())
      continue;
    ++inlined;
    history.push_back({callee, from});
    for (CallBase *inner : IFI.InlinedCallSites)
      add(*inner, (int)history.size() - 1);
  }
  return inlined;
}

NestedAnalysisManagers::NestedAnalysisManagers(
    PassBuilder &PB,
    function_ref<void(NestedAnalysisManagers &)> registerFirst) {
  registerFirst(*this);
  PB.registerModuleAnalyses(MAM);
  PB.registerCGSCCAnalyses(CGAM);
  PB.registerFunctionAnalyses(FAM);
  PB.registerLoopAnalyses(LAM);
  PB.crossRegisterProxies(LAM, FAM, CGAM, MAM);
}

// Runs `Passes` on F with analysis managers of its own that hold the analyses
// of `PB`, calling `afterPass`, when given, after each pass.
static void runPasses(Function &F, PassBuilder &PB, FunctionPassManager Passes,
                      function_ref<void()> afterPass) {
  // The compile's pass instrumentation (printing, bisection, timing) stays
  // out of these runs.
  PassInstrumentationCallbacks PIC;
  if (afterPass) {
    PIC.registerAfterPassCallback(
        [&](StringRef, auto, const PreservedAnalyses &) { afterPass(); });
    PIC.registerAfterPassInvalidatedCallback(
        [&](StringRef, const PreservedAnalyses &) { afterPass(); });
  }
  // The compile's pipeline has settled the loops. Run again on a GPU kernel,
  // this pass computes the last value of a counter that steps by the block's
  // size ahead of the loop, with a division the hardware has to emulate.
  PIC.registerShouldRunOptionalPassCallback(
      [](StringRef Pass, auto) { return Pass != IndVarSimplifyPass::name(); });
  NestedAnalysisManagers AMs(PB, [&](NestedAnalysisManagers &AMs) {
    auto instrumentation = [&] { return PassInstrumentationAnalysis(&PIC); };
    AMs.LAM.registerPass(instrumentation);
    AMs.FAM.registerPass(instrumentation);
    AMs.CGAM.registerPass(instrumentation);
    AMs.MAM.registerPass(instrumentation);
  });

  if (verifyFunction(F, &llvm::errs())) {
    F.print(llvm::errs());
    reportFatalInternalError("Poseidon: a rewritten function does not verify");
  }

  Passes.run(F, AMs.FAM);
}

void simplifyFunction(Function &F, PassBuilder &PB, OptimizationLevel Level,
                      function_ref<void()> afterPass) {
  runPasses(
      F, PB,
      PB.buildFunctionSimplificationPipeline(Level, ThinOrFullLTOPhase::None),
      afterPass);
}

void versionLoops(Function &F) {
  PassBuilder Untargeted = makePassBuilder(F.getContext());
  LoopPassManager Version;
  Version.addPass(LICMPass(LICMOptions()));
  Version.addPass(SimpleLoopUnswitchPass(/*NonTrivial=*/true));
  FunctionPassManager Passes;
  Passes.addPass(createFunctionToLoopPassAdaptor(std::move(Version),
                                                 /*UseMemorySSA=*/true));
  runPasses(F, Untargeted, std::move(Passes), nullptr);
}

SCEVExpander makeSCEVExpander(ScalarEvolution &SE, const char *name) {
#if LLVM_VERSION_MAJOR >= 22 && !defined(ENZYME_LLVM22_PRERELEASE)
  return SCEVExpander(SE, name);
#else
  return SCEVExpander(SE, SE.getDataLayout(), name);
#endif
}

std::string shortDouble(double v) {
  std::string s;
  raw_string_ostream(s) << format("%g", v);
  return s;
}

std::string exactDouble(double v) {
  std::string s;
  raw_string_ostream(s) << format("%.17g", v);
  return s;
}

bool callsFunctionNamed(const Function &F, StringRef name) {
  return any_of(instructions(F), [&](const Instruction &I) {
    auto *CI = dyn_cast<CallInst>(&I);
    const Function *callee = CI ? CI->getCalledFunction() : nullptr;
    return callee && callee->getName() == name;
  });
}

std::string displayName(const Function &F) {
  return demangle(F.getName().str());
}

static void collectGlobals(Value *V, SmallVectorImpl<WeakVH> &out) {
  if (auto *G = dyn_cast<GlobalValue>(V))
    out.push_back(G);
  else if (auto *C = dyn_cast<Constant>(V))
    for (Value *op : C->operands())
      collectGlobals(op, out);
}

void collectReferences(GlobalValue &G, SmallVectorImpl<WeakVH> &out) {
  if (auto *F = dyn_cast<Function>(&G)) {
    for (Instruction &I : instructions(*F))
      for (Value *op : I.operands())
        collectGlobals(op, out);
  } else if (auto *V = dyn_cast<GlobalVariable>(&G); V && V->hasInitializer()) {
    collectGlobals(V->getInitializer(), out);
  }
}

void eraseDeadGlobals(SmallVectorImpl<WeakVH> &maybeDead, bool declarations) {
  while (!maybeDead.empty()) {
    auto *G = dyn_cast_or_null<GlobalValue>(maybeDead.pop_back_val());
    if (!G)
      continue;
    G->removeDeadConstantUsers();
    if (!G->use_empty() ||
        !(G->isDiscardableIfUnused() || (declarations && G->isDeclaration())))
      continue;
    collectReferences(*G, maybeDead);
    auto *GO = dyn_cast<GlobalObject>(G);
    Comdat *C = GO ? GO->getComdat() : nullptr;
    Module &M = *G->getParent();
    G->eraseFromParent();
    if (C && C->getUsers().empty())
      M.getComdatSymbolTable().erase(C->getName());
  }
}

void topoSort(const SetVector<Instruction *> &insts,
              SmallVectorImpl<Instruction *> &instsSorted) {
  SmallPtrSet<Instruction *, 8> visited;
  SmallPtrSet<Instruction *, 8> onStack;

  std::function<void(Instruction *)> dfsVisit = [&](Instruction *I) {
    if (!visited.insert(I).second)
      return;
    onStack.insert(I);

    for (Value *op : fpOperands(*I)) {
      if (auto *oI = dyn_cast<Instruction>(op)) {
        if (insts.contains(oI)) {
          assert(!onStack.count(oI) &&
                 "a subgraph's instructions depend on each other in a cycle");
          dfsVisit(oI);
        }
      }
    }

    onStack.erase(I);
    instsSorted.push_back(I);
  };

  for (Instruction *I : insts)
    dfsVisit(I);
}

SourceLoc locOf(const DebugLoc &DL) {
  if (!DL)
    return {};
  return {DL->getFilename().str(), DL.getLine(), DL.getCol()};
}

SourceLoc locOf(const Value *V) {
  if (auto *I = dyn_cast_or_null<Instruction>(V))
    return locOf(I->getDebugLoc());
  return {};
}

json::Object locJSON(const SourceLoc &L) {
  json::Object o;
  o["file"] = L.file;
  o["line"] = (int64_t)L.line;
  o["col"] = (int64_t)L.col;
  return o;
}

void putLoc(json::Object &o, StringRef key, const SourceLoc &L) {
  if (L.valid())
    o[key] = locJSON(L);
}

std::string getSourceLocationStr(Value *V) {
  if (auto *I = dyn_cast<Instruction>(V)) {
    if (I->getDebugLoc()) {
      SourceLoc L = locOf(I->getDebugLoc());
      return (L.file + ":" + Twine(L.line) + ":" + Twine(L.col)).str();
    }
  }
  return "";
}

std::string getValueStr(Value *V) { return formatv("{0}", *V).str(); }

} // namespace poseidon
