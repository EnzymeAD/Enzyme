//===- SitePrice.cpp - the price of a site with a strategy applied --------===//
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "SitePrice.h"
#include "Core/FPNode.h"
#include "Core/Session.h"
#include "Core/SiteImage.h"
#include "Core/Technique.h"
#include "Model/CostModel.h"
#include "Profile/ProfileReader.h"
#include "Sites/Canonicalize.h"
#include "Solve.h"
#include "Support/Utils.h"

#include "llvm/ADT/PostOrderIterator.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Analysis/BlockFrequencyInfo.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/PostDominators.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/PassManager.h"
#include "llvm/Passes/PassBuilder.h"

#include <algorithm>
#include <cstdint>

using namespace llvm;

namespace poseidon {

BlockRuns blockRuns(Function &F, const SiteProfileData &P) {
  BlockRuns Runs;
  for (BasicBlock &BB : F)
    for (Instruction &I : BB)
      if (std::optional<size_t> Slot = slotOf(&I)) {
        // The profile has no record of an instruction that never ran.
        double &Count = Runs[&BB];
        if (auto It = P.map.find(*Slot); It != P.map.end())
          Count = std::max(Count, (double)It->second.exec);
      }

  DominatorTree DT(F);
  PostDominatorTree PDT(F);
  LoopInfo LI(DT);
  // Each run of a block takes one of every block that post-dominates it and,
  // in a loop, is part of every iteration.
  const BlockRuns Profiled = Runs;
  auto bounded = [&](BasicBlock *BB, double Count) {
    SmallVector<BasicBlock *, 2> Latches;
    if (const Loop *L = LI.getLoopFor(BB))
      L->getLoopLatches(Latches);
    for (const DomTreeNode *P = PDT.getNode(BB); P && P->getBlock();
         P = P->getIDom())
      if (auto It = Profiled.find(P->getBlock());
          It != Profiled.end() && all_of(Latches, [&](BasicBlock *Latch) {
            return DT.dominates(P->getBlock(), Latch);
          }))
        Count = std::min(Count, It->second);
    return Count;
  };
  // The most often a profiled block of `L`, or of no loop, runs.
  auto mostIn = [&](const Loop *L) {
    double Count = 0.0;
    for (BasicBlock &BB : F)
      if (LI.getLoopFor(&BB) == L)
        Count = std::max(Count, Runs.lookup(&BB));
    return Count;
  };
  for (BasicBlock *BB : ReversePostOrderTraversal<Function *>(&F)) {
    if (Runs.count(BB))
      continue;
    const Loop *L = LI.getLoopFor(BB);
    const DomTreeNode *Dom = DT.getNode(BB)->getIDom();
    while (Dom && LI.getLoopFor(Dom->getBlock()) != L)
      Dom = Dom->getIDom();
    double Count = Dom ? Runs.lookup(Dom->getBlock()) : mostIn(L);
    if (Count == 0.0 && !Dom) {
      if (const DomTreeNode *Outer = DT.getNode(BB)->getIDom()) {
        Count = Runs.lookup(Outer->getBlock());
      } else {
        const SiteProfileHeader &H = P.header;
        Count = H.entries ? (double)H.entries
                          : (double)H.launchCount * H.maxBlockDim[0] *
                                H.maxBlockDim[1] * H.maxBlockDim[2];
      }
    }
    Runs[BB] = bounded(BB, Count);
  }
  return Runs;
}

Error applySteps(SiteImage &At, ArrayRef<SolutionStep> Steps) {
  if (Steps.empty())
    return Error::success();
  for (const SolutionStep &Step : Steps)
    if (Error E = unitOf(Step).materialize(Step.candidateIndex, At))
      return E;
  // Intermediate operations cannot be erased safely.
  SetVector<Instruction *> Replaced;
  for (const Subgraph &SG : At.subgraphs())
    if (SG.outputsRewritten == SG.outputs.size())
      Replaced.insert(SG.operations.begin(), SG.operations.end());
  SmallVector<Instruction *, 8> Sorted;
  topoSort(Replaced, Sorted);
  // One that another subgraph reads is still used, and stays.
  for (Instruction *I : reverse(Sorted))
    if (I->use_empty())
      I->eraseFromParent();
  return Error::success();
}

// Marks block k of `Blocks` by a pseudo-probe of index k, which the clean-up
// carries along with the code of the block without optimizing any less.
static void probeBlocks(ArrayRef<BasicBlock *> Blocks) {
  for (auto [K, BB] : enumerate(Blocks)) {
    IRBuilder<> B = builderAt(BB, BB->getFirstInsertionPt());
    Function *Probe = Intrinsic::getOrInsertDeclaration(BB->getModule(),
                                                        Intrinsic::pseudoprobe);
    B.CreateCall(Probe, {B.getInt64(0), B.getInt64(K + 1), B.getInt32(0),
                         B.getInt64(~0ull)});
  }
}

// The runs of the blocks of the simplified copy `F`, whose probes carry the
// runs `Marked`. The copies the clean-up made of a block share its runs by
// their static frequency, as LLVM distributes a sampled count over duplicated
// probes; a block that lost its probe runs in the static proportion to the
// block that dominates it.
static BlockRuns runsOfCopy(Function &F, PassBuilder &PB,
                            ArrayRef<double> Marked) {
  FunctionAnalysisManager FAM;
  PB.registerFunctionAnalyses(FAM);
  const DominatorTree &DT = FAM.getResult<DominatorTreeAnalysis>(F);
  const BlockFrequencyInfo &BFI = FAM.getResult<BlockFrequencyAnalysis>(F);
  auto frequency = [&](const BasicBlock *BB) {
    return (double)BFI.getBlockFreq(BB).getFrequency();
  };
  std::vector<double> Total(Marked.size(), 0.0);
  DenseMap<const BasicBlock *, SmallVector<size_t, 2>> Held;
  for (BasicBlock &BB : F)
    for (Instruction &I : BB)
      if (auto *P = dyn_cast<PseudoProbeInst>(&I)) {
        const size_t K = P->getIndex()->getZExtValue() - 1;
        Total[K] += frequency(&BB);
        Held[&BB].push_back(K);
      }
  BlockRuns Runs;
  for (BasicBlock *BB : ReversePostOrderTraversal<Function *>(&F)) {
    double Count = 0.0;
    if (auto It = Held.find(BB); It != Held.end()) {
      for (size_t K : It->second)
        Count = std::max(Count, Total[K] > 0.0
                                    ? Marked[K] * frequency(BB) / Total[K]
                                    : Marked[K]);
    } else if (const DomTreeNode *Dom = DT.getNode(BB)->getIDom()) {
      const BasicBlock *D = Dom->getBlock();
      const double Of = frequency(D);
      Count = Runs.lookup(D) * (Of > 0.0 ? frequency(BB) / Of : 1.0);
    }
    Runs[BB] = Count;
  }
  return Runs;
}

Expected<double> SitePricer::price(ArrayRef<SolutionStep> Steps) {
  SiteImage At = SiteImage::copyOf(Site);
  Function &F = At.function();
  if (Error E = applySteps(At, Steps))
    return std::move(E);
  if (!Steps.empty())
    for (const Technique *T : techniques())
      T->siteApplied(S, At);

  const BlockRuns &SiteRuns = Site.blockRuns;
  SmallVector<BasicBlock *, 16> Blocks;
  SmallVector<double, 16> Marked;
  for (BasicBlock &BB : *Site.F) {
    Blocks.push_back(cast<BasicBlock>(At.of(&BB)));
    Marked.push_back(SiteRuns.lookup(&BB));
  }
  probeBlocks(Blocks);
  simplifyFunction(F, S.PB, OptimizationLevel::O3);
  if (!Steps.empty())
    for (const Technique *T : techniques())
      T->siteCleanedUp(S, F);

  const BlockRuns Runs = runsOfCopy(F, S.PB, Marked);
  double Cost = 0.0;
  for (BasicBlock &BB : F) {
    const double Count = Runs.lookup(&BB);
    for (Instruction &I : BB) {
      if (isa<PseudoProbeInst>(I))
        continue;
      Expected<double> Price = instructionCost(S.get<CostModelState>(), &I);
      if (Price) {
        Cost += *Price * Count;
        continue;
      }
      auto *Call = dyn_cast<CallBase>(&I);
      const std::pair<unsigned, const Value *> Kind(
          I.getOpcode(), Call ? Call->getCalledOperand() : nullptr);
      if (Steps.empty() && !isOptimizable(I))
        Unpriced.insert(Kind);
      if (!Unpriced.contains(Kind))
        return Price.takeError();
      consumeError(Price.takeError());
    }
  }
  return Cost;
}

Expected<double> SitePricer::costWith(ArrayRef<SolutionStep> Steps) {
  std::vector<std::pair<const OptimizationUnit *, size_t>> Key;
  for (const SolutionStep &Step : Steps)
    Key.push_back({Step.unit, Step.candidateIndex});
  if (auto It = Prices.find(Key); It != Prices.end())
    return It->second;
  Expected<double> Cost = price(Steps);
  if (Cost)
    Prices[Key] = *Cost;
  return Cost;
}

Expected<std::optional<double>>
SitePricer::costDelta(ArrayRef<SolutionStep> Steps) {
  double Measured = 0.0;
  SmallVector<SolutionStep> InCopy;
  for (const SolutionStep &Step : stepsToApply(Steps)) {
    if (unitOf(Step).materializesInCopy()) {
      InCopy.push_back(Step);
      continue;
    }
    if (!Step.unit->pricedAlone())
      return std::nullopt;
    Measured += Step.unit->costDelta(Step.candidateIndex, {});
  }
  // The copy as written first: it finds the operations no price needs.
  Expected<double> Written = costWith({});
  if (!Written)
    return Written.takeError();
  Expected<double> Applied = costWith(InCopy);
  if (!Applied)
    return Applied.takeError();
  return Measured + *Applied - *Written;
}

} // namespace poseidon
