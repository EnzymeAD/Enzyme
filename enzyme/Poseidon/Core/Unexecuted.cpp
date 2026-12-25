//===- Unexecuted.cpp - code the profiling run never executed -------------===//
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Core/Unexecuted.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/CFG.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/ProfDataUtils.h"

using namespace llvm;

namespace poseidon {

// The blocks reached from the entry of `F` through the edges `Taken` admits,
// each given by its branch and successor number.
static BlockSet
reached(const Function &F,
        function_ref<bool(const Instruction &, unsigned)> Taken) {
  BlockSet Found;
  SmallVector<const BasicBlock *, 16> Work{&F.getEntryBlock()};
  Found.insert(Work.front());
  while (!Work.empty()) {
    const Instruction &T = *Work.pop_back_val()->getTerminator();
    for (unsigned i = 0, e = T.getNumSuccessors(); i != e; ++i)
      if (Taken(T, i) && Found.insert(T.getSuccessor(i)).second)
        Work.push_back(T.getSuccessor(i));
  }
  return Found;
}

void markUnexecuted(Function &F, BlockSet Never, const BlockSet &Ran,
                    uint64_t Runs) {
  if (Never.empty())
    return;
  for (bool Grew = true; Grew;) {
    Grew = false;
    const BlockSet Reached = reached(F, [&](const Instruction &T, unsigned i) {
      return !Never.contains(T.getSuccessor(i));
    });
    for (const BasicBlock &BB : F) {
      if (BB.isEntryBlock() || Ran.contains(&BB) || Never.contains(&BB))
        continue;
      if (!Reached.contains(&BB) ||
          (!succ_empty(&BB) && all_of(successors(&BB), [&](auto *Next) {
            return Never.contains(Next);
          })))
        Grew |= Never.insert(&BB).second;
    }
  }

  for (BasicBlock &BB : F) {
    Instruction &T = *BB.getTerminator();
    const unsigned N = T.getNumSuccessors();
    if (N < 2 ||
        isa<InvokeInst, IndirectBrInst, CallBrInst, CatchSwitchInst>(T))
      continue;
    SmallVector<uint32_t, 4> Weights;
    if (!extractBranchWeights(T, Weights))
      Weights.assign(N, 1);
    unsigned Dropped = 0;
    for (unsigned i = 0; i != N; ++i)
      if (Never.contains(T.getSuccessor(i))) {
        Weights[i] = 0;
        ++Dropped;
      }
    if (Dropped == 0 || Dropped == N)
      continue;
    if (all_of(Weights, [](uint32_t W) { return W == 0; }))
      for (unsigned i = 0; i != N; ++i)
        Weights[i] = !Never.contains(T.getSuccessor(i));
    setBranchWeights(T, Weights, /*IsExpected=*/false);
  }
  if (!F.hasProfileData())
    F.setEntryCount(Runs);
}

void shareEntryCount(Function &F) {
  if (!F.hasProfileData())
    return;
  for (User *U : F.users())
    if (auto *Call = dyn_cast<CallBase>(U);
        Call && !Call->getFunction()->hasProfileData())
      Call->getFunction()->setMetadata(LLVMContext::MD_prof,
                                       F.getMetadata(LLVMContext::MD_prof));
}

BlockSet unexecutedBlocks(const Function &F) {
  const BlockSet Reached = reached(F, [](const Instruction &T, unsigned i) {
    SmallVector<uint32_t, 4> Weights;
    return !extractBranchWeights(T, Weights) || Weights[i] != 0;
  });
  BlockSet Never;
  for (const BasicBlock &BB : F)
    if (!Reached.contains(&BB))
      Never.insert(&BB);
  return Never;
}

} // namespace poseidon
