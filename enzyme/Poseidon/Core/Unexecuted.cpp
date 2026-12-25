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
#include "llvm/ADT/StringRef.h"
#include "llvm/IR/CFG.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/ProfDataUtils.h"

using namespace llvm;

namespace poseidon {

// On the terminator of a block that never ran. A branch weight of 0 does not
// say so: the program can bring its own.
static constexpr StringLiteral kUnexecuted = "poseidon.unexecuted";

// The blocks reached from the entry of `F` through blocks `Runs` admits.
static BlockSet reached(const Function &F,
                        function_ref<bool(const BasicBlock &)> Runs) {
  BlockSet Found;
  SmallVector<const BasicBlock *, 16> Work{&F.getEntryBlock()};
  Found.insert(Work.front());
  while (!Work.empty())
    for (const BasicBlock *Next : successors(Work.pop_back_val()))
      if (Runs(*Next) && Found.insert(Next).second)
        Work.push_back(Next);
  return Found;
}

void markUnexecuted(Function &F, BlockSet Never, const BlockSet &Ran,
                    uint64_t Runs) {
  if (Never.empty())
    return;
  for (bool Grew = true; Grew;) {
    Grew = false;
    const BlockSet Reached =
        reached(F, [&](const BasicBlock &BB) { return !Never.contains(&BB); });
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
    if (Never.contains(&BB))
      T.setMetadata(kUnexecuted, MDNode::get(F.getContext(), {}));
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
  const BlockSet Reached = reached(F, [](const BasicBlock &BB) {
    return !BB.getTerminator()->hasMetadata(kUnexecuted);
  });
  BlockSet Never;
  for (const BasicBlock &BB : F)
    if (!Reached.contains(&BB))
      Never.insert(&BB);
  return Never;
}

void forgetUnexecuted(Function &F) {
  for (BasicBlock &BB : F)
    BB.getTerminator()->setMetadata(kUnexecuted, nullptr);
}

} // namespace poseidon
