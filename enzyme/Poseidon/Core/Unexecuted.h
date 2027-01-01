//===- Unexecuted.h - code the profiling run never executed ---------------===//
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef POSEIDON_CORE_UNEXECUTED_H
#define POSEIDON_CORE_UNEXECUTED_H

#include "llvm/ADT/SmallPtrSet.h"

namespace llvm {
class BasicBlock;
class Function;
} // namespace llvm

namespace poseidon {

using BlockSet = llvm::SmallPtrSet<const llvm::BasicBlock *, 16>;

/// Gives the branches of `F` into code the profiling run never executed the
/// weight 0, and `F` the entry count `Runs` if it has none, as LLVM's
/// profile-guided optimization does: its passes then keep that code, which
/// stays as written, off the paths the run took. `Never` holds the blocks known
/// not to have run, `Ran` those known to have; the others follow from the
/// branches. unexecutedBlocks finds the blocks until forgetUnexecuted.
void markUnexecuted(llvm::Function &F, BlockSet Never, const BlockSet &Ran,
                    uint64_t Runs);

/// Gives the callers of `F` that have no entry count the one markUnexecuted
/// gave `F`, if it did: LLVM reads the weights only in a function that has one,
/// and inlining does not hand it on.
void shareEntryCount(llvm::Function &F);

/// The blocks of `F` that markUnexecuted found never to have run.
BlockSet unexecutedBlocks(const llvm::Function &F);

/// Removes from `F` what unexecutedBlocks reads.
void forgetUnexecuted(llvm::Function &F);

} // namespace poseidon
#endif // POSEIDON_CORE_UNEXECUTED_H
