//=- SkipZeroAdjointLoops.h - Skip loops that only add zero adjoints =========//
//
//                             Enzyme Project
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// If using this code in an academic setting, please cite the following:
// @incollection{enzymeNeurips,
// title = {Instead of Rewriting Foreign Code for Machine Learning,
//          Automatically Synthesize Fast Gradients},
// author = {Moses, William S. and Churavy, Valentin},
// booktitle = {Advances in Neural Information Processing Systems 33},
// year = {2020},
// note = {To appear in},
// }
//
//===----------------------------------------------------------------------===//
//
// This file declares a transformation that guards a loop whose only effect is
// to accumulate values into memory (`*p = *p + t`), when every accumulated
// value `t` is zero whenever one loop-invariant condition holds. The loop is
// then skipped when that condition holds.
//
// The typical source is the reverse pass of a `min`/`max` or another select:
// the adjoint of the operand that was not chosen is `select(c, x, 0)`, and
// without the guard the whole reverse of the computation that produced that
// operand runs with a zero adjoint.
//
//===----------------------------------------------------------------------===//

#ifndef ENZYME_SKIP_ZERO_ADJOINT_LOOPS_H
#define ENZYME_SKIP_ZERO_ADJOINT_LOOPS_H

#include "PassUtils.h"
#include "llvm/IR/PassManager.h"
#include "llvm/Support/CommandLine.h"

namespace llvm {
class Function;
class LoopInfo;
class ScalarEvolution;
} // namespace llvm

extern llvm::cl::opt<bool> EnzymeSkipZeroAdjointLoops;

/// Guard the loops of \p F that only accumulate zero when a loop-invariant
/// condition holds. Returns true if \p F was changed.
bool skipZeroAdjointLoops(llvm::Function &F, llvm::LoopInfo &LI,
                          llvm::ScalarEvolution &SE);

class SkipZeroAdjointLoopsNewPM final
    : public PassParent<SkipZeroAdjointLoopsNewPM> {
  friend PassParent<SkipZeroAdjointLoopsNewPM>;

private:
  static llvm::AnalysisKey Key;

public:
  using Result = llvm::PreservedAnalyses;
  SkipZeroAdjointLoopsNewPM() {}

  Result run(llvm::Function &F, llvm::FunctionAnalysisManager &FAM);

  static bool isRequired() { return true; }
};

#endif // ENZYME_SKIP_ZERO_ADJOINT_LOOPS_H
