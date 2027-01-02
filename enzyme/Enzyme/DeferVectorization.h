//===- DeferVectorization.h - Keep full LTO pre-link loops scalar ---------===//
//
//                             Enzyme Project
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Under full LTO, Enzyme differentiates at link time, but the pre-link
// pipeline is the complete per-module pipeline, so the loops Enzyme later
// differentiates arrive vectorized and unrolled. Enzyme then caches every
// vector body, remainder and prologue on its own. The ThinLTO pre-link
// pipeline stops before these transforms, and the post-link pipelines of both
// run them again after Enzyme.
//
// The Hold step makes the rest of a full LTO pre-link leave the loops scalar:
// it marks each function noimplicitfloat, which the loop and SLP vectorizers
// respect, and each loop llvm.loop.unroll.disable. The Release step at link
// time, before Enzyme, removes exactly what Hold added.
//
//===----------------------------------------------------------------------===//

#ifndef ENZYME_DEFER_VECTORIZATION_H
#define ENZYME_DEFER_VECTORIZATION_H

#include "PassUtils.h"
#include "llvm/Config/llvm-config.h"
#include "llvm/IR/PassManager.h"

// Enzyme defers differentiation to the LTO post-link from LLVM 20 on.
#if LLVM_VERSION_MAJOR >= 20

/// Keeps vectorization and unrolling out of a full LTO pre-link and restores
/// them at link time.
class EnzymeDeferVectorizationPass final
    : public PassParent<EnzymeDeferVectorizationPass> {
  friend PassParent<EnzymeDeferVectorizationPass>;

public:
  enum class Step {
    /// In the full LTO pre-link, before the vectorizers and the unroller.
    Hold,
    /// In the full LTO post-link, before Enzyme.
    Release,
  };

private:
  Step S;
  static llvm::AnalysisKey Key;

public:
  explicit EnzymeDeferVectorizationPass(Step S) : S(S) {}
  llvm::PreservedAnalyses run(llvm::Module &M, llvm::ModuleAnalysisManager &);
};

#endif // LLVM_VERSION_MAJOR >= 20

#endif // ENZYME_DEFER_VECTORIZATION_H
