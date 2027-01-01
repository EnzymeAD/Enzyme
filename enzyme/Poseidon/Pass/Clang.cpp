//===- Clang.cpp - what a profile action sets in a compile from source ----===//
//
//                             Enzyme Project
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The one call Enzyme's clang plugin makes into Poseidon. LLVMEnzyme and
// LLDEnzyme hold this file too and link no clang, so it uses clang's headers
// alone.
//
//===----------------------------------------------------------------------===//

#include "Support/Options.h"
#include "Targets/MathLibrary.h"

#include "clang/Basic/LangOptions.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/TargetParser/Triple.h"

using namespace llvm;
using clang::LangOptions;

extern cl::opt<bool> EnzymeLTOPreLink;

// Prepares a compile with a profile action before it parses, and returns the
// source to parse ahead of the program. Any other compile is left alone.
StringRef preparePoseidonCompile(LangOptions &LangOpts, const Triple &T) {
  const poseidon::ProfilingOptions Profiling =
      poseidon::readOptions().Profiling;
  if (!Profiling.profileAction() || !LangOpts.CUDA)
    return "";

  // Error-free transformations survive only if nothing is fused across
  // statements, which CUDA and HIP allow by default. -ffast-math is left for
  // the pass to refuse.
  const LangOptions::FPModeKind Default =
      LangOpts.HIP ? LangOptions::FPM_FastHonorPragmas : LangOptions::FPM_Fast;
  if (LangOpts.getDefaultFPContractMode() == Default &&
      !LangOpts.AllowFPReassoc)
    LangOpts.setDefaultFPContractMode(LangOptions::FPM_On);
  if (!LangOpts.CUDAIsDevice)
    return "";

  // A HIP device compile is an LTO pre-link compile, where Enzyme leaves
  // derivatives to a device link that loads no plugin.
  if (LangOpts.HIP && Profiling.generatesProfile() &&
      !EnzymeLTOPreLink.getNumOccurrences())
    EnzymeLTOPreLink = true;
  return poseidon::deviceMathKeeper(T);
}
