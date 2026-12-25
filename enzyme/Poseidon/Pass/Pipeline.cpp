//===- Pipeline.cpp - Poseidon passes -------------------------------------===//
//
//                             Enzyme Project
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "PassUtils.h"
#include "Sites/Annotations.h"
#include "Utils.h"

using namespace llvm;

class PoseidonNewPM final : public PassParent<PoseidonNewPM> {
  friend PassParent<PoseidonNewPM>;

private:
  static AnalysisKey Key;

public:
  using Result = PreservedAnalyses;
  PoseidonNewPM() {}

  Result run(Module &M, ModuleAnalysisManager &MAM) {
    for (Function *F : poseidon::getMarkedFunctions(M))
      EmitWarningAlways("PoseidonNotOptimized", *F,
                        "this function is marked poseidon_optimize, but "
                        "Poseidon does not optimize anything yet; it is left "
                        "as written");
    return PreservedAnalyses::all();
  }

  static bool isRequired() { return true; }
};

AnalysisKey PoseidonNewPM::Key;

bool registerPoseidonPass(StringRef Name, ModulePassManager &MPM) {
  if (Name == "poseidon") {
    MPM.addPass(PoseidonNewPM());
    return true;
  }
  return false;
}
