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
#include "Sites/CallSites.h"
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
    SmallVector<CallBase *> Calls = poseidon::lowerMarkedCalls(M);
    for (CallBase *CB : Calls)
      EmitWarningAlways("PoseidonNotOptimized", *CB,
                        "this call is marked __poseidon_optimize, but "
                        "Poseidon does not optimize anything yet; it is left "
                        "as written");
    return Calls.empty() ? PreservedAnalyses::all() : PreservedAnalyses::none();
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
