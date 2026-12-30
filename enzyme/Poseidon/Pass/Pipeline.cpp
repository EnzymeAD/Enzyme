//===- Pipeline.cpp - Poseidon passes -------------------------------------===//
//
//                             Enzyme Project
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Core/Subgraph.h"
#include "Model/CostTable.h"
#include "PassUtils.h"
#include "Sites/Annotations.h"
#include "Sites/CallSites.h"
#include "Utils.h"

#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/CallingConv.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/InstrTypes.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/Regex.h"
#include "llvm/Support/raw_ostream.h"

#include <optional>
#include <string>
#include <utility>

using namespace llvm;

static cl::opt<std::string> PoseidonKernels(
    "poseidon-kernels", cl::init(""), cl::Hidden, cl::value_desc("regex"),
    cl::desc("Optimize the GPU kernels whose names match this regular "
             "expression, as if they were marked poseidon_optimize"));

static cl::opt<bool> PoseidonPrint(
    "poseidon-print", cl::init(false), cl::Hidden,
    cl::desc("Print the floating-point operations Poseidon looks at"));

static cl::opt<std::string> PoseidonCostModel(
    "poseidon-cost-model", cl::init(""), cl::Hidden, cl::value_desc("csv"),
    cl::desc("Table with the measured cost of each floating-point operation"));

/// Returns the kernels defined in `M` that -poseidon-kernels selects.
static SmallVector<Function *> getSelectedKernels(Module &M) {
  SmallVector<Function *> Kernels;
  if (PoseidonKernels.empty())
    return Kernels;
  Regex Pattern(PoseidonKernels);
  std::string Message;
  if (!Pattern.isValid(Message)) {
    EmitFailure("InvalidRegex", M, "invalid regular expression '",
                PoseidonKernels, "' in -poseidon-kernels: ", Message);
    return Kernels;
  }
  for (Function &F : M) {
    bool IsKernel = F.getCallingConv() == CallingConv::PTX_Kernel ||
                    F.getCallingConv() == CallingConv::AMDGPU_KERNEL;
    if (IsKernel && !F.isDeclaration() && Pattern.match(F.getName()))
      Kernels.push_back(&F);
  }
  return Kernels;
}

/// Prints the subgraphs of `F`, with their costs if there is a cost table.
static void printSubgraphs(Function &F,
                           const std::optional<poseidon::CostTable> &Costs) {
  errs() << "Poseidon: subgraphs of " << F.getName() << '\n';
  for (const poseidon::Subgraph &S : poseidon::findSubgraphs(F)) {
    S.print(errs());
    if (!Costs)
      continue;
    double Total = 0;
    for (Instruction *I : S.Operations) {
      Expected<double> Cost = Costs->getCost(*I);
      if (!Cost) {
        std::string Message = toString(Cost.takeError());
        EmitFailure("NoCost", I->getDebugLoc(), I, Message);
        return;
      }
      Total += *Cost;
    }
    errs() << "  cost: " << format("%g", Total) << '\n';
  }
}

class PoseidonNewPM final : public PassParent<PoseidonNewPM> {
  friend PassParent<PoseidonNewPM>;

private:
  static AnalysisKey Key;

public:
  using Result = PreservedAnalyses;
  PoseidonNewPM() {}

  Result run(Module &M, ModuleAnalysisManager &MAM) {
    SetVector<Function *> Functions = poseidon::getMarkedFunctions(M);
    for (Function *F : Functions)
      EmitWarningAlways("PoseidonNotOptimized", *F,
                        "this function is marked poseidon_optimize, but "
                        "Poseidon does not optimize anything yet; it is left "
                        "as written");
    for (Function *F : getSelectedKernels(M))
      if (Functions.insert(F))
        EmitWarningAlways("PoseidonNotOptimized", *F,
                          "this kernel is selected by -poseidon-kernels, but "
                          "Poseidon does not optimize anything yet; it is left "
                          "as written");
    SmallVector<CallBase *> Calls = poseidon::lowerMarkedCalls(M);
    for (CallBase *CB : Calls) {
      EmitWarningAlways("PoseidonNotOptimized", *CB,
                        "this call is marked __poseidon_optimize, but "
                        "Poseidon does not optimize anything yet; it is left "
                        "as written");
      Functions.insert(CB->getCalledFunction());
    }

    std::optional<poseidon::CostTable> Costs;
    if (!PoseidonCostModel.empty()) {
      Expected<poseidon::CostTable> Table =
          poseidon::CostTable::read(PoseidonCostModel);
      if (Table) {
        Costs = std::move(*Table);
      } else {
        std::string Message = toString(Table.takeError());
        EmitFailure("InvalidCostModel", M, Message);
      }
    }

    if (PoseidonPrint)
      for (Function *F : Functions)
        printSubgraphs(*F, Costs);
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
