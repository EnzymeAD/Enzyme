//===- CostTable.cpp - Measured cost of floating-point operations ---------===//
//
//                             Enzyme Project
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Model/CostTable.h"
#include "TypeAnalysis/TypeAnalysis.h"
#include "Utils.h"

#include "llvm/ADT/Twine.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Intrinsics.h"
#include "llvm/Support/ErrorOr.h"
#include "llvm/Support/LineIterator.h"
#include "llvm/Support/MemoryBuffer.h"

#include <cmath>
#include <memory>

using namespace llvm;

/// Returns the name of the operation `I` in a cost table. For a call it is the
/// name of the intrinsic or math function, without the prefix of CUDA or HIP
/// and the suffix for its type: `sin` for `sinf`, `__nv_sinf` and
/// `__ocml_sin_f32`.
static StringRef getOperationName(const Instruction &I) {
  auto *CI = dyn_cast<CallInst>(&I);
  if (!CI)
    return I.getOpcodeName();
  if (Intrinsic::ID ID = CI->getIntrinsicID()) {
    StringRef Name = Intrinsic::getBaseName(ID);
    Name.consume_front("llvm.");
    return Name;
  }
  StringRef Name = getFuncNameFromCall(CI);
  if (Name.consume_front("__ocml_")) {
    Name.consume_back(I.getType()->isFloatTy() ? "_f32" : "_f64");
    return Name;
  }
  Name.consume_front("__nv_");
  // The last letter of `erf` is no suffix.
  if (I.getType()->isFloatTy() && !LIBM_FUNCTIONS.count(Name))
    Name.consume_back("f");
  return Name;
}

Expected<poseidon::CostTable> poseidon::CostTable::read(StringRef File) {
  ErrorOr<std::unique_ptr<MemoryBuffer>> Buffer = MemoryBuffer::getFile(File);
  if (!Buffer)
    return createFileError(File, Buffer.getError());

  CostTable Table;
  Table.File = File.str();
  for (line_iterator Line(**Buffer, /*SkipBlanks=*/true, '#');
       !Line.is_at_end(); ++Line) {
    auto [Row, Number] = Line->rsplit(',');
    double Cost;
    if (Row.count(',') != 1 || Number.getAsDouble(Cost) ||
        !std::isfinite(Cost) || Cost < 0)
      return createFileError(
          File, Line.line_number(),
          createStringError(inconvertibleErrorCode(),
                            "expected <operation>,<type>,<cost>, found '" +
                                *Line + "'"));
    if (!Table.Costs.try_emplace(Row, Cost).second)
      return createFileError(File, Line.line_number(),
                             createStringError(inconvertibleErrorCode(),
                                               "second cost for " + Row));
  }
  return Table;
}

Expected<double> poseidon::CostTable::getCost(const Instruction &I) const {
  StringRef Type = I.getType()->isFloatTy() ? "float" : "double";
  std::string Row = (getOperationName(I) + "," + Type).str();
  auto It = Costs.find(Row);
  if (It == Costs.end())
    return createFileError(File, createStringError(inconvertibleErrorCode(),
                                                   "no cost for " + Row));
  return It->second;
}
