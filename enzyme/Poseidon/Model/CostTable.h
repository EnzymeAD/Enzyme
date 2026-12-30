//===- CostTable.h - Measured cost of floating-point operations -*- C++ -*-===//
//
//                             Enzyme Project
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef POSEIDON_MODEL_COSTTABLE_H
#define POSEIDON_MODEL_COSTTABLE_H

#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"

#include <string>

namespace llvm {
class Instruction;
} // namespace llvm

namespace poseidon {

/// The cost of floating-point operations as measured on one device.
class CostTable {
public:
  /// Reads the table in `File`. Each line `<operation>,<type>,<cost>`, such as
  /// `fadd,double,1.5`, gives the cost of an operation in a type. Lines that
  /// start with `#` are comments.
  static llvm::Expected<CostTable> read(llvm::StringRef File);

  /// Returns the cost of `I`, an operation of a subgraph, or an error if the
  /// table does not have it.
  llvm::Expected<double> getCost(const llvm::Instruction &I) const;

private:
  std::string File;
  /// The costs by `<operation>,<type>`.
  llvm::StringMap<double> Costs;
};

} // namespace poseidon

#endif // POSEIDON_MODEL_COSTTABLE_H
