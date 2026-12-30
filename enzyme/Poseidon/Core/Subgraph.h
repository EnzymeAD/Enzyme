//===- Subgraph.h - Connected floating-point operations ---------*- C++ -*-===//
//
//                             Enzyme Project
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef POSEIDON_CORE_SUBGRAPH_H
#define POSEIDON_CORE_SUBGRAPH_H

#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"

namespace llvm {
class Function;
class Instruction;
class Value;
class raw_ostream;
} // namespace llvm

namespace poseidon {

/// Floating-point operations of a function that are connected through their
/// operands.
struct Subgraph {
  /// The operations, in the order they have in the function.
  llvm::SmallVector<llvm::Instruction *> Operations;
  /// The values the operations read from outside the subgraph. Constants are
  /// left out.
  llvm::SetVector<llvm::Value *> Inputs;
  /// The operations whose values are used outside the subgraph.
  llvm::SmallVector<llvm::Instruction *> Outputs;

  void print(llvm::raw_ostream &OS) const;
};

/// Splits the `float` and `double` arithmetic and math calls of `F` into
/// subgraphs, in the order of their first operations.
llvm::SmallVector<Subgraph> findSubgraphs(llvm::Function &F);

} // namespace poseidon

#endif // POSEIDON_CORE_SUBGRAPH_H
