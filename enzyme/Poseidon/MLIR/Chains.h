//===- Chains.h - Chains of elementwise floating-point ops ----------------===//
//
// Part of the Poseidon Project, under the Apache License v2.0 with LLVM
// Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The chains poseidon-rewrite writes as FPCore, and the names of their cores,
// which poseidon-profile names the same way.
//
//===----------------------------------------------------------------------===//

#ifndef POSEIDON_MLIR_CHAINS_H
#define POSEIDON_MLIR_CHAINS_H

#include "FPCoreInterface.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Operation.h"

#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SetVector.h"

#include <optional>
#include <string>

namespace mlir::poseidon {

// A chain op's entry in its vocabulary, and the vocabulary. Both are null for
// an op that is not part of a chain.
struct ChainOp {
  const FPCoreOp *op = nullptr;
  const FPCoreDialectInterface *vocabulary = nullptr;
};

// The ops of the vocabularies of the context's loaded dialects, by name.
class ChainOpTable {
public:
  explicit ChainOpTable(MLIRContext *context);

  ChainOp forOp(Operation *op) const { return byName.lookup(op->getName()); }

  // The reduction `op` computes, as the first vocabulary that recognizes it
  // reads it, and that vocabulary.
  std::optional<std::pair<FPCoreReduce, const FPCoreDialectInterface *>>
  matchReduce(Operation *op) const;

  // The tensor `op` sums windows of, as the first vocabulary that recognizes
  // it reads it, and that vocabulary.
  std::optional<std::pair<Value, const FPCoreDialectInterface *>>
  matchWindowSum(Operation *op) const;

  // The first vocabulary that reads `op` as a contraction, or null.
  const FPCoreDialectInterface *contractionVocabulary(Operation *op) const;

  // The operands `op` carries without rounding, as the first vocabulary that
  // recognizes it reads them, and that vocabulary; none for another op.
  std::optional<
      std::pair<SmallVector<unsigned>, const FPCoreDialectInterface *>>
  carriedOperands(Operation *op) const;

private:
  llvm::DenseMap<OperationName, ChainOp> byName;
  SmallVector<const FPCoreDialectInterface *> vocabularies;
};

// The op of `vocabulary` that computes `fpcore` of `arity` operands, or null
// when there is none, or its dialect is not loaded.
const FPCoreOp *lookupFPCoreOp(const FPCoreDialectInterface &vocabulary,
                               MLIRContext *context, StringRef fpcore,
                               unsigned arity);

// Builds `op` of `operands`, with one result of their type.
Value buildFPCoreOp(OpBuilder &builder, Location loc, const FPCoreOp &op,
                    ValueRange operands);

// The element of a tensor whose elements are all the same float. Such a
// tensor is written into the FPCore as a number instead of becoming an input.
std::optional<llvm::APFloat> splatValue(Value value);

// A connected group of chain ops in one block, connected through the values
// they pass each other.
struct Chain {
  // In block order.
  llvm::SetVector<Operation *> ops;
  // The values the chain reads from outside it, in first-use order, each with
  // its position: input i is the FPCore variable xi. Splat constants are not
  // inputs.
  llvm::MapVector<Value, unsigned> inputs;
  // The chain's results that something outside the chain uses: each is
  // written as its own FPCore and is what a rewrite replaces.
  SmallVector<Value> outputs;
};

// The chain of `ops`, in block order: its inputs and outputs.
Chain makeChain(ArrayRef<Operation *> ops);

// The chains of `func` of at least `minOps` ops with a result used outside the
// chain; by default those a rewrite can improve.
SmallVector<Chain> findChains(func::FuncOp func, const ChainOpTable &table,
                              unsigned minOps = 2);

// The name of the core of the `index`th output of `func`'s chains, counted
// chain by chain in the order findChains returns them.
std::string coreName(func::FuncOp func, unsigned index);

} // namespace mlir::poseidon

#endif // POSEIDON_MLIR_CHAINS_H
