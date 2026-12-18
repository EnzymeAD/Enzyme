//===- Chains.cpp - Chains of elementwise floating-point ops --------------===//
//
// Part of the Poseidon Project, under the Apache License v2.0 with LLVM
// Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Chains.h"

#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Matchers.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/Support/FormatVariadic.h"

using namespace mlir;
using namespace mlir::poseidon;

ChainOpTable::ChainOpTable(MLIRContext *context) {
  for (Dialect *dialect : context->getLoadedDialects()) {
    auto *vocabulary =
        dialect->getRegisteredInterface<FPCoreDialectInterface>();
    if (!vocabulary)
      continue;
    vocabularies.push_back(vocabulary);
    for (const FPCoreOp &op : vocabulary->getOps())
      byName.try_emplace(OperationName(op.opName, context),
                         ChainOp{&op, vocabulary});
  }
}

std::optional<std::pair<FPCoreReduce, const FPCoreDialectInterface *>>
ChainOpTable::matchReduce(Operation *op) const {
  for (const FPCoreDialectInterface *vocabulary : vocabularies)
    if (std::optional<FPCoreReduce> reduce = vocabulary->matchReduce(op))
      return std::make_pair(std::move(*reduce), vocabulary);
  return std::nullopt;
}

std::optional<std::pair<Value, const FPCoreDialectInterface *>>
ChainOpTable::matchWindowSum(Operation *op) const {
  for (const FPCoreDialectInterface *vocabulary : vocabularies)
    if (Value summed = vocabulary->matchWindowSum(op))
      return std::make_pair(summed, vocabulary);
  return std::nullopt;
}

const FPCoreDialectInterface *
ChainOpTable::contractionVocabulary(Operation *op) const {
  for (const FPCoreDialectInterface *vocabulary : vocabularies)
    if (vocabulary->isContraction(op))
      return vocabulary;
  return nullptr;
}

std::optional<std::pair<SmallVector<unsigned>, const FPCoreDialectInterface *>>
ChainOpTable::carriedOperands(Operation *op) const {
  for (const FPCoreDialectInterface *vocabulary : vocabularies) {
    SmallVector<unsigned> carried = vocabulary->getCarriedOperands(op);
    if (!carried.empty())
      return std::make_pair(std::move(carried), vocabulary);
  }
  return std::nullopt;
}

const FPCoreOp *
mlir::poseidon::lookupFPCoreOp(const FPCoreDialectInterface &vocabulary,
                               MLIRContext *context, StringRef fpcore,
                               unsigned arity) {
  const FPCoreOp *op =
      llvm::find_if(vocabulary.getOps(), [&](const FPCoreOp &op) {
        return op.fpcore == fpcore && op.arity == arity;
      });
  if (op == vocabulary.getOps().end() ||
      !OperationName(op->opName, context).isRegistered())
    return nullptr;
  return op;
}

Value mlir::poseidon::buildFPCoreOp(OpBuilder &builder, Location loc,
                                    const FPCoreOp &op, ValueRange operands) {
  OperationState state(loc, op.opName);
  state.addOperands(operands);
  state.addTypes(operands.front().getType());
  return builder.create(state)->getResult(0);
}

std::optional<APFloat> mlir::poseidon::splatValue(Value value) {
  DenseFPElementsAttr dense;
  if (!matchPattern(value, m_Constant(&dense)) || !dense.isSplat())
    return std::nullopt;
  return dense.getSplatValue<APFloat>();
}

// A tensor of static shape, which a literal can be built in, of f32 or f64:
// the precisions Herbie searches in.
static bool isF32OrF64Tensor(Type type) {
  auto tensor = dyn_cast<RankedTensorType>(type);
  return tensor && tensor.hasStaticShape() &&
         (tensor.getElementType().isF32() || tensor.getElementType().isF64());
}

static bool isChainOp(const ChainOpTable &table, Operation *op) {
  return table.forOp(op).op &&
         llvm::all_of(op->getOperandTypes(), isF32OrF64Tensor) &&
         llvm::all_of(op->getResultTypes(), isF32OrF64Tensor);
}

static SmallVector<Chain> findChains(Block &block, const ChainOpTable &table) {
  SmallVector<Chain> chains;
  llvm::SmallPtrSet<Operation *, 32> assigned;
  for (Operation &start : block) {
    if (!isChainOp(table, &start) || assigned.contains(&start))
      continue;

    // Everything reachable from `start` through def-use edges between chain
    // ops of this block, in either direction.
    llvm::SetVector<Operation *> found;
    SmallVector<Operation *> worklist = {&start};
    while (!worklist.empty()) {
      Operation *op = worklist.pop_back_val();
      if (!found.insert(op))
        continue;
      for (Value operand : op->getOperands())
        if (Operation *def = operand.getDefiningOp())
          if (def->getBlock() == &block && isChainOp(table, def))
            worklist.push_back(def);
      for (Operation *user : op->getUsers())
        if (user->getBlock() == &block && isChainOp(table, user))
          worklist.push_back(user);
    }
    assigned.insert(found.begin(), found.end());

    // In block order, so that the inputs are numbered the same way however
    // the chain was discovered.
    SmallVector<Operation *> sorted = found.takeVector();
    llvm::sort(sorted, [](Operation *a, Operation *b) {
      return a->isBeforeInBlock(b);
    });
    chains.push_back(mlir::poseidon::makeChain(sorted));
  }
  return chains;
}

Chain mlir::poseidon::makeChain(ArrayRef<Operation *> ops) {
  Chain chain;
  chain.ops.insert(ops.begin(), ops.end());
  for (Operation *op : chain.ops) {
    for (Value operand : op->getOperands()) {
      Operation *def = operand.getDefiningOp();
      if (def && chain.ops.contains(def))
        continue;
      if (!splatValue(operand))
        chain.inputs.try_emplace(operand, chain.inputs.size());
    }
    for (Value result : op->getResults())
      if (llvm::any_of(result.getUsers(), [&](Operation *user) {
            return !chain.ops.contains(user);
          }))
        chain.outputs.push_back(result);
  }
  return chain;
}

SmallVector<Chain> mlir::poseidon::findChains(func::FuncOp func,
                                              const ChainOpTable &table,
                                              unsigned minOps) {
  SmallVector<Chain> chains;
  func.walk([&](Block *block) {
    for (Chain &chain : ::findChains(*block, table))
      if (chain.ops.size() >= minOps && !chain.outputs.empty())
        chains.push_back(std::move(chain));
  });
  return chains;
}

std::string mlir::poseidon::coreName(func::FuncOp func, unsigned index) {
  return llvm::formatv("{0}/{1}", func.getSymName(), index).str();
}
