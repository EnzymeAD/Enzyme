//===- FPCoreInterface.h - Dialect vocabulary of poseidon-rewrite ---------===//
//
// Part of the Poseidon Project, under the Apache License v2.0 with LLVM
// Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// What poseidon-rewrite needs from a dialect: which of its ops compute an
// FPCore operator on each element of their tensors, how to build the
// constants, conditions and selects of a rewrite, and how poseidon-profile
// reduces a tensor to its range and sums. Attached to a dialect from outside
// it, with DialectRegistry::addExtension.
//
//===----------------------------------------------------------------------===//

#ifndef POSEIDON_MLIR_FPCOREINTERFACE_H
#define POSEIDON_MLIR_FPCOREINTERFACE_H

#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectInterface.h"

#include "llvm/ADT/APFloat.h"

namespace mlir {
class DialectRegistry;

namespace poseidon {

// An elementwise op and the FPCore operator it applies to each element of its
// operands, which are all of its result's tensor type. An operator may have
// ops of several arities, as - has.
struct FPCoreOp {
  StringRef opName;
  StringRef fpcore;
  unsigned arity;
};

// A comparison of an FPCore condition. The ordered ones are false when either
// side is NaN, as in C; NE is true then.
enum class FPCoreComparison { LT, LE, GT, GE, EQ, NE };

enum class FPCoreReduction { Min, Max, Sum };

// The value a reduction starts from.
inline llvm::APFloat reductionIdentity(FPCoreReduction reduction,
                                       const llvm::fltSemantics &semantics) {
  if (reduction == FPCoreReduction::Sum)
    return llvm::APFloat::getZero(semantics);
  return llvm::APFloat::getInf(semantics,
                               /*Negative=*/reduction == FPCoreReduction::Max);
}

class FPCoreDialectInterface
    : public DialectInterface::Base<FPCoreDialectInterface> {
public:
  FPCoreDialectInterface(Dialect *dialect) : Base(dialect) {}

  // The ops a chain is made of and a rewrite is built from. An op may be of
  // another dialect, where one vocabulary spans several. An op is listed only
  // if it computes the FPCore operator exactly, NaNs included.
  virtual ArrayRef<FPCoreOp> getOps() const = 0;

  virtual Value buildConstant(OpBuilder &builder, Location loc,
                              DenseElementsAttr value) const = 0;

  // Elementwise operations on tensors of one shape; conditions are tensors of
  // i1.
  virtual Value buildCompare(OpBuilder &builder, Location loc,
                             FPCoreComparison predicate, Value lhs,
                             Value rhs) const = 0;
  virtual Value buildAnd(OpBuilder &builder, Location loc, Value lhs,
                         Value rhs) const = 0;
  virtual Value buildOr(OpBuilder &builder, Location loc, Value lhs,
                        Value rhs) const = 0;
  virtual Value buildSelect(OpBuilder &builder, Location loc, Value condition,
                            Value trueValue, Value falseValue) const = 0;

  // The least element, greatest element or sum of the elements of a
  // floating-point tensor, as a 0-d tensor: NaN when an element is NaN.
  virtual Value buildReduce(OpBuilder &builder, Location loc,
                            FPCoreReduction reduction, Value tensor) const = 0;
};

// Attaches the arith and math vocabulary to both dialects.
void registerArithMathFPCoreInterface(DialectRegistry &registry);

} // namespace poseidon
} // namespace mlir

#endif // POSEIDON_MLIR_FPCOREINTERFACE_H
