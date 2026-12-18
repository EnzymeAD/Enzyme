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
// constants, conditions and selects of a rewrite, which of its ops reduce a
// tensor or sum its windows, and how to build reductions, windowed sums,
// broadcasts and conversions. Attached to a dialect from outside it, with
// DialectRegistry::addExtension.
//
//===----------------------------------------------------------------------===//

#ifndef POSEIDON_MLIR_FPCOREINTERFACE_H
#define POSEIDON_MLIR_FPCOREINTERFACE_H

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/DialectInterface.h"
#include "mlir/IR/Matchers.h"

#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/SmallVector.h"

#include <cstdint>
#include <optional>
#include <random>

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

// A reduction of the elementwise product of `operands`, which are all of one
// tensor type, over `dims`, starting from the identity of `kind`. One operand
// is reduced as it is.
struct FPCoreReduce {
  FPCoreReduction kind;
  SmallVector<Value, 2> operands;
  SmallVector<int64_t> dims;
};

// The value a reduction starts from.
inline llvm::APFloat reductionIdentity(FPCoreReduction reduction,
                                       const llvm::fltSemantics &semantics) {
  if (reduction == FPCoreReduction::Sum)
    return llvm::APFloat::getZero(semantics);
  return llvm::APFloat::getInf(semantics,
                               /*Negative=*/reduction == FPCoreReduction::Max);
}

// Whether `init` is a tensor whose every element is the identity of
// `reduction`, bit for bit: a reduction from it is the reduction alone.
inline bool isReductionIdentity(Value init, FPCoreReduction reduction) {
  DenseFPElementsAttr dense;
  if (!matchPattern(init, m_Constant(&dense)) || !dense.isSplat())
    return false;
  APFloat value = dense.getSplatValue<APFloat>();
  return value.bitwiseIsEqual(
      reductionIdentity(reduction, value.getSemantics()));
}

// Builds the body of a reduction of several tensors at once: from the values
// of `lhs` and of `rhs`, each one element of each tensor (or a partial result),
// the values that combine them, one per tensor.
using SumCombiner = llvm::function_ref<SmallVector<Value>(
    OpBuilder &, Location, ValueRange lhs, ValueRange rhs)>;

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

  // The reduction `op` computes, when it computes one of a floating-point
  // tensor: as buildReduce builds it, or as a contraction.
  virtual std::optional<FPCoreReduce> matchReduce(Operation *op) const = 0;

  // The least element, greatest element or sum of the elements of a
  // floating-point tensor over `dims`, the other dimensions kept in order: NaN
  // when an element is NaN.
  virtual Value buildReduce(OpBuilder &builder, Location loc,
                            FPCoreReduction reduction, Value tensor,
                            ArrayRef<int64_t> dims) const = 0;

  // The reduction of `tensors`, all of one shape, together over `dims`, each
  // from 0, `combine` building its body: one result per tensor.
  virtual SmallVector<Value> buildSumReduce(OpBuilder &builder, Location loc,
                                            ValueRange tensors,
                                            ArrayRef<int64_t> dims,
                                            SumCombiner combine) const = 0;

  // The tensor `op` sums windows of, from 0, element by element of its
  // result, when it is a floating-point tensor: a sliding or cumulative sum.
  // Null otherwise.
  virtual Value matchWindowSum(Operation *op) const = 0;

  // The windowed sum `like`, which matchWindowSum accepted, computes, of
  // `value`, in the element type of `value`.
  virtual Value buildWindowSum(OpBuilder &builder, Location loc,
                               Operation *like, Value value) const = 0;

  // The windows of `like`, which matchWindowSum accepted, of `values`, all of
  // one shape, reduced together, each from 0, `combine` building the body.
  virtual SmallVector<Value> buildWindowSum(OpBuilder &builder, Location loc,
                                            Operation *like, ValueRange values,
                                            SumCombiner combine) const = 0;

  // Whether `op` is a contraction of two floating-point tensors with
  // dimensions it neither contracts nor batches, whose operands and result
  // have one element type, and which buildContraction can build in another.
  virtual bool isContraction(Operation *op) const = 0;

  // The contraction `like` computes, of `lhs` and `rhs`, which are of `type`,
  // with a result of `type`.
  virtual Value buildContraction(OpBuilder &builder, Location loc,
                                 Operation *like, Value lhs, Value rhs,
                                 FloatType type) const = 0;

  // The type of the terms of the contraction `like` (which isContraction
  // accepted), in its element type: its result's shape followed by its
  // contracting dimensions.
  virtual RankedTensorType getContractionTermsType(Operation *like) const = 0;

  // `lhs` and `rhs`, the operands of the contraction `like` (which
  // isContraction accepted) in any one element type, broadcast to the shape of
  // getContractionTermsType: the contraction is the sum of their elementwise
  // product over the trailing dimensions.
  virtual std::pair<Value, Value>
  buildContractionTerms(OpBuilder &builder, Location loc, Operation *like,
                        Value lhs, Value rhs) const = 0;

  // `value` broadcast to `type`, its dimension i becoming dimension dims[i].
  virtual Value buildBroadcast(OpBuilder &builder, Location loc, Value value,
                               RankedTensorType type,
                               ArrayRef<int64_t> dims) const = 0;

  // The next wider float type this vocabulary computes in, or null.
  virtual FloatType getWiderFloatType(FloatType type) const = 0;

  // `value` converted elementwise to `type`, rounded to nearest.
  virtual Value buildConvert(OpBuilder &builder, Location loc, Value value,
                             FloatType type) const = 0;

  // The operands of `op` that it moves, selects or compares without rounding
  // them, when it is such an op: built with those operands of another float
  // type, its floating-point results have that type and the same values. Empty
  // for any other op.
  virtual SmallVector<unsigned> getCarriedOperands(Operation *op) const {
    return {};
  }

  // A tensor of `type`, a floating-point type, whose elements are 1 or -1,
  // each drawn from a pseudo-random sequence that `seed` fixes. By default a
  // constant.
  virtual Value buildRandomSigns(OpBuilder &builder, Location loc,
                                 RankedTensorType type, uint64_t seed) const {
    const llvm::fltSemantics &semantics =
        cast<FloatType>(type.getElementType()).getFloatSemantics();
    llvm::APFloat one = llvm::APFloat::getOne(semantics);
    llvm::APFloat minusOne =
        llvm::APFloat::getOne(semantics, /*Negative=*/true);
    std::mt19937_64 random(seed);
    SmallVector<llvm::APFloat> signs;
    for (int64_t i = 0, e = type.getNumElements(); i < e; ++i)
      signs.push_back(random() & 1 ? one : minusOne);
    return buildConstant(builder, loc, DenseElementsAttr::get(type, signs));
  }
};

// The dimensions of a tensor of rank `rank`, 0 to rank - 1.
inline SmallVector<int64_t> allDims(int64_t rank) {
  return llvm::to_vector(llvm::seq<int64_t>(0, rank));
}

// The type of `type` reduced over `dims`.
inline RankedTensorType reducedType(RankedTensorType type,
                                    ArrayRef<int64_t> dims) {
  SmallVector<int64_t> kept;
  for (auto [i, size] : llvm::enumerate(type.getShape()))
    if (!llvm::is_contained(dims, static_cast<int64_t>(i)))
      kept.push_back(size);
  return RankedTensorType::get(kept, type.getElementType());
}

// Attaches the arith and math vocabulary to both dialects.
void registerArithMathFPCoreInterface(DialectRegistry &registry);

} // namespace poseidon
} // namespace mlir

#endif // POSEIDON_MLIR_FPCOREINTERFACE_H
