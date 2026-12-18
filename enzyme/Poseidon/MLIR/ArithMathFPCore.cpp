//===- ArithMathFPCore.cpp - arith and math ops as FPCore -----------------===//
//
// Part of the Poseidon Project, under the Apache License v2.0 with LLVM
// Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "FPCoreInterface.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/TypeUtilities.h"

#include "llvm/ADT/TypeSwitch.h"

using namespace mlir;
using namespace mlir::poseidon;

namespace {

// The op's name comes from its class, so that the compiler checks it.
template <typename OpTy>
constexpr FPCoreOp fpcoreOp(StringRef fpcore, unsigned arity) {
  return {OpTy::getOperationName(), fpcore, arity};
}

// FPCore's fmax and fmin return the other operand when one is NaN, as
// arith.maxnumf and arith.minnumf do; arith.maximumf and arith.minimumf
// return NaN instead, so they compute no FPCore operator.
const FPCoreOp arithMathOps[] = {
    fpcoreOp<arith::AddFOp>("+", 2),
    fpcoreOp<arith::SubFOp>("-", 2),
    fpcoreOp<arith::MulFOp>("*", 2),
    fpcoreOp<arith::DivFOp>("/", 2),
    fpcoreOp<arith::NegFOp>("-", 1),
    fpcoreOp<arith::RemFOp>("fmod", 2),
    fpcoreOp<arith::MaxNumFOp>("fmax", 2),
    fpcoreOp<arith::MinNumFOp>("fmin", 2),
    fpcoreOp<math::AbsFOp>("fabs", 1),
    fpcoreOp<math::SqrtOp>("sqrt", 1),
    fpcoreOp<math::CbrtOp>("cbrt", 1),
    fpcoreOp<math::ExpOp>("exp", 1),
    fpcoreOp<math::Exp2Op>("exp2", 1),
    fpcoreOp<math::ExpM1Op>("expm1", 1),
    fpcoreOp<math::LogOp>("log", 1),
    fpcoreOp<math::Log2Op>("log2", 1),
    fpcoreOp<math::Log10Op>("log10", 1),
    fpcoreOp<math::Log1pOp>("log1p", 1),
    fpcoreOp<math::PowFOp>("pow", 2),
    fpcoreOp<math::FmaOp>("fma", 3),
    fpcoreOp<math::SinOp>("sin", 1),
    fpcoreOp<math::CosOp>("cos", 1),
    fpcoreOp<math::TanOp>("tan", 1),
    fpcoreOp<math::AsinOp>("asin", 1),
    fpcoreOp<math::AcosOp>("acos", 1),
    fpcoreOp<math::AtanOp>("atan", 1),
    fpcoreOp<math::Atan2Op>("atan2", 2),
    fpcoreOp<math::SinhOp>("sinh", 1),
    fpcoreOp<math::CoshOp>("cosh", 1),
    fpcoreOp<math::TanhOp>("tanh", 1),
    fpcoreOp<math::AsinhOp>("asinh", 1),
    fpcoreOp<math::AcoshOp>("acosh", 1),
    fpcoreOp<math::AtanhOp>("atanh", 1),
    fpcoreOp<math::ErfOp>("erf", 1),
    fpcoreOp<math::ErfcOp>("erfc", 1),
    fpcoreOp<math::CopySignOp>("copysign", 2),
    fpcoreOp<math::FloorOp>("floor", 1),
    fpcoreOp<math::CeilOp>("ceil", 1),
    fpcoreOp<math::RoundOp>("round", 1),
    fpcoreOp<math::TruncOp>("trunc", 1),
};

arith::CmpFPredicate cmpFPredicate(FPCoreComparison predicate) {
  switch (predicate) {
  case FPCoreComparison::LT:
    return arith::CmpFPredicate::OLT;
  case FPCoreComparison::LE:
    return arith::CmpFPredicate::OLE;
  case FPCoreComparison::GT:
    return arith::CmpFPredicate::OGT;
  case FPCoreComparison::GE:
    return arith::CmpFPredicate::OGE;
  case FPCoreComparison::EQ:
    return arith::CmpFPredicate::OEQ;
  case FPCoreComparison::NE:
    return arith::CmpFPredicate::UNE;
  }
  llvm_unreachable("unknown FPCoreComparison");
}

struct ArithMathFPCore : public FPCoreDialectInterface {
  using FPCoreDialectInterface::FPCoreDialectInterface;

  ArrayRef<FPCoreOp> getOps() const override { return arithMathOps; }

  Value buildConstant(OpBuilder &builder, Location loc,
                      DenseElementsAttr value) const override {
    return arith::ConstantOp::create(builder, loc, cast<TypedAttr>(value));
  }

  Value buildCompare(OpBuilder &builder, Location loc,
                     FPCoreComparison predicate, Value lhs,
                     Value rhs) const override {
    return arith::CmpFOp::create(builder, loc, cmpFPredicate(predicate), lhs,
                                 rhs);
  }

  Value buildAnd(OpBuilder &builder, Location loc, Value lhs,
                 Value rhs) const override {
    return arith::AndIOp::create(builder, loc, lhs, rhs);
  }

  Value buildOr(OpBuilder &builder, Location loc, Value lhs,
                Value rhs) const override {
    return arith::OrIOp::create(builder, loc, lhs, rhs);
  }

  Value buildSelect(OpBuilder &builder, Location loc, Value condition,
                    Value trueValue, Value falseValue) const override {
    return arith::SelectOp::create(builder, loc, condition, trueValue,
                                   falseValue);
  }

  // A linalg.reduce of one tensor whose body combines the element and the
  // accumulator with the op buildReduce builds, from the identity.
  std::optional<FPCoreReduce> matchReduce(Operation *op) const override {
    auto reduce = dyn_cast<linalg::ReduceOp>(op);
    if (!reduce || reduce.getInputs().size() != 1 ||
        !isa<FloatType>(getElementTypeOrSelf(reduce.getInputs()[0])))
      return std::nullopt;
    Block &body = reduce.getCombiner().front();
    if (!llvm::hasSingleElement(body.without_terminator()))
      return std::nullopt;
    Operation &combine = body.front();
    Operation *yield = body.getTerminator();
    if (combine.getNumOperands() != 2 || yield->getNumOperands() != 1 ||
        yield->getOperand(0) != combine.getResult(0) ||
        !llvm::is_contained(combine.getOperands(), body.getArgument(0)) ||
        !llvm::is_contained(combine.getOperands(), body.getArgument(1)))
      return std::nullopt;
    std::optional<FPCoreReduction> kind =
        llvm::TypeSwitch<Operation *, std::optional<FPCoreReduction>>(&combine)
            .Case([](arith::AddFOp) { return FPCoreReduction::Sum; })
            .Case([](arith::MinimumFOp) { return FPCoreReduction::Min; })
            .Case([](arith::MaximumFOp) { return FPCoreReduction::Max; })
            .Default(std::nullopt);
    if (!kind || !isReductionIdentity(reduce.getInits()[0], *kind))
      return std::nullopt;
    return FPCoreReduce{*kind,
                        {reduce.getInputs()[0]},
                        llvm::to_vector(reduce.getDimensions())};
  }

  Value buildReduce(OpBuilder &builder, Location loc, FPCoreReduction reduction,
                    Value tensor, ArrayRef<int64_t> dims) const override {
    auto type = cast<RankedTensorType>(tensor.getType());
    APFloat identity = reductionIdentity(
        reduction, cast<FloatType>(type.getElementType()).getFloatSemantics());
    Value init = arith::ConstantOp::create(
        builder, loc,
        DenseElementsAttr::get(reducedType(type, dims), ArrayRef(identity)));
    auto reduce = linalg::ReduceOp::create(
        builder, loc, tensor, init, dims,
        [&](OpBuilder &builder, Location loc, ValueRange args) {
          Value combined;
          switch (reduction) {
          case FPCoreReduction::Min:
            combined =
                arith::MinimumFOp::create(builder, loc, args[0], args[1]);
            break;
          case FPCoreReduction::Max:
            combined =
                arith::MaximumFOp::create(builder, loc, args[0], args[1]);
            break;
          case FPCoreReduction::Sum:
            combined = arith::AddFOp::create(builder, loc, args[0], args[1]);
            break;
          }
          linalg::YieldOp::create(builder, loc, combined);
        });
    return reduce.getResult(0);
  }

  SmallVector<Value> buildSumReduce(OpBuilder &builder, Location loc,
                                    ValueRange tensors, ArrayRef<int64_t> dims,
                                    SumCombiner combine) const override {
    SmallVector<Value> inits;
    for (Value tensor : tensors) {
      auto type = reducedType(cast<RankedTensorType>(tensor.getType()), dims);
      inits.push_back(arith::ConstantOp::create(
          builder, loc,
          DenseElementsAttr::get(
              type, builder.getFloatAttr(type.getElementType(), 0))));
    }
    auto reduce = linalg::ReduceOp::create(
        builder, loc, tensors, inits, dims,
        [&](OpBuilder &builder, Location loc, ValueRange args) {
          linalg::YieldOp::create(builder, loc,
                                  combine(builder, loc,
                                          args.take_front(tensors.size()),
                                          args.drop_front(tensors.size())));
        });
    return llvm::to_vector_of<Value>(reduce->getResults());
  }

  // linalg sums windows only with the pooling ops, of fixed layouts and
  // without padding of their own: none is read as a windowed sum.
  Value matchWindowSum(Operation *) const override { return nullptr; }

  Value buildWindowSum(OpBuilder &, Location, Operation *,
                       Value) const override {
    llvm_unreachable("arith and math read no op as a windowed sum");
  }

  SmallVector<Value> buildWindowSum(OpBuilder &, Location, Operation *,
                                    ValueRange, SumCombiner) const override {
    llvm_unreachable("arith and math read no op as a windowed sum");
  }

  // A linalg contraction computes in the element types of its body, which a
  // rebuild in another type would have to rewrite: none is read as one.
  bool isContraction(Operation *) const override { return false; }

  Value buildContraction(OpBuilder &, Location, Operation *, Value, Value,
                         FloatType) const override {
    llvm_unreachable("arith and math read no op as a contraction");
  }

  RankedTensorType getContractionTermsType(Operation *) const override {
    llvm_unreachable("arith and math read no op as a contraction");
  }

  std::pair<Value, Value> buildContractionTerms(OpBuilder &, Location,
                                                Operation *, Value,
                                                Value) const override {
    llvm_unreachable("arith and math read no op as a contraction");
  }

  // linalg.broadcast names the dimensions it adds.
  Value buildBroadcast(OpBuilder &builder, Location loc, Value value,
                       RankedTensorType type,
                       ArrayRef<int64_t> dims) const override {
    SmallVector<int64_t> added;
    for (int64_t i : llvm::seq<int64_t>(0, type.getRank()))
      if (!llvm::is_contained(dims, i))
        added.push_back(i);
    Value init = tensor::EmptyOp::create(builder, loc, type.getShape(),
                                         type.getElementType());
    return linalg::BroadcastOp::create(builder, loc, value, init, added)
        ->getResult(0);
  }

  // No wider than f64: the measurement that judges a candidate has nothing
  // wider.
  FloatType getWiderFloatType(FloatType type) const override {
    if (type.getWidth() < 32)
      return Float32Type::get(type.getContext());
    if (type.isF32())
      return Float64Type::get(type.getContext());
    return nullptr;
  }

  Value buildConvert(OpBuilder &builder, Location loc, Value value,
                     FloatType type) const override {
    auto from = cast<RankedTensorType>(value.getType());
    Type to = from.clone(type);
    if (type.getWidth() > getElementTypeOrSelf(from).getIntOrFloatBitWidth())
      return arith::ExtFOp::create(builder, loc, to, value,
                                   arith::FastMathFlagsAttr());
    return arith::TruncFOp::create(builder, loc, to, value);
  }

  SmallVector<unsigned> getCarriedOperands(Operation *op) const override {
    return llvm::TypeSwitch<Operation *, SmallVector<unsigned>>(op)
        .Case<tensor::ExtractSliceOp>(
            [](auto) { return SmallVector<unsigned>{0}; })
        .Case<arith::SelectOp>([](auto) {
          return SmallVector<unsigned>{1, 2};
        })
        .Case<arith::CmpFOp>([](auto) {
          return SmallVector<unsigned>{0, 1};
        })
        .Case<tensor::ConcatOp>([](tensor::ConcatOp concat) {
          return llvm::to_vector(
              llvm::seq<unsigned>(0, concat.getNumOperands()));
        })
        .Default([](Operation *) { return SmallVector<unsigned>(); });
  }
};

} // namespace

void mlir::poseidon::registerArithMathFPCoreInterface(
    DialectRegistry &registry) {
  // A rewrite of an arith chain may need math ops, and of a math chain arith
  // ops, so loading either dialect loads the other; tensors are reduced and
  // broadcast with linalg.
  registry.addExtension(
      +[](MLIRContext *context, arith::ArithDialect *dialect) {
        dialect->addInterfaces<ArithMathFPCore>();
        context->loadDialect<math::MathDialect, linalg::LinalgDialect,
                             tensor::TensorDialect>();
      });
  registry.addExtension(+[](MLIRContext *context, math::MathDialect *dialect) {
    dialect->addInterfaces<ArithMathFPCore>();
    context->loadDialect<arith::ArithDialect, linalg::LinalgDialect,
                         tensor::TensorDialect>();
  });
}
