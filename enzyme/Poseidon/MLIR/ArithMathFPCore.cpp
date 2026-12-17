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
#include "mlir/IR/DialectRegistry.h"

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

  Value buildReduce(OpBuilder &builder, Location loc, FPCoreReduction reduction,
                    Value tensor) const override {
    auto type = cast<RankedTensorType>(tensor.getType());
    auto scalar = RankedTensorType::get({}, type.getElementType());
    APFloat identity = reductionIdentity(
        reduction, cast<FloatType>(type.getElementType()).getFloatSemantics());
    Value init = arith::ConstantOp::create(
        builder, loc, DenseElementsAttr::get(scalar, ArrayRef(identity)));
    auto reduce = linalg::ReduceOp::create(
        builder, loc, tensor, init,
        llvm::to_vector(llvm::seq<int64_t>(0, type.getRank())),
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
};

} // namespace

void mlir::poseidon::registerArithMathFPCoreInterface(
    DialectRegistry &registry) {
  // A rewrite of an arith chain may need math ops, and of a math chain arith
  // ops, so loading either dialect loads the other; tensors are reduced with
  // linalg.
  registry.addExtension(
      +[](MLIRContext *context, arith::ArithDialect *dialect) {
        dialect->addInterfaces<ArithMathFPCore>();
        context->loadDialect<math::MathDialect, linalg::LinalgDialect>();
      });
  registry.addExtension(+[](MLIRContext *context, math::MathDialect *dialect) {
    dialect->addInterfaces<ArithMathFPCore>();
    context->loadDialect<arith::ArithDialect, linalg::LinalgDialect>();
  });
}
