//===- DistBuilder.cpp - Emit the bijections of supports ------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The bijection of each support kind between unconstrained values and the
// support, its inverse and the log absolute determinant of its Jacobian.
//
//===----------------------------------------------------------------------===//

#include "Interfaces/DistBuilder.h"
#include "Interfaces/ImpulseUtils.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "llvm/Support/ErrorHandling.h"

#include <cmath>

using namespace mlir;
using namespace mlir::impulse;

/// Elementwise log(x / (1 - x)).
static Value emitLogit(OpBuilder &builder, Location loc, Value x) {
  auto xType = cast<RankedTensorType>(x.getType());
  Value oneConst = emitSplatConstant(builder, loc, xType, 1.0);
  auto oneMinusX = arith::SubFOp::create(builder, loc, oneConst, x);
  auto logX = math::LogOp::create(builder, loc, x);
  auto logOneMinusX = math::LogOp::create(builder, loc, oneMinusX);
  return arith::SubFOp::create(builder, loc, logX, logOneMinusX);
}

/// Elementwise log(sigmoid(x)) as -log_add_exp(-x, 0), which is stable for
/// large |x|.
static Value emitLogSigmoid(OpBuilder &builder, Location loc, Value x) {
  auto negX = arith::NegFOp::create(builder, loc, x);
  Value zeroConst =
      emitSplatConstant(builder, loc, cast<RankedTensorType>(x.getType()), 0.0);
  auto softplusNegX = impulse::emitLogAddExp(builder, loc, negX, zeroConst);
  return arith::NegFOp::create(builder, loc, softplusNegX);
}

namespace {
/// m contiguous simplex blocks of eventSize constrained (n = eventSize - 1
/// free) entries.
struct SimplexDims {
  int64_t eventSize;
  int64_t n;
  int64_t m;
};
} // namespace

/// The n x n matrix of ones above the diagonal, and on it unless `strict`.
static Value triOnes(OpBuilder &builder, Location loc, int64_t n, bool strict,
                     Type elemType) {
  return emitMatrixConstant(builder, loc,
                            RankedTensorType::get({n, n}, elemType),
                            [&](int64_t i, int64_t j) {
                              return (strict ? i < j : i <= j) ? 1.0 : 0.0;
                            });
}

/// Multiplies `mat` on the right by the triangular ones matrix `tri`, which
/// sums each row along its prefixes.
static Value prefixSum(OpBuilder &builder, Location loc, Value mat, Value tri) {
  return impulse::DotOp::create(builder, loc, mat.getType(), mat, tri,
                                builder.getDenseI64ArrayAttr({1}),
                                builder.getDenseI64ArrayAttr({0}));
}

/// The m x n matrix whose column c holds log(n - c), the stick-breaking offset.
static Value shiftMat(OpBuilder &builder, Location loc, const SimplexDims &d,
                      Type elemType) {
  return emitMatrixConstant(builder, loc,
                            RankedTensorType::get({d.m, d.n}, elemType),
                            [&](int64_t, int64_t c) {
                              return std::log(static_cast<double>(d.n - c));
                            });
}

/// Stick-breaking map from m * n unconstrained values to m simplex blocks.
static Value constrainSimplex(OpBuilder &builder, Location loc,
                              Value unconstrained, const SimplexDims &d) {
  auto elemType =
      cast<RankedTensorType>(unconstrained.getType()).getElementType();
  auto xMatType = RankedTensorType::get({d.m, d.n}, elemType);
  auto yBufType = RankedTensorType::get({d.m, d.eventSize}, elemType);
  auto colType = RankedTensorType::get({d.m, 1}, elemType);

  Value xmat =
      impulse::ReshapeOp::create(builder, loc, xMatType, unconstrained);
  Value xsh = arith::SubFOp::create(builder, loc, xmat,
                                    shiftMat(builder, loc, d, elemType));
  Value z = impulse::LogisticOp::create(builder, loc, xMatType, xsh);
  Value negXsh = arith::NegFOp::create(builder, loc, xsh);
  Value log1mZ = emitLogSigmoid(builder, loc, negXsh);

  Value logPexcl =
      prefixSum(builder, loc, log1mZ,
                triOnes(builder, loc, d.n, /*strict=*/true, elemType));
  Value pExcl = math::ExpOp::create(builder, loc, logPexcl);
  Value ybody = arith::MulFOp::create(builder, loc, z, pExcl);

  Value onesCol = emitSplatConstant(
      builder, loc, RankedTensorType::get({d.n, 1}, elemType), 1.0);
  Value total = impulse::DotOp::create(builder, loc, colType, log1mZ, onesCol,
                                       builder.getDenseI64ArrayAttr({1}),
                                       builder.getDenseI64ArrayAttr({0}));
  Value remainder = math::ExpOp::create(builder, loc, total);

  auto idx = [&](int64_t v) { return emitI64ScalarConstant(builder, loc, v); };
  Value ybuf = emitSplatConstant(builder, loc, yBufType, 0.0);
  ybuf = impulse::DynamicUpdateSliceOp::create(
      builder, loc, yBufType, ybuf, ybody, ValueRange{idx(0), idx(0)});
  ybuf = impulse::DynamicUpdateSliceOp::create(
      builder, loc, yBufType, ybuf, remainder,
      ValueRange{idx(0), idx(d.eventSize - 1)});

  return impulse::ReshapeOp::create(
      builder, loc, RankedTensorType::get({d.m * d.eventSize}, elemType), ybuf);
}

/// Inverse of constrainSimplex.
static Value unconstrainSimplex(OpBuilder &builder, Location loc,
                                Value constrained, const SimplexDims &d) {
  auto elemType =
      cast<RankedTensorType>(constrained.getType()).getElementType();
  auto yMatType = RankedTensorType::get({d.m, d.eventSize}, elemType);
  auto xMatType = RankedTensorType::get({d.m, d.n}, elemType);

  Value ymat = impulse::ReshapeOp::create(builder, loc, yMatType, constrained);
  Value ycrop = impulse::SliceOp::create(
      builder, loc, xMatType, ymat, builder.getDenseI64ArrayAttr({0, 0}),
      builder.getDenseI64ArrayAttr({d.m, d.n}),
      builder.getDenseI64ArrayAttr({1, 1}));

  Value cumIncl =
      prefixSum(builder, loc, ycrop,
                triOnes(builder, loc, d.n, /*strict=*/false, elemType));
  Value z1m = arith::SubFOp::create(
      builder, loc, emitSplatConstant(builder, loc, xMatType, 1.0), cumIncl);
  Value ratio = arith::DivFOp::create(builder, loc, ycrop, z1m);
  Value logRatio = math::LogOp::create(builder, loc, ratio);
  Value x = arith::AddFOp::create(builder, loc, logRatio,
                                  shiftMat(builder, loc, d, elemType));

  return impulse::ReshapeOp::create(
      builder, loc, RankedTensorType::get({d.m * d.n}, elemType), x);
}

/// log|det J| of constrainSimplex at `unconstrained`, summed over all blocks.
static Value logDetSimplex(OpBuilder &builder, Location loc,
                           Value unconstrained, const SimplexDims &d) {
  auto elemType =
      cast<RankedTensorType>(unconstrained.getType()).getElementType();
  auto xMatType = RankedTensorType::get({d.m, d.n}, elemType);

  Value xmat =
      impulse::ReshapeOp::create(builder, loc, xMatType, unconstrained);
  Value xsh = arith::SubFOp::create(builder, loc, xmat,
                                    shiftMat(builder, loc, d, elemType));
  Value logZ = emitLogSigmoid(builder, loc, xsh);
  Value negXsh = arith::NegFOp::create(builder, loc, xsh);
  Value log1mZ = emitLogSigmoid(builder, loc, negXsh);
  Value logPexcl =
      prefixSum(builder, loc, log1mZ,
                triOnes(builder, loc, d.n, /*strict=*/true, elemType));
  Value term = arith::AddFOp::create(builder, loc, logZ, log1mZ);
  term = arith::AddFOp::create(builder, loc, term, logPexcl);

  Value flat = impulse::ReshapeOp::create(
      builder, loc, RankedTensorType::get({d.m * d.n}, elemType), term);
  return emitSumAll(builder, loc, flat);
}

/// Simplex block sizes of a constrained vector of `constrainedSize` entries.
static SimplexDims simplexDimsFromConstrained(SupportAttr support,
                                              int64_t constrainedSize) {
  int64_t eventSize = support.getEventSize().getInt();
  return {eventSize, eventSize - 1, constrainedSize / eventSize};
}

/// Simplex block sizes of an unconstrained vector of `unconstrainedSize`
/// entries.
static SimplexDims simplexDimsFromUnconstrained(SupportAttr support,
                                                int64_t unconstrainedSize) {
  int64_t eventSize = support.getEventSize().getInt();
  return {eventSize, eventSize - 1, unconstrainedSize / (eventSize - 1)};
}

Value impulse::emitConstrain(OpBuilder &builder, Location loc,
                             SupportAttr support, Value z) {
  if (!support)
    return z;
  auto zType = cast<RankedTensorType>(z.getType());
  switch (support.getKind()) {
  case SupportKind::REAL:
    return z;
  case SupportKind::POSITIVE:
    return math::ExpOp::create(builder, loc, z);
  case SupportKind::UNIT_INTERVAL:
    return impulse::LogisticOp::create(builder, loc, zType, z);
  case SupportKind::INTERVAL: {
    double lower = support.getLowerBound().getValueAsDouble();
    double upper = support.getUpperBound().getValueAsDouble();
    Value lowerConst = emitSplatConstant(builder, loc, zType, lower);
    Value scaleConst = emitSplatConstant(builder, loc, zType, upper - lower);
    auto sigmoid = impulse::LogisticOp::create(builder, loc, zType, z);
    auto scaled = arith::MulFOp::create(builder, loc, scaleConst, sigmoid);
    return arith::AddFOp::create(builder, loc, lowerConst, scaled);
  }
  case SupportKind::GREATER_THAN: {
    double lower = support.getLowerBound().getValueAsDouble();
    Value lowerConst = emitSplatConstant(builder, loc, zType, lower);
    auto expZ = math::ExpOp::create(builder, loc, z);
    return arith::AddFOp::create(builder, loc, lowerConst, expZ);
  }
  case SupportKind::LESS_THAN: {
    double upper = support.getUpperBound().getValueAsDouble();
    Value upperConst = emitSplatConstant(builder, loc, zType, upper);
    auto expZ = math::ExpOp::create(builder, loc, z);
    return arith::SubFOp::create(builder, loc, upperConst, expZ);
  }
  case SupportKind::SIMPLEX:
    return constrainSimplex(
        builder, loc, z,
        simplexDimsFromUnconstrained(support, zType.getNumElements()));
  }
  llvm_unreachable("unknown SupportKind");
}

Value impulse::emitUnconstrain(OpBuilder &builder, Location loc,
                               SupportAttr support, Value y) {
  if (!support)
    return y;
  auto yType = cast<RankedTensorType>(y.getType());
  switch (support.getKind()) {
  case SupportKind::REAL:
    return y;
  case SupportKind::POSITIVE:
    return math::LogOp::create(builder, loc, y);
  case SupportKind::UNIT_INTERVAL:
    return emitLogit(builder, loc, y);
  case SupportKind::INTERVAL: {
    double lower = support.getLowerBound().getValueAsDouble();
    double upper = support.getUpperBound().getValueAsDouble();
    Value lowerConst = emitSplatConstant(builder, loc, yType, lower);
    Value scaleConst = emitSplatConstant(builder, loc, yType, upper - lower);
    auto shifted = arith::SubFOp::create(builder, loc, y, lowerConst);
    auto normalized = arith::DivFOp::create(builder, loc, shifted, scaleConst);
    return emitLogit(builder, loc, normalized);
  }
  case SupportKind::GREATER_THAN: {
    double lower = support.getLowerBound().getValueAsDouble();
    Value lowerConst = emitSplatConstant(builder, loc, yType, lower);
    auto shifted = arith::SubFOp::create(builder, loc, y, lowerConst);
    return math::LogOp::create(builder, loc, shifted);
  }
  case SupportKind::LESS_THAN: {
    double upper = support.getUpperBound().getValueAsDouble();
    Value upperConst = emitSplatConstant(builder, loc, yType, upper);
    auto shifted = arith::SubFOp::create(builder, loc, upperConst, y);
    return math::LogOp::create(builder, loc, shifted);
  }
  case SupportKind::SIMPLEX:
    return unconstrainSimplex(
        builder, loc, y,
        simplexDimsFromConstrained(support, yType.getNumElements()));
  }
  llvm_unreachable("unknown SupportKind");
}

/// Elementwise log of the sigmoid derivative, log sigmoid(z) + log sigmoid(-z).
static Value emitLogSigmoidDerivative(OpBuilder &builder, Location loc,
                                      Value z) {
  Value logSigZ = emitLogSigmoid(builder, loc, z);
  Value negZ = arith::NegFOp::create(builder, loc, z);
  Value logSigNegZ = emitLogSigmoid(builder, loc, negZ);
  return arith::AddFOp::create(builder, loc, logSigZ, logSigNegZ);
}

Value impulse::emitConstrainLogAbsDetJacobian(OpBuilder &builder, Location loc,
                                              SupportAttr support,
                                              Value unconstrained) {
  auto zType = cast<RankedTensorType>(unconstrained.getType());
  auto elemType = zType.getElementType();
  auto scalarType = RankedTensorType::get({}, elemType);

  if (!support)
    return emitSplatConstant(builder, loc, scalarType, 0.0);
  switch (support.getKind()) {
  case SupportKind::REAL:
    return emitSplatConstant(builder, loc, scalarType, 0.0);
  case SupportKind::POSITIVE:
  case SupportKind::GREATER_THAN:
  case SupportKind::LESS_THAN:
    return emitSumAll(builder, loc, unconstrained);
  case SupportKind::UNIT_INTERVAL:
    return emitSumAll(builder, loc,
                      emitLogSigmoidDerivative(builder, loc, unconstrained));
  case SupportKind::INTERVAL: {
    double scale = support.getUpperBound().getValueAsDouble() -
                   support.getLowerBound().getValueAsDouble();
    Value sumLogProduct = emitSumAll(
        builder, loc, emitLogSigmoidDerivative(builder, loc, unconstrained));

    int64_t n = zType.getNumElements();
    double logScaleTerm = n * std::log(scale);
    Value logScaleConst =
        emitSplatConstant(builder, loc, scalarType, logScaleTerm);
    return arith::AddFOp::create(builder, loc, sumLogProduct, logScaleConst);
  }
  case SupportKind::SIMPLEX:
    return logDetSimplex(
        builder, loc, unconstrained,
        simplexDimsFromUnconstrained(support, zType.getNumElements()));
  }
  llvm_unreachable("unknown SupportKind");
}
