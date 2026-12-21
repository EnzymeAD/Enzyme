//===- DistBuilder.h - Emit the bijections of supports ----------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Builds, out of impulse, arith and math ops, the map of unconstrained values
// onto a support, its inverse and the log absolute determinant of its
// Jacobian.
//
//===----------------------------------------------------------------------===//

#ifndef ENZYME_MLIR_INTERFACES_DIST_BUILDER_H
#define ENZYME_MLIR_INTERFACES_DIST_BUILDER_H

#include "Dialect/Impulse/Impulse.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Value.h"

namespace mlir {
namespace impulse {

/// Maps `unconstrained` onto `support`; the identity for a null or REAL
/// support.
Value emitConstrain(OpBuilder &builder, Location loc, SupportAttr support,
                    Value unconstrained);
/// Inverse of emitConstrain.
Value emitUnconstrain(OpBuilder &builder, Location loc, SupportAttr support,
                      Value constrained);
/// Returns log|det J| of emitConstrain at `unconstrained`, summed to a rank-0
/// tensor.
Value emitConstrainLogAbsDetJacobian(OpBuilder &builder, Location loc,
                                     SupportAttr support, Value unconstrained);

} // namespace impulse
} // namespace mlir

#endif // ENZYME_MLIR_INTERFACES_DIST_BUILDER_H
