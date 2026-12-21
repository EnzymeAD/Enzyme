//===- TestDialect.cpp - Test dialect for Enzyme MLIR tests ---------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Dialect/Test/TestDialect.h"
#include "Interfaces/AutoDiffOpInterface.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/OpImplementation.h"

using namespace mlir;
using namespace mlir::enzyme;

#include "Dialect/Test/TestOpsDialect.cpp.inc"

#define GET_OP_CLASSES
#include "Dialect/Test/TestOps.cpp.inc"

namespace {
/// Marks the received value as active: it comes from another process, which
/// may have sent active data, so the tag says nothing about its activity.
struct RecvOpActivityInterface
    : public ActivityOpInterface::ExternalModel<RecvOpActivityInterface,
                                                test::RecvOp> {
  bool isInactive(Operation *op) const { return false; }
  bool isArgInactive(Operation *op, size_t) const { return true; }
  bool isResultForcedActive(Operation *op, unsigned) const { return true; }
};
} // namespace

void test::TestDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "Dialect/Test/TestOps.cpp.inc"
      >();
  test::RecvOp::attachInterface<RecvOpActivityInterface>(*getContext());
}
