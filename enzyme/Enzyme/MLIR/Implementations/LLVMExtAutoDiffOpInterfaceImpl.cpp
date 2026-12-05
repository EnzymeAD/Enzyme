//===- LLVMExtAutoDiffOpInterfaceImpl.cpp - Interface external model
//--------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file contains the external model implementation of the automatic
// differentiation op interfaces for the LLVMExt dialect.
//
//===----------------------------------------------------------------------===//

#include "Dialect/LLVMExt/LLVMExt.h"
#include "Implementations/CoreDialectsAutoDiffImplementations.h"
#include "Interfaces/AutoDiffOpInterface.h"
#include "Interfaces/AutoDiffTypeInterface.h"
#include "Interfaces/GradientUtils.h"
#include "Interfaces/GradientUtilsReverse.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Support/LogicalResult.h"

using namespace mlir;
using namespace mlir::enzyme;

namespace {
#include "Implementations/LLVMExtDerivatives.inc"

// Freeing memory says its lifetime is over. In forward mode the shadow is
// memory too and lives exactly as long, so the tangent is the same free said
// again of the shadow. The op is declared inactive, which is about what it
// makes active and not about whether the derivative needs it said.
struct FreeForwardInterface
    : public AutoDiffOpInterface::ExternalModel<FreeForwardInterface,
                                                llvm_ext::FreeOp> {
  LogicalResult createForwardModeTangent(Operation *op, OpBuilder &builder,
                                         MGradientUtils *gutils) const {
    auto freeOp = cast<llvm_ext::FreeOp>(op);
    // Memory nothing differentiates has no shadow to free.
    if (gutils->isConstantValue(freeOp.getPtr()))
      return success();

    Value shadow = gutils->invertPointerM(freeOp.getPtr(), builder);
    auto newOp = cast<llvm_ext::FreeOp>(gutils->getNewFromOriginal(op));
    auto shadowOp = cast<llvm_ext::FreeOp>(builder.clone(*newOp));
    shadowOp.getPtrMutable().assign(shadow);
    return success();
  }
};

// In reverse mode the shadow outlives the primal: the reverse sweep still
// accumulates into it after the forward sweep has freed the memory it
// shadows. The primal free stays where it is, and nothing is said of the
// shadow here.
//
// TODO: the shadow is never freed. The place to do so is the adjoint of the
// allocation, once it can tell that the allocation is freed in this function
// rather than handed to the caller.
struct FreeReverseInterface
    : public ReverseAutoDiffOpInterface::ExternalModel<FreeReverseInterface,
                                                       llvm_ext::FreeOp> {
  LogicalResult createReverseModeAdjoint(Operation *op, OpBuilder &builder,
                                         MGradientUtilsReverse *gutils,
                                         SmallVector<Value> caches) const {
    return success();
  }

  SmallVector<Value> cacheValues(Operation *op,
                                 MGradientUtilsReverse *gutils) const {
    return SmallVector<Value>();
  }

  LogicalResult createShadowValues(Operation *op, OpBuilder &builder,
                                   MGradientUtilsReverse *gutils) const {
    return success();
  }
};
} // namespace

void mlir::enzyme::registerLLVMExtDialectAutoDiffInterface(
    DialectRegistry &registry) {
  registry.addExtension(+[](MLIRContext *context, llvm_ext::LLVMExtDialect *) {
    registerInterfaces(context);
    llvm_ext::FreeOp::attachInterface<FreeForwardInterface>(*context);
    llvm_ext::FreeOp::attachInterface<FreeReverseInterface>(*context);
  });
}
