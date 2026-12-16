//===- ArithAutoDiffOpInterfaceImpl.cpp - Interface external model --------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file contains the external model implementation of the automatic
// differentiation op interfaces for the upstream MLIR arithmetic dialect.
//
//===----------------------------------------------------------------------===//

#include "Implementations/CoreDialectsAutoDiffImplementations.h"
#include "Interfaces/AutoDiffOpInterface.h"
#include "Interfaces/GradientUtils.h"
#include "Interfaces/GradientUtilsReverse.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Support/LogicalResult.h"

#include "Dialect/Dialect.h"
#include "Dialect/Ops.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/IR/TypeSupport.h"

using namespace mlir;
using namespace mlir::enzyme;

namespace {
#include "Implementations/EnzymeDerivatives.inc"

// The primal op atomically performs old = m[i]; m[i] = old + v and yields
// old. Backward, the location's adjoint serves both reads: the added value
// takes it (d_v += dm[i]), and it keeps flowing to whatever wrote m[i]
// before -- the atomic changed the value, not which value the location
// stands for. A used result read the pre-add value, so its adjoint joins
// the location's, atomically for the same reason the primal add was atomic.
// The load of the location's adjoint is plain: the reverse sweep mirrors
// the forward structure, so the barriers that ordered the primal's atomics
// against this thread's reads order the shadow's atomics against this load.
struct AffineAtomicRMWOpInterfaceReverse
    : public ReverseAutoDiffOpInterface::ExternalModel<
          AffineAtomicRMWOpInterfaceReverse, enzyme::AffineAtomicRMWOp> {
  LogicalResult createReverseModeAdjoint(Operation *op, OpBuilder &builder,
                                         MGradientUtilsReverse *gutils,
                                         SmallVector<Value> caches) const {
    auto rmwOp = cast<enzyme::AffineAtomicRMWOp>(op);
    Value memref = rmwOp.getMemref();
    Value val = rmwOp.getValue();

    if (gutils->isConstantValue(memref)) {
      // Inactive memory: the value folds into it and the result read from it
      // carries nothing out.
      if (!gutils->isConstantValue(rmwOp.getResult()))
        gutils->zeroDiffe(rmwOp.getResult(), builder);
      return success();
    }

    if (rmwOp.getKind() != arith::AtomicRMWKind::addf)
      return op->emitError()
             << "could not compute the adjoint of a non-add atomic rmw " << *op;

    auto iface = dyn_cast<AutoDiffTypeInterface>(val.getType());
    if (!iface)
      return op->emitError()
             << "could not compute the adjoint of an atomic rmw on a type "
                "without autodiff semantics "
             << *op;

    Value memrefGradient = gutils->popCache(caches.front(), builder);
    SmallVector<Value> retrievedArguments;
    for (Value cache : ValueRange(caches).drop_front(1))
      retrievedArguments.push_back(gutils->popCache(cache, builder));

    auto alignAttr = rmwOp.getAlignmentAttr();
    if (!gutils->isConstantValue(val)) {
      auto loadedGradient = affine::AffineLoadOp::create(
          builder, rmwOp.getLoc(), memrefGradient, rmwOp.getMap(),
          ArrayRef<Value>(retrievedArguments));
      if (alignAttr)
        loadedGradient->setAttr("alignment", alignAttr);
      gutils->addToDiffe(val, loadedGradient, builder);
    }

    if (!gutils->isConstantValue(rmwOp.getResult())) {
      Value gradient = gutils->diffe(rmwOp.getResult(), builder);
      gutils->zeroDiffe(rmwOp.getResult(), builder);
      // The adjoint accumulates where the primal did, so it is ordered as
      // the primal was.
      setDerivativeFastMath(enzyme::AffineAtomicRMWOp::create(
          builder, rmwOp.getLoc(), gradient.getType(),
          arith::AtomicRMWKind::addf, rmwOp.getOrdering(), gradient,
          memrefGradient, retrievedArguments, rmwOp.getMap(), alignAttr,
          arith::FastMathFlags::none, rmwOp.getIgnoreDenormalMode()));
    }

    return success();
  }

  SmallVector<Value> cacheValues(Operation *op,
                                 MGradientUtilsReverse *gutils) const {
    auto rmwOp = cast<enzyme::AffineAtomicRMWOp>(op);
    if (gutils->isConstantValue(rmwOp.getMemref()))
      return {};
    OpBuilder cacheBuilder(gutils->getNewFromOriginal(op));
    SmallVector<Value> caches;
    caches.push_back(gutils->initAndPushCache(
        gutils->invertPointerM(rmwOp.getMemref(), cacheBuilder), cacheBuilder));
    for (Value v : rmwOp.getIndices())
      caches.push_back(gutils->initAndPushCache(gutils->getNewFromOriginal(v),
                                                cacheBuilder));
    return caches;
  }

  LogicalResult createShadowValues(Operation *op, OpBuilder &builder,
                                   MGradientUtilsReverse *gutils) const {
    return success();
  }
};

// Forward mode mirrors the primal on the shadows: the tangent of the value
// joins the location's tangent through the same atomic add, and what the
// primal read out (the pre-add value) has as its tangent what the shadow
// location held before the shadow's add -- exactly what the mirrored atomic
// returns.
struct AffineAtomicRMWOpForwardInterface
    : public AutoDiffOpInterface::ExternalModel<
          AffineAtomicRMWOpForwardInterface, enzyme::AffineAtomicRMWOp> {
  LogicalResult createForwardModeTangent(Operation *op, OpBuilder &builder,
                                         MGradientUtils *gutils) const {
    auto rmwOp = cast<enzyme::AffineAtomicRMWOp>(op);
    auto iface = dyn_cast<AutoDiffTypeInterface>(rmwOp.getValue().getType());
    if (!iface)
      return op->emitError()
             << "could not compute the tangent of an atomic rmw on a type "
                "without autodiff semantics "
             << *op;

    if (gutils->isConstantValue(rmwOp.getMemref())) {
      // Inactive memory: the value's tangent folds into it and the result
      // read from it carries a zero tangent out.
      if (!gutils->isConstantValue(rmwOp.getResult()))
        gutils->setDiffe(rmwOp.getResult(),
                         iface.createNullValue(builder, op->getLoc()), builder);
      return success();
    }

    if (rmwOp.getKind() != arith::AtomicRMWKind::addf)
      return op->emitError()
             << "could not compute the tangent of a non-add atomic rmw " << *op;

    Value shadowMemref = gutils->invertPointerM(rmwOp.getMemref(), builder);
    Value shadowVal = gutils->isConstantValue(rmwOp.getValue())
                          ? iface.createNullValue(builder, op->getLoc())
                          : gutils->invertPointerM(rmwOp.getValue(), builder);
    auto newOp =
        cast<enzyme::AffineAtomicRMWOp>(gutils->getNewFromOriginal(op));
    SmallVector<Value> shadowIndices;
    for (Value v : newOp.getIndices())
      shadowIndices.push_back(v);
    auto shadowOp = enzyme::AffineAtomicRMWOp::create(
        builder, rmwOp.getLoc(), shadowVal.getType(),
        arith::AtomicRMWKind::addf, rmwOp.getOrdering(), shadowVal,
        shadowMemref, shadowIndices, rmwOp.getMap(), rmwOp.getAlignmentAttr());
    shadowOp->setAttr("fastmath", newOp.getFastmathAttr());
    shadowOp.setIgnoreDenormalMode(rmwOp.getIgnoreDenormalMode());
    if (!gutils->isConstantValue(rmwOp.getResult()))
      gutils->setDiffe(rmwOp.getResult(), shadowOp.getResult(), builder);
    return success();
  }
};

struct EnzymeTransposeOpForwardInterface
    : public AutoDiffOpInterface::ExternalModel<
          EnzymeTransposeOpForwardInterface, enzyme::TransposeOp> {
  LogicalResult createForwardModeTangent(Operation *op, OpBuilder &builder,
                                         MGradientUtils *gutils) const {
    auto transOp = cast<enzyme::TransposeOp>(op);
    gutils->eraseIfUnused(op);
    if (gutils->isConstantInstruction(op) ||
        gutils->isConstantValue(transOp.getOutput()))
      return success();

    if (gutils->isConstantValue(transOp.getInput())) {
      auto iface = cast<AutoDiffTypeInterface>(
          gutils->getShadowType(transOp.getOutput().getType()));
      gutils->setDiffe(transOp.getOutput(),
                       iface.createNullValue(builder, transOp.getLoc()),
                       builder);
      return success();
    }

    Value shadowIn = gutils->invertPointerM(transOp.getInput(), builder);
    int64_t offset = gutils->width > 1 ? 1 : 0;
    ArrayRef<int64_t> origPerm = transOp.getPermutation();
    SmallVector<int64_t> perm;
    perm.reserve(origPerm.size() + offset);
    if (offset)
      perm.push_back(0);
    for (int64_t d : origPerm)
      perm.push_back(d + offset);

    auto shadowOut =
        enzyme::TransposeOp::create(builder, transOp.getLoc(), shadowIn, perm);
    gutils->setDiffe(transOp.getOutput(), shadowOut.getOutput(), builder);
    return success();
  }
};

struct EnzymeTransposeOpReverseInterface
    : public ReverseAutoDiffOpInterface::ExternalModel<
          EnzymeTransposeOpReverseInterface, enzyme::TransposeOp> {
  LogicalResult createReverseModeAdjoint(Operation *op, OpBuilder &builder,
                                         MGradientUtilsReverse *gutils,
                                         SmallVector<Value> caches) const {
    auto transOp = cast<enzyme::TransposeOp>(op);
    if (gutils->isConstantValue(transOp.getOutput()))
      return success();

    Value dret = gutils->diffe(transOp.getOutput(), builder);
    gutils->zeroDiffe(transOp.getOutput(), builder);
    if (!gutils->isConstantValue(transOp.getInput())) {
      int64_t offset = gutils->width > 1 ? 1 : 0;
      ArrayRef<int64_t> origPerm = transOp.getPermutation();
      SmallVector<int64_t> invPerm(origPerm.size() + offset, 0);
      for (auto [i, d] : llvm::enumerate(origPerm))
        invPerm[d + offset] = static_cast<int64_t>(i) + offset;

      auto dInput =
          enzyme::TransposeOp::create(builder, transOp.getLoc(), dret, invPerm);
      gutils->addToDiffe(transOp.getInput(), dInput.getOutput(), builder);
    }
    return success();
  }

  SmallVector<Value> cacheValues(Operation *op,
                                 MGradientUtilsReverse *gutils) const {
    return {};
  }

  LogicalResult createShadowValues(Operation *op, OpBuilder &builder,
                                   MGradientUtilsReverse *gutils) const {
    return success();
  }
};

struct EnzymeTransposeOpBatchInterface
    : public BatchOpInterface::ExternalModel<EnzymeTransposeOpBatchInterface,
                                             enzyme::TransposeOp> {
  LogicalResult createBatch(Operation *src, OpBuilder &builder,
                            IRMapping &mapper,
                            ArrayRef<int64_t> batchSizes) const {
    auto transOp = cast<enzyme::TransposeOp>(src);
    int64_t numBatchDims = static_cast<int64_t>(batchSizes.size());
    SmallVector<int64_t> perm;
    perm.reserve(numBatchDims + transOp.getPermutation().size());
    for (int64_t i = 0; i < numBatchDims; ++i)
      perm.push_back(i);
    for (int64_t d : transOp.getPermutation())
      perm.push_back(d + numBatchDims);
    auto newTrans = enzyme::TransposeOp::create(
        builder, transOp.getLoc(), mapper.lookup(transOp.getInput()), perm);
    mapper.map(transOp.getOutput(), newTrans.getOutput());
    return success();
  }
};

} // namespace

void mlir::enzyme::registerEnzymeDialectAutoDiffInterface(
    DialectRegistry &registry) {
  registry.addExtension(+[](MLIRContext *context, enzyme::EnzymeDialect *) {
    registerInterfaces(context);
    // The rules build affine loads and atomic adds over affine maps.
    context->getOrLoadDialect<affine::AffineDialect>();
    enzyme::AffineAtomicRMWOp::attachInterface<
        AffineAtomicRMWOpInterfaceReverse>(*context);
    enzyme::AffineAtomicRMWOp::attachInterface<
        AffineAtomicRMWOpForwardInterface>(*context);
    enzyme::TransposeOp::attachInterface<EnzymeTransposeOpForwardInterface>(
        *context);
    enzyme::TransposeOp::attachInterface<EnzymeTransposeOpReverseInterface>(
        *context);
    enzyme::TransposeOp::attachInterface<EnzymeTransposeOpBatchInterface>(
        *context);
  });
}
