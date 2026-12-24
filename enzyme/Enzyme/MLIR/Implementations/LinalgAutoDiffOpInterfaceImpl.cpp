//===- LinalgAutoDiffOpInterfaceImpl.cpp - Interface external model -------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file contains the external model implementation of the automatic
// differentiation op interfaces for the upstream MLIR linalg dialect.
//
//===----------------------------------------------------------------------===//

#include "Implementations/CoreDialectsAutoDiffImplementations.h"
#include "Interfaces/AutoDiffOpInterface.h"
#include "Interfaces/AutoDiffTypeInterface.h"
#include "Interfaces/GradientUtils.h"
#include "Interfaces/GradientUtilsReverse.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"

#include "mlir/IR/DialectRegistry.h"
#include "mlir/Support/LogicalResult.h"
#include <functional>

#include "mlir/Dialect/Linalg/IR/LinalgInterfaces.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/DialectConversion.h"

using namespace mlir;
using namespace mlir::enzyme;

namespace {

Value invertMemref(Value inp, OpBuilder &builder, Location loc) {
  MemRefType iType = cast<MemRefType>(inp.getType());
  SmallVector<Value> dims;
  SmallVector<Value> dimSubOnes;
  SmallVector<Value> strides;
  Value negOne = arith::ConstantIndexOp::create(builder, loc, -1);
  int shapeDim = iType.getShape().size();
  for (int i = 0; i < shapeDim; i++) {
    Value dim = memref::DimOp::create(builder, loc, inp, i);
    dims.push_back(dim);
    auto dimSubOne = arith::AddIOp::create(builder, loc, dim, negOne);
    dimSubOnes.push_back(dimSubOne);
    strides.push_back(negOne);
  }
  Value view =
      memref::SubViewOp::create(builder, loc, inp, ValueRange(dimSubOnes),
                                ValueRange(dims), ValueRange(strides));
  return view;
}

SmallVector<AffineMap> getIndexingMapsArray(enzyme::GenericAdjointOp &op) {
  auto attr = op.getIndexingMapsAttr();
  SmallVector<AffineMap> indexingMaps;
  for (auto map : attr.getValue()) {
    indexingMaps.push_back(cast<AffineMapAttr>(map).getValue());
  }
  return indexingMaps;
}

template <typename T_>
struct GenericOpInterfaceReverse
    : public ReverseAutoDiffOpInterface::ExternalModel<
          GenericOpInterfaceReverse<T_>, T_> {
  LogicalResult createReverseModeAdjoint(Operation *op, OpBuilder &builder,
                                         MGradientUtilsReverse *gutils,
                                         SmallVector<Value> caches) const {
    auto linalgOp = cast<linalg::LinalgOp>(op);
    if (!linalgOp.hasPureBufferSemantics()) {
      llvm::errs() << "Linalg op with tensor semantics not yet supported\n";
      return failure();
    }

    linalg::LinalgOp newOp =
        cast<linalg::LinalgOp>(gutils->getNewFromOriginal(linalgOp));

    // Replace the op by a linalg.generic op if necessary
    IRRewriter rewriter(builder.getContext(), builder.getListener());
    auto failiureOrLinalgOp = generalizeNamedOp(rewriter, newOp);
    if (!failed(failiureOrLinalgOp)) {
      linalg::LinalgOp replacement = failiureOrLinalgOp.value();
      auto scope = OpBuilder::InsertionGuard(builder);
      builder.setInsertionPointAfter(newOp);
      builder.insert(replacement);
      newOp.erase();
      newOp = replacement;
    }

    auto cacheBuilder = OpBuilder(newOp, builder.getListener());

    // Calculate the iteration domain
    AffineMap aMap = newOp.getShapesToLoopsMap();
    SmallVector<Value> dims;
    for (OpOperand *input : newOp.getDpsInputOperands()) {
      auto shape = cast<MemRefType>(input->get().getType()).getShape();
      for (unsigned i = 0; i < shape.size(); i++) {
        auto dimI =
            arith::ConstantIndexOp::create(cacheBuilder, op->getLoc(), i);
        auto dim = memref::DimOp::create(cacheBuilder, op->getLoc(),
                                         input->get(), dimI);
        dims.push_back(dim);
      }
    }
    for (Value output : newOp.getDpsInits()) {
      auto shape = cast<MemRefType>(output.getType()).getShape();
      for (unsigned i = 0; i < shape.size(); i++) {
        auto dimI =
            arith::ConstantIndexOp::create(cacheBuilder, op->getLoc(), i);
        auto dim =
            memref::DimOp::create(cacheBuilder, op->getLoc(), output, dimI);
        dims.push_back(dim);
      }
    }

    SmallVector<Value> iterationDomains;
    SmallVector<int64_t> shapes;
    for (unsigned int i = 0; i < aMap.getNumResults(); i++) {
      AffineMap subMap = aMap.getSubMap({i});
      Value domain = affine::AffineApplyOp::create(cacheBuilder, op->getLoc(),
                                                   subMap, ValueRange(dims));
      iterationDomains.push_back(domain);
      shapes.push_back(ShapedType::kDynamic);
    }
    //

    SmallVector<Value> inputs, outputs;
    SmallVector<AffineMap> indexingMaps;
    SmallVector<utils::IteratorType> iteratorTypes{
        linalgOp.getNumLoops(), utils::IteratorType::parallel};

    for (OpOperand &output : linalgOp.getDpsInitsMutable()) {
      if (gutils->isConstantValue(output.get())) {
        continue;
      }
      indexingMaps.push_back(linalgOp.getMatchingIndexingMap(&output));
      Value out = gutils->invertPointerM(output.get(), builder);
      Value view = invertMemref(out, builder, op->getLoc());
      outputs.push_back(view);
    }

    for (OpOperand *input : linalgOp.getDpsInputOperands()) {
      if (gutils->isConstantValue(input->get())) {
        continue;
      }
      indexingMaps.push_back(linalgOp.getMatchingIndexingMap(input));
      Value inp = gutils->invertPointerM(input->get(), builder);
      Value view = invertMemref(inp, builder, op->getLoc());
      inputs.push_back(view);
    }

    ArrayAttr indexingMapsArrayAttr =
        builder.getAffineMapArrayAttr(indexingMaps);
    ArrayAttr iteratorTypesArrayAttr =
        builder.getArrayAttr(llvm::to_vector(llvm::map_range(
            iteratorTypes, [&](utils::IteratorType iter) -> mlir::Attribute {
              return linalg::IteratorTypeAttr::get(builder.getContext(), iter);
            })));
    auto adjoint = enzyme::GenericAdjointOp::create(
        builder, op->getLoc(), TypeRange(), ValueRange(outputs),
        ValueRange(inputs), indexingMapsArrayAttr, iteratorTypesArrayAttr,
        StringAttr(), StringAttr());

    int numInputs = inputs.size();
    auto buildFuncReturnOp = [&gutils, numInputs](OpBuilder &builder,
                                                  Block *oBB) {
      auto loc = oBB->rbegin()->getLoc();
      SmallVector<Value> retargs;
      for (auto arg : oBB->getArguments()) {
        retargs.push_back(gutils->invertPointerM(arg, builder));
      }
      enzyme::AddToOp::create(builder, loc,
                              ValueRange{retargs}.take_front(numInputs));
      return;
    };

    Region *newOpRegion = newOp.getBlock()->getParent();
    Region *adjointRegion = &adjoint.getRegion();
    int numInputsAdjoint = adjoint.getInputs().size();
    Location loc = op->getLoc();
    int numCaches = 0;
    SmallVector<Value> pushCaches;

    auto hook = [newOpRegion, adjointRegion, loc, &numCaches = numCaches,
                 numInputsAdjoint, &pushCaches = pushCaches](Type t) {
      OpBuilder builder(newOpRegion);
      Value pushCache = enzyme::InitOp::create(builder, loc, t);
      pushCaches.push_back(pushCache);
      newOpRegion->addArgument(t, loc);

      Value popCache =
          adjointRegion->insertArgument(numInputsAdjoint + numCaches, t, loc);
      numCaches++;
      return std::make_pair(pushCache, popCache);
    };

    auto sub = gutils->Logic.differentiate(
        gutils, *linalgOp.getBlock()->getParent(), adjoint.getRegion(),
        buildFuncReturnOp, hook);
    if (!sub.succeeded())
      return sub;

    auto newOpYield = cast<linalg::YieldOp>(
        cast<linalg::GenericOp>(newOp).getBodyRegion().front().getTerminator());
    for (Value pc : pushCaches) {
      newOpYield.getValuesMutable().append(pc);
    }

    Block *body = &(adjoint.getRegion().front());
    auto yieldOp = cast<enzyme::AddToOp>(body->getTerminator());
    for (auto opOperand : yieldOp.getOperands()) {
      body->addArgument(opOperand.getType(), opOperand.getLoc());
    }

    OpBuilder builderAdd(yieldOp);

    auto newIndexingMaps = newOp.getIndexingMapsArray();
    auto indexingMapsAdjoint = getIndexingMapsArray(adjoint);
    for (int i = 0; i < numCaches; i++) {
      Value cacheArg = body->getArgument(outputs.size() + i);

      Type ct = cacheArg.getType();
      Type type = MemRefType::get(shapes, ct);
      auto alloc = memref::AllocOp::create(cacheBuilder, op->getLoc(), type,
                                           ValueRange(iterationDomains));
      Value cache = gutils->initAndPushCache(alloc, cacheBuilder);
      // TODO use higher level API
      alloc->setAttr(alloc.getOperandSegmentSizesAttrName(),
                     cacheBuilder.getDenseI32ArrayAttr(
                         {static_cast<int32_t>(iterationDomains.size()), 0}));

      cast<linalg::GenericOp>(newOp).getOutputsMutable().append(
          ValueRange({alloc}));
      newIndexingMaps.push_back(AffineMap::getMultiDimIdentityMap(
          iterationDomains.size(), cacheBuilder.getContext()));

      builderAdd.setInsertionPoint(adjoint);
      Value retrievedValue = gutils->popCache(cache, builderAdd);
      retrievedValue = invertMemref(retrievedValue, builderAdd, op->getLoc());
      adjoint.getInputsMutable().append(ValueRange({retrievedValue}));
      indexingMapsAdjoint.insert(
          indexingMapsAdjoint.begin() + numInputsAdjoint + i,
          AffineMap::getMultiDimIdentityMap(iterationDomains.size(),
                                            builderAdd.getContext()));
    }
    SmallVector<Attribute> indexingMapsAttr;
    SmallVector<Attribute> indexingMapsAttrAdjoint;
    for (auto &map : newIndexingMaps) {
      indexingMapsAttr.push_back(AffineMapAttr::get(map));
    }
    for (auto &map : indexingMapsAdjoint) {
      indexingMapsAttrAdjoint.push_back(AffineMapAttr::get(map));
    }
    cast<linalg::GenericOp>(newOp).setIndexingMapsAttr(
        cacheBuilder.getArrayAttr(indexingMapsAttr));
    adjoint->setAttr(adjoint.getIndexingMapsAttrName(),
                     builder.getArrayAttr(indexingMapsAttrAdjoint));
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

class GenericFwd
    : public AutoDiffOpInterface::ExternalModel<GenericFwd, linalg::GenericOp> {
public:
  LogicalResult createForwardModeTangent(Operation *orig, OpBuilder &builder,
                                         MGradientUtils *gutils) const {

    auto op = cast<linalg::GenericOp>(orig);

    // For all active results, add shadow types.
    // For now, assuming all results are relevant.
    Operation *newOp = gutils->getNewFromOriginal(op);
    SmallVector<Type> newOpResultTypes;
    newOpResultTypes.reserve(op->getNumResults() * 2);
    for (auto &&[result, init] :
         llvm::zip_equal(op->getResults(), op.getOutputs())) {
      newOpResultTypes.push_back(result.getType());
      if (gutils->isConstantValue(result) && gutils->isConstantValue(init)) {
        continue;
      }
      auto typeIface = dyn_cast<AutoDiffTypeInterface>(result.getType());
      if (!typeIface) {
        op->emitError() << " AutoDiffTypeInterface not implemented for "
                        << result.getType() << "\n";
        return failure();
      }
      newOpResultTypes.push_back(typeIface.getShadowType(gutils->width));
    }

    SmallVector<Value> newInputs;
    SmallVector<Value> newOutputs;
    SmallVector<AffineMap> indexingMaps;
    {
      size_t idx = 0;
      for (Value operand : op.getInputs()) {
        newInputs.push_back(gutils->getNewFromOriginal(operand));
        indexingMaps.push_back(op.getIndexingMapsArray()[idx]);
        if (!gutils->isConstantValue(operand)) {
          newInputs.push_back(gutils->invertPointerM(operand, builder));
          indexingMaps.push_back(op.getIndexingMapsArray()[idx]);
        }
        idx++;
      }
      for (auto &&[operand, res, oarg] :
           llvm::zip_equal(op.getOutputs(), op->getResults(),
                           op.getRegion().front().getArguments().slice(
                               op.getInputs().size()))) {
        newOutputs.push_back(gutils->getNewFromOriginal(operand));
        indexingMaps.push_back(op.getIndexingMapsArray()[idx]);
        bool shadow = false;
        if (!gutils->isConstantValue(operand)) {
          shadow = true;
          newOutputs.push_back(gutils->invertPointerM(operand, builder));
          indexingMaps.push_back(op.getIndexingMapsArray()[idx]);
        } else if (!gutils->isConstantValue(res)) {
          auto typeIface = dyn_cast<AutoDiffTypeInterface>(operand.getType());
          shadow = true;
          newOutputs.push_back(
              typeIface.createNullValue(builder, operand.getLoc()));
          indexingMaps.push_back(op.getIndexingMapsArray()[idx]);
        }

        if (shadow && gutils->isConstantValue(oarg)) {
          auto typeIface = dyn_cast<AutoDiffTypeInterface>(oarg.getType());
          auto newBA = cast<BlockArgument>(gutils->getNewFromOriginal(oarg));
          newBA.getOwner()->insertArgument(newBA.getArgNumber() + 1,
                                           typeIface.getShadowType(),
                                           newBA.getLoc());
        }

        idx++;
      }
    }
    // We are assuming the op can forward additional operands, listed
    // immediately after the original operands, to the same regions.
    // ^^
    // Our interface guarantees this.
    // We also assume that the region-holding op returns all of the values
    // yielded by terminators, and only those values.

    auto replacement = linalg::GenericOp::create(
        builder, op.getLoc(), newOpResultTypes, newInputs, newOutputs,
        indexingMaps, op.getIteratorTypesArray(),
        /*doc*/ "",
        /*libraryCall*/ "");

    assert(replacement->getNumResults() == newOpResultTypes.size());
    for (auto &&[region, replacementRegion] :
         llvm::zip(newOp->getRegions(), replacement->getRegions())) {
      replacementRegion.takeBody(region);
    }

    // Inject the mapping for the new results into GradientUtil's shadow
    // table.
    SmallVector<Value> reps;
    size_t idx = 0;
    for (OpResult r : op->getResults()) {
      // TODO only if used
      reps.push_back(replacement->getResult(idx));
      idx++;
      if (!gutils->isConstantValue(r)) {
        auto inverted = gutils->invertedPointers.lookupOrNull(r);
        assert(inverted);
        gutils->invertedPointers.map(r, replacement->getResult(idx));
        inverted.replaceAllUsesWith(replacement->getResult(idx));
        gutils->erase(inverted.getDefiningOp());
        idx++;
      }
    }

    // Differentiate body.
    for (auto &origRegion : op->getRegions()) {
      for (auto &origBlock : origRegion) {
        for (Operation &o : origBlock) {
          if (failed(gutils->visitChild(&o))) {
            return failure();
          }
        }
      }
    }

    // Replace all uses of original results
    gutils->replaceOrigOpWith(op, reps);
    gutils->erase(newOp);
    gutils->originalToNewFn.map(orig, replacement.getOperation());

    return success();
  }
};

// The derivative rules below cover linalg.matmul and linalg.batch_matmul with
// any indexing maps their verifiers accept, on tensors with one floating-point
// element type shared by all operands, at vector width 1.
template <typename OpTy> constexpr bool isMatmulOp() {
  return llvm::is_one_of<OpTy, linalg::MatmulOp, linalg::BatchMatmulOp>::value;
}

// Buffer semantics are checked first: a matmul on buffers has no result, so
// its activity is that of its operands.
LogicalResult checkMatmulBufferSemantics(linalg::LinalgOp op,
                                         MGradientUtils *gutils) {
  if (op.hasPureTensorSemantics() ||
      llvm::all_of(op->getOperands(),
                   [&](Value v) { return gutils->isConstantValue(v); }))
    return success();
  return op->emitError() << "differentiating " << op->getName()
                         << " with buffer semantics is not yet supported";
}

LogicalResult checkMatmulSupported(linalg::LinalgOp op,
                                   MGradientUtils *gutils) {
  if (gutils->width != 1)
    return op->emitError() << "differentiating " << op->getName()
                           << " in vector mode is not yet supported";
  Type elementType = getElementTypeOrSelf(op.getDpsInits()[0].getType());
  if (!isa<FloatType>(elementType))
    return op->emitError() << "differentiating " << op->getName()
                           << " needs a floating-point result";
  for (Value v : op.getDpsInputs())
    if (getElementTypeOrSelf(v.getType()) != elementType)
      return op->emitError() << "differentiating " << op->getName()
                             << " with mixed element types is not yet "
                                "supported";
  return success();
}

// R = C + A B is linear in each operand, so its tangent dR = dC + dA B + A dB
// is the op itself with one operand replaced by its tangent. Chaining the
// terms through outs keeps every one the same op with the original indexing
// maps.
template <typename OpTy>
struct MatmulOpFwd
    : public AutoDiffOpInterface::ExternalModel<MatmulOpFwd<OpTy>, OpTy> {
  LogicalResult createForwardModeTangent(Operation *orig, OpBuilder &builder,
                                         MGradientUtils *gutils) const {
    auto op = cast<linalg::LinalgOp>(orig);
    if (failed(checkMatmulBufferSemantics(op, gutils)))
      return failure();
    if (!op.hasPureTensorSemantics())
      return success();
    if (gutils->isConstantValue(orig->getResult(0)))
      return success();
    if (failed(checkMatmulSupported(op, gutils)))
      return failure();

    Value lhs = op.getDpsInputs()[0], rhs = op.getDpsInputs()[1];
    Value init = op.getDpsInits()[0];
    Value acc;
    if (gutils->isConstantValue(init)) {
      auto iface =
          cast<AutoDiffTypeInterface>(gutils->getShadowType(init.getType()));
      acc = iface.createNullValue(builder, orig->getLoc());
    } else {
      acc = gutils->invertPointerM(init, builder);
    }

    // The cloned op's body has been given shadow arguments for a body
    // differentiation this rule doesn't do, so rebuild the primal from the
    // original instead.
    Operation *newOp = gutils->getNewFromOriginal(orig);
    IRMapping mapping;
    for (Value operand : orig->getOperands())
      mapping.map(operand, gutils->getNewFromOriginal(operand));
    Operation *primal = builder.clone(*orig, mapping);

    auto addTerm = [&](Value termLhs, Value termRhs) {
      Operation *term = builder.clone(*primal);
      term->setOperands({termLhs, termRhs, acc});
      acc = term->getResult(0);
    };
    if (!gutils->isConstantValue(lhs))
      addTerm(gutils->invertPointerM(lhs, builder),
              gutils->getNewFromOriginal(rhs));
    if (!gutils->isConstantValue(rhs))
      addTerm(gutils->getNewFromOriginal(lhs),
              gutils->invertPointerM(rhs, builder));

    gutils->setDiffe(orig->getResult(0), acc, builder);
    gutils->replaceOrigOpWith(orig, primal->getResults());
    gutils->erase(newOp);
    gutils->originalToNewFn.map(orig, primal);
    return success();
  }
};

// The loop dims `map` returns, in order.
SmallVector<unsigned> resultDims(AffineMap map) {
  SmallVector<unsigned> dims;
  for (AffineExpr expr : map.getResults())
    dims.push_back(cast<AffineDimExpr>(expr).getPosition());
  return dims;
}

// An input map linalg.matmul's verifier accepts, with loop dims m, n, k as
// d0, d1, d2: a matrix over `own` (m for the lhs, n for the rhs) and k, in
// either order, or a vector over k.
bool isMatmulInputMap(AffineMap map, unsigned own) {
  SmallVector<unsigned> dims = resultDims(map);
  if (dims.size() == 1)
    return dims[0] == 2;
  return dims.size() == 2 && llvm::is_contained(dims, own) &&
         llvm::is_contained(dims, 2u);
}

// An input map linalg.batch_matmul's verifier accepts, with loop dims b, m, n,
// k as d0..d3, for a matrix per batch: b first, then `own` (m for the lhs, n
// for the rhs) and k in either order. The verifier also accepts a matrix or
// vector shared across the batch, which these rules don't emit.
bool isBatchMatmulInputMap(AffineMap map, unsigned own) {
  SmallVector<unsigned> dims = resultDims(map);
  return dims.size() == 3 && dims[0] == 0 && llvm::is_contained(dims, own) &&
         llvm::is_contained(dims, 3u);
}

// Whether OpTy's verifier accepts these lhs, rhs and output maps, over its
// loop dims numbered as in its default maps.
template <typename OpTy>
bool acceptsMaps(AffineMap lhs, AffineMap rhs, AffineMap out) {
  if constexpr (std::is_same_v<OpTy, linalg::MatmulOp>)
    return isMatmulInputMap(lhs, 0) && isMatmulInputMap(rhs, 1) &&
           ArrayRef<unsigned>(resultDims(out)) == ArrayRef<unsigned>{0, 1};
  else
    return isBatchMatmulInputMap(lhs, 1) && isBatchMatmulInputMap(rhs, 2) &&
           ArrayRef<unsigned>(resultDims(out)) == ArrayRef<unsigned>{0, 1, 2};
}

// Renames loop dim d of `map` to perm[d].
AffineMap renameDims(AffineMap map, ArrayRef<unsigned> perm) {
  SmallVector<AffineExpr> dims;
  for (unsigned p : perm)
    dims.push_back(getAffineDimExpr(p, map.getContext()));
  return map.replaceDimsAndSymbols(dims, {}, map.getNumDims(), 0);
}

// Emits acc + a b summed over the loop dim `outMap` lacks, where (aMap, bMap,
// outMap) share one loop space, as an OpTy whose verifier accepts the maps as
// they are, under some renaming of the loop dims and with the operands in
// either order. No operand is transposed first. Returns null if there is no
// such op.
template <typename OpTy>
Value createMatmulAdjoint(OpBuilder &builder, Location loc, Type type, Value a,
                          AffineMap aMap, Value b, AffineMap bMap,
                          AffineMap outMap, Value acc) {
  auto create = [&](Value lhs, Value rhs, ArrayRef<AffineMap> maps) {
    auto op = OpTy::create(builder, loc, TypeRange{type}, ValueRange{lhs, rhs},
                           ValueRange{acc});
    op.setIndexingMapsAttr(builder.getAffineMapArrayAttr(maps));
    return op->getResult(0);
  };
  SmallVector<unsigned> perm =
      llvm::to_vector(llvm::seq(0u, outMap.getNumDims()));
  do {
    AffineMap l = renameDims(aMap, perm), r = renameDims(bMap, perm);
    AffineMap o = renameDims(outMap, perm);
    if (acceptsMaps<OpTy>(l, r, o))
      return create(a, b, {l, r, o});
    if (acceptsMaps<OpTy>(r, l, o))
      return create(b, a, {r, l, o});
  } while (std::next_permutation(perm.begin(), perm.end()));
  return Value();
}

// The adjoints of R = C + A B are dA += dR B^T, dB += A^T dR and dC += dR:
// the adjoint of an input is the same contraction with that input and the
// output trading places, summed over the loop dim the input lacks. Each is
// the same op, accumulating into the existing adjoint through outs, with maps
// chosen so that no operand is transposed first.
//
// Each input must use every loop dim but one. A matmul's vector input
// broadcasts over a dim only the output uses, so the other input's adjoint
// would sum dR over it first; a batch_matmul's operand shared across the
// batch has an adjoint that sums over the batch. Neither is supported yet.
template <typename OpTy>
struct MatmulOpRev
    : public ReverseAutoDiffOpInterface::ExternalModel<MatmulOpRev<OpTy>,
                                                       OpTy> {
  LogicalResult createReverseModeAdjoint(Operation *orig, OpBuilder &builder,
                                         MGradientUtilsReverse *gutils,
                                         SmallVector<Value> caches) const {
    auto op = cast<linalg::LinalgOp>(orig);
    if (failed(checkMatmulBufferSemantics(op, gutils)))
      return failure();
    if (!op.hasPureTensorSemantics())
      return success();
    Value result = orig->getResult(0);
    if (gutils->isConstantValue(result))
      return success();
    if (failed(checkMatmulSupported(op, gutils)))
      return failure();
    SmallVector<AffineMap> maps = op.getIndexingMapsArray();
    unsigned inputRank = op.getNumLoops() - 1;
    if (maps[0].getNumResults() != inputRank ||
        maps[1].getNumResults() != inputRank) {
      if constexpr (std::is_same_v<OpTy, linalg::MatmulOp>)
        return op->emitError() << "differentiating " << op->getName()
                               << " with a broadcast vector operand is not "
                                  "yet supported";
      else
        return op->emitError() << "differentiating " << op->getName()
                               << " with an operand shared across the batch "
                                  "is not yet supported";
    }

    Value lhs = op.getDpsInputs()[0], rhs = op.getDpsInputs()[1];
    Value init = op.getDpsInits()[0];
    bool lhsActive = !gutils->isConstantValue(lhs);
    bool rhsActive = !gutils->isConstantValue(rhs);
    Location loc = orig->getLoc();

    Value dResult = gutils->diffe(result, builder);
    gutils->zeroDiffe(result, builder);

    // cacheValues pushes rhs for the lhs adjoint, then lhs for the rhs one.
    unsigned cacheIdx = 0;
    Value primalRhs =
        lhsActive ? gutils->popCache(caches[cacheIdx++], builder) : Value();
    Value primalLhs =
        rhsActive ? gutils->popCache(caches[cacheIdx++], builder) : Value();

    auto addAdjoint = [&](Value target, AffineMap targetMap, Value a,
                          AffineMap aMap, Value b, AffineMap bMap) {
      Value dTarget = gutils->diffe(target, builder);
      Value term = createMatmulAdjoint<OpTy>(builder, loc, dTarget.getType(), a,
                                             aMap, b, bMap, targetMap, dTarget);
      if (!term)
        return failure();
      gutils->setDiffe(target, term, builder);
      return success();
    };
    if (lhsActive &&
        failed(addAdjoint(lhs, maps[0], dResult, maps[2], primalRhs, maps[1])))
      return op->emitError()
             << "no " << op->getName() << " expresses the lhs adjoint";
    if (rhsActive &&
        failed(addAdjoint(rhs, maps[1], primalLhs, maps[0], dResult, maps[2])))
      return op->emitError()
             << "no " << op->getName() << " expresses the rhs adjoint";
    if (!gutils->isConstantValue(init))
      gutils->addToDiffe(init, dResult, builder);
    return success();
  }

  SmallVector<Value> cacheValues(Operation *orig,
                                 MGradientUtilsReverse *gutils) const {
    auto op = cast<linalg::LinalgOp>(orig);
    SmallVector<Value> caches;
    if (!op.hasPureTensorSemantics() ||
        gutils->isConstantValue(orig->getResult(0)))
      return caches;
    Value lhs = op.getDpsInputs()[0], rhs = op.getDpsInputs()[1];
    OpBuilder cacheBuilder(gutils->getNewFromOriginal(orig));
    if (!gutils->isConstantValue(lhs))
      caches.push_back(gutils->initAndPushCache(gutils->getNewFromOriginal(rhs),
                                                cacheBuilder));
    if (!gutils->isConstantValue(rhs))
      caches.push_back(gutils->initAndPushCache(gutils->getNewFromOriginal(lhs),
                                                cacheBuilder));
    return caches;
  }

  LogicalResult createShadowValues(Operation *op, OpBuilder &builder,
                                   MGradientUtilsReverse *gutils) const {
    return success();
  }
};

#include "Implementations/LinalgDerivatives.inc"
} // namespace

// linalg.matmul and linalg.batch_matmul are routed to their own reverse rule
// here: an op takes only the first model attached for an interface.
template <typename T> void attachReverseInterface(MLIRContext *context) {
  if constexpr (isMatmulOp<T>())
    T::template attachInterface<MatmulOpRev<T>>(*context);
  else
    T::template attachInterface<GenericOpInterfaceReverse<T>>(*context);
}

template <typename... Ts> void attachAllInterfaces(MLIRContext *context) {
  (attachReverseInterface<Ts>(context), ...);
}

void mlir::enzyme::registerLinalgDialectAutoDiffInterface(
    DialectRegistry &registry) {
  registry.addExtension(+[](MLIRContext *context, linalg::LinalgDialect *) {
    registerInterfaces(context);
    linalg::GenericOp::attachInterface<GenericFwd>(*context);
    linalg::MatmulOp::attachInterface<MatmulOpFwd<linalg::MatmulOp>>(*context);
    linalg::BatchMatmulOp::attachInterface<MatmulOpFwd<linalg::BatchMatmulOp>>(
        *context);
    attachAllInterfaces<
#define GET_OP_LIST
#include "mlir/Dialect/Linalg/IR/LinalgStructuredOps.cpp.inc"
        >(context);
  });
}
