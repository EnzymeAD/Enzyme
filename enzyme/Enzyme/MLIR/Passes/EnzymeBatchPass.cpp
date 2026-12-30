//===- EnzymeBatchPass.cpp - Replace calls with their batched versions
//------------ //
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements a pass to lower gpu kernels in NVVM/gpu dialects into
// a generic parallel for representation
//===----------------------------------------------------------------------===//

#include "Passes/EnzymeBatchPass.h"
#include "Dialect/Ops.h"
#include "Interfaces/GradientUtilsReverse.h"
#include "PassDetails.h"
#include "Passes/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "llvm/ADT/TypeSwitch.h"

#define DEBUG_TYPE "enzyme-batch"

using namespace mlir;
using namespace mlir::enzyme;
using namespace enzyme;

namespace mlir {
namespace enzyme {
#define GEN_PASS_DEF_BATCHPASS
#include "Passes/Passes.h.inc"
} // namespace enzyme
} // namespace mlir

namespace mlir {
namespace enzyme {
namespace batchutils {

mlir::TensorType applyBatchSizes(mlir::Type Ty,
                                 llvm::ArrayRef<int64_t> batchSizes) {
  auto T = dyn_cast<TensorType>(Ty);
  if (!T) {
    return RankedTensorType::get(batchSizes, Ty);
  }

  SmallVector<int64_t> shape(batchSizes.begin(), batchSizes.end());
  shape.append(T.getShape().begin(), T.getShape().end());
  auto T2 = T.clone(shape);
  return T2;
}

LogicalResult handleCallLikeOp(
    Operation *callLike, StringRef symbolAttrName, OpBuilder &builder,
    IRMapping &mapper, llvm::ArrayRef<int64_t> batchSizes,
    std::map<BatchCacheKey, FunctionOpInterface> &batchedFunctionCache) {
  auto calledFunc = SymbolTable::lookupNearestSymbolFrom<FunctionOpInterface>(
      callLike, callLike->getAttrOfType<SymbolRefAttr>(symbolAttrName));

  if (!calledFunc) {
    return failure();
  }

  std::string fnName = "batched_" + calledFunc.getName().str();
  FunctionOpInterface batchedFunc = batchCloneFunction(
      builder, calledFunc, fnName, batchSizes, batchedFunctionCache);

  if (!batchedFunc) {
    return failure();
  }

  // Create new call operation to the batched function
  SmallVector<Value> newOperands;
  for (auto operand : callLike->getOperands())
    newOperands.push_back(mapper.lookup(operand));

  SmallVector<Type> resultTypes =
      llvm::map_to_vector(callLike->getResultTypes(), [&](Type Ty) -> Type {
        return applyBatchSizes(Ty, batchSizes);
      });

  Operation *newCallLike =
      builder.create(callLike->getLoc(), callLike->getName().getIdentifier(),
                     newOperands, resultTypes, callLike->getAttrs());

  newCallLike->setAttr(symbolAttrName, SymbolRefAttr::get(batchedFunc));

  for (auto [oldRes, newRes] :
       llvm::zip_equal(callLike->getResults(), newCallLike->getResults())) {
    mapper.map(oldRes, newRes);
  }

  return success();
}

// Permute a shadow tensor between (batch..., width, inner...) and
// (width, batch..., inner...).
static SmallVector<int64_t>
makeBatchWidthPerm(int64_t rank, int64_t numBatchDims, bool toWidthFirst) {
  SmallVector<int64_t> perm;
  perm.reserve(rank);
  if (toWidthFirst) {
    perm.push_back(numBatchDims);
    for (int64_t i = 0; i < numBatchDims; ++i)
      perm.push_back(i);
  } else {
    for (int64_t i = 0; i < numBatchDims; ++i)
      perm.push_back(i + 1);
    perm.push_back(0);
  }
  for (int64_t i = numBatchDims + 1; i < rank; ++i)
    perm.push_back(i);
  return perm;
}

// Batch a vector-mode (width > 1) differentiation op (call- or region-based),
// permuting shadow operands/results between (batch..., width, inner...) and
// (width, batch..., inner...).
template <typename DiffOpTy>
static LogicalResult handleVectorDiffOp(
    DiffOpTy diffOp, OpBuilder &builder, IRMapping &mapper,
    llvm::ArrayRef<int64_t> batchSizes,
    std::map<BatchCacheKey, FunctionOpInterface> &batchedFunctionCache) {
  constexpr bool isRegion =
      std::is_same_v<DiffOpTy, enzyme::ForwardDiffRegionOp> ||
      std::is_same_v<DiffOpTy, enzyme::AutoDiffRegionOp>;

  FunctionOpInterface calledFunc;
  if constexpr (!isRegion) {
    calledFunc = SymbolTable::lookupNearestSymbolFrom<FunctionOpInterface>(
        diffOp, diffOp.getFnAttr());
    if (!calledFunc)
      return failure();
  }

  SmallVector<bool> isShadowIn(diffOp->getNumOperands(), false);
  for (OpOperand *opnd : diffOp.getShadowOperands())
    isShadowIn[opnd->getOperandNumber()] = true;

  SmallVector<bool> isShadowOut(diffOp->getNumResults(), false);
  for (OpResult res : diffOp.getShadowResults())
    isShadowOut[res.getResultNumber()] = true;

  int64_t numBatchDims = static_cast<int64_t>(batchSizes.size());
  for (auto [idx, operand] : llvm::enumerate(diffOp->getOperands())) {
    if (!isShadowIn[idx])
      continue;
    auto rtt = dyn_cast<RankedTensorType>(mapper.lookup(operand).getType());
    if (!rtt || rtt.getRank() <= numBatchDims)
      return failure();
  }

  SmallVector<Type> resultTypes;
  for (auto [idx, ty] : llvm::enumerate(diffOp->getResultTypes())) {
    TensorType batchedTy = applyBatchSizes(ty, batchSizes);
    if (!isShadowOut[idx]) {
      resultTypes.push_back(batchedTy);
      continue;
    }
    auto rtt = dyn_cast<RankedTensorType>(batchedTy);
    if (!rtt || rtt.getRank() <= numBatchDims)
      return failure();
    SmallVector<int64_t> shape;
    for (int64_t d : makeBatchWidthPerm(rtt.getRank(), numBatchDims, true))
      shape.push_back(rtt.getDimSize(d));
    resultTypes.push_back(rtt.clone(shape));
  }

  FunctionOpInterface batchedFunc;
  if constexpr (!isRegion) {
    batchedFunc = batchCloneFunction(builder, calledFunc,
                                     "batched_" + calledFunc.getName().str(),
                                     batchSizes, batchedFunctionCache);
    if (!batchedFunc)
      return failure();
  }

  Location loc = diffOp.getLoc();
  SmallVector<Value> newOperands;
  for (auto [idx, operand] : llvm::enumerate(diffOp->getOperands())) {
    Value mapped = mapper.lookup(operand);
    if (isShadowIn[idx]) {
      auto rtt = cast<RankedTensorType>(mapped.getType());
      mapped = enzyme::TransposeOp::create(
          builder, loc, mapped,
          makeBatchWidthPerm(rtt.getRank(), numBatchDims, true));
    }
    newOperands.push_back(mapped);
  }

  OperationState state(loc, diffOp->getName());
  state.addOperands(newOperands);
  state.addTypes(resultTypes);
  state.addAttributes(diffOp->getAttrs());
  for (unsigned i = 0; i < diffOp->getNumRegions(); ++i)
    state.addRegion();
  Operation *newOp = builder.create(state);

  if constexpr (!isRegion) {
    newOp->setAttr("fn", SymbolRefAttr::get(batchedFunc));
  } else {
    for (auto &&[oldReg, newReg] :
         llvm::zip(diffOp->getRegions(), newOp->getRegions()))
      batchCloneRegion(builder, &oldReg, &newReg, mapper, batchSizes,
                       batchedFunctionCache);
  }

  for (auto [idx, oldRes, newRes] :
       llvm::enumerate(diffOp->getResults(), newOp->getResults())) {
    Value mappedRes = newRes;
    if (isShadowOut[idx]) {
      auto rtt = cast<RankedTensorType>(newRes.getType());
      mappedRes = enzyme::TransposeOp::create(
          builder, loc, newRes,
          makeBatchWidthPerm(rtt.getRank(), numBatchDims, false));
    }
    mapper.map(oldRes, mappedRes);
  }
  return success();
}

LogicalResult handleCallOp(
    func::CallOp callOp, OpBuilder &builder, IRMapping &mapper,
    llvm::ArrayRef<int64_t> batchSizes,
    std::map<BatchCacheKey, FunctionOpInterface> &batchedFunctionCache) {
  return handleCallLikeOp(callOp, "callee", builder, mapper, batchSizes,
                          batchedFunctionCache);
}

namespace {

template <typename DenseIntArrayAttrT, typename IntT>
Attribute offsetDenseIntArray(DenseIntArrayAttrT denseAttr, int64_t offset) {
  SmallVector<IntT> newDims;
  newDims.reserve(denseAttr.size());
  for (IntT d : denseAttr.asArrayRef())
    newDims.push_back(d + static_cast<IntT>(offset));
  return DenseIntArrayAttrT::get(denseAttr.getContext(), newDims);
}

NamedAttrList offsetDimensionAttrs(Operation &src, OpBuilder &builder,
                                   int64_t offset) {
  NamedAttrList attrs;
  for (NamedAttribute attr : src.getAttrs()) {
    StringRef name = attr.getName().strref();
    Attribute val = attr.getValue();
    if (name.contains("dimensions")) {
      if (auto dense = dyn_cast<DenseI64ArrayAttr>(val)) {
        val = offsetDenseIntArray<DenseI64ArrayAttr, int64_t>(dense, offset);
      } else if (auto dense = dyn_cast<DenseI32ArrayAttr>(val)) {
        val = offsetDenseIntArray<DenseI32ArrayAttr, int32_t>(dense, offset);
      } else if (auto dense = dyn_cast<DenseI16ArrayAttr>(val)) {
        val = offsetDenseIntArray<DenseI16ArrayAttr, int16_t>(dense, offset);
      } else if (auto dense = dyn_cast<DenseI8ArrayAttr>(val)) {
        val = offsetDenseIntArray<DenseI8ArrayAttr, int8_t>(dense, offset);
      } else if (auto arrAttr = dyn_cast<ArrayAttr>(val)) {
        if (llvm::all_of(arrAttr,
                         [](Attribute el) { return isa<IntegerAttr>(el); })) {
          SmallVector<Attribute> newDims;
          newDims.reserve(arrAttr.size());
          for (Attribute el : arrAttr) {
            auto intAttr = cast<IntegerAttr>(el);
            newDims.push_back(IntegerAttr::get(intAttr.getType(),
                                               intAttr.getValue() + offset));
          }
          val = builder.getArrayAttr(newDims);
        }
      }
    } else if (name.contains("dimension")) {
      if (auto intAttr = dyn_cast<IntegerAttr>(val)) {
        val = IntegerAttr::get(intAttr.getType(), intAttr.getValue() + offset);
      }
    }
    attrs.append(attr.getName(), val);
  }
  return attrs;
}

} // namespace

void batchCloneBlock(
    OpBuilder &builder, Block *blk, IRMapping &mapper,
    llvm::ArrayRef<int64_t> batchSizes,
    std::map<BatchCacheKey, FunctionOpInterface> &batchedFunctionCache,
    bool withoutTerminator) {
  for (auto &src : *blk) {
    if (auto callOp = dyn_cast<func::CallOp>(&src)) {
      if (succeeded(handleCallOp(callOp, builder, mapper, batchSizes,
                                 batchedFunctionCache)))
        continue;
    }

    auto diffRes =
        llvm::TypeSwitch<Operation *, LogicalResult>(&src)
            .Case<enzyme::ForwardDiffOp, enzyme::AutoDiffOp>([&](auto op) {
              if (op.getWidth() > 1 && !batchSizes.empty())
                return handleVectorDiffOp(op, builder, mapper, batchSizes,
                                          batchedFunctionCache);
              return handleCallLikeOp(op, "fn", builder, mapper, batchSizes,
                                      batchedFunctionCache);
            })
            .Case<enzyme::ForwardDiffRegionOp, enzyme::AutoDiffRegionOp>(
                [&](auto op) {
                  if (op.getWidth() > 1 && !batchSizes.empty())
                    return handleVectorDiffOp(op, builder, mapper, batchSizes,
                                              batchedFunctionCache);
                  return failure();
                })
            .Default([](Operation *) { return failure(); });
    if (succeeded(diffRes))
      continue;

    if (auto ifaceOp = dyn_cast<BatchOpInterface>(&src)) {
      auto res = ifaceOp.createBatch(builder, mapper, batchSizes);
      if (res.succeeded())
        continue;
    }

    SmallVector<Value, 8> operands;
    SmallVector<Block *, 2> successors;

    // Remap the operands.
    operands.reserve(src.getNumOperands());
    for (auto opValue : src.getOperands())
      operands.push_back(mapper.lookup(opValue));

    if (withoutTerminator && src.hasTrait<OpTrait::IsTerminator>()) {
      // map the operands and the results
      for (unsigned i = 0, e = src.getNumResults(); i != e; ++i)
        mapper.map(src.getResult(i), operands[i]);
      continue;
    }

    // Remap the successors.
    successors.reserve(src.getNumSuccessors());
    for (Block *successor : src.getSuccessors())
      successors.push_back(mapper.lookup(successor));

    if (src.getNumOperands() == 0) {
      Operation *newOp = Operation::create(
          src.getLoc(), src.getName(), src.getResultTypes(), operands,
          src.getDiscardableAttrDictionary(), src.getPropertiesStorage(),
          successors, src.getNumRegions());

      // Clone the regions.
      for (auto &&[oldReg, newReg] :
           llvm::zip(src.getRegions(), newOp->getRegions())) {
        batchCloneRegion(builder, &oldReg, &newReg, mapper, batchSizes,
                         batchedFunctionCache);
      }

      builder.insert(newOp);

      // Broadcast each result across the batch dimensions.
      for (unsigned i = 0, e = src.getNumResults(); i != e; ++i) {
        Value newRes = newOp->getResult(i);
        Value bcast = enzyme::BroadcastOp::create(
            builder, src.getLoc(),
            applyBatchSizes(newRes.getType(), batchSizes), newRes,
            builder.getDenseI64ArrayAttr(batchSizes));
        mapper.map(src.getResult(i), bcast);
      }
      continue;
    }

    SmallVector<Type> resultTypes(src.getResultTypes().begin(),
                                  src.getResultTypes().end());
    for (auto &Ty : resultTypes) {
      Ty = applyBatchSizes(Ty, batchSizes);
    }

    NamedAttrList attrs = offsetDimensionAttrs(src, builder, batchSizes.size());

    Operation *newOp = Operation::create(
        src.getLoc(), src.getName(), resultTypes, operands, std::move(attrs),
        src.getPropertiesStorage(), successors, src.getNumRegions());

    // Clone the regions.
    for (auto &&[oldReg, newReg] :
         llvm::zip(src.getRegions(), newOp->getRegions())) {
      batchCloneRegion(builder, &oldReg, &newReg, mapper, batchSizes,
                       batchedFunctionCache);
    }

    // Remember the mapping of any results.
    for (unsigned i = 0, e = src.getNumResults(); i != e; ++i)
      mapper.map(src.getResult(i), newOp->getResult(i));

    builder.insert(newOp);
  }
}

void batchCloneRegion(
    OpBuilder &builder, Region *src, Region *dest, IRMapping &mapper,
    llvm::ArrayRef<int64_t> batchSizes,
    std::map<BatchCacheKey, FunctionOpInterface> &batchedFunctionCache) {
  // For each block in src, generate a corresponding block in the dest region.
  for (auto &blk : *src) {
    auto newBlk = new Block();
    dest->push_back(newBlk);

    mapper.map(&blk, newBlk);

    for (auto arg : blk.getArguments()) {
      Value newArg = newBlk->addArgument(
          applyBatchSizes(arg.getType(), batchSizes), arg.getLoc());
      mapper.map(arg, newArg);
    }
  }

  for (auto &&[blk, newBlk] : llvm::zip(*src, *dest)) {
    IRRewriter::InsertionGuard insertGuard(builder);
    builder.setInsertionPointToEnd(&newBlk);
    batchCloneBlock(builder, &blk, mapper, batchSizes, batchedFunctionCache,
                    false);
  }
}

FunctionOpInterface batchCloneFunction(
    OpBuilder &builder, FunctionOpInterface F, Twine name,
    llvm::ArrayRef<int64_t> batchSizes,
    std::map<BatchCacheKey, FunctionOpInterface> &batchedFunctionCache) {
  assert(!F.getFunctionBody().empty());

  // Add the function to the cache BEFORE processing its body to support
  // recursion.
  BatchCacheKey key{F,
                    SmallVector<int64_t>(batchSizes.begin(), batchSizes.end())};

  auto it = batchedFunctionCache.find(key);
  if (it != batchedFunctionCache.end())
    return it->second;

  auto FTy = cast<FunctionType>(F.getFunctionType());

  llvm::SmallVector<mlir::Type> RetTypes;
  RetTypes.reserve(FTy.getNumResults());

  for (auto Ty : FTy.getResults()) {
    RetTypes.push_back(applyBatchSizes(Ty, batchSizes));
  }

  SmallVector<mlir::Type, 4> ArgTypes;
  ArgTypes.reserve(FTy.getNumInputs());

  for (auto Ty : FTy.getInputs()) {
    ArgTypes.push_back(applyBatchSizes(Ty, batchSizes));
  }

  FunctionType newFTy = builder.getFunctionType(ArgTypes, RetTypes);

  auto NewF = cast<FunctionOpInterface>(F->cloneWithoutRegions());
  SymbolTable::setSymbolName(NewF, name.str());
  NewF.setType(newFTy);

  Operation *parent = F->getParentWithTrait<OpTrait::SymbolTable>();
  SymbolTable table(parent);
  table.insert(NewF);
  SymbolTable::setSymbolVisibility(NewF, SymbolTable::Visibility::Private);

  batchedFunctionCache[key] = NewF;

  auto &origReg = F.getFunctionBody();
  auto &newReg = NewF.getFunctionBody();

  IRMapping mapper;
  batchCloneRegion(builder, &origReg, &newReg, mapper, batchSizes,
                   batchedFunctionCache);

  return NewF;
}

template <typename T>
FunctionOpInterface batchOperationWithoutInsertingCallOp(
    OpBuilder &builder, T CI, FunctionOpInterface fn,
    std::map<BatchCacheKey, FunctionOpInterface> &batchedFunctionCache) {
  enzyme::batchutils::BatchCacheKey key{
      fn, SmallVector<int64_t>(CI.getBatchShape().begin(),
                               CI.getBatchShape().end())};

  // Check if we already have a batched version
  auto it = batchedFunctionCache.find(key);
  FunctionOpInterface newFunc;

  if (it != batchedFunctionCache.end()) {
    return it->second;
  } else {
    // Create new batched function and store in cache
    std::string newFnName = "batched_" + fn.getName().str();
    newFunc = batchCloneFunction(builder, fn, newFnName, CI.getBatchShape(),
                                 batchedFunctionCache);
    return newFunc;
  }
}

} // namespace batchutils
} // namespace enzyme
} // namespace mlir

/// Collects all `enzyme.batch` ops nested inside `op` in post-order.
static void collectBatchOps(Operation *op,
                            SmallVectorImpl<enzyme::BatchOp> &out) {
  for (Region &region : op->getRegions()) {
    for (Block &block : region) {
      for (Operation &nested : block) {
        collectBatchOps(&nested, out);
        if (auto batchOp = dyn_cast<enzyme::BatchOp>(&nested))
          out.push_back(batchOp);
      }
    }
  }
}

namespace {

struct BatchPass : public enzyme::impl::BatchPassBase<BatchPass> {
  void runOnOperation() override;

  bool lowerEnzymeBatchCalls(
      SymbolTableCollection &symbolTable, FunctionOpInterface op,
      std::map<enzyme::batchutils::BatchCacheKey, FunctionOpInterface>
          &batchedFunctionCache) {
    SmallVector<enzyme::BatchOp> toLower;
    collectBatchOps(op, toLower);
    if (toLower.empty())
      return false;

    OpBuilder builder(op);
    for (enzyme::BatchOp batchOp : toLower) {
      LogicalResult res = enzyme::batchutils::batchOperation(
          symbolTable, builder, batchOp, batchedFunctionCache);
      if (failed(res)) {
        signalPassFailure();
        return true;
      }
    }
    return true;
  }

  bool visitFunctions(Operation *op, SymbolTableCollection &symbolTable,
                      std::map<enzyme::batchutils::BatchCacheKey,
                               FunctionOpInterface> &batchedFunctionCache) {
    if (auto funcOp = dyn_cast<FunctionOpInterface>(op))
      return lowerEnzymeBatchCalls(symbolTable, funcOp, batchedFunctionCache);

    bool changed = false;
    for (Region &region : op->getRegions()) {
      for (Block &block : region) {
        for (Operation &nested : llvm::make_early_inc_range(block))
          changed |= visitFunctions(&nested, symbolTable, batchedFunctionCache);
      }
    }
    return changed;
  }
};

} // end anonymous namespace

void BatchPass::runOnOperation() {
  std::map<enzyme::batchutils::BatchCacheKey, FunctionOpInterface>
      batchedFunctionCache;
  SymbolTableCollection symbolTable;
  if (!visitFunctions(getOperation(), symbolTable, batchedFunctionCache))
    markAllAnalysesPreserved();
}
