//===- CoreDialectsAutoDiffImplementations.cpp ----------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file contains common utilities for the external model implementation of
// the automatic differentiation op interfaces for upstream MLIR dialects.
//
//===----------------------------------------------------------------------===//

#include "Implementations/CoreDialectsAutoDiffImplementations.h"
#include "Dialect/Ops.h"
#include "Interfaces/AutoDiffOpInterface.h"
#include "Interfaces/AutoDiffTypeInterface.h"
#include "Interfaces/GradientUtils.h"
#include "Interfaces/GradientUtilsReverse.h"
#include "Interfaces/Utils.h"
#include "Passes/Utils.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Complex/IR/Complex.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Matchers.h"

#include "llvm/ADT/APFloat.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/CommandLine.h"

using namespace mlir;
using namespace mlir::enzyme;

static llvm::cl::opt<bool> EnzymeMLIRFastMath(
    "enzyme-mlir-fast-math", llvm::cl::init(true), llvm::cl::Hidden,
    llvm::cl::desc("Build derivative expressions with fast-math enabled"));

void mlir::enzyme::setDerivativeFastMath(Operation *op) {
  if (!op || !EnzymeMLIRFastMath)
    return;
  if (auto iface = dyn_cast<arith::ArithFastMathInterface>(op))
    op->setAttr(iface.getFastMathAttrName(),
                arith::FastMathFlagsAttr::get(op->getContext(),
                                              arith::FastMathFlags::fast));
  else if (auto iface = dyn_cast<LLVM::FastmathFlagsInterface>(op))
    op->setAttr(iface.getFastmathAttrName(),
                LLVM::FastmathFlagsAttr::get(op->getContext(),
                                             LLVM::FastmathFlags::fast));
}

mlir::TypedAttr mlir::enzyme::getConstantAttr(mlir::Type type,
                                              llvm::StringRef value) {
  using namespace mlir;
  if (value == "0") {
    auto ATI = cast<AutoDiffTypeInterface>(type);
    return cast<TypedAttr>(ATI.createNullAttr());
  }
  if (auto T = dyn_cast<TensorType>(type)) {
    if (auto ET = dyn_cast<FloatType>(T.getElementType())) {
      APFloat values[] = {APFloat(ET.getFloatSemantics(), value)};
      return DenseElementsAttr::get(cast<ShapedType>(type),
                                    ArrayRef<APFloat>(values));
    } else if (auto CET = dyn_cast<ComplexType>(T.getElementType())) {
      auto ET = cast<FloatType>(CET.getElementType());
      mlir::Complex<APFloat> values[] = {
          mlir::Complex<APFloat>(APFloat(ET.getFloatSemantics(), value),
                                 APFloat(ET.getFloatSemantics(), "0"))};
      return DenseElementsAttr::get(cast<ShapedType>(type),
                                    ArrayRef<mlir::Complex<APFloat>>(values));
    } else if (auto IET = dyn_cast<IntegerType>(T.getElementType())) {
      APInt values[] = {APInt(IET.getWidth(), value, /*radix=*/10)};
      return DenseElementsAttr::get(cast<ShapedType>(type),
                                    ArrayRef<APInt>(values));
    } else {
      llvm::errs() << " unsupported eltype: " << T.getElementType()
                   << " of type " << type << "\n";
      llvm_unreachable("unsupported eltype");
    }
  } else if (auto T = dyn_cast<FloatType>(type)) {
    APFloat apvalue(T.getFloatSemantics(), value);
    return FloatAttr::get(T, apvalue);
    // NOTE `complex::ConstantOp` doesn't accept `TypedAttr`, only `ArrayAttr`
    // } else if (auto T = cast<ComplexType>(type)) {
    //   auto F = cast<FloatType>(T.getElementType());
    //   return mlir::ArrayAttr::get({
    //     FloatAttr::get(F, APFloat(F.getFloatSemantics(), value)),
    //     FloatAttr::get(F, APFloat(F.getFloatSemantics(), "0"));
    //   });
  } else if (auto T = dyn_cast<IntegerType>(type)) {
    APInt apvalue(T.getWidth(), value, /*radix=*/10);
    return IntegerAttr::get(T, apvalue);
  } else {
    llvm::errs() << " unsupported type: " << type << "\n";
    llvm_unreachable("unsupported eltype");
  }
}

mlir::Attribute mlir::enzyme::getComplexConstantAttr(mlir::Type type,
                                                     llvm::StringRef re,
                                                     llvm::StringRef im) {
  using namespace mlir;

  if (auto T = dyn_cast<ComplexType>(type)) {
    auto F = cast<FloatType>(T.getElementType());
    APFloat revalue(F.getFloatSemantics(), re);
    APFloat imvalue(F.getFloatSemantics(), im);
    return mlir::ArrayAttr::get(
        type.getContext(),
        {FloatAttr::get(F, revalue), FloatAttr::get(F, imvalue)});
  } else if (auto T = dyn_cast<TensorType>(type)) {
    if (auto CET = dyn_cast<ComplexType>(T.getElementType())) {
      auto ET = cast<FloatType>(CET.getElementType());
      APFloat revalue(ET.getFloatSemantics(), re);
      APFloat imvalue(ET.getFloatSemantics(), im);
      mlir::Complex<APFloat> values[] = {
          mlir::Complex<APFloat>(revalue, imvalue)};
      return DenseElementsAttr::get(cast<ShapedType>(type),
                                    ArrayRef<mlir::Complex<APFloat>>(values));
    }
  }
  llvm::errs() << " unsupported type: " << type << "\n";
  llvm_unreachable("unsupported eltype");
}

bool mlir::enzyme::allResultsActive(Operation *op,
                                    const MGradientUtils *gutils) {
  for (Value result : op->getResults())
    if (gutils->isConstantValue(result))
      return false;
  return true;
}
void mlir::enzyme::detail::branchingForwardHandler(Operation *inst,
                                                   OpBuilder &builder,
                                                   MGradientUtils *gutils) {
  auto newInst = gutils->getNewFromOriginal(inst);

  auto binst = cast<BranchOpInterface>(inst);

  // TODO generalize to cloneWithNewBlockArgs interface
  SmallVector<Value> newVals;

  SmallVector<int32_t> segSizes;
  // Keep non-differentiated, non-forwarded operands. These are the ones ahead
  // of the first operand any successor forwards -- a condition, a switch value.
  // When no successor takes an operand there is no such boundary to find, and
  // every operand the op has is one of these.
  size_t non_forwarded = binst->getNumOperands();
  for (size_t i = 0; i < newInst->getNumSuccessors(); i++) {
    auto ops = binst.getSuccessorOperands(i).getForwardedOperands();
    if (ops.empty())
      continue;
    non_forwarded = ops.getBeginOperandIndex();
    break;
  }

  for (size_t i = 0; i < non_forwarded; i++)
    newVals.push_back(gutils->getNewFromOriginal(binst->getOperand(i)));

  segSizes.push_back(newVals.size());
  for (size_t i = 0; i < newInst->getNumSuccessors(); i++) {
    size_t cur = newVals.size();
    auto ops = binst.getSuccessorOperands(i).getForwardedOperands();
    for (auto &&[idx, op] : llvm::enumerate(ops)) {
      auto arg =
          *binst.getSuccessorBlockArgument(ops.getBeginOperandIndex() + idx);
      newVals.push_back(gutils->getNewFromOriginal(op));
      if (!gutils->isConstantValue(arg)) {
        if (!gutils->isConstantValue(op)) {
          newVals.push_back(gutils->invertPointerM(op, builder));
        } else {
          Type retTy = cast<AutoDiffTypeInterface>(arg.getType())
                           .getShadowType(gutils->width);
          auto toret = cast<AutoDiffTypeInterface>(retTy).createNullValue(
              builder, op.getLoc());
          newVals.push_back(toret);
        }
      }
    }
    cur = newVals.size() - cur;
    segSizes.push_back(cur);
  }

  SmallVector<NamedAttribute> attrs(newInst->getAttrs());
  bool has_cases = false;
  for (auto &attr : attrs) {
    if (attr.getName() == "case_operand_segments") {
      has_cases = true;
    }
  }
  for (auto &attr : attrs) {
    if (attr.getName() == "operandSegmentSizes") {
      if (!has_cases) {
        attr.setValue(builder.getDenseI32ArrayAttr(segSizes));
      } else {
        SmallVector<int32_t> segSlices2(segSizes.begin(), segSizes.begin() + 2);
        segSlices2.push_back(0);
        for (size_t i = 2; i < segSizes.size(); i++)
          segSlices2[2] += segSizes[i];
        attr.setValue(builder.getDenseI32ArrayAttr(segSlices2));
      }
    }
    if (attr.getName() == "case_operand_segments") {
      SmallVector<int32_t> segSlices2(segSizes.begin() + 2, segSizes.end());
      attr.setValue(builder.getDenseI32ArrayAttr(segSlices2));
    }
  }

  gutils->getNewFromOriginal(inst->getBlock())
      ->push_back(newInst->create(newInst->getLoc(), newInst->getName(),
                                  TypeRange(), newVals, attrs,
                                  mlir::PropertyRef(), newInst->getSuccessors(),
                                  newInst->getNumRegions()));
  gutils->erase(newInst);
  return;
}

static bool contains(ArrayRef<int> ar, int v) {
  for (auto a : ar) {
    if (a == v) {
      return true;
    }
  }
  return false;
}

LogicalResult mlir::enzyme::detail::memoryIdentityForwardHandler(
    Operation *orig, OpBuilder &builder, MGradientUtils *gutils,
    ArrayRef<int> storedVals) {
  auto iface = cast<ActivityOpInterface>(orig);

  bool allStored = contains(storedVals, -1);
  bool needsShadow = false;
  for (Value v : orig->getResults()) {
    if (!gutils->isConstantValue(v)) {
      needsShadow = true;
      break;
    }
  }
  if (!needsShadow && !allStored) {
    for (OpOperand &operand : orig->getOpOperands()) {
      unsigned idx = operand.getOperandNumber();
      if (!iface.isArgInactive(idx) && !contains(storedVals, idx) &&
          !gutils->isConstantValue(operand.get())) {
        needsShadow = true;
        break;
      }
    }
  }
  if (!needsShadow)
    return success();

  SmallVector<Value> newOperands;
  newOperands.reserve(orig->getNumOperands());
  SmallVector<bool> inverted(orig->getNumOperands(), false);
  for (OpOperand &operand : orig->getOpOperands()) {
    if (iface.isArgInactive(operand.getOperandNumber())) {
      newOperands.push_back(gutils->getNewFromOriginal(operand.get()));
    } else {
      if (gutils->isConstantValue(operand.get())) {

        if (allStored || contains(storedVals, operand.getOperandNumber())) {
          if (isa<AutoDiffTypeInterface>(operand.get().getType())) {
            // Zero for an immutable value; for a mutable value -- an
            // inactive pointer -- the primal is its own shadow.
            newOperands.push_back(oputils::inactiveStoredValueShadow(
                orig, *gutils, operand.get(), builder));
            continue;
          }
        }
        orig->emitError()
            << "Unsupported constant arg to memory identity forward "
               "handler(opidx="
            << operand.getOperandNumber() << ", op=" << operand.get() << ")\n";
        return failure();
      }
      inverted[newOperands.size()] = true;
      newOperands.push_back(gutils->invertPointerM(operand.get(), builder));
    }
  }

  // Assuming shadows following the originals are fine.
  // TODO: consider extending to have a ShadowableTerminatorOpInterface
  Operation *primal = gutils->getNewFromOriginal(orig);
  SmallVector<Operation *, 1> shadows;
  if (gutils->width == 1) {
    Operation *shadow = builder.clone(*primal);
    shadow->setOperands(newOperands);
    shadows.push_back(shadow);
  } else {
    for (size_t w = 0; w < gutils->width; w++) {
      SmallVector<Value> newOperands2(newOperands);
      for (size_t i = 0; i < newOperands.size(); i++) {
        if (!inverted[i])
          continue;
        newOperands2[i] = enzyme::getExtractValue(
            builder, orig->getLoc(), orig->getOperands()[i].getType(),
            newOperands2[i], w);
      }
      Operation *shadow = builder.clone(*primal);
      shadow->setOperands(newOperands2);
      shadows.push_back(shadow);
    }
  }
  for (auto &&[i, oval] : llvm::enumerate(orig->getResults())) {
    if (gutils->isConstantValue(oval))
      continue;
    Value sval;
    if (gutils->width == 1) {
      sval = shadows[0]->getResult(i);
    } else {
      SmallVector<Value> shadowRes;
      for (auto s : shadows) {
        shadowRes.push_back(s->getResult(i));
      }
      sval = enzyme::getConcatValue(builder, orig->getLoc(), shadowRes);
    }
    gutils->setDiffe(oval, sval, builder);
  }

  // A store into memory whose primal contents the caller declared unneeded
  // (enzyme_dupnoneed) need not happen: the shadow store above is the whole
  // of the derivative.
  if (auto store = dyn_cast<enzyme::StoreLikeInterface>(orig))
    if (gutils->primalStoreElidable(store.getStoredPointer()))
      gutils->erase(primal);

  return success();
}

LogicalResult mlir::enzyme::detail::memoryViewIdentityShadowHandler(
    Operation *orig, OpBuilder &builder, MGradientUtilsReverse *gutils,
    ArrayRef<int> ptrArgs) {
  bool needsShadow = false;
  for (Value v : orig->getResults()) {
    if (gutils->isConstantValue(v))
      continue;
    // An immutable result has an adjoint to propagate, which a view rule does
    // not provide.
    auto iface = dyn_cast<AutoDiffTypeInterface>(v.getType());
    if (!iface || !iface.isMutable())
      return orig->emitError()
             << "active result of a memory view op is not of a mutable type "
             << *orig;
    needsShadow = true;
  }
  if (!needsShadow)
    return success();

  bool allPtrArgs = contains(ptrArgs, -1);
  SmallVector<Value> newOperands;
  newOperands.reserve(orig->getNumOperands());
  for (OpOperand &operand : orig->getOpOperands()) {
    if (!allPtrArgs && !contains(ptrArgs, (int)operand.getOperandNumber())) {
      newOperands.push_back(gutils->getNewFromOriginal(operand.get()));
      continue;
    }
    if (gutils->isConstantValue(operand.get()))
      return orig->emitError()
             << "active result of a memory view op has a constant source "
                "operand (opidx="
             << operand.getOperandNumber() << ") " << *orig;
    newOperands.push_back(gutils->invertPointerM(operand.get(), builder));
  }

  Operation *shadow = builder.clone(*gutils->getNewFromOriginal(orig));
  shadow->setOperands(newOperands);
  for (auto [oval, sval] :
       llvm::zip_equal(orig->getResults(), shadow->getResults()))
    if (!gutils->isConstantValue(oval))
      gutils->setInvertedPointer(oval, sval);
  return success();
}

LogicalResult mlir::enzyme::detail::allocationForwardHandler(
    Operation *orig, OpBuilder &builder, MGradientUtils *gutils, bool zero) {
  // An inactive allocation has no shadow.
  if (gutils->isConstantValue(orig->getResult(0)))
    return success();

  Operation *primal = gutils->getNewFromOriginal(orig);
  Operation *shadow = builder.clone(*primal);

  Value shadowRes = shadow->getResult(0);

  gutils->setInvertedPointer(orig->getResult(0), shadowRes);
  gutils->eraseIfUnused(orig);

  if (zero) {
    // Fill with zeros
    if (auto iface = dyn_cast<AutoDiffTypeInterface>(shadowRes.getType())) {
      return iface.zeroInPlace(builder, orig->getLoc(), shadowRes);
    } else {
      orig->emitError() << "Type " << shadowRes.getType()
                        << " does not implement "
                           "AutoDiffTypeInterface";
      return failure();
    }
  }
  return success();
}

void mlir::enzyme::detail::returnReverseHandler(Operation *op,
                                                OpBuilder &builder,
                                                MGradientUtilsReverse *gutils) {
  size_t num_out = 0;
  for (auto act : gutils->RetDiffeTypes) {
    if (act == DIFFE_TYPE::OUT_DIFF)
      num_out++;
  }

  size_t idx = 0;
  auto args = gutils->newFunc->getRegions().begin()->begin()->getArguments();

  for (auto &&[op, act] : llvm::zip(op->getOperands(), gutils->RetDiffeTypes)) {
    if (act == DIFFE_TYPE::OUT_DIFF) {
      if (!gutils->isConstantValue(op)) {
        auto d_out = args[args.size() - num_out + idx];
        gutils->addToDiffe(op, d_out, builder);
      }
      idx++;
    }
  }
}

void mlir::enzyme::detail::regionTerminatorForwardHandler(
    Operation *origTerminator, OpBuilder &builder, MGradientUtils *gutils) {
  auto parentOp = origTerminator->getParentOp();

  llvm::SmallDenseSet<unsigned> operandsToShadow;
  auto termIface = dyn_cast<RegionBranchTerminatorOpInterface>(origTerminator);
  auto regionBranchOp =
      dyn_cast<RegionBranchOpInterface>(origTerminator->getParentOp());
  bool hasForwardedOperands = false;
  if (termIface && regionBranchOp) {

    SmallVector<RegionSuccessor> successors;
    termIface.getSuccessorRegions(
        SmallVector<Attribute>(origTerminator->getNumOperands(), Attribute()),
        successors);

    for (auto &successor : successors) {
      OperandRange operandRange = termIface.getSuccessorOperands(successor);
      if (operandRange.empty())
        continue;
      hasForwardedOperands = true;
      ValueRange targetValues =
          successor.isOperation()
              ? parentOp->getResults()
              : regionBranchOp.getSuccessorInputs(successor);
      // The parent may carry more results than the terminator forwards to it
      // (a gpu wrapper's token-like result has no yield operand); only the
      // paired prefix can be shadowed.
      size_t numPaired = std::min(operandRange.size(), targetValues.size());
      for (auto &&[i, target] :
           llvm::enumerate(targetValues.take_front(numPaired))) {
        if (!gutils->isConstantValue(target))
          operandsToShadow.insert(operandRange.getBeginOperandIndex() + i);
      }
    }
  }
  if (!hasForwardedOperands) {
    // Reductions (e.g., affine.parallel) and non-RegionBranch ops do not expose
    // yielded operands as forwarded successor operands; pair the common prefix
    // with the parent's results positionally.
    size_t numPaired = std::min<size_t>(parentOp->getNumResults(),
                                        origTerminator->getNumOperands());
    for (auto res : parentOp->getResults().take_front(numPaired)) {
      if (!gutils->isConstantValue(res))
        operandsToShadow.insert(res.getResultNumber());
    }
  }

  SmallVector<Value> newOperands;
  newOperands.reserve(origTerminator->getNumOperands() +
                      operandsToShadow.size());
  for (OpOperand &operand : origTerminator->getOpOperands()) {
    newOperands.push_back(gutils->getNewFromOriginal(operand.get()));
    if (operandsToShadow.contains(operand.getOperandNumber()))
      newOperands.push_back(gutils->invertPointerM(operand.get(), builder));
  }

  // Assuming shadows following the originals are fine.
  // TODO: consider extending to have a ShadowableTerminatorOpInterface
  Operation *replTerminator = gutils->getNewFromOriginal(origTerminator);
  replTerminator->setOperands(newOperands);
}

LogicalResult mlir::enzyme::detail::controlFlowForwardHandler(
    Operation *op, OpBuilder &builder, MGradientUtils *gutils) {

  // For all operands that are forwarded to the body, if they are active, also
  // add the shadow as operand.
  auto regionBranchOp = dyn_cast<RegionBranchOpInterface>(op);
  if (!regionBranchOp) {
    return op->emitError()
           << " RegionBranchOpInterface not implemented for this op";
  }
  auto iface = dyn_cast<ControlFlowAutoDiffOpInterface>(op);
  if (!iface) {
    return op->emitError()
           << " ControlFlowAutoDiffOpInterface not implemented for this op ";
  }

  // TODO: we may need to record, for every successor, which of its inputs
  // need a shadow to recreate the body correctly.
  llvm::SmallDenseSet<unsigned> operandPositionsToShadow;
  llvm::SmallDenseSet<unsigned> resultPositionsToShadow;

  SmallVector<RegionSuccessor> entrySuccessors;
  regionBranchOp.getEntrySuccessorRegions(
      SmallVector<Attribute>(op->getNumOperands(), Attribute()),
      entrySuccessors);

  for (const RegionSuccessor &successor : entrySuccessors) {

    OperandRange operandRange =
        iface.getSuccessorOperands(regionBranchOp, successor);
    if (operandRange.empty())
      continue;

    ValueRange targetValues =
        successor.isOperation() ? op->getResults()
                                : regionBranchOp.getSuccessorInputs(successor);

    // Need to know which of the arguments are being forwarded to from
    // operands.
    for (auto &&[i, regionValue, operand] :
         llvm::enumerate(targetValues, operandRange)) {

      // if all the possible predecessors for this value are also const, then
      // we can skip creating a shadow. Else we need to create a shadow for
      // activity correctness
      if (gutils->isConstantValue(regionValue)) {
        SmallVector<Value> possibleActivePreds;
        SmallVector<RegionBranchPoint> predecessors;
        regionBranchOp.getPredecessors(successor, predecessors);
        for (RegionBranchPoint predecessor : predecessors) {
          if (predecessor.isParent()) {
            // if the predecessor is the parent itself, then it's just
            // `operand`
            possibleActivePreds.push_back(operand);
            continue;
          }
          auto terminator = predecessor.getTerminatorPredecessorOrNull();
          auto predecessorOperands = terminator.getSuccessorOperands(successor);
          if (i < predecessorOperands.size())
            possibleActivePreds.push_back(predecessorOperands[i]);
        }

        bool skipOpShadow = true;
        for (auto pv : possibleActivePreds) {
          if (!skipOpShadow)
            break;
          skipOpShadow = skipOpShadow && gutils->isConstantValue(pv);
        };
        if (skipOpShadow)
          continue;
        // if there's any possible active predecessor, we create a shadow for it
      }
      operandPositionsToShadow.insert(operandRange.getBeginOperandIndex() + i);
      if (successor.isOperation())
        resultPositionsToShadow.insert(i);
    }
  }

  for (auto res : op->getResults())
    if (!gutils->isConstantValue(res))
      resultPositionsToShadow.insert(res.getResultNumber());

  return controlFlowForwardHandler(
      op, builder, gutils, operandPositionsToShadow, resultPositionsToShadow);
}

LogicalResult mlir::enzyme::detail::controlFlowForwardHandler(
    Operation *op, OpBuilder &builder, MGradientUtils *gutils,
    const llvm::SmallDenseSet<unsigned> &operandPositionsToShadow,
    const llvm::SmallDenseSet<unsigned> &resultPositionsToShadow) {
  // For all active results, add shadow types.
  // For now, assuming all results are relevant.
  Operation *newOp = gutils->getNewFromOriginal(op);
  SmallVector<Type> newOpResultTypes;
  newOpResultTypes.reserve(op->getNumResults() * 2);
  for (auto result : op->getResults()) {
    // TODO only if used (can we DCE the primal after having done the
    // derivative).
    newOpResultTypes.push_back(result.getType());
    if (!gutils->isConstantValue(result)) {
      assert(resultPositionsToShadow.count(result.getResultNumber()));
    }
    if (!resultPositionsToShadow.count(result.getResultNumber()))
      continue;
    auto typeIface = dyn_cast<AutoDiffTypeInterface>(result.getType());
    if (!typeIface) {
      return op->emitError() << " AutoDiffTypeInterface not implemented for "
                             << result.getType();
    }
    newOpResultTypes.push_back(typeIface.getShadowType(gutils->width));
  }

  SmallVector<Value> newOperands;
  newOperands.reserve(op->getNumOperands() + operandPositionsToShadow.size());

  auto iface = dyn_cast<ControlFlowAutoDiffOpInterface>(op);
  if (!iface) {
    return op->emitError()
           << " ControlFlowAutoDiffOpInterface not implemented for this op";
  }

  // Not all users of ControlFlowHandler(...) implement the
  // RegionBranchOpInterface -- for example stablehlo.while doesn't implement
  // this. We will still retain creating shadows for constant operands, but only
  // restrict the behavior to RegionBranchOpInterface.
  auto regionBranchOp = dyn_cast<RegionBranchOpInterface>(op);
  SmallVector<RegionSuccessor> entrySuccessors;
  if (regionBranchOp)
    regionBranchOp.getEntrySuccessorRegions(
        SmallVector<Attribute>(op->getNumOperands(), Attribute()),
        entrySuccessors);

  for (OpOperand &operand : op->getOpOperands()) {
    newOperands.push_back(gutils->getNewFromOriginal(operand.get()));
    if (operandPositionsToShadow.contains(operand.getOperandNumber())) {
      Value shadowValue = nullptr;
      if (!gutils->isConstantValue(operand.get())) {
        shadowValue = gutils->invertPointerM(operand.get(), builder);
      } else if (regionBranchOp) {
        Type type = operand.get().getType();
        Type shadowType =
            cast<AutoDiffTypeInterface>(type).getShadowType(gutils->width);
        shadowValue = cast<AutoDiffTypeInterface>(shadowType)
                          .createNullValue(builder, operand.get().getLoc());

        // modify block arguments for entry successors to newOp, since
        // forceAugmentedReturns will not shadow const operands. No need to add
        // to the invertPointers map since `operand` is const (the shadow will
        // be unused)
        for (const RegionSuccessor &successor : entrySuccessors) {
          if (!successor.isRegion())
            continue;
          Region &newOpRegion =
              newOp->getRegion(successor.getSuccessor()->getRegionNumber());
          OperandRange succOperands =
              iface.getSuccessorOperands(regionBranchOp, successor);
          ValueRange succInputs = regionBranchOp.getSuccessorInputs(successor);

          if (succOperands.empty())
            continue;

          unsigned int succInputPos =
              operand.getOperandNumber() - succOperands.getBeginOperandIndex();

          // check if there is a corresponding successorInput for the given
          // successor operand index
          if (succInputPos >= succInputs.size())
            continue;
          auto oldRegionInput =
              dyn_cast<BlockArgument>(succInputs[succInputPos]);
          if (!oldRegionInput)
            continue;
          if (gutils->invertedPointers.contains(oldRegionInput))
            continue;
          auto newOpBlockVal =
              cast<BlockArgument>(gutils->getNewFromOriginal(oldRegionInput));
          auto i = newOpBlockVal.getArgNumber();
          if (i == newOpRegion.getNumArguments() - 1) {
            newOpRegion.addArgument(shadowType, newOpBlockVal.getLoc());
          } else {
            newOpRegion.insertArgument(newOpRegion.args_begin() + i + 1,
                                       shadowType, newOpBlockVal.getLoc());
          }
        }
      } else {
        // Preserve older behaviour non-RegionBranchOpInterface operations (e.g
        // `stablehlo.reduce`)
        shadowValue = gutils->invertPointerM(operand.get(), builder);
      }
      newOperands.push_back(shadowValue);
    }
  }

  // We are assuming the op can forward additional operands, listed
  // immediately after the original operands, to the same regions.
  // ^^
  // Our interface guarantees this.
  // We also assume that the region-holding op returns all of the values
  // yielded by terminators, and only those values.
  Operation *replacement = iface.createWithShadows(
      builder, gutils, op, newOperands, newOpResultTypes);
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
      assert(resultPositionsToShadow.count(r.getResultNumber()));
      auto inverted = gutils->invertedPointers.lookupOrNull(r);
      assert(inverted);
      gutils->invertedPointers.map(r, replacement->getResult(idx));
      inverted.replaceAllUsesWith(replacement->getResult(idx));
      gutils->erase(inverted.getDefiningOp());
      idx++;
    } else if (resultPositionsToShadow.count(r.getResultNumber())) {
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
  gutils->originalToNewFn.map(op, replacement);

  return success();
}

namespace edetail = mlir::enzyme::detail;

// The callee of `op`, or null where it is not a direct call to something this
// can see the body of.
static FunctionOpInterface getDirectCallee(Operation *op) {
  auto callOp = dyn_cast<CallOpInterface>(op);
  if (!callOp)
    return nullptr;
  auto sym = dyn_cast<SymbolRefAttr>(callOp.getCallableForCallee());
  if (!sym)
    return nullptr;
  return dyn_cast_or_null<FunctionOpInterface>(
      SymbolTable::lookupNearestSymbolFrom(op, sym));
}

LogicalResult edetail::callForwardHandler(Operation *orig, OpBuilder &builder,
                                          MGradientUtils *gutils) {
  DerivativeMode mode = DerivativeMode::ForwardMode;

  auto fn = getDirectCallee(orig);
  if (!fn) {
    return orig->emitError()
           << "could not find the callee of: " << *orig << "\n";
  }
  if (fn.getFunctionBody().empty()) {
    return orig->emitError()
           << "cannot differentiate a call to a function without a body and "
              "without a registered derivative: "
           << fn.getNameAttr() << "\n";
  }

  auto narg = orig->getNumOperands();
  auto nret = orig->getNumResults();

  std::vector<DIFFE_TYPE> RetActivity;
  RetActivity.reserve(nret);
  for (auto res : orig->getResults()) {
    RetActivity.push_back(gutils->isConstantValue(res) ? DIFFE_TYPE::CONSTANT
                                                       : DIFFE_TYPE::DUP_ARG);
  }

  std::vector<DIFFE_TYPE> ArgActivity;
  ArgActivity.reserve(narg);
  for (auto arg : orig->getOperands()) {
    if (gutils->isConstantValue(arg)) {
      ArgActivity.push_back(DIFFE_TYPE::CONSTANT);
      continue;
    }
    // A pointer whose base the caller declared enzyme_dupnoneed keeps that
    // declaration through the call: the callee is where the stores live,
    // and it can only skip their primal halves if it is told.
    ArgActivity.push_back(gutils->getDiffeTypeOfBase(arg) ==
                                  DIFFE_TYPE::DUP_NONEED
                              ? DIFFE_TYPE::DUP_NONEED
                              : DIFFE_TYPE::DUP_ARG);
  }

  std::vector<bool> returnPrimal(nret, true);
  std::vector<bool> returnShadow(nret, false);

  auto type_args = gutils->TA.getAnalyzedTypeInfo(fn);

  bool freeMemory = true;
  size_t width = gutils->width;

  std::vector<bool> overwritten_args(narg, false);

  auto forwardFn = gutils->Logic.CreateForwardDiff(
      fn, RetActivity, ArgActivity, gutils->TA, returnPrimal, mode, freeMemory,
      width,
      /* addedType */ nullptr, type_args, overwritten_args,
      /* augmented */ nullptr, gutils->omp, gutils->postpasses,
      gutils->verifyPostPasses, gutils->strongZero);

  if (!forwardFn)
    return orig->emitError()
           << "failed to create forward-mode derivative for callee "
           << fn.getNameAttr() << "\n";

  SmallVector<Value> fwdArguments;

  for (auto &&[arg, act] : llvm::zip_equal(orig->getOperands(), ArgActivity)) {
    fwdArguments.push_back(gutils->getNewFromOriginal(arg));
    if (act == DIFFE_TYPE::DUP_ARG || act == DIFFE_TYPE::DUP_NONEED)
      fwdArguments.push_back(gutils->invertPointerM(arg, builder));
  }

  auto *fwdCallOp = cast<AutoDiffFunctionInterface>(forwardFn.getOperation())
                        .createCall(builder, orig->getLoc(), fwdArguments);

  SmallVector<Value> primals;
  primals.reserve(nret);

  int fwdIndex = 0;
  for (auto &&[ret, act] : llvm::zip_equal(orig->getResults(), RetActivity)) {
    auto fwdRet = fwdCallOp->getResult(fwdIndex);
    primals.push_back(fwdRet);

    fwdIndex++;

    if (act == DIFFE_TYPE::DUP_ARG) {
      gutils->setDiffe(ret, fwdCallOp->getResult(fwdIndex), builder);
      fwdIndex++;
    }
  }

  auto newOp = gutils->getNewFromOriginal(orig);
  gutils->replaceOrigOpWith(orig, primals);
  gutils->erase(newOp);

  return success();
}

// A callee may already carry a hand-written reverse rule; that rule is used
// as-is instead of one being derived for it.
static Operation *getCustomRule(FunctionOpInterface func) {
  auto attr = func->getAttrOfType<FlatSymbolRefAttr>("enzyme.custom_rule");
  if (!attr)
    return nullptr;

  return SymbolTable::lookupNearestSymbolFrom(func, attr);
}

// Split mode builds the callee's augmented primal and reverse out of a custom
// reverse rule, whose signatures are spelled as builtin FunctionTypes (see
// CreateSplitModeDiff). An llvm.func spells its signature as an
// LLVMFunctionType, so a call to one still takes the combined-mode path
// below.
static bool splitModeSupported(FunctionOpInterface fn) {
  return isa<FunctionType>(fn.getFunctionType());
}

// A call to a func-like callee is differentiated in split mode: the primal
// becomes a call to the callee's augmented primal, which returns a tape, and
// the adjoint becomes a call to the callee's reverse, which reads that tape.
// Nothing the callee overwrote has to be reconstructed by the caller --
// whatever the reverse needs was put on the tape while the primal ran.
static LogicalResult callReverseHandlerSplit(Operation *orig,
                                             OpBuilder &builder,
                                             MGradientUtilsReverse *gutils,
                                             SmallVector<Value> caches,
                                             FunctionOpInterface fn) {
  DerivativeMode mode = DerivativeMode::ReverseModeGradient;

  auto narg = orig->getNumOperands();
  auto nret = orig->getNumResults();

  std::vector<DIFFE_TYPE> RetActivity;
  for (auto res : orig->getResults()) {
    RetActivity.push_back(
        gutils->isConstantValue(res) ? DIFFE_TYPE::CONSTANT
        : cast<AutoDiffTypeInterface>(res.getType()).isMutable()
            ? DIFFE_TYPE::DUP_ARG
            : DIFFE_TYPE::OUT_DIFF);
  }

  // A custom reverse rule spells its argument activities as enzyme_dup /
  // enzyme_active / enzyme_const, so dupnoneed is not distinguished here --
  // a dupnoneed pointer is passed as plain dup, which is conservative.
  std::vector<DIFFE_TYPE> ArgActivity;
  for (auto arg : orig->getOperands()) {
    ArgActivity.push_back(
        gutils->isConstantValue(arg) ? DIFFE_TYPE::CONSTANT
        : cast<AutoDiffTypeInterface>(arg.getType()).isMutable()
            ? DIFFE_TYPE::DUP_ARG
            : DIFFE_TYPE::OUT_DIFF);
  }

  if (llvm::any_of(RetActivity,
                   [&](auto act) { return act == DIFFE_TYPE::DUP_ARG; })) {
    return orig->emitError()
           << "could not emit adjoint with mutable return types in: " << *orig
           << "\n";
  }

  CallAugmentedPrimalOp primalCall;
  CustomReverseRuleOp cr = nullptr;
  if (Operation *crOp = getCustomRule(fn)) {
    // The primal was already replaced by an augmented primal in cacheValues;
    // point it at the rule the callee named.
    cr = cast<CustomReverseRuleOp>(crOp);
    primalCall = cast<CallAugmentedPrimalOp>(gutils->getNewFromOriginal(orig));

    auto diffeTypeToActivity = [](DIFFE_TYPE act) {
      switch (act) {
      case DIFFE_TYPE::CONSTANT:
        return Activity::enzyme_const;
      case DIFFE_TYPE::OUT_DIFF:
        return Activity::enzyme_active;
      case DIFFE_TYPE::DUP_ARG:
        return Activity::enzyme_dup;
      case DIFFE_TYPE::DUP_NONEED:
        return Activity::enzyme_dupnoneed;
      default:
        llvm_unreachable("cannot handle act");
      }
    };

    SmallVector<enzyme::Activity> ArgActivityAct =
        llvm::map_to_vector(ArgActivity, diffeTypeToActivity);
    SmallVector<enzyme::Activity> RetActivityAct =
        llvm::map_to_vector(RetActivity, diffeTypeToActivity);

    if (failed(cr.activityMatch(ArgActivityAct, RetActivityAct)))
      return orig->emitError()
             << "could not find a rule with the right activity (rule activity="
             << cr.getActivity() << ", ret_activity=" << cr.getRetActivity()
             << ")";

  } else {
    std::vector<bool> overwritten_args(narg, true);
    std::vector<bool> returnShadow(nret, false);
    std::vector<bool> returnPrimal(nret, false);

    auto type_args = gutils->TA.getAnalyzedTypeInfo(fn);

    bool freeMemory = true;
    size_t width = gutils->width;

    auto myCr = gutils->Logic.CreateSplitModeDiff(
        fn, RetActivity, ArgActivity, gutils->TA, returnPrimal, returnShadow,
        mode, freeMemory, width, /*addedType*/ nullptr, type_args,
        overwritten_args, /*augmented*/ nullptr, gutils->omp,
        gutils->postpasses, gutils->verifyPostPasses, gutils->strongZero);
    if (!myCr)
      return orig->emitError()
             << "failed to create reverse-mode adjoint for callee "
             << fn.getNameAttr() << "\n";

    SymbolTable symbolTable = SymbolTable::getNearestSymbolTable(orig);

    primalCall = cast<CallAugmentedPrimalOp>(gutils->getNewFromOriginal(orig));
    primalCall.setFnAttr(myCr);

    cr = cast<CustomReverseRuleOp>(symbolTable.lookup(myCr.getValue()));
  }

  {
    auto crArgActivity = cr.getActivity();
    auto crRetActivity = cr.getRetActivity();

    if (crArgActivity.size() != ArgActivity.size())
      return orig->emitError()
             << "cannot apply custom rule for func " << fn.getNameAttr()
             << " (wrong arg activity size)";

    if (crRetActivity.size() != RetActivity.size())
      return orig->emitError()
             << "cannot apply custom rule to func " << fn.getNameAttr()
             << " (wrong ret activity size)";

    for (auto [act, crAct] : llvm::zip(ArgActivity, crArgActivity)) {
      auto iattr = cast<ActivityAttr>(crAct);
      auto val = iattr.getValue();

      if ((val == Activity::enzyme_active && act == DIFFE_TYPE::OUT_DIFF) ||
          (val == Activity::enzyme_dup && act == DIFFE_TYPE::DUP_ARG) ||
          (val == Activity::enzyme_const && act == DIFFE_TYPE::CONSTANT))
        continue;

      return orig->emitError(
          "custom rule for function does not match operand activities");
    }

    for (auto [act, crAct] : llvm::zip(RetActivity, crRetActivity)) {
      auto iattr = cast<ActivityAttr>(crAct);
      auto val = iattr.getValue();

      if ((val == Activity::enzyme_active && act == DIFFE_TYPE::OUT_DIFF) ||
          (val == Activity::enzyme_dup && act == DIFFE_TYPE::DUP_ARG) ||
          (val == Activity::enzyme_const && act == DIFFE_TYPE::CONSTANT))
        continue;

      return orig->emitError(
          "custom rule for function does not match result activities");
    }
  }

  Value tape = gutils->popCache(caches[0], builder);

  SmallVector<Value> operands;
  SmallVector<Type> resultTypes;

  for (auto [act, res] : llvm::zip_equal(RetActivity, orig->getResults())) {
    if (act == DIFFE_TYPE::OUT_DIFF) {
      operands.push_back(gutils->diffe(res, builder));
    }
  }

  {
    OpBuilder::InsertionGuard guard(builder);
    builder.setInsertionPoint(primalCall);

    int operandIndex = 0;
    for (auto [act, operand] :
         llvm::zip_equal(ArgActivity, orig->getOperands())) {
      if (act == DIFFE_TYPE::OUT_DIFF) {
        resultTypes.push_back(cast<AutoDiffTypeInterface>(operand.getType())
                                  .getShadowType(/*width=*/1));
      }
      if (act == DIFFE_TYPE::DUP_ARG) {
        operandIndex++;
        primalCall->insertOperands(operandIndex,
                                   gutils->invertPointerM(operand, builder));
      }
      operandIndex++;
    }
  }

  auto revCall = CallCustomReverseOp::create(
      builder, orig->getLoc(), resultTypes, cr.getSymName(), operands, tape);

  int didx = 0;
  for (auto [act, operand] :
       llvm::zip_equal(ArgActivity, orig->getOperands())) {
    if (act == DIFFE_TYPE::OUT_DIFF) {
      Value diffe = revCall->getResult(didx);
      gutils->addToDiffe(operand, diffe, builder);
      didx++;
    }
  }

  for (auto [act, res] : llvm::zip_equal(RetActivity, orig->getResults())) {
    if (act == DIFFE_TYPE::OUT_DIFF)
      gutils->zeroDiffe(res, builder);
  }

  return success();
}

static SmallVector<Value> callCacheValuesSplit(Operation *orig,
                                               MGradientUtilsReverse *gutils,
                                               FunctionOpInterface fn) {
  SmallVector<Value> cachedArguments;

  Operation *newOp = gutils->getNewFromOriginal(orig);
  OpBuilder cacheBuilder(newOp);

  // The rule to call is only known once the adjoint has derived it; until
  // then the augmented primal names a placeholder.
  StringAttr symName = nullptr;
  if (Operation *crOp = getCustomRule(fn)) {
    symName = cast<CustomReverseRuleOp>(crOp).getSymNameAttr();
  } else {
    symName = StringAttr::get(orig->getContext(), "<placeholder>");
  }

  SmallVector<Value> operands(newOp->getOperands());

  SmallVector<Type> resultTypes(newOp->getResultTypes());
  resultTypes.push_back(enzyme::TapeType::get(orig->getContext()));

  auto primal = CallAugmentedPrimalOp::create(cacheBuilder, orig->getLoc(),
                                              resultTypes, symName, operands);

  for (auto [oldRes, newRes] :
       llvm::zip(newOp->getResults(), primal->getResults()))
    oldRes.replaceAllUsesWith(newRes);

  Value tape = primal.getTape();
  cachedArguments.push_back(gutils->initAndPushCache(tape, cacheBuilder));

  gutils->erase(newOp);
  gutils->originalToNewFn.map(orig, primal.getOperation());

  return cachedArguments;
}

// The combined-mode reverse call runs long after the forward one, against
// whatever memory looks like by then -- even argument memory may have been
// overwritten in between, and deciding which of it was is the overwritten-args
// analysis Enzyme's LLVM side has and this side does not yet. Until it does,
// only a callee that touches no memory at all is differentiable this way:
// readnone, or every op in its body free of memory effects. (A func-like
// callee sidesteps this entirely -- it goes through split mode above.)
// Whether a memory-effects attribute -- later LLVM's spelling of
// readnone -- rules out every kind of access.
static bool memoryEffectsNone(LLVM::MemoryEffectsAttr me) {
  return me && me.getArgMem() == LLVM::ModRefInfo::NoModRef &&
         me.getInaccessibleMem() == LLVM::ModRefInfo::NoModRef &&
         me.getOther() == LLVM::ModRefInfo::NoModRef &&
         me.getErrnoMem() == LLVM::ModRefInfo::NoModRef &&
         me.getTargetMem0() == LLVM::ModRefInfo::NoModRef &&
         me.getTargetMem1() == LLVM::ModRefInfo::NoModRef;
}

static bool splitReverseMemoryOkImpl(Operation *orig, FunctionOpInterface fn,
                                     SmallPtrSetImpl<Operation *> &visited) {
  if (auto call = dyn_cast<LLVM::CallOp>(orig))
    if (memoryEffectsNone(call.getMemoryEffectsAttr()))
      return true;
  if (auto llvmFn = dyn_cast<LLVM::LLVMFuncOp>(fn.getOperation())) {
    if (memoryEffectsNone(llvmFn.getMemoryEffectsAttr()))
      return true;
    if (auto pass = llvmFn->getAttrOfType<ArrayAttr>("passthrough"))
      for (Attribute a : pass)
        if (auto s = dyn_cast<StringAttr>(a))
          if (s.getValue() == "readnone")
            return true;
  }
  if (fn.getFunctionBody().empty())
    return false;
  // A cycle contributes no effects beyond those already under check.
  if (!visited.insert(fn.getOperation()).second)
    return true;
  WalkResult res = fn.getFunctionBody().walk([&](Operation *op) {
    if (isMemoryEffectFree(op))
      return WalkResult::advance();
    // A call op answers conservatively for itself -- its effects are its
    // callee's, so ask the callee.
    if (auto callee = getDirectCallee(op))
      if (splitReverseMemoryOkImpl(op, callee, visited))
        return WalkResult::advance();
    return WalkResult::interrupt();
  });
  return !res.wasInterrupted();
}

static bool splitReverseMemoryOk(Operation *orig, FunctionOpInterface fn) {
  SmallPtrSet<Operation *, 8> visited;
  return splitReverseMemoryOkImpl(orig, fn, visited);
}

static LogicalResult checkSplitReverseMemory(Operation *orig,
                                             FunctionOpInterface fn) {
  if (splitReverseMemoryOk(orig, fn))
    return success();
  return orig->emitError()
         << "cannot differentiate a call in reverse mode whose callee "
            "touches memory; caching of overwritten arguments is not yet "
            "implemented here: "
         << fn.getNameAttr() << "\n";
}

static LogicalResult callReverseHandlerCombined(Operation *orig,
                                                OpBuilder &builder,
                                                MGradientUtilsReverse *gutils,
                                                SmallVector<Value> caches,
                                                FunctionOpInterface fn) {
  DerivativeMode mode = DerivativeMode::ReverseModeGradient;

  if (failed(checkSplitReverseMemory(orig, fn)))
    return failure();

  auto narg = orig->getNumOperands();
  auto nret = orig->getNumResults();

  std::vector<DIFFE_TYPE> RetActivity;
  for (auto res : orig->getResults()) {
    RetActivity.push_back(
        gutils->isConstantValue(res) ? DIFFE_TYPE::CONSTANT
        : cast<AutoDiffTypeInterface>(res.getType()).isMutable()
            ? DIFFE_TYPE::DUP_ARG
            : DIFFE_TYPE::OUT_DIFF);
  }

  std::vector<DIFFE_TYPE> ArgActivity;
  for (auto arg : orig->getOperands()) {
    if (gutils->isConstantValue(arg)) {
      ArgActivity.push_back(DIFFE_TYPE::CONSTANT);
      continue;
    }
    if (cast<AutoDiffTypeInterface>(arg.getType()).isMutable()) {
      // A pointer whose base the caller declared enzyme_dupnoneed keeps
      // that declaration through the call: the callee is where the stores
      // live, and it can only skip their primal halves if it is told.
      ArgActivity.push_back(gutils->getDiffeTypeOfBase(arg) ==
                                    DIFFE_TYPE::DUP_NONEED
                                ? DIFFE_TYPE::DUP_NONEED
                                : DIFFE_TYPE::DUP_ARG);
      continue;
    }
    ArgActivity.push_back(DIFFE_TYPE::OUT_DIFF);
  }

  if (llvm::any_of(RetActivity,
                   [&](auto act) { return act == DIFFE_TYPE::DUP_ARG; })) {
    return orig->emitError()
           << "could not emit adjoint with mutable return types in: " << *orig
           << "\n";
  }

  std::vector<bool> overwritten_args(narg, true);
  std::vector<bool> returnShadow(nret, false);
  std::vector<bool> returnPrimal(nret, false);

  auto type_args = gutils->TA.getAnalyzedTypeInfo(fn);

  bool freeMemory = true;
  size_t width = gutils->width;

  auto revFn = gutils->Logic.CreateReverseDiff(
      fn, RetActivity, ArgActivity, gutils->TA, returnPrimal, returnShadow,
      mode, freeMemory, gutils->AtomicAdd, width, /*addedType*/ nullptr,
      type_args, overwritten_args, /*augmented*/ nullptr, gutils->omp,
      gutils->postpasses, gutils->verifyPostPasses, gutils->strongZero,
      /*markReadonly=*/false);

  if (!revFn)
    return orig->emitError()
           << "failed to create reverse-mode adjoint for callee "
           << fn.getNameAttr() << "\n";

  SmallVector<Value> revArguments;

  size_t cacheIdx = 0;
  for (auto [arg, act] : llvm::zip_equal(orig->getOperands(), ArgActivity)) {
    revArguments.push_back(gutils->popCache(caches[cacheIdx++], builder));
    if (act == DIFFE_TYPE::DUP_ARG || act == DIFFE_TYPE::DUP_NONEED)
      revArguments.push_back(gutils->popCache(caches[cacheIdx++], builder));
  }
  assert(cacheIdx == caches.size());

  for (auto result : orig->getResults()) {
    if (gutils->isConstantValue(result))
      continue;
    revArguments.push_back(gutils->diffe(result, builder));
  }

  auto *revCallOp = cast<AutoDiffFunctionInterface>(revFn.getOperation())
                        .createCall(builder, orig->getLoc(), revArguments);

  int revIndex = 0, fwdIndex = 0;
  for (auto [arg, act] : llvm::zip_equal(orig->getOperands(), ArgActivity)) {
    fwdIndex++;

    if (gutils->isConstantValue(arg))
      continue;

    if (act == DIFFE_TYPE::DUP_ARG || act == DIFFE_TYPE::DUP_NONEED) {
      cast<ClonableTypeInterface>(arg.getType())
          .freeClonedValue(builder, revArguments[fwdIndex - 1]);
      fwdIndex++;
    } else {
      auto diffe = revCallOp->getResult(revIndex);
      gutils->addToDiffe(arg, diffe, builder);
      revIndex++;
    }
  }

  return success();
}

static SmallVector<Value> callCacheValuesCombined(Operation *orig,
                                                  MGradientUtilsReverse *gutils,
                                                  FunctionOpInterface fn) {
  SmallVector<Value> cachedArguments;

  // A callee the adjoint will refuse gets nothing cached: the caching of
  // pointer arguments would already need the sizes and copies that the
  // refusal is about.
  if (!splitReverseMemoryOk(orig, fn))
    return cachedArguments;

  Operation *newOp = gutils->getNewFromOriginal(orig);
  OpBuilder cacheBuilder(newOp);

  for (auto arg : orig->getOperands()) {
    Value toCache = gutils->getNewFromOriginal(arg);
    if (auto iface = dyn_cast<ClonableTypeInterface>(arg.getType())) {
      toCache = iface.cloneValue(cacheBuilder, toCache);
    }
    Value cache = gutils->initAndPushCache(toCache, cacheBuilder);
    cachedArguments.push_back(cache);
    // A mutable shadow is a value of the forward pass -- a shadow of a
    // pointer derived inside a loop body, say -- and the reverse pass
    // cannot always rebuild it. Cache it beside its primal; the shadow
    // buffer itself is shared, so it is the pointer that is put by, not a
    // copy. (Groundwork: a memory-touching callee is refused until
    // overwritten-args support lands, so this does not fire yet.)
    if (!gutils->isConstantValue(arg) &&
        cast<AutoDiffTypeInterface>(arg.getType()).isMutable()) {
      Value shadow = gutils->invertPointerM(arg, cacheBuilder);
      cachedArguments.push_back(gutils->initAndPushCache(shadow, cacheBuilder));
    }
  }

  return cachedArguments;
}

LogicalResult edetail::callReverseHandler(Operation *orig, OpBuilder &builder,
                                          MGradientUtilsReverse *gutils,
                                          SmallVector<Value> caches) {
  auto fn = getDirectCallee(orig);
  if (!fn) {
    return orig->emitError()
           << "could not find the callee of: " << *orig << "\n";
  }
  if (fn.getFunctionBody().empty()) {
    return orig->emitError()
           << "cannot differentiate a call to a function without a body and "
              "without a registered derivative: "
           << fn.getNameAttr() << "\n";
  }

  if (splitModeSupported(fn))
    return callReverseHandlerSplit(orig, builder, gutils, caches, fn);
  return callReverseHandlerCombined(orig, builder, gutils, caches, fn);
}

SmallVector<Value> edetail::callCacheValues(Operation *orig,
                                            MGradientUtilsReverse *gutils) {
  // A callee the adjoint will refuse gets nothing cached, and the primal is
  // left as the plain call it already is.
  auto fn = getDirectCallee(orig);
  if (!fn || fn.getFunctionBody().empty())
    return SmallVector<Value>();

  if (splitModeSupported(fn))
    return callCacheValuesSplit(orig, gutils, fn);
  return callCacheValuesCombined(orig, gutils, fn);
}
