//===- EnzymeMLIRPass.cpp - Replace calls with their derivatives ------------ //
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

#include "Dialect/Ops.h"
#include "Interfaces/GradientUtilsReverse.h"
#include "PassDetails.h"
#include "Passes/Passes.h"

#include "Dialect/LLVMExt/LLVMExt.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/IR/Builders.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Pass/PassManager.h"

#define DEBUG_TYPE "enzyme"

using namespace mlir;
using namespace mlir::enzyme;
using namespace enzyme;

namespace mlir {
namespace enzyme {
#define GEN_PASS_DEF_DIFFERENTIATEPASS
#include "Passes/Passes.h.inc"
} // namespace enzyme
} // namespace mlir

namespace {
struct DifferentiatePass
    : public enzyme::impl::DifferentiatePassBase<DifferentiatePass> {
  using DifferentiatePassBase::DifferentiatePassBase;

  void runOnOperation() override;

  void getDependentDialects(DialectRegistry &registry) const override {
    mlir::OpPassManager pm;
    mlir::LogicalResult result = mlir::parsePassPipeline(postpasses, pm);
    if (!mlir::failed(result)) {
      pm.getDependentDialects(registry);
    }

    // llvm_ext is what a clone of a pointer is written in -- see
    // PointerClonableTypeInterface -- so this pass builds ops of it and has to
    // say so. In a pipeline that raised through llvm_ext it is already loaded,
    // which is why only running this pass on its own ever noticed.
    // math is used by derivative rules of ops from other dialects (e.g. the
    // signed-zero handling of arith.minimumf/arith.maximumf builds
    // math.copysign), so it may be built even if the input has no math ops.
    registry.insert<mlir::arith::ArithDialect, mlir::complex::ComplexDialect,
                    mlir::cf::ControlFlowDialect, mlir::tensor::TensorDialect,
                    mlir::memref::MemRefDialect, mlir::math::MathDialect,
                    mlir::enzyme::EnzymeDialect, mlir::LLVM::LLVMDialect,
                    mlir::enzyme::llvm_ext::LLVMExtDialect>();
  }

  static std::vector<DIFFE_TYPE> mode_from_fn(FunctionOpInterface fn,
                                              DerivativeMode mode) {
    std::vector<DIFFE_TYPE> retTypes;
    for (auto ty : fn.getResultTypes()) {
      if (isa<IntegerType>(ty)) {
        retTypes.push_back(DIFFE_TYPE::CONSTANT);
        continue;
      }

      if (mode == DerivativeMode::ReverseModeCombined)
        retTypes.push_back(DIFFE_TYPE::OUT_DIFF);
      else
        retTypes.push_back(DIFFE_TYPE::DUP_ARG);
    }
    return retTypes;
  }

  template <typename T>
  LogicalResult HandleAutoDiff(MEnzymeLogic &Logic,
                               SymbolTableCollection &symbolTable, T CI) {
    std::vector<DIFFE_TYPE> constants;
    SmallVector<mlir::Value, 2> args;

    size_t truei = 0;
    auto activityAttr = CI.getActivity();

    for (unsigned i = 0; i < CI.getInputs().size(); ++i) {
      mlir::Value res = CI.getInputs()[i];

      auto mop = activityAttr[truei];
      auto iattr = cast<mlir::enzyme::ActivityAttr>(mop);
      DIFFE_TYPE ty;

      switch (iattr.getValue()) {
      case mlir::enzyme::Activity::enzyme_active:
        ty = DIFFE_TYPE::OUT_DIFF;
        break;
      case mlir::enzyme::Activity::enzyme_dup:
        ty = DIFFE_TYPE::DUP_ARG;
        break;
      case mlir::enzyme::Activity::enzyme_const:
        ty = DIFFE_TYPE::CONSTANT;
        break;
      case mlir::enzyme::Activity::enzyme_dupnoneed:
        ty = DIFFE_TYPE::DUP_NONEED;
        break;
      case mlir::enzyme::Activity::enzyme_activenoneed:
        ty = DIFFE_TYPE::OUT_DIFF;
        assert(0 && "unsupported arg activenoneed");
        break;
      case mlir::enzyme::Activity::enzyme_constnoneed:
        ty = DIFFE_TYPE::CONSTANT;
        assert(0 && "unsupported arg constnoneed");
        break;
      }

      constants.push_back(ty);
      args.push_back(res);
      if (ty == DIFFE_TYPE::DUP_ARG || ty == DIFFE_TYPE::DUP_NONEED) {
        ++i;
        res = CI.getInputs()[i];
        args.push_back(res);
      }

      truei++;
    }

    auto *symbolOp = symbolTable.lookupNearestSymbolFrom(CI, CI.getFnAttr());
    auto fn = cast<FunctionOpInterface>(symbolOp);

    auto mode = DerivativeMode::ForwardMode;
    std::vector<DIFFE_TYPE> retType;

    std::vector<bool> returnPrimals;
    for (auto act : CI.getRetActivity()) {
      auto iattr = cast<mlir::enzyme::ActivityAttr>(act);
      auto val = iattr.getValue();
      DIFFE_TYPE ty;
      bool primalNeeded = true;
      switch (val) {
      case mlir::enzyme::Activity::enzyme_active:
        ty = DIFFE_TYPE::OUT_DIFF;
        break;
      case mlir::enzyme::Activity::enzyme_dup:
        ty = DIFFE_TYPE::DUP_ARG;
        break;
      case mlir::enzyme::Activity::enzyme_const:
        ty = DIFFE_TYPE::CONSTANT;
        break;
      case mlir::enzyme::Activity::enzyme_dupnoneed:
        ty = DIFFE_TYPE::DUP_NONEED;
        primalNeeded = false;
        break;
      case mlir::enzyme::Activity::enzyme_activenoneed:
        ty = DIFFE_TYPE::OUT_DIFF;
        primalNeeded = false;
        break;
      case mlir::enzyme::Activity::enzyme_constnoneed:
        ty = DIFFE_TYPE::CONSTANT;
        primalNeeded = false;
        break;
      }
      retType.push_back(ty);
      returnPrimals.push_back(primalNeeded);
    }

    MTypeAnalysis TA;
    auto type_args = TA.getAnalyzedTypeInfo(fn);
    bool freeMemory = true;
    bool omp = false;
    size_t width = CI.getWidth();

    std::vector<bool> overwritten_args;
    for (auto &a : fn.getFunctionBody().getArguments()) {
      (void)a;
      overwritten_args.push_back(
          !(mode == DerivativeMode::ReverseModeCombined));
    }

    FunctionOpInterface newFunc = Logic.CreateForwardDiff(
        fn, retType, constants, TA, returnPrimals, mode, freeMemory, width,
        /*addedType*/ nullptr, type_args, overwritten_args,
        /*augmented*/ nullptr, omp, postpasses, verifyPostPasses,
        CI.getStrongZero());
    if (!newFunc)
      return failure();

    OpBuilder builder(CI);
    // Ask the function how it is called, as the reverse handler does: what is
    // being differentiated is often an llvm.func, and a func.call to one of
    // those is not a call at all.
    auto iface = dyn_cast<AutoDiffFunctionInterface>(newFunc.getOperation());
    if (!iface) {
      newFunc.getOperation()->emitError()
          << "this function operation does not implement "
             "AutoDiffFunctionInterface";
      return failure();
    }
    Operation *dCI = iface.createCall(builder, CI.getLoc(), args);
    if (dCI->getNumResults() != CI.getNumResults()) {
      CI.emitError() << "Incorrect number of results for enzyme operation: "
                     << *CI << " expected " << *dCI;
      return failure();
    }
    CI.replaceAllUsesWith(dCI);
    CI->erase();
    return success();
  }

  template <typename T>
  LogicalResult HandleAutoDiffReverse(MEnzymeLogic &Logic,
                                      SymbolTableCollection &symbolTable,
                                      T CI) {

    auto *symbolOp = symbolTable.lookupNearestSymbolFrom(CI, CI.getFnAttr());
    auto fn = cast<FunctionOpInterface>(symbolOp);
    assert(fn);
    if (CI.getActivity().size() != fn.getNumArguments()) {
      llvm::errs() << "Incorrect number of argument activities on autodiff op"
                   << "CI: " << CI << ", expected " << fn.getNumArguments()
                   << " found " << CI.getActivity().size() << "\n";
      return failure();
    }
    if (CI.getRetActivity().size() != fn.getNumResults()) {
      llvm::errs() << "Incorrect number of result activities on autodiff op"
                   << "CI: " << CI << ", expected " << fn.getNumResults()
                   << " found " << CI.getRetActivity().size() << "\n";
      return failure();
    }

    std::vector<DIFFE_TYPE> arg_activities;
    SmallVector<mlir::Value, 2> args;

    size_t call_idx = 0;
    {
      for (auto act : CI.getActivity()) {
        if (call_idx >= CI.getInputs().size()) {
          llvm::errs() << "Too few arguments to autodiff op"
                       << "CI: " << CI << "\n";
          return failure();
        }
        mlir::Value res = CI.getInputs()[call_idx];
        ++call_idx;

        auto iattr = cast<mlir::enzyme::ActivityAttr>(act);
        auto val = iattr.getValue();
        DIFFE_TYPE ty;
        switch (val) {
        case mlir::enzyme::Activity::enzyme_active:
          ty = DIFFE_TYPE::OUT_DIFF;
          break;
        case mlir::enzyme::Activity::enzyme_dup:
          ty = DIFFE_TYPE::DUP_ARG;
          break;
        case mlir::enzyme::Activity::enzyme_const:
          ty = DIFFE_TYPE::CONSTANT;
          break;
        case mlir::enzyme::Activity::enzyme_dupnoneed:
          ty = DIFFE_TYPE::DUP_NONEED;
          break;
        case mlir::enzyme::Activity::enzyme_activenoneed:
          ty = DIFFE_TYPE::OUT_DIFF;
          assert(0 && "unsupported arg activenoneed");
          break;
        case mlir::enzyme::Activity::enzyme_constnoneed:
          ty = DIFFE_TYPE::CONSTANT;
          assert(0 && "unsupported arg constnoneed");
          break;
        }
        arg_activities.push_back(ty);
        args.push_back(res);
        if (ty == DIFFE_TYPE::DUP_ARG || ty == DIFFE_TYPE::DUP_NONEED) {
          if (call_idx >= CI.getInputs().size()) {
            llvm::errs() << "Too few arguments to autodiff op"
                         << "CI: " << CI << "\n";
            return failure();
          }
          res = CI.getInputs()[call_idx];
          ++call_idx;
          args.push_back(res);
        }
      }
    }

    bool omp = false;
    auto mode = DerivativeMode::ReverseModeCombined;
    std::vector<DIFFE_TYPE> retType;
    std::vector<bool> returnPrimals;
    std::vector<bool> returnShadows;

    // Add the return gradient
    for (auto act : CI.getRetActivity()) {
      auto iattr = cast<mlir::enzyme::ActivityAttr>(act);
      auto val = iattr.getValue();
      DIFFE_TYPE ty;
      bool primalNeeded = true;
      switch (val) {
      case mlir::enzyme::Activity::enzyme_active:
        ty = DIFFE_TYPE::OUT_DIFF;
        break;
      case mlir::enzyme::Activity::enzyme_dup:
        ty = DIFFE_TYPE::DUP_ARG;
        break;
      case mlir::enzyme::Activity::enzyme_const:
        ty = DIFFE_TYPE::CONSTANT;
        break;
      case mlir::enzyme::Activity::enzyme_dupnoneed:
        ty = DIFFE_TYPE::DUP_NONEED;
        primalNeeded = false;
        break;
      case mlir::enzyme::Activity::enzyme_activenoneed:
        ty = DIFFE_TYPE::OUT_DIFF;
        primalNeeded = false;
        break;
      case mlir::enzyme::Activity::enzyme_constnoneed:
        ty = DIFFE_TYPE::CONSTANT;
        primalNeeded = false;
        break;
      }
      retType.push_back(ty);
      returnPrimals.push_back(primalNeeded);
      returnShadows.push_back(false);
      if (ty == DIFFE_TYPE::OUT_DIFF) {
        if (call_idx >= CI.getInputs().size()) {
          llvm::errs() << "Too few arguments to autodiff op"
                       << "CI: " << CI << "\n";
          return failure();
        }
        mlir::Value res = CI.getInputs()[call_idx];
        ++call_idx;
        args.push_back(res);
      }
    }

    MTypeAnalysis TA;
    auto type_args = TA.getAnalyzedTypeInfo(fn);
    bool freeMemory = true;
    size_t width = CI.getWidth();

    std::vector<bool> overwritten_args;
    for (auto &a : fn.getFunctionBody().getArguments()) {
      (void)a;
      overwritten_args.push_back(
          !(mode == DerivativeMode::ReverseModeCombined));
    }

    FunctionOpInterface newFunc = Logic.CreateReverseDiff(
        fn, retType, arg_activities, TA, returnPrimals, returnShadows, mode,
        freeMemory, CI.getAtomicAdd(), width,
        /*addedType*/ nullptr, type_args, overwritten_args,
        /*augmented*/ nullptr, omp, postpasses, verifyPostPasses,
        CI.getStrongZero(), markReadonly);
    if (!newFunc)
      return failure();

    OpBuilder builder(CI);
    if (auto iface =
            dyn_cast<AutoDiffFunctionInterface>(newFunc.getOperation())) {
      auto dCI = iface.createCall(builder, CI.getLoc(), args);
      CI.replaceAllUsesWith(dCI);
    } else {
      newFunc.getOperation()->emitError()
          << "this function operation does not implement "
             "AutoDiffFunctionInterface";
      return failure();
    }
    CI->erase();
    return success();
  }

  bool lowerEnzymeCalls(MEnzymeLogic &logic, SymbolTableCollection &symbolTable,
                        FunctionOpInterface op) {
    SmallVector<enzyme::ForwardDiffOp> fwdOps;
    SmallVector<enzyme::AutoDiffOp> revOps;
    collectDiffOps(op, fwdOps, revOps);
    if (fwdOps.empty() && revOps.empty())
      return false;

    bool changed = false;
    if (!fwdOps.empty()) {
      for (enzyme::ForwardDiffOp dop : fwdOps) {
        Operation *symbolOp =
            symbolTable.lookupNearestSymbolFrom(dop, dop.getFnAttr());
        auto callableOp = cast<FunctionOpInterface>(symbolOp);
        changed |= lowerEnzymeCalls(logic, symbolTable, callableOp);
      }

      for (enzyme::ForwardDiffOp dop : fwdOps) {
        LogicalResult res = HandleAutoDiff(logic, symbolTable, dop);
        if (failed(res)) {
          signalPassFailure();
          return true;
        }
        changed = true;
      }
    }

    if (!revOps.empty()) {
      for (enzyme::AutoDiffOp dop : revOps) {
        Operation *symbolOp =
            symbolTable.lookupNearestSymbolFrom(dop, dop.getFnAttr());
        auto callableOp = cast<FunctionOpInterface>(symbolOp);
        changed |= lowerEnzymeCalls(logic, symbolTable, callableOp);
      }

      for (enzyme::AutoDiffOp dop : revOps) {
        LogicalResult res = HandleAutoDiffReverse(logic, symbolTable, dop);
        if (failed(res)) {
          signalPassFailure();
          return true;
        }
        changed = true;
      }
    }

    return changed;
  }

  bool visitFunctions(Operation *op, MEnzymeLogic &logic,
                      SymbolTableCollection &symbolTable) {
    if (auto funcOp = dyn_cast<FunctionOpInterface>(op))
      return lowerEnzymeCalls(logic, symbolTable, funcOp);

    bool changed = false;
    for (Region &region : op->getRegions()) {
      for (Block &block : region) {
        for (Operation &nested : llvm::make_early_inc_range(block))
          changed |= visitFunctions(&nested, logic, symbolTable);
      }
    }
    return changed;
  }

  static void collectDiffOps(Operation *op,
                             SmallVectorImpl<enzyme::ForwardDiffOp> &fwdOps,
                             SmallVectorImpl<enzyme::AutoDiffOp> &revOps) {
    for (Region &region : op->getRegions()) {
      for (Block &block : region) {
        for (Operation &nested : block) {
          collectDiffOps(&nested, fwdOps, revOps);
          if (auto fwdOp = dyn_cast<enzyme::ForwardDiffOp>(&nested))
            fwdOps.push_back(fwdOp);
          else if (auto revOp = dyn_cast<enzyme::AutoDiffOp>(&nested))
            revOps.push_back(revOp);
        }
      }
    }
  }
};

} // end anonymous namespace

/// Removes activity summary attributes from all `FunctionOpInterface` ops
/// nested under `op`, skipping function bodies.
static bool removeSummariesOnFunctions(Operation *op) {
  if (isa<FunctionOpInterface>(op))
    return removeSummaries(op);

  bool removed = false;
  for (Region &region : op->getRegions()) {
    for (Block &block : region) {
      for (Operation &nested : block)
        removed |= removeSummariesOnFunctions(&nested);
    }
  }
  return removed;
}

void DifferentiatePass::runOnOperation() {
  MEnzymeLogic logic(dataflowActivity);
  SymbolTableCollection symbolTable;
  bool changed = visitFunctions(getOperation(), logic, symbolTable);
  changed |= removeSummariesOnFunctions(getOperation());
  if (!changed)
    markAllAnalysesPreserved();
}
