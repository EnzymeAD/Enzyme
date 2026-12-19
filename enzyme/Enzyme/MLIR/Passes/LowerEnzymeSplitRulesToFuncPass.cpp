//===- LowerEnzymeSplitRulesToFuncPass.cpp - ------------------------------- //
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file defines a pass to lower enzyme split rules to the func dialect.
//
//===----------------------------------------------------------------------===//

#include "Dialect/Ops.h"
#include "Interfaces/AutoDiffTypeInterface.h"
#include "Passes/Passes.h"
#include "Passes/RemovalUtils.h"

#include "RemovalUtils.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Pass/PassManager.h"

#define DEBUG_TYPE "enzyme"

using namespace mlir;
using namespace mlir::enzyme;
using namespace enzyme;

namespace mlir {
namespace enzyme {
#define GEN_PASS_DEF_LOWERENZYMESPLITRULESTOFUNCPASS
#include "Passes/Passes.h.inc"
} // namespace enzyme
} // namespace mlir

namespace {
struct LowerEnzymeSplitRulesToFuncPass
    : public enzyme::impl::LowerEnzymeSplitRulesToFuncPassBase<
          LowerEnzymeSplitRulesToFuncPass> {
  using LowerEnzymeSplitRulesToFuncPassBase::
      LowerEnzymeSplitRulesToFuncPassBase;

  void runOnOperation() override;
};
} // end anonymous namespace

static LogicalResult lowerSplitRuleToFunc(enzyme::SplitRuleSetOp ruleSet,
                                          enzyme::SplitRuleOp revRule) {
  // The functions go next to the set, in the symbol table that holds it.
  SymbolTable symbolTable(
      SymbolTable::getNearestSymbolTable(ruleSet->getParentOp()));

  Block *bodyDef = &revRule.getBody().front();

  enzyme::SplitRuleAugmentedPrimalOp primal = nullptr;
  enzyme::SplitRuleReverseOp reverse = nullptr;

  for (Operation &op : bodyDef->without_terminator()) {
    if (auto augPrimal = dyn_cast<enzyme::SplitRuleAugmentedPrimalOp>(op)) {
      if (primal) {
        augPrimal->emitError()
            << "multiple augmented primal ops in a split rule";
        return failure();
      }
      primal = augPrimal;
    } else if (auto reverseOp = dyn_cast<enzyme::SplitRuleReverseOp>(op)) {
      if (reverse) {
        reverseOp->emitError() << "multiple reverse op in a split rule";
        return failure();
      }
      reverse = reverseOp;
    }
  }

  bool singleBlock =
      primal.getBody().hasOneBlock() && reverse.getBody().hasOneBlock();
  if (!singleBlock) {
    // TODO: caching with non-structured control flow;
    return revRule->emitError()
           << "todo: lowering to func.func is not supported for "
              "split rules with more than one block.";
  }

  auto funcType = revRule.getFunctionType();

  SmallVector<mlir::Type> primalArgTypes;
  SmallVector<mlir::Type> primalResultTypes(funcType.getResults().begin(),
                                            funcType.getResults().end());

  SmallVector<mlir::Type> reverseArgTypes;
  for (auto [retTy, act] :
       llvm::zip_equal(funcType.getResults(), revRule.getRetActivity())) {

    auto iattr = cast<mlir::enzyme::ActivityAttr>(act);
    switch (iattr.getValue()) {
    case mlir::enzyme::Activity::enzyme_active:
    case mlir::enzyme::Activity::enzyme_activenoneed:
      reverseArgTypes.push_back(retTy);
      break;
    case mlir::enzyme::Activity::enzyme_const:
      break;
    default:
      llvm_unreachable("todo");
    }
  }

  SmallVector<mlir::Type> reverseResultTypes;
  for (auto [argTy, act] :
       llvm::zip_equal(funcType.getInputs(), revRule.getActivity())) {

    auto iattr = cast<mlir::enzyme::ActivityAttr>(act);
    switch (iattr.getValue()) {
    case mlir::enzyme::Activity::enzyme_active:
    case mlir::enzyme::Activity::enzyme_activenoneed:
      reverseResultTypes.push_back(argTy);
      primalArgTypes.push_back(argTy);
      break;
    case mlir::enzyme::Activity::enzyme_const:
      primalArgTypes.push_back(argTy);
      break;
    case mlir::enzyme::Activity::enzyme_dup:
      primalArgTypes.push_back(argTy);
      primalArgTypes.push_back(
          cast<AutoDiffTypeInterface>(argTy).getShadowType(/*width*/ 1));
      break;
    default:
      llvm_unreachable("todo");
    }
  }

  SmallVector<CacheInfo> caches;
  SmallVector<mlir::Type> cacheTypes;
  for (Operation &op : *bodyDef) {
    if (auto init = dyn_cast<enzyme::InitOp>(&op)) {
      auto cacheType = dyn_cast<enzyme::CacheType>(init.getType());
      if (!cacheType)
        continue;

      CacheInfo info(init.getResult());
      if (info.pushOp->getBlock() != &primal.getBody().front()) {
        info.pushOp->emitError()
            << "push operation not hoisted to the top level.";
        return failure();
      }

      if (info.popOp->getBlock() != &reverse.getBody().front()) {
        info.popOp->emitError()
            << "pop operation not hoisted to the top level.";
        return failure();
      }

      Type elemType = cacheType.getType();
      cacheTypes.push_back(elemType);
      caches.push_back(info);
    }
  }

  if (singleBlock && !revRule->hasAttr("enzyme.disable_mincut")) {
    Block *fwdBlock = &primal.getBody().front(),
          *bwdBlock = &reverse.getBody().front();

    IRMapping fwdrevmap;
    PatternRewriter rewriter(primal.getContext());
    rewriter.setInsertionPointToStart(bwdBlock);
    mlir::enzyme::minCutCache(fwdBlock, bwdBlock, caches, rewriter, fwdrevmap);

    cacheTypes = llvm::map_to_vector(
        caches, [](CacheInfo info) { return info.cachedType(); });
  }

  SmallVector<Operation *> toCopyOnBoth;

  for (Operation &op :
       llvm::make_early_inc_range(bodyDef->without_terminator())) {
    if (isa<enzyme::InitOp, enzyme::SplitRuleReverseOp,
            enzyme::SplitRuleAugmentedPrimalOp>(op)) {
      // allowed
      continue;
    }

    if (auto pushOp = dyn_cast<PushOp>(&op)) {
      CacheInfo info(pushOp.getCache());

      if (info.initOp->getBlock() == bodyDef &&
          info.pushOp->getBlock() == bodyDef &&
          info.popOp->getBlock() == bodyDef) {
        info.popOp.getResult().replaceAllUsesWith(info.pushedValue());

        info.pushOp.erase();
        info.popOp.erase();
        info.initOp.erase();
      }

      continue;
    }

    toCopyOnBoth.push_back(&op);
  }

  primalResultTypes.append(cacheTypes.begin(), cacheTypes.end());
  reverseArgTypes.append(cacheTypes.begin(), cacheTypes.end());

  std::string baseName =
      (ruleSet.getFn() + "_split_" + revRule.getRuleName()).str();

  FunctionType primalFuncType = FunctionType::get(
      revRule->getContext(), primalArgTypes, primalResultTypes);
  auto primalFunc =
      func::FuncOp::create(primal.getLoc(), baseName + "_primal",
                           primalFuncType, ArrayRef<NamedAttribute>());

  FunctionType reverseFuncType = FunctionType::get(
      revRule->getContext(), reverseArgTypes, reverseResultTypes);
  auto reverseFunc =
      func::FuncOp::create(reverse.getLoc(), baseName + "_reverse",
                           reverseFuncType, ArrayRef<NamedAttribute>());

  primalFunc.getBody().takeBody(primal.getBody());
  for (Block &b : primalFunc.getBody()) {
    Operation *term = b.getTerminator();
    if (isa<enzyme::YieldOp>(term)) {
      OpBuilder builder(term);
      SmallVector<Value> toReturn(term->getOperands().begin(),
                                  term->getOperands().end());
      for (auto &info : caches) {
        toReturn.push_back(info.pushOp.getValue());
        info.pushOp->erase();
      }
      func::ReturnOp::create(builder, term->getLoc(), toReturn);
      term->erase();
    }
  }

  {
    IRMapping mapping;
    OpBuilder builder(&primalFunc.getBody().front(),
                      primalFunc.getBody().front().begin());
    for (int i = toCopyOnBoth.size() - 1; i >= 0; --i) {
      auto op = toCopyOnBoth[i];
      auto newOp = builder.clone(*op, mapping);
      for (auto [newRes, oldRes] :
           llvm::zip_equal(newOp->getResults(), op->getResults())) {
        oldRes.replaceUsesWithIf(newRes, [&](OpOperand &use) {
          return primalFunc->isProperAncestor(use.getOwner());
        });
      }
    }
  }

  reverseFunc.getBody().takeBody(reverse.getBody());
  SmallVector<Location> cacheLocs = llvm::map_to_vector(
      caches, [](CacheInfo info) { return info.initOp->getLoc(); });
  for (auto [info, arg] : llvm::zip_equal(
           caches,
           reverseFunc.getBody().front().addArguments(cacheTypes, cacheLocs))) {
    info.popOp.getResult().replaceAllUsesWith(arg);
    info.popOp->erase();
    info.initOp->erase();
  }
  for (Block &b : reverseFunc.getBody()) {
    Operation *term = b.getTerminator();
    if (isa<enzyme::YieldOp>(term)) {
      OpBuilder builder(term);
      func::ReturnOp::create(builder, term->getLoc(), term->getOperands());
      term->erase();
    }
  }

  {
    IRMapping mapping;
    OpBuilder builder(&reverseFunc.getBody().front(),
                      reverseFunc.getBody().front().begin());
    for (int i = toCopyOnBoth.size() - 1; i >= 0; --i) {
      auto op = toCopyOnBoth[i];
      auto newOp = builder.clone(*op, mapping);
      for (auto [newRes, oldRes] :
           llvm::zip_equal(newOp->getResults(), op->getResults())) {
        oldRes.replaceUsesWithIf(newRes, [&](OpOperand &use) {
          return reverseFunc->isProperAncestor(use.getOwner());
        });
      }
    }
  }

  symbolTable.insert(primalFunc);
  SymbolTable::setSymbolVisibility(primalFunc,
                                   SymbolTable::Visibility::Private);

  symbolTable.insert(reverseFunc);
  SymbolTable::setSymbolVisibility(reverseFunc,
                                   SymbolTable::Visibility::Private);

  SmallVector<enzyme::CallAugmentedPrimalOp> augPrimalCalls;
  SmallVector<enzyme::CallReverseOp> revCalls;
  if (auto uses = SymbolTable::getSymbolUses(ruleSet, symbolTable.getOp())) {
    for (SymbolTable::SymbolUse use : *uses) {
      Operation *user = use.getUser();
      if (auto call = dyn_cast<enzyme::CallAugmentedPrimalOp>(user)) {
        if (call.getRule() == revRule.getRuleName())
          augPrimalCalls.push_back(call);
      } else if (auto call = dyn_cast<enzyme::CallReverseOp>(user)) {
        if (call.getRule() == revRule.getRuleName())
          revCalls.push_back(call);
      }
    }
  }

  SmallVector<Value> tapes;

  SetVector<Operation *> toDelete;

  // Tracks the func.return ops whose tape result we have already threaded
  // through. Revisiting one means the tape flows through a cycle of function
  // returns (mutually recursive split rules). That is fine as long as the
  // tape stays opaque; only an attempt to flatten it across the recursion is
  // unrepresentable (the flattened representation would be infinitely nested).
  DenseSet<Operation *> expandedReturns;

  for (enzyme::CallAugmentedPrimalOp augPrimalCall : augPrimalCalls) {
    OpBuilder builder(augPrimalCall);
    auto primalCall =
        func::CallOp::create(builder, augPrimalCall.getLoc(), primalFunc,
                             augPrimalCall->getOperands());
    for (auto [oldRes, newRes] :
         llvm::zip(augPrimalCall.getOutputs(), primalCall->getResults())) {
      oldRes.replaceAllUsesWith(newRes);
    }

    llvm::DenseMap<Value, SmallVector<Value>> tapeToCaches;

    Value tape = augPrimalCall->getResult(augPrimalCall->getNumResults() - 1);

    {
      SmallVector<Value> values(
          primalCall.getResults()
              .slice(revRule.getFunctionType().getNumResults(), caches.size())
              .begin(),
          primalCall.getResults()
              .slice(revRule.getFunctionType().getNumResults(), caches.size())
              .end());
      tapeToCaches[tape] = values;
    }

    toDelete.insert(augPrimalCall);
    SmallVector<std::pair<unsigned, Operation *>> tapeUsers;
    for (auto &tapeUse : tape.getUses())
      tapeUsers.push_back({tapeUse.getOperandNumber(), tapeUse.getOwner()});

    while (!tapeUsers.empty()) {
      auto [operandNumber, tapeUser] = tapeUsers.pop_back_val();
      Value curTape = tapeUser->getOperand(operandNumber);
      if (auto revCall = dyn_cast<enzyme::CallReverseOp>(tapeUser)) {
        OpBuilder::InsertionGuard guard(builder);
        builder.setInsertionPoint(revCall);
        SmallVector<Value> operands(revCall->getOperands()
                                        .slice(0, revCall->getNumOperands() - 1)
                                        .begin(),
                                    revCall->getOperands()
                                        .slice(0, revCall->getNumOperands() - 1)
                                        .end());
        SmallVector<Value> &values = tapeToCaches[revCall.getTape()];
        operands.append(values.begin(), values.end());
        auto reverseCall = func::CallOp::create(builder, revCall.getLoc(),
                                                reverseFunc, operands);
        for (auto [oldRes, newRes] :
             llvm::zip(revCall.getResults(), reverseCall.getResults())) {
          oldRes.replaceAllUsesWith(newRes);
        }

        toDelete.insert(revCall);
      } else if (auto pushOp = dyn_cast<enzyme::PushOp>(tapeUser)) {
        CacheInfo cInfo(pushOp.getCache());

        Value poppedTape = cInfo.popOp.getResult();
        for (auto &tapeUse : poppedTape.getUses())
          tapeUsers.push_back({tapeUse.getOperandNumber(), tapeUse.getOwner()});

        OpBuilder::InsertionGuard guard(builder);
        builder.setInsertionPoint(cInfo.initOp);

        SmallVector<Value> values = tapeToCaches[pushOp.getValue()];
        SmallVector<Value> caches;
        caches.reserve(values.size());

        for (auto value : values) {
          Value cache = enzyme::InitOp::create(
              builder, cInfo.initOp->getLoc(),
              enzyme::CacheType::get(value.getContext(), value.getType()));
          caches.push_back(cache);
        }

        builder.setInsertionPoint(cInfo.pushOp);
        for (auto [value, cache] : llvm::zip_equal(values, caches)) {
          enzyme::PushOp::create(builder, pushOp.getLoc(), cache, value);
        }

        builder.setInsertionPoint(cInfo.popOp);
        for (auto [i, cache] : llvm::enumerate(caches)) {
          Value value = values[i];
          values[i] = enzyme::PopOp::create(builder, cInfo.popOp.getLoc(),
                                            value.getType(), cache);
        }

        tapeToCaches[poppedTape] = values;

        toDelete.insert(cInfo.initOp);
        toDelete.insert(cInfo.pushOp);
        toDelete.insert(cInfo.popOp);
      } else if (auto retOp = dyn_cast<func::ReturnOp>(tapeUser)) {
        auto parentFn = retOp->getParentOfType<func::FuncOp>();
        if (!parentFn)
          return tapeUser->emitError() << "invalid return using tape";

        auto values = tapeToCaches[curTape];

        SmallVector<mlir::Type> cacheResultTypes =
            llvm::map_to_vector(values, [](Value v) { return v.getType(); });

        bool signatureChanged = !(cacheResultTypes.size() == 1 &&
                                  cacheResultTypes[0] == curTape.getType());

        if (!expandedReturns.insert(retOp).second) {
          if (signatureChanged)
            return retOp->emitError()
                   << "todo: lowering to func.func is not supported for "
                      "recursive split rules whose tape is flattened across "
                      "the recursion.";
          continue;
        }

        retOp->setOperands(operandNumber, 1, values);

        if (signatureChanged) {
          SmallVector<mlir::Type> newResultTypes(
              parentFn.getResultTypes().begin(),
              parentFn.getResultTypes().end());
          newResultTypes.erase(newResultTypes.begin() + operandNumber);
          newResultTypes.insert(newResultTypes.begin() + operandNumber,
                                cacheResultTypes.begin(),
                                cacheResultTypes.end());
          parentFn.setType(FunctionType::get(parentFn.getContext(),
                                             parentFn.getArgumentTypes(),
                                             newResultTypes));
        }

        SmallVector<func::CallOp> callers;
        if (auto fnUses = SymbolTable::getSymbolUses(parentFn.getNameAttr(),
                                                     symbolTable.getOp())) {
          for (auto fnUse : *fnUses)
            if (auto call = dyn_cast<func::CallOp>(fnUse.getUser()))
              callers.push_back(call);
        }

        unsigned n = cacheResultTypes.size();
        for (auto call : callers) {
          func::CallOp target = call;
          if (signatureChanged) {
            OpBuilder callBuilder(call);
            target = func::CallOp::create(callBuilder, call.getLoc(), parentFn,
                                          call.getOperands());

            // Results before the tape map one-to-one.
            for (unsigned i = 0; i < operandNumber; ++i)
              call.getResult(i).replaceAllUsesWith(target.getResult(i));

            // Results after the tape are shifted by (n - 1).
            for (unsigned i = operandNumber + 1; i < call.getNumResults(); ++i)
              call.getResult(i).replaceAllUsesWith(target.getResult(i - 1 + n));

            toDelete.insert(call);
          }

          Value oldTapeResult = call.getResult(operandNumber);
          SmallVector<Value> newCaches(
              target.getResults().slice(operandNumber, n).begin(),
              target.getResults().slice(operandNumber, n).end());
          tapeToCaches[oldTapeResult] = newCaches;
          for (auto &tapeUse : oldTapeResult.getUses())
            tapeUsers.push_back(
                {tapeUse.getOperandNumber(), tapeUse.getOwner()});
        }
      } else {
        tapeUser->emitError()
            << "todo: support tape going through this operation";
        return failure();
      }
    }
  }

  for (enzyme::CallReverseOp revCall : revCalls) {
    if (toDelete.contains(revCall))
      continue;

    OpBuilder builder(revCall);
    SmallVector<Value> operands(
        revCall->getOperands().slice(0, revCall->getNumOperands() - 1).begin(),
        revCall->getOperands().slice(0, revCall->getNumOperands() - 1).end());
    operands.push_back(revCall.getTape());
    auto reverseCall =
        func::CallOp::create(builder, revCall.getLoc(), reverseFunc, operands);
    for (auto [oldRes, newRes] :
         llvm::zip(revCall.getResults(), reverseCall.getResults())) {
      oldRes.replaceAllUsesWith(newRes);
    }

    toDelete.insert(revCall);
  }

  toDelete.insert(revRule);

  auto worklist = toDelete.takeVector();
  while (!worklist.empty()) {
    Operation *op = worklist.back();
    op->erase();
    worklist.pop_back();
  }

  return success();
}

void LowerEnzymeSplitRulesToFuncPass::runOnOperation() {
  SmallVector<enzyme::SplitRuleSetOp> ruleSets;
  getOperation()->walk(
      [&](enzyme::SplitRuleSetOp ruleSet) { ruleSets.push_back(ruleSet); });

  for (enzyme::SplitRuleSetOp ruleSet : ruleSets) {
    auto rules =
        llvm::to_vector(ruleSet.getBody().getOps<enzyme::SplitRuleOp>());
    for (enzyme::SplitRuleOp rule : rules) {
      if (failed(lowerSplitRuleToFunc(ruleSet, rule))) {
        signalPassFailure();
        return;
      }
    }
    ruleSet->erase();
  }
}
