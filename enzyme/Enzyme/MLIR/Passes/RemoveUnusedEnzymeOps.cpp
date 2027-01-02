//===- RemoveUnusedEnzymeOps.cpp - Remove unnecessary or unused gradient and
// cache ops
//------------------ //
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
//===----------------------------------------------------------------------===//

#include "Dialect/Dialect.h"
#include "Dialect/Ops.h"
#include "Interfaces/AutoDiffOpInterface.h"
#include "PassDetails.h"
#include "Passes/Passes.h"
#include "Passes/RemovalUtils.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Transforms/DialectConversion.h"

#include "mlir/Rewrite/PatternApplicator.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include "mlir/IR/Dominance.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/Support/raw_ostream.h"

namespace mlir {
namespace enzyme {
#define GEN_PASS_DEF_REMOVEUNUSEDENZYMEOPSPASS
#include "Passes/Passes.h.inc"
} // namespace enzyme
} // namespace mlir

using namespace mlir;
using namespace enzyme;
namespace {

// Starting at the beginning of blk, is there a path that can execute
// check before end.
bool mayExecuteBefore(Block *blk, Operation *check, Operation *end) {
  auto reg = blk->getParent();
  (void)reg;
  assert(reg->isAncestor(end->getParentRegion()));

  DenseSet<Block *> visitedBlocks;

  SmallVector<Block *> blocksToVisit;
  for (auto succ : blk->getSuccessors()) {
    blocksToVisit.push_back(succ);
  }

  while (!blocksToVisit.empty()) {
    Block *cur = blocksToVisit.pop_back_val();

    if (visitedBlocks.contains(cur))
      continue;

    visitedBlocks.insert(cur);

    bool seenEnd = false;
    for (auto &op : *cur) {

      // If we've seen the thing to check with, it may execute before
      if (op.isAncestor(check)) {
        // The sole exception to this is if they are in the same sub region,
        // which is known to execute only once. TODO this later
        /*
        if (op.isAncestor(end)) {

          for (auto reg2 : op.getRegions()) {

          }
        }
        */

        return true;
      }

      // Otherwise if we've seen the end op, this path is over as the route we
      // found here didn't first find a check.
      if (op.isAncestor(end)) {
        seenEnd = true;
        break;
      }
    }

    if (seenEnd)
      continue;

    // If we didn't find the end, try all successors
    for (auto succ : cur->getSuccessors()) {
      blocksToVisit.push_back(succ);
    }
  }

  return false;
}

bool mayExecuteBetween(Operation *start, Operation *check, Operation *end) {
  Block *blk = start->getBlock();
  auto checkAnc = check;
  while (checkAnc && checkAnc->getBlock() != blk)
    checkAnc = checkAnc->getParentOp();

  auto endAnc = end;
  while (endAnc && endAnc->getBlock() != blk)
    endAnc = endAnc->getParentOp();

  // Both operations are either the same, or in a joint parent (which could
  // rerun)
  if (checkAnc && checkAnc == endAnc)
    return true;

  if (checkAnc) {
    if (checkAnc->isBeforeInBlock(start))
      checkAnc = nullptr;
  }
  if (endAnc) {
    if (endAnc->isBeforeInBlock(start))
      endAnc = nullptr;
  }

  if (checkAnc && endAnc) {
    if (checkAnc->isBeforeInBlock(endAnc))
      return true;
    else
      return false;
  }

  if (checkAnc)
    return true;
  if (endAnc)
    return false;

  auto reg = blk->getParent();
  if (reg->isAncestor(end->getParentRegion())) {
    return mayExecuteBefore(blk, check, end);
  }

  // If the check is in the parent op, but the end is not, assume
  // we may execute that parent op part before going to any later ops
  if (reg->isAncestor(check->getParentRegion())) {
    return true;
  }

  return mayExecuteBetween(start->getParentOp(), check, end);
}

// TODO this isn't necessarily correct. This is because there could be a
// non dominating use bewteen the dominating one and the op, causing
// correctness issues when not seen. In interim, be conservative and only
// succeed if these have the same parent block, and no other ops in path
template <class T, class T2 = T>
T findNearestDominatingOpByUse(Operation *op, Value v) {
  DominanceInfo dInfo;

  SmallVector<T, 1> options;
  SmallVector<Operation *, 1> conflicts;
  for (Operation *userSet : v.getUsers()) {
    if (auto setOp = dyn_cast<T>(userSet)) {
      options.push_back(setOp);
      conflicts.push_back(setOp);
      continue;
    }
    if (auto setOp = dyn_cast<T2>(userSet)) {
      conflicts.push_back(setOp);
      continue;
    }
  }

  // Among dominating options, only the nearest one (dominated by every other
  // dominating option) can be free of conflicts from other dominating options.
  T nearest = nullptr;
  for (auto opt : options) {
    if (!dInfo.dominates(opt, op))
      continue;
    if (!nearest || dInfo.dominates(nearest, opt))
      nearest = opt;
  }
  if (!nearest)
    return nullptr;

  for (auto opt2 : conflicts) {
    if (nearest == opt2 || opt2 == op)
      continue;
    if (mayExecuteBetween(nearest, opt2, op))
      return nullptr;
  }

  return nearest;
}

// Per-applyPatterns cache accelerating same-block set->get forwarding in O(N)
// time instead of scanning all users of an enzyme.init for every enzyme.get.
struct SameBlockGradCache {
  DenseSet<Operation *> knownPureGradInits;
  DenseSet<Block *> scannedBlocks;
  DenseMap<Operation *, enzyme::SetOp> sameBlockMatch;
  DenseSet<Operation *> blockedInSameBlock;

  bool isPureGradInit(enzyme::InitOp init) {
    if (knownPureGradInits.contains(init))
      return true;
    for (Operation *user : init.getResult().getUsers()) {
      if (!isa<enzyme::GetOp, enzyme::SetOp>(user))
        return false;
    }
    knownPureGradInits.insert(init);
    return true;
  }

  void ensureBlockScanned(Block *block) {
    if (!scannedBlocks.insert(block).second)
      return;

    DenseSet<Value> targetInits;
    SmallVector<enzyme::InitOp> initOps;
    for (Operation &op : *block) {
      auto get = dyn_cast<enzyme::GetOp>(&op);
      if (!get)
        continue;
      if (auto init = get.getGradient().getDefiningOp<enzyme::InitOp>()) {
        if (targetInits.insert(init.getResult()).second)
          initOps.push_back(init);
      }
    }
    if (initOps.empty())
      return;

    DenseMap<Operation *, SmallVector<Value, 2>> nestedSetsByRegionOp;
    for (enzyme::InitOp init : initOps) {
      Value val = init.getResult();
      for (Operation *user : val.getUsers()) {
        if (!isa<enzyme::SetOp>(user))
          continue;
        Operation *anc = block->findAncestorOpInBlock(*user);
        if (anc && anc != user) {
          auto &vec = nestedSetsByRegionOp[anc];
          if (vec.empty() || vec.back() != val)
            vec.push_back(val);
        }
      }
    }

    // Absent entry means no same-block set or nested-set region op has been
    // seen yet; a null SetOp means a nested region op containing a set blocked
    // forwarding from any earlier set.
    DenseMap<Value, enzyme::SetOp> latestSet;
    for (Operation &op : *block) {
      if (auto set = dyn_cast<enzyme::SetOp>(&op)) {
        Value grad = set.getGradient();
        if (targetInits.contains(grad))
          latestSet[grad] = set;
      } else if (auto get = dyn_cast<enzyme::GetOp>(&op)) {
        auto it = latestSet.find(get.getGradient());
        if (it != latestSet.end()) {
          if (it->second)
            sameBlockMatch[get] = it->second;
          else
            blockedInSameBlock.insert(get);
        }
      } else if (op.getNumRegions() > 0) {
        auto it = nestedSetsByRegionOp.find(&op);
        if (it != nestedSetsByRegionOp.end()) {
          for (Value val : it->second)
            latestSet[val] = nullptr;
        }
      }
    }
  }
};

struct PopSimplify : public OpRewritePattern<enzyme::PopOp> {
  using OpRewritePattern<enzyme::PopOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(enzyme::PopOp pop,
                                PatternRewriter &rewriter) const final {

    auto init = pop.getCache().getDefiningOp<enzyme::InitOp>();
    if (!init)
      return failure();

    for (Operation *userSet : init.getResult().getUsers()) {
      if (isa<enzyme::PushOp, enzyme::PopOp>(userSet))
        continue;
      return failure();
    }

    if (auto push = findNearestDominatingOpByUse<enzyme::PushOp, enzyme::PopOp>(
            pop, init)) {
      // Do the block check to conservatively avoid multi execute push/pop
      if (pop->getBlock() == push->getBlock()) {
        rewriter.replaceOp(pop, push.getValue());
        rewriter.eraseOp(push);
        return success();
      }
    }

    return failure();
  }
};

// A pop nobody reads is worth keeping only for what it does to the cache: it
// moves the stack on for whatever pops next. When it is the one pop its cache
// has, there is no next, and the whole cache is dead -- so the pushes go with
// it, in the one rewrite. Taking the pop alone would leave a cache pushed and
// never popped, which is worse than what was there before.
//
// PopSimplify cannot reach these: it pairs a pop with the push that dominates
// it and gives up when the two are in different blocks, which is exactly the
// shape reverse mode leaves behind for a branch whose adjoint turned out empty.
struct DeadPopSimplify : public OpRewritePattern<enzyme::PopOp> {
  using OpRewritePattern<enzyme::PopOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(enzyme::PopOp pop,
                                PatternRewriter &rewriter) const final {
    if (!pop.getResult().use_empty())
      return failure();

    auto init = pop.getCache().getDefiningOp<enzyme::InitOp>();
    if (!init)
      return failure();

    // Anything else holding the cache could be reading the stack in a way this
    // cannot see; only a cache that is nothing but pushed and popped is known.
    SmallVector<enzyme::PushOp> pushes;
    for (Operation *user : init.getResult().getUsers()) {
      if (user == pop)
        continue;
      if (auto push = dyn_cast<enzyme::PushOp>(user)) {
        pushes.push_back(push);
        continue;
      }
      return failure();
    }

    rewriter.eraseOp(pop);
    for (enzyme::PushOp push : pushes)
      rewriter.eraseOp(push);
    rewriter.eraseOp(init);
    return success();
  }
};

struct GetSimplify : public OpRewritePattern<enzyme::GetOp> {
  SameBlockGradCache &cache;

  GetSimplify(MLIRContext *ctx, SameBlockGradCache &cache)
      : OpRewritePattern<enzyme::GetOp>(ctx), cache(cache) {}

  LogicalResult matchAndRewrite(enzyme::GetOp get,
                                PatternRewriter &rewriter) const final {

    auto init = get.getGradient().getDefiningOp<enzyme::InitOp>();
    if (!init)
      return failure();

    if (!cache.isPureGradInit(init))
      return failure();

    cache.ensureBlockScanned(get->getBlock());
    if (auto it = cache.sameBlockMatch.find(get);
        it != cache.sameBlockMatch.end()) {
      rewriter.replaceOp(get, it->second.getValue());
      return success();
    }
    if (cache.blockedInSameBlock.contains(get))
      return failure();

    if (auto set = findNearestDominatingOpByUse<enzyme::SetOp>(get, init)) {
      rewriter.replaceOp(get, set.getValue());
      return success();
    }
    return failure();
  }
};

struct SetSimplify : public OpRewritePattern<enzyme::SetOp> {
  using OpRewritePattern<enzyme::SetOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(enzyme::SetOp get,
                                PatternRewriter &rewriter) const final {

    auto init = get.getGradient().getDefiningOp<enzyme::InitOp>();
    if (!init)
      return failure();

    llvm::SmallSetVector<enzyme::SetOp, 4> sets;
    for (Operation *userSet : init.getResult().getUsers()) {
      if (auto setOp = dyn_cast<enzyme::SetOp>(userSet);
          setOp && setOp.getGradient() == init) {
        sets.insert(setOp);
        continue;
      }
      return failure();
    }

    for (enzyme::SetOp setOp : sets)
      rewriter.eraseOp(setOp);
    return success();
  }
};

struct PushSimplify : public OpRewritePattern<enzyme::PushOp> {
  using OpRewritePattern<enzyme::PushOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(enzyme::PushOp get,
                                PatternRewriter &rewriter) const final {

    auto init = get.getCache().getDefiningOp<enzyme::InitOp>();
    if (!init)
      return failure();

    llvm::SmallSetVector<enzyme::PushOp, 4> pushes;
    for (Operation *userSet : init.getResult().getUsers()) {
      if (auto pushOp = dyn_cast<enzyme::PushOp>(userSet);
          pushOp && pushOp.getCache() == init) {
        pushes.insert(pushOp);
        continue;
      }
      return failure();
    }

    for (enzyme::PushOp pushOp : pushes)
      rewriter.eraseOp(pushOp);
    return success();
  }
};

struct InitSimplify : public OpRewritePattern<enzyme::InitOp> {
  using OpRewritePattern<enzyme::InitOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(enzyme::InitOp init,
                                PatternRewriter &rewriter) const final {
    if (init.use_empty()) {
      rewriter.eraseOp(init);
      return success();
    }
    return failure();
  }
};

struct IgnoreDerivativesSimplifyPattern
    : public OpRewritePattern<enzyme::IgnoreDerivativesOp> {
  using OpRewritePattern<enzyme::IgnoreDerivativesOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(enzyme::IgnoreDerivativesOp op,
                                PatternRewriter &rewriter) const override {
    rewriter.replaceOp(op, op.getOperand());
    return success();
  }
};

static void applyPatterns(Operation *op) {
  SameBlockGradCache gradCache;
  RewritePatternSet patterns(op->getContext());
  patterns.insert<GetSimplify>(op->getContext(), gradCache);
  patterns.insert<PopSimplify, DeadPopSimplify, PushSimplify, SetSimplify,
                  InitSimplify, IgnoreDerivativesSimplifyPattern>(
      op->getContext());

  GreedyRewriteConfig config;
  config.setRegionSimplificationLevel(GreedySimplifyRegionLevel::Normal);
  config.enableFolding();
  (void)applyPatternsGreedily(op, std::move(patterns), config);
}

// Same patterns, for an op that is not IsolatedFromAbove: the greedy driver
// only takes those, so the enzyme ops inside are handed to it individually.
static void applyPatternsToEnzymeOps(Operation *op,
                                     RewriterBase::Listener *listener) {
  SmallVector<Operation *> ops;
  op->walk([&](Operation *nested) {
    if (isa<enzyme::InitOp, enzyme::PushOp, enzyme::PopOp, enzyme::GetOp,
            enzyme::SetOp>(nested))
      ops.push_back(nested);
  });
  if (ops.empty())
    return;

  SameBlockGradCache gradCache;
  RewritePatternSet patterns(op->getContext());
  patterns.insert<GetSimplify>(op->getContext(), gradCache);
  patterns.insert<PopSimplify, DeadPopSimplify, PushSimplify, SetSimplify,
                  InitSimplify>(op->getContext());

  GreedyRewriteConfig config;
  config.setRegionSimplificationLevel(GreedySimplifyRegionLevel::Normal);
  config.enableFolding();
  if (listener)
    config.setListener(listener);
  (void)applyOpPatternsGreedily(ops, std::move(patterns), config);
}

static bool hasInitInRegions(Operation *op) {
  return op->walk([](enzyme::InitOp) { return WalkResult::interrupt(); })
      .wasInterrupted();
}

static void annotateRegionOpsInLoops(Operation *op) {
  // When we have non-looping region branch ops (e.g. scf.if) inside of a loop,
  // we want the pushes/pops to be removed by the outer loop remover, not the
  // inner op remover. This helps mincut reduce the overall caching overhead.
  //
  // Only for caches the loop remover can take. One it can is initialized
  // outside the loop, so that it outlives an iteration and its pushes can be
  // paired with pops in the reverse loop. An init inside the loop belongs to
  // that iteration alone; removal stops at the init's parent and never reaches
  // the loop, so standing the region op down for it leaves nothing to remove it
  // at all. Inlining a differentiated function into a loop body brings in
  // exactly those, along with the ifs it cached across.
  op->walk([](LoopLikeOpInterface loop) {
    loop->walk([&](RegionBranchOpInterface regionBranch) {
      if (regionBranch.hasLoop())
        return;

      // The attribute covers the whole region op, so one loop-local cache in it
      // is enough to have to keep removing them here. Both ends count: the
      // push and the pop of such a cache sit in different region ops, and
      // standing either of them down strands it.
      bool anyLoopLocal = false;
      auto checkCache = [&](Value cache) {
        Operation *init = cache.getDefiningOp();
        if (!init || loop->isProperAncestor(init))
          anyLoopLocal = true;
      };
      regionBranch->walk([&](Operation *nested) {
        // A cache under a nested loop is that loop's to pair, and its own
        // region ops are annotated when the walk above reaches it.
        if (nested != regionBranch.getOperation() &&
            isa<LoopLikeOpInterface>(nested))
          return WalkResult::skip();

        if (auto push = dyn_cast<enzyme::PushOp>(nested))
          checkCache(push.getCache());
        else if (auto pop = dyn_cast<enzyme::PopOp>(nested))
          checkCache(pop.getCache());
        return WalkResult::advance();
      });
      if (anyLoopLocal)
        return;

      regionBranch->setAttr(kPreserveCacheAttrName,
                            UnitAttr::get(regionBranch.getContext()));
    });
  });
}

// A worklist that supports removing operations
// original implementation is from
// https://github.com/llvm/llvm-project/blob/9d8d538e40ef040cb53e8db7a32f3024865187f3/mlir/lib/Transforms/Utils/GreedyPatternRewriteDriver.cpp#L198
class Worklist {
public:
  Worklist() { list.reserve(8); }

  bool empty();
  void push(Operation *op);
  void remove(Operation *op);
  Operation *pop();
  void reverse();

private:
  std::vector<Operation *> list;
  llvm::DenseMap<Operation *, unsigned> map;
};

bool Worklist::empty() {
  // Skip all nullptr.
  return !llvm::any_of(list,
                       [](Operation *op) { return static_cast<bool>(op); });
}

void Worklist::push(Operation *op) {
  assert(op && "cannot push nullptr to worklist");
  // Check to see if the worklist already contains this op.
  if (!map.insert({op, list.size()}).second)
    return;
  list.push_back(op);
}

void Worklist::reverse() {
  std::reverse(list.begin(), list.end());
  for (size_t i = 0, e = list.size(); i < e; ++i)
    map[list[i]] = i;
}

Operation *Worklist::pop() {
  // Skip and remove all trailing nullptr.
  while (!list.back())
    list.pop_back();
  Operation *op = list.back();
  list.pop_back();
  map.erase(op);
  // Cleanup: Remove all trailing nullptr.
  while (!list.empty() && !list.back())
    list.pop_back();
  return op;
}

void Worklist::remove(Operation *op) {
  assert(op && "cannot remove nullptr from worklist");
  auto it = map.find(op);
  if (it != map.end()) {
    assert(list[it->second] == op && "malformed worklist data structure");
    list[it->second] = nullptr;
    map.erase(it);
  }
}

// Drives Enzyme ops removal with the following goals:
//  * Each EnzymeOpsRemoverOpInterface should be processed once.
//  * Inserted ops next in the post order should still be run.
class PostOrderWalkDriver : public RewriterBase::Listener {
public:
  PostOrderWalkDriver(Operation *root_) : root(root_) {}

  void initializeWorklist();
  LogicalResult processWorklist();

protected:
  void notifyOperationInserted(Operation *op,
                               OpBuilder::InsertPoint previous) override;
  void notifyOperationErased(Operation *op) override;

  void
  notifyMatchFailure(Location loc,
                     function_ref<void(Diagnostic &)> reasonCallback) override;

private:
  void addToWorklist(Operation *op);

  Worklist worklist;

  Operation *current = nullptr;
  Operation *root;
};

void PostOrderWalkDriver::addToWorklist(Operation *op) {
  // This driver only processes EnzymeOpsRemoverOpInterface ops.
  if (!isa<EnzymeOpsRemoverOpInterface>(op))
    return;
  worklist.push(op);
}

void PostOrderWalkDriver::notifyOperationInserted(
    Operation *op, OpBuilder::InsertPoint previous) {
  if (!isa<EnzymeOpsRemoverOpInterface>(op))
    return;

  if (!current) {
    addToWorklist(op);
    return;
  }

  // Check if the inserted op would be next in the post order or not compared to
  // the current operation.
  bool shouldInsert = false;

  if (current == op) {
    shouldInsert = true;
  } else if (current->isAncestor(op)) {
    shouldInsert = false;
  } else if (op->isAncestor(current)) {
    shouldInsert = true;
  } else if (current->getBlock() == op->getBlock()) {
    if (current->getNextNode() == op)
      shouldInsert = true;
    else if (op->getNextNode() == current)
      shouldInsert = false;
    else
      shouldInsert = current->isBeforeInBlock(op);
  } else if (Operation *sib = current->getBlock()->findAncestorOpInBlock(*op)) {
    shouldInsert = current->isBeforeInBlock(sib);
  } else if (Operation *anc = op->getBlock()->findAncestorOpInBlock(*current)) {
    shouldInsert = anc->isBeforeInBlock(op);
  } else {
    Operation *common = current->getParentOp();
    while (common && !common->isAncestor(op))
      common = common->getParentOp();

    if (!common) {
      shouldInsert = true; // what the walk from root found first: current
    } else {
      // The branches of `common` that hold current and op.
      Region *rc = nullptr, *ro = nullptr;
      Operation *ac = nullptr, *ao = nullptr;
      for (Region &region : common->getRegions()) {
        if (!ac && (ac = region.findAncestorOpInRegion(*current)))
          rc = &region;
        if (!ao && (ao = region.findAncestorOpInRegion(*op)))
          ro = &region;
      }
      if (rc != ro) {
        // Regions are walked in order: is current's region first?
        shouldInsert = rc->getRegionNumber() < ro->getRegionNumber();
      } else {
        // Same region, different blocks: blocks are walked in list order.
        for (Block &block : *rc) {
          if (&block == ac->getBlock()) {
            shouldInsert = true;
            break;
          }
          if (&block == ao->getBlock()) {
            shouldInsert = false;
            break;
          }
        }
      }
    }
  }

  if (shouldInsert)
    addToWorklist(op);
}

void PostOrderWalkDriver::notifyOperationErased(Operation *op) {
  if (op == current) {
    current = nullptr;
  }
  if (!isa<EnzymeOpsRemoverOpInterface>(op))
    return;
  worklist.remove(op);
}

void PostOrderWalkDriver::notifyMatchFailure(
    Location loc, function_ref<void(Diagnostic &)> reasonCallback) {
  auto diag = mlir::emitError(loc);
  reasonCallback(*diag.getUnderlyingDiagnostic());
}

void PostOrderWalkDriver::initializeWorklist() {
  root->walk<WalkOrder::PreOrder>(
      [this](EnzymeOpsRemoverOpInterface iface) { addToWorklist(iface); });
}

LogicalResult PostOrderWalkDriver::processWorklist() {
  PatternRewriter rewriter(root->getContext());
  rewriter.setListener(this);

  bool result = true;
  while (!worklist.empty()) {
    auto op = worklist.pop();
    auto iface = cast<EnzymeOpsRemoverOpInterface>(op);
    current = op;

    if (hasInitInRegions(op))
      applyPatternsToEnzymeOps(op, this);

    rewriter.setInsertionPoint(current);
    result &= iface.removeEnzymeOps(rewriter).succeeded();
    current = nullptr;
  }

  return LogicalResult::success(result);
}

struct RemoveUnusedEnzymeOpsPass
    : public enzyme::impl::RemoveUnusedEnzymeOpsPassBase<
          RemoveUnusedEnzymeOpsPass> {
  void runOnOperation() override;
};

} // end anonymous namespace

/// Returns interrupt if `op` is an Enzyme op handled by
/// RemoveUnusedEnzymeOpsPass.
static WalkResult checkRemovableEnzymeOp(Operation *op) {
  if (isa<enzyme::InitOp, enzyme::PushOp, enzyme::PopOp, enzyme::GetOp,
          enzyme::SetOp, enzyme::IgnoreDerivativesOp>(op))
    return WalkResult::interrupt();
  return WalkResult::advance();
}

/// Returns true if `root` contains any Enzyme op handled by
/// RemoveUnusedEnzymeOpsPass.
static bool hasRemovableEnzymeOps(Operation *root) {
  return root->walk(checkRemovableEnzymeOp).wasInterrupted();
}

void RemoveUnusedEnzymeOpsPass::runOnOperation() {
  Operation *op = getOperation();
  if (!hasRemovableEnzymeOps(op)) {
    markAllAnalysesPreserved();
    return;
  }

  applyPatterns(op);

  annotateRegionOpsInLoops(op);
  bool failed = false;
  op->walk([&](FunctionOpInterface func) {
    PostOrderWalkDriver driver(func);
    driver.initializeWorklist();
    failed |= driver.processWorklist().failed();
  });

  if (failed) {
    signalPassFailure();
    return;
  }

  applyPatterns(op);
}
