//===- DifferentialUseAnalysis.h - Determine values needed in reverse pass-===//
//
//                             Enzyme Project
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// If using this code in an academic setting, please cite the following:
// @incollection{enzymeNeurips,
// title = {Instead of Rewriting Foreign Code for Machine Learning,
//          Automatically Synthesize Fast Gradients},
// author = {Moses, William S. and Churavy, Valentin},
// booktitle = {Advances in Neural Information Processing Systems 33},
// year = {2020},
// note = {To appear in},
// }
//
//===----------------------------------------------------------------------===//
//
// This file contains the declaration of Differential USe Analysis -- an
// AD-specific analysis that deduces if a given value is needed in the reverse
// pass.
//
//===----------------------------------------------------------------------===//

#ifndef ENZYME_DIFFERENTIALUSEANALYSIS_H_
#define ENZYME_DIFFERENTIALUSEANALYSIS_H_

#include <deque>
#include <map>
#include <set>

#include "llvm/IR/BasicBlock.h"
#include "llvm/IR/Instruction.h"
#include "llvm/Support/Compiler.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"

#include "llvm/Support/Casting.h"
#include "llvm/Support/ErrorHandling.h"

#include "DiffeGradientUtils.h"
#include "GradientUtils.h"
#include "LibraryFuncs.h"

extern "C" {
extern llvm::cl::opt<bool> EnzymePrintDiffUse;
}

extern llvm::StringMap<
    std::function<bool(const llvm::CallInst *, const GradientUtils *,
                       const llvm::Value *, bool, DerivativeMode, bool &)>>
    customDiffUseHandlers;

static inline std::string to_string(QueryType mode) {
  switch (mode) {
  case QueryType::Primal:
    return "Primal";
  case QueryType::Shadow:
    return "Shadow";
  case QueryType::ShadowByConstPrimal:
    return "ShadowByConstPrimal";
  }
  llvm_unreachable("illegal QueryType");
}

namespace DifferentialUseAnalysis {

/// Determine if a value is needed directly to compute the adjoint
/// of the given instruction user. `shadow` denotes whether we are considering
/// the shadow of the value (shadow=true) or the primal of the value
/// (shadow=false).
/// Recursive use is only usable in shadow mode.
bool is_use_directly_needed_in_reverse(
    const GradientUtils *gutils, const llvm::Value *val, DerivativeMode mode,
    const llvm::Instruction *user,
    const llvm::SmallPtrSetImpl<llvm::BasicBlock *> &oldUnreachable,
    QueryType shadow, bool *recursiveUse = nullptr);

/// Whether the derivative of the BLAS call `CI` reads the value `CI` itself
/// returned, rather than computing it again.
bool is_blas_return_needed_in_reverse(const GradientUtils *gutils,
                                      const llvm::CallInst *CI,
                                      DerivativeMode mode);

bool checkLoopyReductionPHI(const GradientUtils *gutils,
                            const llvm::PHINode *P0,
                            const llvm::Value *incomingVal);

void pushLoopyPHIPreheader(const GradientUtils *gutils, llvm::Value *V,
                           llvm::SetVector<llvm::Value *> &Intermediates,
                           std::deque<llvm::Value *> &todo);

/// Whether `user` is a phi of a loop header which cannot be recomputed in the
/// reverse pass, and `val` is the value an iteration of that loop computes for
/// the next one.
bool isBackedgeOfNonRecomputableLoopPHI(const GradientUtils *gutils,
                                        const llvm::Instruction *user,
                                        const llvm::Value *val);

/// `CachedPHIs` denotes that the caller itself asks about (or treats as
/// available, such as the canonical induction variable) each loop phi which
/// cannot be recomputed in the reverse pass, and caches it or what it is needed
/// for.
template <QueryType VT, bool OneLevel = false, bool CachedPHIs = false>
inline bool is_value_needed_in_reverse(
    const GradientUtils *gutils, const llvm::Value *inst, DerivativeMode mode,
    std::map<UsageKey, bool> &seen,
    const llvm::SmallPtrSetImpl<llvm::BasicBlock *> &oldUnreachable) {
  using namespace llvm;

  TypeResults const &TR = gutils->TR;
  static_assert(VT == QueryType::Primal || VT == QueryType::Shadow ||
                VT == QueryType::ShadowByConstPrimal);
  auto idx = UsageKey(inst, VT);
  if (seen.find(idx) != seen.end())
    return seen[idx];
  if (auto ainst = dyn_cast<Instruction>(inst)) {
    assert(ainst->getParent()->getParent() == gutils->oldFunc);
  }

  // Inductively claim we aren't needed (and try to find contradiction)
  seen[idx] = false;

  if (VT == QueryType::Primal) {
    if (auto op = dyn_cast<BinaryOperator>(inst)) {
      if (op->getOpcode() == Instruction::FDiv) {
        if (!gutils->isConstantValue(const_cast<Value *>(inst)) &&
            !gutils->isConstantValue(op->getOperand(1))) {
          if (EnzymePrintDiffUse)
            llvm::errs() << " Need: " << to_string(VT) << " of " << *inst
                         << " in reverse as is active div\n";
          return seen[idx] = true;
        }
      }
    }
    if (auto CI = dyn_cast<CallInst>(inst)) {
      if (is_blas_return_needed_in_reverse(gutils, CI, mode)) {
        if (EnzymePrintDiffUse)
          llvm::errs() << " Need: " << to_string(VT) << " of " << *inst
                       << " in reverse as its derivative reads it\n";
        return seen[idx] = true;
      }
    }
    if (gutils->mode == DerivativeMode::ForwardModeError &&
        !gutils->isConstantValue(const_cast<Value *>(inst))) {
      if (EnzymePrintDiffUse)
        llvm::errs()
            << " Need: " << to_string(VT) << " of " << *inst
            << " in reverse as forward mode error always needs result\n";
      return seen[idx] = true;
    }
  }

  if (auto CI = dyn_cast<CallInst>(inst)) {
    StringRef funcName = getFuncNameFromCall(const_cast<CallInst *>(CI));
    if (funcName == "julia.get_pgcstack" || funcName == "julia.ptls_states")
      return seen[idx] = true;
  }

  bool inst_cv = gutils->isConstantValue(const_cast<Value *>(inst));

  // Consider all users of this value, do any of them need this in the reverse?
  for (auto use : inst->users()) {
    if (use == inst)
      continue;

    const Instruction *user = dyn_cast<Instruction>(use);

    // A shadow value is only needed in reverse if it or one of its descendants
    // is used in an active instruction.
    // If inst is a constant value, the primal may be used in its place and
    // thus required.
    if (VT == QueryType::Shadow || VT == QueryType::ShadowByConstPrimal ||
        inst_cv) {
      bool recursiveUse = false;
      if (is_use_directly_needed_in_reverse(
              gutils, inst, mode, user, oldUnreachable,
              (VT == QueryType::Shadow) ? QueryType::Shadow
                                        : QueryType::ShadowByConstPrimal,
              &recursiveUse)) {
        return seen[idx] = true;
      }

      if (recursiveUse && !OneLevel) {
        bool val;
        if (VT == QueryType::Shadow)
          val = is_value_needed_in_reverse<QueryType::Shadow>(
              gutils, user, mode, seen, oldUnreachable);
        else
          val = is_value_needed_in_reverse<QueryType::ShadowByConstPrimal>(
              gutils, user, mode, seen, oldUnreachable);
        if (val) {
          if (EnzymePrintDiffUse)
            llvm::errs() << " Need: " << to_string(VT) << " of " << *inst
                         << " in reverse as shadow sub-need " << *user << "\n";
          return seen[idx] = true;
        }
      }

      if (!TR.allFloat(const_cast<Value *>(inst)))
        if (auto IVI = dyn_cast<Instruction>(user)) {
          bool inserted = false;
          if (auto II = dyn_cast<InsertValueInst>(IVI))
            inserted = II->getInsertedValueOperand() == inst ||
                       II->getAggregateOperand() == inst;
          if (auto II = dyn_cast<ExtractValueInst>(IVI))
            inserted = II->getAggregateOperand() == inst;
          if (auto II = dyn_cast<InsertElementInst>(IVI))
            inserted = II->getOperand(1) == inst || II->getOperand(0) == inst;
          if (auto II = dyn_cast<ExtractElementInst>(IVI))
            inserted = II->getOperand(0) == inst;
          if (inserted) {
            SmallVector<const Instruction *, 1> todo;
            todo.push_back(IVI);
            while (todo.size()) {
              auto cur = todo.pop_back_val();
              for (auto u : cur->users()) {
                if (auto IVI2 = dyn_cast<InsertValueInst>(u)) {
                  todo.push_back(IVI2);
                  continue;
                }
                if (auto IVI2 = dyn_cast<ExtractValueInst>(u)) {
                  todo.push_back(IVI2);
                  continue;
                }
                if (auto IVI2 = dyn_cast<InsertElementInst>(u)) {
                  todo.push_back(IVI2);
                  continue;
                }
                if (auto IVI2 = dyn_cast<ExtractElementInst>(u)) {
                  todo.push_back(IVI2);
                  continue;
                }

                bool partial = false;
                if (auto UI = dyn_cast<Instruction>(u)) {
                  if (!gutils->isConstantValue(
                          const_cast<Instruction *>(cur))) {
                    bool recursiveUse = false;
                    if (is_use_directly_needed_in_reverse(
                            gutils, cur, mode, UI, oldUnreachable,
                            QueryType::Shadow, &recursiveUse)) {
                      partial = true;
                    } else if (recursiveUse && !OneLevel) {
                      partial = is_value_needed_in_reverse<QueryType::Shadow>(
                          gutils, UI, mode, seen, oldUnreachable);
                    }
                  } else if (VT == QueryType::Shadow) {
                    bool recursiveUse = false;
                    if (is_use_directly_needed_in_reverse(
                            gutils, cur, mode, UI, oldUnreachable,
                            QueryType::ShadowByConstPrimal, &recursiveUse)) {
                      partial = true;
                    } else if (recursiveUse && !OneLevel) {
                      partial = is_value_needed_in_reverse<
                          QueryType::ShadowByConstPrimal>(gutils, UI, mode,
                                                          seen, oldUnreachable);
                    }
                  }
                }

                if (partial) {

                  if (EnzymePrintDiffUse)
                    llvm::errs()
                        << " Need (partial) direct " << to_string(VT) << " of "
                        << *inst << " in reverse from insertelem " << *user
                        << " via " << *cur << " in " << *u << "\n";
                  return seen[idx] = true;
                }
              }
            }
          }
        }

      if (VT != QueryType::Primal)
        continue;
    }

    assert(VT == QueryType::Primal);

    if (auto P0 = dyn_cast<PHINode>(user)) {
      if (checkLoopyReductionPHI(gutils, P0, inst)) {
        if (EnzymePrintDiffUse)
          llvm::errs() << " Need: " << to_string(VT) << "(" << mode << ") of "
                       << *inst
                       << " in reverse as loopy reduction preheader of "
                       << *user << "\n";
        return seen[idx] = true;
      }
      if (P0->getNumIncomingValues() == 1) {
        for (auto u2 : P0->users()) {
          if (auto P1 = dyn_cast<PHINode>(u2)) {
            if (checkLoopyReductionPHI(gutils, P1, inst) ||
                checkLoopyReductionPHI(gutils, P1, P0)) {
              if (EnzymePrintDiffUse)
                llvm::errs()
                    << " Need: " << to_string(VT) << "(" << mode << ") of "
                    << *inst
                    << " in reverse via LCSSA loopy reduction preheader of "
                    << *P1 << "\n";
              return seen[idx] = true;
            }
          }
        }
      }
    }

    // With `CachedPHIs`, a loop phi which cannot be recomputed is never
    // recomputed from `inst`, the value of its previous iteration. Do not
    // start the query of such a phi from here: it may reach back to a query
    // still in progress, whose inductive `false` would then be recorded for
    // the phi.
    bool startsLoopPHIQuery =
        CachedPHIs && isa<PHINode>(user) && !seen.count(UsageKey(user, VT)) &&
        isBackedgeOfNonRecomputableLoopPHI(gutils, user, inst);

    // If a sub user needs, we need
    if (!OneLevel && !startsLoopPHIQuery &&
        is_value_needed_in_reverse<VT, OneLevel, CachedPHIs>(
            gutils, user, mode, seen, oldUnreachable)) {
      if (EnzymePrintDiffUse)
        llvm::errs() << " Need: " << to_string(VT) << "(" << mode << ") of "
                     << *inst << " in reverse as sub-need " << *user << "\n";
      return seen[idx] = true;
    }

    // One may need to this value in the computation of loop
    // bounds/comparisons/etc (which even though not active -- will be used for
    // the reverse pass)
    //   We could potentially optimize this to avoid caching if in combined mode
    //   and the instruction dominates all returns
    //   otherwise it will use the local cache (rather than save for a separate
    //   backwards cache)
    //   We also don't need this if looking at the shadow rather than primal
    {
      // Proving that none of the uses (or uses' uses) are used in control flow
      // allows us to safely not do this load

      // TODO save loop bounds for dynamic loop

      // TODO make this more aggressive and dont need to save loop latch
      if (isAnyBranch(use) || isa<SwitchInst>(use)) {
        size_t num = 0;
        for (auto suc : successors(cast<Instruction>(use)->getParent())) {
          if (!oldUnreachable.count(suc)) {
            num++;
          }
        }
        if (num <= 1)
          continue;
        if (EnzymePrintDiffUse)
          llvm::errs() << " Need: " << to_string(VT) << " of " << *inst
                       << " in reverse as control-flow " << *user << "\n";
        return seen[idx] = true;
      }

      if (auto CI = dyn_cast<CallInst>(use)) {
        if (auto F = CI->getCalledFunction()) {
          if (F->getName() == "__kmpc_for_static_init_4" ||
              F->getName() == "__kmpc_for_static_init_4u" ||
              F->getName() == "__kmpc_for_static_init_8" ||
              F->getName() == "__kmpc_for_static_init_8u") {
            if (EnzymePrintDiffUse)
              llvm::errs() << " Need: " << to_string(VT) << " of " << *inst
                           << " in reverse as omp init " << *user << "\n";
            return seen[idx] = true;
          }
        }
      }
    }

    // The following are types we know we don't need to compute adjoints

    // If a primal value is needed to compute a shadow pointer (e.g. int offset
    // in gep), it needs preserving.
    bool primalUsedInShadowPointer = true;
    if (isa<CastInst>(user) || isa<LoadInst>(user))
      primalUsedInShadowPointer = false;
    if (auto CI = dyn_cast<CallInst>(user)) {
      auto funcName = getFuncNameFromCall(CI);
      if (funcName == "julia.pointer_from_objref") {
        primalUsedInShadowPointer = false;
      }
      if (funcName == "julia.gc_loaded") {
        primalUsedInShadowPointer = false;
      }
      if (funcName.contains("__enzyme_todense")) {
        primalUsedInShadowPointer = false;
      }
      if (funcName.contains("__enzyme_ignore_derivatives")) {
        primalUsedInShadowPointer = false;
      }
    }
    if (auto GEP = dyn_cast<GetElementPtrInst>(user)) {
      bool idxUsed = false;
      for (auto &idx : GEP->indices()) {
        if (idx.get() == inst)
          idxUsed = true;
      }
      if (!idxUsed)
        primalUsedInShadowPointer = false;
    }
    if (auto II = dyn_cast<IntrinsicInst>(user)) {
      if (isIntelSubscriptIntrinsic(*II)) {
        const std::array<size_t, 4> idxArgsIndices{{0, 1, 2, 4}};
        bool idxUsed = false;
        for (auto i : idxArgsIndices) {
          if (II->getOperand(i) == inst)
            idxUsed = true;
        }
        if (!idxUsed)
          primalUsedInShadowPointer = false;
      }
    }
    // No need for insert/extractvalue since indices are unsigned
    //  not llvm runtime values
    if (isa<InsertValueInst>(user) || isa<ExtractValueInst>(user))
      primalUsedInShadowPointer = false;
    // The shadow of a phi or select is made of the shadows of the values it
    // chooses between, which for an active value does not involve its primal.
    if (isa<PHINode>(user) || (isa<SelectInst>(user) &&
                               cast<SelectInst>(user)->getCondition() != inst))
      if (!gutils->isConstantValue(const_cast<Value *>(inst)))
        primalUsedInShadowPointer = false;

    if (primalUsedInShadowPointer)
      if (!user->getType()->isVoidTy() &&
          TR.anyPointer(const_cast<Instruction *>(user))) {
        if (is_value_needed_in_reverse<QueryType::Shadow>(
                gutils, user, mode, seen, oldUnreachable)) {
          if (EnzymePrintDiffUse)
            llvm::errs() << " Need: " << to_string(VT) << " of " << *inst
                         << " in reverse as used to compute shadow ptr "
                         << *user << "\n";
          return seen[idx] = true;
        }
      }

    bool direct = is_use_directly_needed_in_reverse(
        gutils, inst, mode, user, oldUnreachable, QueryType::Primal);
    if (!direct)
      continue;

    if (inst->getType()->isTokenTy()) {
      llvm::errs() << " need " << *inst << " via " << *user << "\n";
    }
    assert(!inst->getType()->isTokenTy());

    return seen[idx] = true;
  }

  // Anything we may try to rematerialize requires its store operands for
  // the reverse pass, including the address a store writes to. Check this
  // after direct and regular user uses above: a store's address is derived
  // from its allocation, so recursing to the allocation first can cycle back
  // to `inst` while `seen[idx]` is still false and record the allocation as
  // unneeded before a direct or regular user (such as a runtime activity check
  // on the store) marks `inst` needed.
  if (VT == QueryType::Primal && !OneLevel &&
      !gutils->rematerializableAllocations.empty()) {
    for (auto use : inst->users()) {
      if (use == inst)
        continue;
      const Instruction *user = dyn_cast<Instruction>(use);
      if (!user)
        continue;

      bool isStored = false;
      if (auto SI = dyn_cast<StoreInst>(user)) {
        isStored =
            inst == SI->getValueOperand() || inst == SI->getPointerOperand();
      } else if (auto MTI = dyn_cast<MemTransferInst>(user)) {
        isStored = inst == MTI->getSource() || inst == MTI->getLength() ||
                   inst == MTI->getDest();
      } else if (auto MS = dyn_cast<MemSetInst>(user)) {
        isStored = inst == MS->getLength() || inst == MS->getValue() ||
                   inst == MS->getDest();
      } else if (auto CB = dyn_cast<CallBase>(user)) {
        auto name = getFuncNameFromCall(CB);
        if (isJuliaWriteBarrier(name)) {
          auto sz = CB->arg_size();
          // First pointer is the destination
          for (size_t i = 1; i < sz; i++)
            isStored |= inst == CB->getArgOperand(i);
        }
      }
      if (!isStored)
        continue;

      for (const auto &pair : gutils->rematerializableAllocations) {
        if (!pair.second.stores.count(user))
          continue;

        // If already decided to cache the whole allocation, ignore
        if (gutils->needsCacheWholeAllocation(pair.first)) {
          continue;
        }

        // If the min cut already decided that this allocation is not needed
        // in the reverse pass, its stores are not replayed. This must be
        // read from the decision itself and not from `seen`: an allocation
        // whose query is still in progress is also unneeded in `seen`, but
        // only as the inductive assumption. Skipping the allocation then
        // would record the address of a store into it (which is derived
        // from the allocation, so reached from its users) as unneeded, and
        // that answer would outlive the assumption once a load is found to
        // need the allocation.
        if (auto AI = dyn_cast<Instruction>(pair.first))
          if (gutils->unnecessaryIntermediates.count(AI)) {
            continue;
          }

        // Directly consider all the load uses to avoid an illegal inductive
        // recurrence. Specifically if we're asking if the alloca is used,
        // we'll set it to unused, then check the gep, then here we'll
        // directly say unused by induction instead of checking the final
        // loads.
        for (LoadInst *L : pair.second.loads)
          if (is_value_needed_in_reverse<VT, OneLevel, CachedPHIs>(
                  gutils, L, mode, seen, oldUnreachable)) {
            if (EnzymePrintDiffUse)
              llvm::errs() << " Need: " << to_string(VT) << " of " << *inst
                           << " in reverse as rematload " << *L << '\n';
            return seen[idx] = true;
          }
        for (const auto &lpair : pair.second.loadLikeCalls)
          if (is_use_directly_needed_in_reverse(gutils, lpair.operand, mode,
                                                lpair.loadCall, oldUnreachable,
                                                QueryType::Primal) ||
              is_value_needed_in_reverse<VT, OneLevel, CachedPHIs>(
                  gutils, lpair.loadCall, mode, seen, oldUnreachable)) {
            if (EnzymePrintDiffUse)
              llvm::errs() << " Need: " << to_string(VT) << " of " << *inst
                           << " in reverse as rematloadcall " << *lpair.loadCall
                           << '\n';
            return seen[idx] = true;
          }

        if (is_value_needed_in_reverse<VT, OneLevel, CachedPHIs>(
                gutils, pair.first, mode, seen, oldUnreachable)) {
          if (EnzymePrintDiffUse)
            llvm::errs() << " Need: " << to_string(VT) << " of " << *inst
                         << " in reverse as rematalloc " << *pair.first << '\n';
          return seen[idx] = true;
        }
      }
    }
  }
  return false;
}

template <QueryType VT>
static inline bool is_value_needed_in_reverse(
    const GradientUtils *gutils, const llvm::Value *inst, DerivativeMode mode,
    const llvm::SmallPtrSetImpl<llvm::BasicBlock *> &oldUnreachable) {
  static_assert(VT == QueryType::Primal || VT == QueryType::Shadow);
  std::map<UsageKey, bool> seen;
  return is_value_needed_in_reverse<VT>(gutils, inst, mode, seen,
                                        oldUnreachable);
}

struct Node {
  llvm::Value *V;
  bool outgoing;
  Node() : V(nullptr), outgoing(false) {}
  Node(llvm::Value *V, bool outgoing) : V(V), outgoing(outgoing) {}
  bool operator==(const Node N) const {
    return V == N.V && outgoing == N.outgoing;
  }
  bool operator!=(const Node N) const { return !(*this == N); }
  void dump() {
    if (V)
      llvm::errs() << "[" << *V << ", " << (int)outgoing << "]\n";
    else
      llvm::errs() << "[" << V << ", " << (int)outgoing << "]\n";
  }
};

}; // namespace DifferentialUseAnalysis

namespace llvm {
template <> struct DenseMapInfo<DifferentialUseAnalysis::Node> {
  using Node = DifferentialUseAnalysis::Node;
  static llvm::Value *getSentinel(uintptr_t Val) {
    Val <<= PointerLikeTypeTraits<llvm::Value *>::NumLowBitsAvailable;
    return reinterpret_cast<llvm::Value *>(Val);
  }
  static Node getEmptyKey() { return Node(getSentinel(~uintptr_t(0)), false); }
  static Node getTombstoneKey() {
    return Node(getSentinel(~uintptr_t(1)), false);
  }
  static unsigned getHashValue(const Node &N) {
    return DenseMapInfo<std::pair<llvm::Value *, char>>::getHashValue(
        {N.V, static_cast<char>(N.outgoing)});
  }
  static bool isEqual(const Node &LHS, const Node &RHS) { return LHS == RHS; }
};
} // namespace llvm

namespace DifferentialUseAnalysis {

using NodeSet = llvm::SmallSetVector<Node, 2>;
using Graph = llvm::MapVector<Node, NodeSet>;

void dump(Graph &G);

/* Returns true if there is a path from source 's' to sink 't' in
 residual graph. Also fills parent[] to store the path */
void bfs(const Graph &G, const llvm::SetVector<llvm::Value *> &Recompute,
         llvm::DenseMap<Node, Node> &parent);

// Return 1 if next is better
// 0 if equal
// -1 if prev is better, or unknown
int cmpLoopNest(llvm::Loop *prev, llvm::Loop *next);

void minCut(const llvm::DataLayout &DL, llvm::LoopInfo &OrigLI,
            const llvm::SetVector<llvm::Value *> &Recomputes,
            const llvm::SetVector<llvm::Value *> &Intermediates,
            llvm::SetVector<llvm::Value *> &Required,
            llvm::SetVector<llvm::Value *> &MinReq, const GradientUtils *gutils,
            llvm::TargetLibraryInfo &TLI);

LLVM_ATTRIBUTE_ALWAYS_INLINE static void
forEachDirectInsertUser(llvm::function_ref<void(llvm::Instruction *)> f,
                        const GradientUtils *gutils, llvm::Instruction *IVI,
                        llvm::Value *val, bool useCheck) {
  using namespace llvm;
  if (!gutils->isConstantValue(IVI))
    return;
  bool inserted = false;
  if (auto II = dyn_cast<InsertValueInst>(IVI))
    inserted = II->getInsertedValueOperand() == val ||
               II->getAggregateOperand() == val;
  if (auto II = dyn_cast<ExtractValueInst>(IVI))
    inserted = II->getAggregateOperand() == val;
  if (auto II = dyn_cast<InsertElementInst>(IVI))
    inserted = II->getOperand(1) == val || II->getOperand(0) == val;
  if (auto II = dyn_cast<ExtractElementInst>(IVI))
    inserted = II->getOperand(0) == val;
  if (inserted) {
    SmallVector<Instruction *, 1> todo;
    todo.push_back(IVI);
    while (todo.size()) {
      auto cur = todo.pop_back_val();
      for (auto u : cur->users()) {
        if (isa<InsertValueInst>(u) || isa<InsertElementInst>(u) ||
            isa<ExtractValueInst>(u) || isa<ExtractElementInst>(u)) {
          auto I2 = cast<Instruction>(u);
          bool subCheck = useCheck;
          if (!subCheck) {
            subCheck = is_value_needed_in_reverse<QueryType::Shadow>(
                gutils, I2, gutils->mode, gutils->notForAnalysis);
          }
          if (subCheck)
            f(I2);
          todo.push_back(I2);
          continue;
        }
      }
    }
  }
}

LLVM_ATTRIBUTE_ALWAYS_INLINE static void
forEachDifferentialUser(llvm::function_ref<void(llvm::Value *)> f,
                        const GradientUtils *gutils, llvm::Value *V,
                        bool useCheck = false) {
  for (auto V2 : V->users()) {
    if (auto Inst = llvm::dyn_cast<llvm::Instruction>(V2)) {
      for (const auto &pair : gutils->rematerializableAllocations) {
        if (pair.second.stores.count(Inst)) {
          f(llvm::cast<llvm::Instruction>(pair.first));
        }
      }
      f(Inst);
      forEachDirectInsertUser(f, gutils, Inst, V, useCheck);
    }
  }
}

//! Return whether or not this is a constant and should use reverse pass
bool callShouldNotUseDerivative(const GradientUtils *gutils,
                                llvm::CallBase &orig, QueryType qtype,
                                const llvm::Value *val);

}; // namespace DifferentialUseAnalysis

#endif
