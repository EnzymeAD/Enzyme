//===- DifferentialUseAnalysis.cpp - Determine values needed in reverse
// pass-===//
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

#include <deque>
#include <map>
#include <set>

#include "DifferentialUseAnalysis.h"
#include "Utils.h"

#include "llvm/IR/BasicBlock.h"
#include "llvm/IR/Instruction.h"
#include "llvm/IR/IntrinsicsX86.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"

#include "llvm/Support/Casting.h"
#include "llvm/Support/ErrorHandling.h"

#include "DiffeGradientUtils.h"
#include "GradientUtils.h"
#include "LibraryFuncs.h"

using namespace llvm;

StringMap<std::function<bool(const CallInst *, const GradientUtils *,
                             const Value *, bool, DerivativeMode, bool &)>>
    customDiffUseHandlers;

/// With runtime activity, the reverse pass compares the pointer of a floating
/// point store or load with its shadow, unless the pointer is into an
/// allocation of this function, which always differs from its shadow (see
/// visitCommonStore and addToInvertedPtrDiffe).
static bool differsFromShadowInReverse(const GradientUtils *gutils,
                                       const Value *ptr, DerivativeMode mode) {
  if (mode != DerivativeMode::ReverseModePrimal &&
      mode != DerivativeMode::ReverseModeGradient &&
      mode != DerivativeMode::ReverseModeCombined)
    return false;
  auto base = getBaseObject(ptr);
  return isa<AllocaInst>(base) || isAllocationCall(base, gutils->TLI);
}

static bool mayCarryPointer(const GradientUtils *gutils, const Value *V) {
  Type *Ty = V->getType();
  if (Ty->isVoidTy() || Ty->isFPOrFPVectorTy())
    return false;
  if (Ty->isIntOrIntVectorTy() &&
      gutils->TR.query(const_cast<Value *>(V))[{-1}] == BaseType::Integer)
    return false;
  return true;
}

/// Whether a fresh allocation \p Alloc can reach \p Target (when non-null),
/// \p AtInst (when \p Target is null), or escape. When \p FollowMemory is
/// true, also follow pointers loaded from or stored into \p Alloc (transitive
/// GC ownership).
static bool allocationMayReachOrEscape(const GradientUtils *gutils,
                                       const Value *Alloc, const Value *Target,
                                       const Instruction *AtInst,
                                       bool FollowMemory) {
  SmallPtrSet<const Value *, 8> seen;
  SmallPtrSet<const Instruction *, 4> internalStores;
  SmallVector<const Value *, 8> todo = {Alloc};
  while (!todo.empty()) {
    const Value *V = todo.pop_back_val();
    if (!seen.insert(V).second)
      continue;
    for (const User *U : V->users()) {
      if (Target ? U == Target : U == AtInst)
        return true;
      auto *UI = dyn_cast<Instruction>(U);
      if (!UI || isa<PtrToIntInst>(UI))
        return true;
      if (isPointerArithmeticInst(UI, /*includephi*/ true,
                                  /*includebin*/ false) ||
          isa<SelectInst, InsertValueInst, ExtractValueInst>(UI)) {
        todo.push_back(UI);
        continue;
      }
      if (isa<CmpInst, MemSetInst, ReturnInst>(UI))
        continue;
      if (auto *SI = dyn_cast<StoreInst>(UI)) {
        if (SI->getValueOperand() == V) {
          if (internalStores.count(SI))
            continue;
          return true;
        }
        if (FollowMemory) {
          const Value *SV = SI->getValueOperand();
          if (mayCarryPointer(gutils, SV)) {
            if (Target && SV == Target)
              return true;
            auto svObjs =
                getBaseObjects(const_cast<Value *>(SV), /*offsetAllowed=*/true);
            for (Value *svObj : svObjs) {
              if (isa<ConstantPointerNull, UndefValue, PoisonValue, AllocaInst,
                      GlobalValue>(svObj))
                continue;
              if (Target && svObj == Target)
                return true;
              if (!isAllocationCall(svObj, gutils->TLI))
                return true;
              internalStores.insert(SI);
              todo.push_back(svObj);
            }
          }
        }
        continue;
      }
      if (auto *MTI = dyn_cast<MemTransferInst>(UI)) {
        if (MTI->getSource() == V)
          return true;
        continue;
      }
      if (auto *LI = dyn_cast<LoadInst>(UI)) {
        if (FollowMemory && mayCarryPointer(gutils, LI))
          todo.push_back(LI);
        continue;
      }
      if (auto *CB = dyn_cast<CallBase>(UI)) {
        StringRef name = getFuncNameFromCall(CB);
        if (name == "llvm.julia.gc_preserve_begin" ||
            isDeallocationCall(CB, gutils->TLI) || isJuliaWriteBarrier(name))
          continue;
        bool safeCall = !mayCarryPointer(gutils, CB);
        bool onlyReads = CB->onlyReadsMemory();
        if (safeCall) {
          for (unsigned i = 0, e = CB->arg_size(); i < e; ++i) {
            if (CB->getArgOperand(i) != V)
              continue;
            if (!isNoCapture(CB, i) ||
                (FollowMemory && !onlyReads && !isWriteOnly(CB, i))) {
              safeCall = false;
              break;
            }
          }
          for (unsigned i = CB->arg_size(), e = CB->getNumOperands(); i < e;
               ++i) {
            if (CB->getOperand(i) == V) {
              safeCall = false;
              break;
            }
          }
        }
        if (safeCall)
          continue;
        return true;
      }
      return true;
    }
  }
  return false;
}

/// Whether GC-preserving \p Owner could keep the memory behind \p Ptr alive at
/// \p AtInst. When \p Ptr is null, \p AtInst may access arbitrary memory.
static bool mayPreserveOwnPointer(const GradientUtils *gutils,
                                  const Value *Owner, const Value *Ptr,
                                  const Instruction *AtInst) {
  auto ownerObjs =
      getBaseObjects(const_cast<Value *>(Owner), /*offsetAllowed=*/true);
  if (!Ptr) {
    for (Value *oObj : ownerObjs) {
      if (isa<ConstantPointerNull, UndefValue, PoisonValue>(oObj))
        continue;
      if (!isAllocationCall(oObj, gutils->TLI) ||
          allocationMayReachOrEscape(gutils, oObj, /*Target=*/nullptr, AtInst,
                                     /*FollowMemory=*/true))
        return true;
    }
    return false;
  }

  auto ptrObjs =
      getBaseObjects(const_cast<Value *>(Ptr), /*offsetAllowed=*/true);
  for (Value *pObj : ptrObjs) {
    if (isa<ConstantPointerNull, UndefValue, PoisonValue, AllocaInst,
            GlobalValue>(pObj))
      continue;
    bool pUnescapedAlloc =
        isAllocationCall(pObj, gutils->TLI) &&
        !allocationMayReachOrEscape(gutils, pObj, /*Target=*/nullptr,
                                    /*AtInst=*/nullptr,
                                    /*FollowMemory=*/false);
    bool pIsTrackedArg = isa<Argument>(pObj) &&
                         pObj->getType()->isPointerTy() &&
                         pObj->getType()->getPointerAddressSpace() == 10;
    for (Value *oObj : ownerObjs) {
      if (isa<ConstantPointerNull, UndefValue, PoisonValue>(oObj))
        continue;
      if (oObj == pObj)
        return true;
      if (pUnescapedAlloc)
        continue;
      if (pIsTrackedArg && gutils->OrigAA && oObj->getType()->isPointerTy() &&
          gutils->OrigAA->isNoAlias(MemoryLocation::getBeforeOrAfter(pObj),
                                    MemoryLocation::getBeforeOrAfter(oObj)))
        continue;
      if (isAllocationCall(oObj, gutils->TLI) &&
          !allocationMayReachOrEscape(gutils, oObj, pObj, AtInst,
                                      /*FollowMemory=*/true))
        continue;
      return true;
    }
  }
  return false;
}

static bool callOnlyAccessesArgMemory(const CallBase *CB) {
  if (CB->onlyAccessesArgMemory() || CB->onlyAccessesInaccessibleMemOrArgMem())
    return true;
  for (unsigned i = 0, e = CB->getNumOperandBundles(); i < e; ++i) {
    StringRef tag = CB->getOperandBundleAt(i).getTagName();
    if (tag != "jl_roots" && tag != "gc-transition")
      return false;
  }
  if (auto *F = getFunctionFromCall(CB))
    if (F->getCallingConv() == CB->getCallingConv() &&
        (F->onlyAccessesArgMemory() ||
         F->onlyAccessesInaccessibleMemOrArgMem()))
      return true;
  return false;
}

static const Value *getDirectMemoryPointer(const Instruction *I) {
  if (auto *LI = dyn_cast<LoadInst>(I))
    return LI->getPointerOperand();
  if (auto *SI = dyn_cast<StoreInst>(I))
    return SI->getPointerOperand();
  if (auto *RMW = dyn_cast<AtomicRMWInst>(I))
    return RMW->getPointerOperand();
  if (auto *CX = dyn_cast<AtomicCmpXchgInst>(I))
    return CX->getPointerOperand();
  if (auto *MSI = dyn_cast<MemSetInst>(I))
    return MSI->getDest();
  return nullptr;
}

static bool
operandShadowUsedByInst(const GradientUtils *gutils, const Value *Op,
                        const Instruction *I, DerivativeMode mode,
                        const SmallPtrSetImpl<BasicBlock *> &oldUnreachable) {
  if (gutils->isConstantValue(const_cast<Value *>(Op)))
    return false;
  bool recursiveUse = false;
  return DifferentialUseAnalysis::is_use_directly_needed_in_reverse(
             gutils, Op, mode, I, oldUnreachable, QueryType::Shadow,
             &recursiveUse) ||
         recursiveUse;
}

static bool
instNeedsPreservedShadow(const GradientUtils *gutils, const Instruction *I,
                         const Value *Val, DerivativeMode mode,
                         const SmallPtrSetImpl<BasicBlock *> &oldUnreachable) {
  if (!I->mayReadOrWriteMemory() || isa<FenceInst>(I))
    return false;
  if (const Value *P = getDirectMemoryPointer(I))
    return operandShadowUsedByInst(gutils, P, I, mode, oldUnreachable) &&
           mayPreserveOwnPointer(gutils, Val, P, I);
  if (auto *MTI = dyn_cast<MemTransferInst>(I)) {
    const Value *Ptrs[2] = {MTI->getDest(), MTI->getSource()};
    for (const Value *P : Ptrs)
      if (operandShadowUsedByInst(gutils, P, I, mode, oldUnreachable) &&
          mayPreserveOwnPointer(gutils, Val, P, I))
        return true;
    return false;
  }
  auto *CB = dyn_cast<CallBase>(I);
  if (!CB)
    return mayPreserveOwnPointer(gutils, Val, /*Ptr=*/nullptr, I);
  StringRef name = getFuncNameFromCall(CB);
  if (name == "llvm.julia.gc_preserve_begin" ||
      name == "llvm.julia.gc_preserve_end")
    return false;
  if (isJuliaWriteBarrier(name) || callOnlyAccessesArgMemory(CB)) {
    for (const Value *Op : CB->args()) {
      if (!mayCarryPointer(gutils, Op) ||
          !operandShadowUsedByInst(gutils, Op, I, mode, oldUnreachable))
        continue;
      const Value *P = Op->getType()->isPointerTy() ? Op : nullptr;
      if (mayPreserveOwnPointer(gutils, Val, P, I))
        return true;
    }
    return false;
  }
  bool hasNonConstArg = false;
  for (const Value *Op : CB->args()) {
    if (gutils->isConstantValue(const_cast<Value *>(Op)))
      continue;
    hasNonConstArg = true;
    if (operandShadowUsedByInst(gutils, Op, I, mode, oldUnreachable))
      return mayPreserveOwnPointer(gutils, Val, /*Ptr=*/nullptr, I);
  }
  if (!hasNonConstArg &&
      !gutils->isConstantInstruction(const_cast<Instruction *>(I)))
    return mayPreserveOwnPointer(gutils, Val, /*Ptr=*/nullptr, I);
  return false;
}

/// Whether preserving the shadow of \p Val in \p Begin (a call to
/// llvm.julia.gc_preserve_begin) is needed for a memory access covered by
/// \p Begin in \p mode.
static bool
preserveNeedsShadow(const GradientUtils *gutils, const CallInst *Begin,
                    const Value *Val, DerivativeMode mode,
                    const SmallPtrSetImpl<BasicBlock *> &oldUnreachable) {
  SmallPtrSet<const BasicBlock *, 4> seen;
  SmallVector<const Instruction *, 4> todo = {Begin->getNextNode()};
  while (!todo.empty()) {
    for (const Instruction *I = todo.pop_back_val(); I; I = I->getNextNode()) {
      if (I == Begin || is_contained(I->operand_values(), Begin))
        break;
      if (instNeedsPreservedShadow(gutils, I, Val, mode, oldUnreachable))
        return true;
      if (I->isTerminator())
        for (const BasicBlock *Succ : successors(I))
          if (!oldUnreachable.count(const_cast<BasicBlock *>(Succ)) &&
              seen.insert(Succ).second)
            todo.push_back(&Succ->front());
    }
  }
  return false;
}

bool DifferentialUseAnalysis::is_use_directly_needed_in_reverse(
    const GradientUtils *gutils, const Value *val, DerivativeMode mode,
    const Instruction *user,
    const SmallPtrSetImpl<BasicBlock *> &oldUnreachable, QueryType qtype,
    bool *recursiveUse) {
  TypeResults const &TR = gutils->TR;
#ifndef NDEBUG
  if (auto ainst = dyn_cast<Instruction>(val)) {
    assert(ainst->getParent()->getParent() == gutils->oldFunc);
  }
#endif

  bool shadow =
      qtype == QueryType::Shadow || qtype == QueryType::ShadowByConstPrimal;

  /// Recursive use is only usable in shadow mode.
  if (!shadow)
    assert(recursiveUse == nullptr);
  else
    assert(recursiveUse != nullptr);

  if (!shadow && isPointerArithmeticInst(user, /*includephi*/ true,
                                         /*includebin*/ false)) {
    return false;
  }

  // Floating point numbers cannot be used as a shadow pointer/etc
  if (qtype == QueryType::ShadowByConstPrimal)
    if (TR.queryOrTrueType(const_cast<Value *>(val))[{-1}].isFloat())
      return false;

  if (!user) {
    if (EnzymePrintDiffUse)
      llvm::errs() << " Need: of " << *val << " in reverse as nullptr user\n";
    return true;
  }

  assert(user->getParent()->getParent() == gutils->oldFunc);

  if (oldUnreachable.count(user->getParent()))
    return false;

  if (auto SI = dyn_cast<StoreInst>(user)) {
    if (!shadow) {

      // We don't need any of the input operands to compute the adjoint of a
      // store instance The one exception to this is stores to the loop bounds.
      if (SI->getValueOperand() == val &&
          !isa<ConstantPointerNull, UndefValue, PoisonValue>(
              SI->getPointerOperand())) {
        for (auto U : SI->getPointerOperand()->users()) {
          if (auto CI = dyn_cast<CallInst>(U)) {
            if (auto F = CI->getCalledFunction()) {
              if (F->getName() == "__kmpc_for_static_init_4" ||
                  F->getName() == "__kmpc_for_static_init_4u" ||
                  F->getName() == "__kmpc_for_static_init_8" ||
                  F->getName() == "__kmpc_for_static_init_8u") {
                if (CI->getArgOperand(4) == val ||
                    CI->getArgOperand(5) == val || CI->getArgOperand(6)) {
                  if (EnzymePrintDiffUse)
                    llvm::errs() << " Need direct primal of " << *val
                                 << " in reverse from omp " << *user << "\n";
                  return true;
                }
              }
            }
          }
        }
      }

      // And runtime activity updates
      if (gutils->runtimeActivity && SI->getPointerOperand() == val &&
          !differsFromShadowInReverse(gutils, val, mode)) {
        auto &DL = gutils->newFunc->getParent()->getDataLayout();
        auto ET = SI->getValueOperand()->getType();
        auto storeSize = (DL.getTypeSizeInBits(ET) + 7) / 8;
        auto vd = TR.query(const_cast<Value *>(SI->getPointerOperand()))
                      .Lookup(storeSize, DL);
        if (!vd.isKnown()) {
          // It verbatim needs to replicate the same behavior as
          // adjointgenerator. From reverse mode type analysis
          // (https://github.com/EnzymeAD/Enzyme/blob/194875cbccd73d63cacfefbfa85c1f583c2fa1fe/enzyme/Enzyme/AdjointGenerator.h#L556)
          if (looseTypeAnalysis || true) {
            vd = defaultTypeTreeForLLVM(ET, const_cast<StoreInst *>(SI));
          }
        }
        bool hasFloat = false;
        for (ssize_t i = -1; i < (ssize_t)storeSize; ++i) {
          if (vd[{(int)i}].isFloat()) {
            hasFloat = true;
            break;
          }
        }
        if (hasFloat && !gutils->isConstantValue(const_cast<llvm::Value *>(
                            SI->getPointerOperand()))) {
          if (EnzymePrintDiffUse)
            llvm::errs() << " Need direct primal of " << *val
                         << " in reverse from runtime active store " << *user
                         << "\n";
          return true;
        }
      }
    } else {
      bool backwardsShadow = false;
      bool forwardsShadow = true;
      for (const auto &pair : gutils->backwardsOnlyShadows) {
        if (pair.second.stores.count(SI) &&
            !gutils->isConstantValue(pair.first)) {
          backwardsShadow = true;
          forwardsShadow = pair.second.primalInitialize;
        }
      }

      // Preserve any non-floating point values that are stored in an active
      // backwards creation shadow.

      if (SI->getValueOperand() == val) {
        // storing an active pointer into a location
        // doesn't require the shadow pointer for the
        // reverse pass
        // Unless the store is into a backwards store, which would
        // would then be performed in the reverse if the stored value was
        // a possible pointer.

        if (!((mode == DerivativeMode::ReverseModePrimal && forwardsShadow) ||
              (mode == DerivativeMode::ReverseModeGradient &&
               backwardsShadow) ||
              (mode == DerivativeMode::ForwardModeSplit && backwardsShadow) ||
              (mode == DerivativeMode::ReverseModeCombined &&
               (forwardsShadow || backwardsShadow)) ||
              mode == DerivativeMode::ForwardMode ||
              mode == DerivativeMode::ForwardModeError))
          return false;
      } else {
        // Likewise, if not rematerializing in reverse pass, you
        // don't need to keep the pointer operand for known pointers

        if (!TR.anyFloat(const_cast<StoreInst *>(SI))) {

          if (!((mode == DerivativeMode::ReverseModePrimal && forwardsShadow) ||
                (mode == DerivativeMode::ReverseModeGradient &&
                 backwardsShadow) ||
                (mode == DerivativeMode::ForwardModeSplit && backwardsShadow) ||
                (mode == DerivativeMode::ReverseModeCombined &&
                 (forwardsShadow || backwardsShadow)) ||
                mode == DerivativeMode::ForwardMode ||
                mode == DerivativeMode::ForwardModeError))
            return false;
        }
      }

      if (!gutils->isConstantValue(
              const_cast<Value *>(SI->getPointerOperand()))) {
        if (EnzymePrintDiffUse)
          llvm::errs() << " Need: shadow of " << *val
                       << " in reverse as shadow store  " << *SI << "\n";
        return true;
      } else
        return false;
    }
    return false;
  }

  if (!shadow)
    if (auto LI = dyn_cast<LoadInst>(user)) {
      if (gutils->runtimeActivity &&
          !differsFromShadowInReverse(gutils, LI->getPointerOperand(), mode)) {
        auto vd = TR.queryOrTrueType(const_cast<llvm::Instruction *>(user));
        if (!vd.isKnown()) {
          auto ET = LI->getType();
          // It verbatim needs to replicate the same behavior as
          // adjointgenerator. From reverse mode type analysis
          // (https://github.com/EnzymeAD/Enzyme/blob/194875cbccd73d63cacfefbfa85c1f583c2fa1fe/enzyme/Enzyme/AdjointGenerator.h#L556)
          if (looseTypeAnalysis || true) {
            vd = defaultTypeTreeForLLVM(ET, const_cast<LoadInst *>(LI));
          }
        }
        auto &DL = gutils->newFunc->getParent()->getDataLayout();
        auto LoadSize = (DL.getTypeSizeInBits(LI->getType()) + 1) / 8;
        bool hasFloat = false;
        for (ssize_t i = -1; i < (ssize_t)LoadSize; ++i) {
          if (vd[{(int)i}].isFloat()) {
            hasFloat = true;
            break;
          }
        }
        if (hasFloat && !gutils->isConstantInstruction(
                            const_cast<llvm::Instruction *>(user))) {
          if (EnzymePrintDiffUse)
            llvm::errs() << " Need direct primal of " << *val
                         << " in reverse from runtime active load " << *user
                         << "\n";
          return true;
        }
      }
      return false;
    }

  if (auto MTI = dyn_cast<MemTransferInst>(user)) {
    // If memtransfer, only the primal of the size is needed reverse pass
    if (!shadow) {
      // Unless we're storing into a backwards only shadow store
      if (MTI->getArgOperand(1) == val || MTI->getArgOperand(2) == val) {
        for (const auto &pair : gutils->backwardsOnlyShadows)
          if (pair.second.stores.count(MTI)) {
            if (EnzymePrintDiffUse)
              llvm::errs() << " Need direct primal of " << *val
                           << " in reverse from remat memtransfer " << *user
                           << "\n";
            return true;
          }
      }
      // we also need the primal of all values if runtime activity is true
      if (!gutils->runtimeActivity && MTI->getArgOperand(2) != val)
        return false;
      bool res = !gutils->isConstantValue(MTI->getArgOperand(0));
      if (res) {
        if (EnzymePrintDiffUse)
          llvm::errs() << " Need direct primal of " << *val
                       << " in reverse from memtransfer " << *user << "\n";
      }
      return res;
    } else {

      if (MTI->getArgOperand(0) != val && MTI->getArgOperand(1) != val)
        return false;

      if (!gutils->isConstantValue(
              const_cast<Value *>(MTI->getArgOperand(0)))) {
        if (EnzymePrintDiffUse)
          llvm::errs() << " Need: shadow of " << *val
                       << " in reverse as shadow MTI  " << *MTI << "\n";
        return true;
      } else
        return false;
    }
  }

  if (auto MS = dyn_cast<MemSetInst>(user)) {
    if (!shadow) {
      // Preserve the primal of length of memsets of backward creation shadows,
      // or if float-like and non constant value.
      if (MS->getArgOperand(1) == val || MS->getArgOperand(2) == val) {
        for (const auto &pair : gutils->backwardsOnlyShadows)
          if (pair.second.stores.count(MS)) {
            if (EnzymePrintDiffUse)
              llvm::errs() << " Need direct primal of " << *val
                           << " in reverse from remat memset " << *user << "\n";
            return true;
          }
        bool res = !gutils->isConstantValue(MS->getArgOperand(0));
        if (res) {
          if (EnzymePrintDiffUse)
            llvm::errs() << " Need direct primal of " << *val
                         << " in reverse from memset " << *user << "\n";
        }
        return res;
      }
    } else {

      if (MS->getArgOperand(0) != val)
        return false;

      if (!gutils->isConstantValue(const_cast<Value *>(MS->getArgOperand(0)))) {
        if (EnzymePrintDiffUse)
          llvm::errs() << " Need: shadow of " << *val
                       << " in reverse as shadow MS  " << *MS << "\n";
        return true;
      } else
        return false;
    }
  }

  if (!shadow)
    if (isa<CmpInst>(user) || isAnyBranch(user) || isa<ReturnInst>(user) ||
        isa<FPExtInst>(user) || isa<FPTruncInst>(user)
        // isa<ExtractElement>(use) ||
        // isa<InsertElementInst>(use) || isa<ShuffleVectorInst>(use) ||
        // isa<ExtractValueInst>(use) || isa<AllocaInst>(use)
        // || isa<StoreInst>(use)
    ) {
      return false;
    }

  if (!shadow)
    if (auto IEI = dyn_cast<InsertElementInst>(user)) {
      // Only need the index in the reverse, so if the value is not
      // the index, short circuit and say we don't need
      if (IEI->getOperand(2) != val) {
        return false;
      }
      // The index is only needed in the reverse if the value being inserted
      // is a possible active floating point value
      if (gutils->isConstantValue(const_cast<InsertElementInst *>(IEI)) ||
          TR.query(const_cast<InsertElementInst *>(IEI))[{-1}] ==
              BaseType::Pointer)
        return false;
      // Otherwise, we need the value.
      if (EnzymePrintDiffUse)
        llvm::errs() << " Need direct primal of " << *val
                     << " in reverse from non-pointer insertelem " << *user
                     << " "
                     << TR.query(const_cast<InsertElementInst *>(IEI)).str()
                     << "\n";
      return true;
    }

  if (!shadow)
    if (auto EEI = dyn_cast<ExtractElementInst>(user)) {
      // Only need the index in the reverse, so if the value is not
      // the index, short circuit and say we don't need
      if (EEI->getIndexOperand() != val) {
        return false;
      }
      // The index is only needed in the reverse if the value being inserted
      // is a possible active floating point value
      if (gutils->isConstantValue(const_cast<ExtractElementInst *>(EEI)) ||
          TR.query(const_cast<ExtractElementInst *>(EEI))[{-1}] ==
              BaseType::Pointer)
        return false;
      // Otherwise, we need the value.
      if (EnzymePrintDiffUse)
        llvm::errs() << " Need direct primal of " << *val
                     << " in reverse from non-pointer extractelem " << *user
                     << " "
                     << TR.query(const_cast<ExtractElementInst *>(EEI)).str()
                     << "\n";
      return true;
    }

  if (!shadow)
    if (auto IVI = dyn_cast<InsertValueInst>(user)) {
      // Only need the index in the reverse, so if the value is not
      // the index, short circuit and say we don't need
      bool valueIsIndex = false;
      for (unsigned i = 2; i < IVI->getNumOperands(); ++i) {
        if (IVI->getOperand(i) == val) {
          valueIsIndex = true;
        }
      }

      if (!valueIsIndex)
        return false;

      // The index is only needed in the reverse if the value being inserted
      // is a possible active floating point value
      if (gutils->isConstantValue(const_cast<InsertValueInst *>(IVI)) ||
          TR.query(const_cast<InsertValueInst *>(IVI))[{-1}] ==
              BaseType::Pointer)
        return false;
      // Otherwise, we need the value.
      if (EnzymePrintDiffUse)
        llvm::errs() << " Need direct primal of " << *val
                     << " in reverse from non-pointer insertval " << *user
                     << " "
                     << TR.query(const_cast<InsertValueInst *>(IVI)).str()
                     << "\n";
      return true;
    }

  if (!shadow)
    if (auto EVI = dyn_cast<ExtractValueInst>(user)) {
      // Only need the index in the reverse, so if the value is not
      // the index, short circuit and say we don't need
      bool valueIsIndex = false;
      for (unsigned i = 2; i < EVI->getNumOperands(); ++i) {
        if (EVI->getOperand(i) == val) {
          valueIsIndex = true;
        }
      }

      if (!valueIsIndex)
        return false;

      // The index is only needed in the reverse if the value being inserted
      // is a possible active floating point value
      if (gutils->isConstantValue(const_cast<ExtractValueInst *>(EVI)) ||
          TR.query(const_cast<ExtractValueInst *>(EVI))[{-1}] ==
              BaseType::Pointer)
        return false;
      // Otherwise, we need the value.
      if (EnzymePrintDiffUse)
        llvm::errs() << " Need direct primal of " << *val
                     << " in reverse from non-pointer extractval " << *user
                     << " "
                     << TR.query(const_cast<ExtractValueInst *>(EVI)).str()
                     << "\n";
      return true;
    }

  Intrinsic::ID ID = Intrinsic::not_intrinsic;
  if (auto II = dyn_cast<IntrinsicInst>(user)) {
    ID = II->getIntrinsicID();
  } else if (auto CI = dyn_cast<CallInst>(user)) {
    StringRef funcName = getFuncNameFromCall(const_cast<CallInst *>(CI));
    isMemFreeLibMFunction(funcName, &ID);
  }

  if (ID != Intrinsic::not_intrinsic) {
    if (ID == Intrinsic::lifetime_start || ID == Intrinsic::lifetime_end ||
        ID == Intrinsic::stacksave || ID == Intrinsic::stackrestore
#if LLVM_VERSION_MAJOR >= 20
        || ID == Intrinsic::fake_use
#endif
    ) {
      return false;
    }
#if LLVM_VERSION_MAJOR > 20
    // Adjoint barriers replay the original barrier ID and thread count in the
    // reverse pass even though the barrier instruction itself is inactive.
    if (!shadow) {
      const auto *CB = cast<CallBase>(user);
      bool needed = false;
      switch (ID) {
      case Intrinsic::nvvm_barrier_cta_sync_aligned_all:
#if LLVM_VERSION_MAJOR >= 22 && !defined(ENZYME_LLVM22_PRERELEASE)
      case Intrinsic::nvvm_barrier_cta_red_and_aligned_all:
      case Intrinsic::nvvm_barrier_cta_red_or_aligned_all:
      case Intrinsic::nvvm_barrier_cta_red_popc_aligned_all:
#endif
        needed = (val == CB->getArgOperand(0));
        break;
      case Intrinsic::nvvm_barrier_cta_sync_aligned_count:
#if LLVM_VERSION_MAJOR >= 22 && !defined(ENZYME_LLVM22_PRERELEASE)
      case Intrinsic::nvvm_barrier_cta_red_and_aligned_count:
      case Intrinsic::nvvm_barrier_cta_red_or_aligned_count:
      case Intrinsic::nvvm_barrier_cta_red_popc_aligned_count:
#endif
        needed = (val == CB->getArgOperand(0) || val == CB->getArgOperand(1));
        break;
      default:
        break;
      }
      if (needed) {
        if (EnzymePrintDiffUse)
          llvm::errs() << " Need direct primal of " << *val
                       << " in reverse from barrier " << *user << '\n';
        return true;
      }
    }
#endif
  }

  if (!shadow)
    if (auto si = dyn_cast<SelectInst>(user)) {
      // Only would potentially need the condition
      if (si->getCondition() != val) {
        return false;
      }

      // only need the condition if select is active
      bool needed = !gutils->isConstantValue(const_cast<SelectInst *>(si));
      if (needed) {
        if (EnzymePrintDiffUse)
          llvm::errs() << " Need direct primal of " << *val
                       << " in reverse from select " << *user << "\n";
      }
      return needed;
    }

#include "BlasDiffUse.inc"

  if (auto CI = dyn_cast<CallInst>(user)) {

    {
      SmallVector<OperandBundleDef, 2> OrigDefs;
      CI->getOperandBundlesAsDefs(OrigDefs);
      SmallVector<OperandBundleDef, 2> Defs;
      for (auto bund : OrigDefs) {
        for (auto inp : bund.inputs()) {
          if (inp == val)
            return true;
        }
      }
    }

    auto funcName = getFuncNameFromCall(CI);

    {
      auto found = customDiffUseHandlers.find(funcName);
      if (found != customDiffUseHandlers.end()) {
        bool useDefault = false;
        bool result = found->second(CI, gutils, val, shadow, mode, useDefault);
        if (!useDefault) {
          if (result) {
            if (EnzymePrintDiffUse)
              llvm::errs() << " Need: " << to_string(qtype) << " of " << *val
                           << " from custom diff use handler of " << *CI
                           << "\n";
          }
          return result;
        }
      }
    }

    // Don't need shadow inputs for alloc function
    if (shadow && isAllocationFunction(funcName, gutils->TLI))
      return false;

    // Even though inactive, keep the shadow pointer around in forward mode
    // to perform the same memory free behavior on the shadow.
    if (shadow &&
        (mode == DerivativeMode::ForwardMode ||
         mode == DerivativeMode::ForwardModeError) &&
        isDeallocationFunction(funcName, gutils->TLI)) {
      if (EnzymePrintDiffUse)
        llvm::errs() << " Need: shadow of " << *val
                     << " in reverse as shadow free " << *CI << "\n";
      return true;
    }

    // Only need primal (and shadow) request for reverse, or shadow buffer
    if (funcName == "MPI_Isend" || funcName == "MPI_Irecv" ||
        funcName == "PMPI_Isend" || funcName == "PMPI_Irecv") {
      if (gutils->isConstantInstruction(const_cast<Instruction *>(user)))
        return false;

      if (val == CI->getArgOperand(6)) {
        if (EnzymePrintDiffUse)
          llvm::errs() << " Need: " << to_string(qtype) << " request " << *val
                       << " in reverse for MPI " << *CI << "\n";
        return true;
      }
      if (shadow && val == CI->getArgOperand(0)) {
        if ((funcName == "MPI_Irecv" || funcName == "PMPI_Irecv") &&
            mode != DerivativeMode::ReverseModeGradient) {
          // Need shadow buffer for forward pass of ireceive
          if (EnzymePrintDiffUse)
            llvm::errs() << " Need: shadow(" << to_string(qtype) << ") of "
                         << *val << " in reverse as shadow MPI " << *CI << "\n";
          return true;
        }
        if (funcName == "MPI_Isend" || funcName == "PMPI_Isend") {
          // Need shadow buffer for forward or reverse pass of isend
          if (EnzymePrintDiffUse)
            llvm::errs() << " Need: shadow(" << to_string(qtype) << ") of "
                         << *val << " in reverse as shadow MPI " << *CI << "\n";
          return true;
        }
      }

      return false;
    }

    if (!shadow) {

      // Need the primal request in reverse.
      if (funcName == "cuStreamSynchronize")
        if (val == CI->getArgOperand(0)) {
          if (EnzymePrintDiffUse)
            llvm::errs() << " Need: primal(" << to_string(qtype) << ") of "
                         << *val << " in reverse for cuda sync " << *CI << "\n";
          return true;
        }

      // Only need the primal request.
      if (funcName == "MPI_Wait" || funcName == "PMPI_Wait")
        if (val != CI->getArgOperand(0))
          return false;

      // Only need element count for reverse of waitall
      if (funcName == "MPI_Waitall" || funcName == "PMPI_Waitall")
        if (val != CI->getArgOperand(0) || val != CI->getOperand(1))
          return false;

    } else {
      // Don't need shadow of anything (all via cache for reverse),
      // but need shadow of request for primal.
      if (funcName == "MPI_Wait" || funcName == "PMPI_Wait") {
        if (gutils->isConstantInstruction(const_cast<Instruction *>(user)))
          return false;
        // Need shadow request in forward pass only
        if (mode != DerivativeMode::ReverseModeGradient)
          if (val == CI->getArgOperand(0)) {
            if (EnzymePrintDiffUse)
              llvm::errs() << " Need: shadow of " << *val
                           << " in reverse as shadow MPI " << *CI << "\n";
            return true;
          }
        return false;
      }
    }

    // Since adjoint of barrier is another barrier in reverse
    // we still need even if instruction is inactive
    if (!shadow)
      if (funcName == "__kmpc_barrier" || funcName == "MPI_Barrier") {
        if (EnzymePrintDiffUse)
          llvm::errs() << " Need direct primal of " << *val
                       << " in reverse from barrier " << *user << "\n";
        return true;
      }

    // Since adjoint of GC preserve is another preserve in reverse
    // we still need even if instruction is inactive
    if (funcName == "llvm.julia.gc_preserve_begin") {
      if (!shadow) {
        if (EnzymePrintDiffUse)
          llvm::errs() << " Need direct primal of " << *val
                       << " in reverse from gc " << *CI << '\n';
        return true;
      }
      // What it covers may go through a pointer into the value without using
      // the value, like the data pointer of a Julia MemoryRef, whose memory
      // only the preserve uses. Its derivative then goes through the same
      // pointer into the shadow.
      if (!gutils->isConstantValue(const_cast<Value *>(val)) &&
          preserveNeedsShadow(gutils, CI, val, mode, oldUnreachable)) {
        if (EnzymePrintDiffUse)
          llvm::errs() << " Need: shadow of " << *val << " in reverse from gc "
                       << *CI << '\n';
        return true;
      }
    }

    if (isJuliaWriteBarrier(funcName)) {
      // Use in a write barrier requires the shadow in the forward, even
      // though the instruction is active.
      if (shadow && (mode != DerivativeMode::ReverseModeGradient &&
                     mode != DerivativeMode::ForwardModeSplit)) {
        if (EnzymePrintDiffUse)
          llvm::errs() << " Need: shadow of " << *val
                       << " in forward as shadow write_barrier " << *CI << "\n";
        return true;
      }
      if (shadow) {
        auto sz = CI->arg_size();
        bool isStored = false;
        // First pointer is the destination
        for (size_t i = 1; i < sz; i++)
          isStored |= val == CI->getArgOperand(i);
        bool rematerialized = false;
        if (isStored)
          for (const auto &pair : gutils->backwardsOnlyShadows)
            if (pair.second.stores.count(CI) &&
                !gutils->isConstantValue(pair.first)) {
              rematerialized = true;
              break;
            }

        if (rematerialized) {
          if (EnzymePrintDiffUse)
            llvm::errs()
                << " Need: shadow of " << *val
                << " in rematerialized reverse as shadow write_barrier " << *CI
                << "\n";
          return true;
        }
      }
    }

    bool writeOnlyNoCapture = true;

    if (shouldDisableNoWrite(CI)) {
      writeOnlyNoCapture = false;
    }
    // Outside of forward mode, we don't need to keep a primal around in reverse
    // just for the deallocation
    if (!(mode == DerivativeMode::ForwardMode ||
          mode == DerivativeMode::ForwardModeError) &&
        isDeallocationFunction(funcName, gutils->TLI)) {
    } else {
      for (size_t i = 0; i < CI->arg_size(); i++) {
        if (val == CI->getArgOperand(i)) {
          if (!isNoCapture(CI, i)) {
            writeOnlyNoCapture = false;
            break;
          }
          if (!isWriteOnly(CI, i)) {
            writeOnlyNoCapture = false;
            break;
          }
        }
      }
    }

    // Don't need the primal argument if it is write only and not captured,
    // unless the callee compares it with its shadow for runtime activity.
    if (!shadow)
      if (writeOnlyNoCapture &&
          !(gutils->runtimeActivity &&
            !gutils->isConstantValue(const_cast<Value *>(val)))) {
        if (EnzymePrintDiffUse)
          llvm::errs() << " No Need: primal of " << *val
                       << " per write-only no-capture use in " << *CI << "\n";
        return false;
      }

    if (shadow) {
      // Don't need the shadow argument if it is a pointer to pointers, which
      // is only written since the shadow pointer store will have been
      // completed in the forward pass.
      if (writeOnlyNoCapture &&
          TR.query(const_cast<Value *>(val))[{-1, -1}] == BaseType::Pointer &&
          mode == DerivativeMode::ReverseModeGradient)
        return false;

      const Value *FV = CI->getCalledOperand();
      if (FV == val) {
        if (!gutils->isConstantInstruction(const_cast<Instruction *>(user)) ||
            !gutils->isConstantValue(const_cast<Value *>((Value *)user))) {
          if (EnzymePrintDiffUse)
            llvm::errs() << " Need: shadow of " << *val
                         << " in reverse as shadow call " << *CI << "\n";
          return true;
        }
      }
    }
  }

  if (shadow) {
    if (isa<ReturnInst>(user)) {
      bool notrev = mode != DerivativeMode::ReverseModeGradient;
      if (gutils->shadowReturnUsed && notrev) {

        bool inst_cv = gutils->isConstantValue(const_cast<Value *>(val));

        if ((qtype == QueryType::ShadowByConstPrimal && inst_cv) ||
            (qtype == QueryType::Shadow && !inst_cv)) {
          if (EnzymePrintDiffUse)
            llvm::errs() << " Need: shadow(qtype=" << (int)qtype
                         << ",cv=" << inst_cv << ") of " << *val
                         << " in reverse as shadow return " << *user << "\n";
          return true;
        }
      }
      return false;
    }

    // With certain exceptions, assume active instructions require the
    // shadow of the operand.
    if (mode == DerivativeMode::ForwardMode ||
        mode == DerivativeMode::ForwardModeSplit ||
        mode == DerivativeMode::ForwardModeError ||
        (!isa<ExtractValueInst>(user) && !isa<ExtractElementInst>(user) &&
         !isa<InsertValueInst>(user) && !isa<InsertElementInst>(user) &&
         !isPointerArithmeticInst(user, /*includephi*/ false,
                                  /*includebin*/ false))) {

      bool inst_cv = gutils->isConstantValue(const_cast<Value *>(val));

      if (!inst_cv &&
          !gutils->isConstantInstruction(const_cast<Instruction *>(user))) {
        if (EnzymePrintDiffUse)
          llvm::errs() << " Need: shadow of " << *val
                       << " in reverse as shadow inst " << *user << "\n";
        return true;
      }
    }

    // Now the remaining instructions are inactive, however note that
    // a constant instruction may still require the use of the shadow
    // in the forward pass, for example double* x = load double** y
    // is a constant instruction, but needed in the forward. However,
    // if the value [and from above also the instruction] is constant
    // we don't need it.
    if (gutils->isConstantValue(
            const_cast<Value *>((const llvm::Value *)user))) {
      return false;
    }

    // Now we don't need this value directly, but we may need it recursively
    // in one the active value users
    assert(recursiveUse);
    *recursiveUse = true;
    return false;
  }

  bool neededFB = false;
  if (auto CB = dyn_cast<CallBase>(const_cast<Instruction *>(user))) {
    neededFB = !callShouldNotUseDerivative(gutils, *CB, qtype, val);
  } else {
    neededFB = !gutils->isConstantInstruction(user) ||
               !gutils->isConstantValue(const_cast<Instruction *>(user));
  }
  if (neededFB) {
    if (EnzymePrintDiffUse)
      llvm::errs() << " Need direct primal(" << mode << ") of " << *val
                   << " in reverse from fallback " << *user << "\n";
  }
  return neededFB;
}

void DifferentialUseAnalysis::dump(Graph &G) {
  for (auto &pair : G) {
    llvm::errs() << "[" << *pair.first.V << ", " << (int)pair.first.outgoing
                 << "]\n";
    for (auto N : pair.second) {
      llvm::errs() << "\t[" << *N.V << ", " << (int)N.outgoing << "]\n";
    }
  }
}

/* Returns true if there is a path from source 's' to sink 't' in
  residual graph. Also fills parent[] to store the path */
void DifferentialUseAnalysis::bfs(const Graph &G,
                                  const SetVector<Value *> &Recompute,
                                  std::map<Node, Node> &parent) {
  std::deque<Node> q;
  for (auto V : Recompute) {
    Node N(V, false);
    parent.emplace(N, Node(nullptr, true));
    q.push_back(N);
  }

  // Standard BFS Loop
  while (!q.empty()) {
    auto u = q.front();
    q.pop_front();
    auto found = G.find(u);
    if (found == G.end())
      continue;
    for (auto v : found->second) {
      if (parent.find(v) == parent.end()) {
        q.push_back(v);
        parent.emplace(v, u);
      }
    }
  }
}

// Return 1 if next is better
// 0 if equal
// -1 if prev is better, or unknown
int DifferentialUseAnalysis::cmpLoopNest(Loop *prev, Loop *next) {
  if (next == prev)
    return 0;
  if (next == nullptr)
    return 1;
  else if (prev == nullptr)
    return -1;
  for (Loop *L = prev; L != nullptr; L = L->getParentLoop()) {
    if (L == next)
      return 1;
  }
  return -1;
}

void DifferentialUseAnalysis::minCut(const DataLayout &DL, LoopInfo &OrigLI,
                                     const SetVector<Value *> &Recomputes,
                                     const SetVector<Value *> &Intermediates,
                                     SetVector<Value *> &Required,
                                     SetVector<Value *> &MinReq,
                                     const GradientUtils *gutils,
                                     llvm::TargetLibraryInfo &TLI) {
  Graph G;
  for (auto V : Intermediates) {
    G[Node(V, false)].insert(Node(V, true));
    forEachDifferentialUser(
        [&](Value *U) {
          if (Intermediates.count(U)) {
            if (V != U)
              G[Node(V, true)].insert(Node(U, false));
          }
        },
        gutils, V);
  }
  for (const auto &pair : gutils->rematerializableAllocations) {
    if (Intermediates.count(pair.first)) {
      for (LoadInst *L : pair.second.loads) {
        if (Intermediates.count(L)) {
          if (L != pair.first)
            G[Node(pair.first, true)].insert(Node(L, false));
        }
      }
      for (auto L : pair.second.loadLikeCalls) {
        if (Intermediates.count(L.loadCall)) {
          if (L.loadCall != pair.first)
            G[Node(pair.first, true)].insert(Node(L.loadCall, false));
        }
      }
    }
  }
#ifndef NDEBUG
  for (auto R : Required) {
    assert(Intermediates.count(R));
  }
  for (auto R : Recomputes) {
    assert(Intermediates.count(R));
  }
#endif

  Graph Orig = G;

  // Augment the flow while there is a path from source to sink
  while (1) {
    std::map<Node, Node> parent;
    bfs(G, Recomputes, parent);
    Node end(nullptr, false);
    for (auto req : Required) {
      if (parent.find(Node(req, true)) != parent.end()) {
        end = Node(req, true);
        break;
      }
    }
    if (end.V == nullptr)
      break;
    // update residual capacities of the edges and reverse edges
    // along the path
    Node v = end;
    while (1) {
      assert(parent.find(v) != parent.end());
      Node u = parent.find(v)->second;
      assert(u.V != nullptr);
      assert(G[u].count(v) == 1);
      assert(G[v].count(u) == 0);
      G[u].erase(v);
      G[v].insert(u);
      if (Recomputes.count(u.V) && u.outgoing == false)
        break;
      v = u;
    }
  }

  // Flow is maximum now, find vertices reachable from s

  std::map<Node, Node> parent;
  bfs(G, Recomputes, parent);

  SetVector<Value *> todo;

  // Print all edges that are from a reachable vertex to
  // non-reachable vertex in the original graph
  for (auto &pair : Orig) {
    if (parent.find(pair.first) != parent.end())
      for (auto N : pair.second) {
        if (parent.find(N) == parent.end()) {
          assert(pair.first.outgoing == 0 && N.outgoing == 1);
          assert(pair.first.V == N.V);
          MinReq.insert(N.V);
          todo.insert(N.V);
        }
      }
  }

  // The innermost loop for which caching V requires caching a distinct value
  // per iteration. This is the loop containing V, except for allocations whose
  // contents are only valid for an iteration of a loop which does not contain
  // the allocation (e.g. a stack allocation in the entry block whose
  // lifetime.start is within a loop). Caching such an allocation requires
  // caching its contents for each iteration of that loop (see
  // GradientUtils::getWholeAllocationCacheLoop).
  auto getCacheLoop = [&](Value *V) {
    auto found = gutils->rematerializableAllocations.find(V);
    if (found != gutils->rematerializableAllocations.end())
      if (auto L = found->second.LI)
        if (!L->contains(cast<Instruction>(V)->getParent()))
          return L;
    return OrigLI.getLoopFor(cast<Instruction>(V)->getParent());
  };

  // The number of bits which must be cached per iteration of getCacheLoop(V) in
  // order to cache V. This is the size of V, except for the allocations
  // described above, for which the contents of the allocation must be cached
  // rather than the pointer.
  auto getCacheSizeInBits = [&](Value *V) -> uint64_t {
    auto found = gutils->rematerializableAllocations.find(V);
    if (found != gutils->rematerializableAllocations.end())
      if (auto L = found->second.LI)
        if (!L->contains(cast<Instruction>(V)->getParent())) {
          SmallVector<Value *, 2> Counts;
          uint64_t EltSize = 0;
          MaybeAlign Alignment;
          if (!gutils->getOrigAllocationSize(cast<Instruction>(V), Counts,
                                             EltSize, Alignment))
            return std::numeric_limits<uint64_t>::max();
          uint64_t Size = 8 * EltSize;
          for (auto Count : Counts) {
            auto CI = dyn_cast<ConstantInt>(Count);
            if (!CI)
              return std::numeric_limits<uint64_t>::max();
            Size *= CI->getLimitedValue();
          }
          return Size;
        }
    return DL.getTypeSizeInBits(V->getType());
  };

  while (todo.size()) {
    auto V = todo.front();
    todo.remove(V);
    assert(MinReq.count(V));

    // Fix up non-cacheable calls to use their operand(s) instead
    if (hasNoCache(V)) {
      MinReq.remove(V);
      for (auto &pair : Orig) {
        if (pair.second.count(Node(V, false))) {
          MinReq.insert(pair.first.V);
          todo.insert(pair.first.V);
        }
      }
      continue;
    }

    auto found = Orig.find(Node(V, true));
    if (found != Orig.end()) {
      const auto &mp = found->second;

      // When ambiguous, push to cache the last value in a computation chain
      // This should be considered in a cost for the max flow
      if (mp.size() == 1 && !Required.count(V)) {
        bool potentiallyRecursive =
            isa<PHINode>((*mp.begin()).V) &&
            OrigLI.isLoopHeader(cast<PHINode>((*mp.begin()).V)->getParent());
        int moreOuterLoop =
            cmpLoopNest(getCacheLoop(V), getCacheLoop((*mp.begin()).V));
        if (potentiallyRecursive)
          continue;
        if (moreOuterLoop == -1)
          continue;
        if (auto ASC = dyn_cast<AddrSpaceCastInst>((*mp.begin()).V)) {
          if (ASC->getDestAddressSpace() == 11 ||
              ASC->getDestAddressSpace() == 13)
            continue;
          if (ASC->getSrcAddressSpace() == 10 &&
              ASC->getDestAddressSpace() == 0)
            continue;
        }
        if (auto CI = dyn_cast<CastInst>((*mp.begin()).V)) {
          if (CI->getType()->isPointerTy() &&
              CI->getType()->getPointerAddressSpace() == 13)
            continue;
        }
        if (auto G = dyn_cast<GetElementPtrInst>((*mp.begin()).V)) {
          if (G->getType()->getPointerAddressSpace() == 13)
            continue;
          // A GEP into a Julia object that stays in addrspace(10) is a
          // derived (interior) pointer. Caching it would put a non-object
          // pointer in a GC-tracked tape slot, which the GC then marks as if
          // it were an object. Cache the base object instead.
          if (G->getType()->getPointerAddressSpace() == 10 &&
              !G->hasAllZeroIndices())
            continue;
        }
        if (hasNoCache((*mp.begin()).V)) {
          continue;
        }
        {
          auto next = (*mp.begin()).V;
          // A pointer into a rematerializable allocation cannot be cached:
          // the reverse pass either recreates the allocation, which the
          // cached pointer would not point into, or caches it whole, and
          // derives the pointer from that. Keep caching V (for instance an
          // index of the pointer).
          if (!gutils->rematerializableAllocations.count(next) &&
              next->getType()->isPointerTy() &&
              gutils->rematerializableAllocations.count(getBaseObject(next)))
            continue;
          // V is an operand of a store into a rematerializable allocation
          // (or is needed to compute one). Caching V lets the reverse pass
          // recreate the allocation, whereas moving the cut onto the
          // allocation keeps the allocation itself alive until the reverse
          // pass, on top of caching the pointer to it. Only do so if that
          // requires caching fewer times than V.
          if (moreOuterLoop == 0 &&
              gutils->rematerializableAllocations.count(next) &&
              !gutils->rematerializableAllocations.count(V))
            continue;
        }
        // If an allocation call, we cannot cache any "capturing" users
        if (isAllocationCall(V, TLI) || isa<AllocaInst>(V)) {
          auto next = (*mp.begin()).V;
          bool noncapture = false;
          if (isa<LoadInst>(next) || isNVLoad(next)) {
            noncapture = true;
          } else if (auto CI = dyn_cast<CallInst>(next)) {
            bool captures = false;
            for (size_t i = 0; i < CI->arg_size(); i++) {
              if (CI->getArgOperand(i) == V && !isNoCapture(CI, i)) {
                captures = true;
                break;
              }
            }
            noncapture = !captures;
          }

          if (!noncapture)
            continue;
        }

        if (moreOuterLoop == 1 ||
            (moreOuterLoop == 0 &&
             getCacheSizeInBits(V) >= getCacheSizeInBits((*mp.begin()).V))) {
          MinReq.remove(V);
          auto nnode = (*mp.begin()).V;
          MinReq.insert(nnode);
          if (Orig.find(Node(nnode, true)) != Orig.end())
            todo.insert(nnode);
        }
      }
    }
  }

  // Fix up non-repeatable writing calls that chain within rematerialized
  // allocations. We could iterate from the keys of the valuemap, but that would
  // be a non-determinstic ordering.
  for (auto V : Intermediates) {
    auto found = gutils->rematerializableAllocations.find(V);
    if (found == gutils->rematerializableAllocations.end())
      continue;
    if (!found->second.nonRepeatableWritingCall)
      continue;

    // We are already caching this allocation directly, we're fine
    if (MinReq.count(V))
      continue;

    // If we are recomputing a load, we need to fix this.
    bool needsLoad = false;
    for (auto load : found->second.loads)
      if (Intermediates.count(load) && !MinReq.count(load)) {
        needsLoad = true;
        break;
      }
    for (auto load : found->second.loadLikeCalls)
      if (Intermediates.count(load.loadCall) && !MinReq.count(load.loadCall)) {
        needsLoad = true;
        break;
      }

    if (!needsLoad)
      continue;

    // Rewire the uses to cache the allocation directly.
    // TODO: as further optimization, we can remove potentially unnecessary
    // values that we are keeping for stores.
    MinReq.insert(V);
  }

  return;
}

bool DifferentialUseAnalysis::callShouldNotUseDerivative(
    const GradientUtils *gutils, CallBase &call, QueryType qtype,
    const Value *val) {
  bool shadowReturnUsed = false;
  auto smode = gutils->mode;
  if (smode == DerivativeMode::ReverseModeGradient)
    smode = DerivativeMode::ReverseModePrimal;
  (void)gutils->getReturnDiffeType(&call, nullptr, &shadowReturnUsed, smode);

  bool useConstantFallback =
      gutils->isConstantInstruction(&call) &&
      (gutils->isConstantValue(&call) || !shadowReturnUsed);
  if (useConstantFallback && gutils->mode != DerivativeMode::ForwardMode &&
      gutils->mode != DerivativeMode::ForwardModeError) {

    // if there is an escaping allocation, which is deduced needed in
    // reverse pass, we need to do the recursive procedure to perform the
    // free.
    bool escapingNeededAllocation = false;

    // First, some calls may be marked, non escaping. If that's the case, we
    // can avoid unnecessary work.
    if (!isNoEscapingAllocation(&call)) {

      // If the function being called has a definition, check if any of the
      // subcalls can allocate.
      if (auto F = getFunctionFromCall(&call)) {
        SmallVector<Function *, 1> todo = {F};
        SmallPtrSet<Function *, 1> done;
        bool seenAllocation = false;
        while (todo.size() && !seenAllocation) {
          auto cur = todo.pop_back_val();
          if (done.count(cur))
            continue;
          done.insert(cur);
          // assume empty functions allocate.
          if (cur->empty()) {
            // unless they are marked
            if (isNoEscapingAllocation(cur))
              continue;
            seenAllocation = true;
            break;
          }
          auto UR = getGuaranteedUnreachable(cur);
          for (auto &BB : *cur) {
            if (UR.count(&BB))
              continue;
            for (auto &I : BB)
              if (auto CB = dyn_cast<CallBase>(&I)) {
                if (isNoEscapingAllocation(CB))
                  continue;
                if (isAllocationCall(CB, gutils->TLI)) {
                  seenAllocation = true;
                  goto finish;
                }
                if (auto F = getFunctionFromCall(CB)) {
                  todo.push_back(F);
                  continue;
                }
                // Conservatively assume indirect functions allocate.
                seenAllocation = true;
                goto finish;
              }
          }
        finish:;
          if (!seenAllocation)
            goto doneEscapeCheck;
        }

        // Next, test if any allocation could be stored into one of the
        // arguments.
        for (unsigned i = 0; i < call.arg_size(); ++i) {
          Value *a = call.getOperand(i);

          if (EnzymeJuliaAddrLoad && isSpecialPtr(a->getType()))
            continue;

          if (!gutils->TR.anyPointer(a))
            continue;

          const auto &vd = gutils->TR.query(a);

          if (!vd[{-1, -1}].isPossiblePointer())
            continue;

          if (isReadOnly(&call, i))
            continue;

          // An allocation could only be needed in the reverse pass if it
          // escapes into an argument. However, is the parameter by which it
          // escapes could capture the pointer, the rest of Enzyme's caching
          // mechanisms cannot assume that the allocation itself is
          // reloadable, since it may have been captured and overwritten
          // elsewhere.
          // TODO: this justification will need revisiting in the future as
          // the caching algorithm becomes increasingly sophisticated.
          if (!isNoCapture(&call, i))
            continue;

          escapingNeededAllocation = true;
          goto doneEscapeCheck;
          break;
        }

        // Finally, test if the return is a potential pointer, and needed for
        // the reverse pass.
        if (EnzymeGlobalActivity) {
          escapingNeededAllocation = true;
          goto doneEscapeCheck;
        }

        // Not a pointer
        if (!gutils->TR.anyPointer(&call)) {
          goto doneEscapeCheck;
        }
        // GC'd pointer, not needed to be explicitly free'd
        if (EnzymeJuliaAddrLoad && isSpecialPtr(call.getType())) {
          goto doneEscapeCheck;
        }

        std::map<UsageKey, bool> CacheResults =
            gutils->populateSeenFromKnownRecompute();
        // to avoid an infinite loop, we assume this is needed by
        // marking the query that led us.
        if (val)
          CacheResults[UsageKey(val, qtype)] = true;

        auto found = gutils->knownRecomputeHeuristic.find(&call);
        if (found != gutils->knownRecomputeHeuristic.end()) {
          if (!found->second) {
            CacheResults.erase(UsageKey(&call, QueryType::Primal));
            escapingNeededAllocation =
                DifferentialUseAnalysis::is_value_needed_in_reverse<
                    QueryType::Primal>(gutils, &call,
                                       DerivativeMode::ReverseModeGradient,
                                       CacheResults, gutils->notForAnalysis);
          }
        } else {
          escapingNeededAllocation =
              DifferentialUseAnalysis::is_value_needed_in_reverse<
                  QueryType::Primal>(gutils, &call,
                                     DerivativeMode::ReverseModeGradient,
                                     CacheResults, gutils->notForAnalysis);
        }
      }
    }

  doneEscapeCheck:;
    if (escapingNeededAllocation)
      useConstantFallback = false;
  }
  return useConstantFallback;
}

namespace DifferentialUseAnalysis {

bool checkLoopyReductionPHI(const GradientUtils *gutils,
                            const llvm::PHINode *P0,
                            const llvm::Value *incomingVal) {
  using namespace llvm;
  if (!gutils->OrigLI)
    return false;
  auto L = gutils->OrigLI->getLoopFor(P0->getParent());
  if (!L || L->getHeader() != P0->getParent())
    return false;
  BasicBlock *preheader = L->getLoopPreheader();
  if (!preheader)
    return false;
  Value *Pstart = P0->getIncomingValueForBlock(preheader);
  while (auto phi = dyn_cast_or_null<PHINode>(Pstart)) {
    if (phi->getNumIncomingValues() == 1)
      Pstart = phi->getIncomingValue(0);
    else
      break;
  }
  if (Pstart != incomingVal &&
      P0->getIncomingValueForBlock(preheader) != incomingVal)
    return false;

  SmallVector<const Instruction *, 4> activeUses;
  for (auto u : P0->users()) {
    if (auto I = dyn_cast<Instruction>(u)) {
      if (!gutils->isConstantInstruction(const_cast<Instruction *>(I))) {
        activeUses.push_back(I);
      }
    }
  }
  if (activeUses.size() != 1)
    return false;
  const Instruction *userInst = activeUses[0];
  bool isLoopyReduction = false;
  if (auto BO = dyn_cast<BinaryOperator>(userInst)) {
    if (BO->getOpcode() == Instruction::FDiv && BO->getOperand(0) == P0 &&
        !gutils->isConstantValue(const_cast<BinaryOperator *>(BO))) {
      isLoopyReduction = true;
    }
  }
  // A select reduction (e.g. a running max) is differentiated through the
  // index of the last selecting iteration and never reads the start value's
  // primal, so only the division form needs it.
  if (!isLoopyReduction)
    return false;

  SmallVector<BasicBlock *, 1> Latches;
  L->getLoopLatches(Latches);
  for (auto Latch : Latches) {
    if (userInst != P0->getIncomingValueForBlock(Latch)) {
      return false;
    }
  }
  SmallVector<BasicBlock *, 2> exitBlocks;
  L->getExitBlocks(exitBlocks);
  if (exitBlocks.size() != 1)
    return false;

  return true;
}

bool isBackedgeOfNonRecomputableLoopPHI(const GradientUtils *gutils,
                                        const llvm::Instruction *user,
                                        const llvm::Value *val) {
  auto P = dyn_cast<PHINode>(user);
  auto I = dyn_cast<Instruction>(val);
  if (!P || !I)
    return false;
  auto L = gutils->OrigLI->getLoopFor(P->getParent());
  if (!L || L->getHeader() != P->getParent() || !L->contains(I))
    return false;
  return !gutils->legalRecompute(P, ValueToValueMapTy(), nullptr);
}

void pushLoopyPHIPreheader(const GradientUtils *gutils, llvm::Value *V,
                           llvm::SetVector<llvm::Value *> &Intermediates,
                           std::deque<llvm::Value *> &todo) {
  using namespace llvm;
  if (auto P0 = dyn_cast<PHINode>(V)) {
    if (!gutils->OrigLI)
      return;
    auto L = gutils->OrigLI->getLoopFor(P0->getParent());
    if (!L || L->getHeader() != P0->getParent())
      return;
    BasicBlock *preheader = L->getLoopPreheader();
    if (!preheader)
      return;
    Value *Pstart = P0->getIncomingValueForBlock(preheader);
    if (!Pstart)
      return;
    SmallVector<const Instruction *, 4> activeUses;
    for (auto u : P0->users()) {
      if (auto I = dyn_cast<Instruction>(u)) {
        if (!gutils->isConstantInstruction(const_cast<Instruction *>(I))) {
          activeUses.push_back(I);
        }
      }
    }
    if (activeUses.size() != 1)
      return;
    const Instruction *userInst = activeUses[0];
    bool isLoopyReduction = false;
    if (auto BO = dyn_cast<BinaryOperator>(userInst)) {
      if (BO->getOpcode() == Instruction::FDiv && BO->getOperand(0) == P0 &&
          !gutils->isConstantValue(const_cast<BinaryOperator *>(BO))) {
        isLoopyReduction = true;
      }
    }
    if (!isLoopyReduction)
      return;

    SmallVector<BasicBlock *, 1> Latches;
    L->getLoopLatches(Latches);
    for (auto Latch : Latches) {
      if (userInst != P0->getIncomingValueForBlock(Latch)) {
        return;
      }
    }
    SmallVector<BasicBlock *, 2> exitBlocks;
    L->getExitBlocks(exitBlocks);
    if (exitBlocks.size() != 1)
      return;

    while (Pstart) {
      // Constants and arguments are always available in the reverse pass, and
      // thus need not be added to the recompute graph (which only contains
      // instructions).
      if (!isa<Instruction>(Pstart))
        break;
      Intermediates.insert(Pstart);
      todo.push_back(Pstart);
      if (auto phi = dyn_cast<PHINode>(Pstart)) {
        if (phi->getNumIncomingValues() == 1)
          Pstart = phi->getIncomingValue(0);
        else
          break;
      } else
        break;
    }
  }
}

bool is_blas_return_needed_in_reverse(const GradientUtils *gutils,
                                      const CallInst *CI, DerivativeMode mode) {
  // Forward mode keeps no value for later.
  if (mode == DerivativeMode::ForwardMode ||
      mode == DerivativeMode::ForwardModeError)
    return false;
  if (CI->getType()->isVoidTy())
    return false;
  auto blasMetaData =
      extractBLAS(getFuncNameFromCall(const_cast<CallInst *>(CI)));
  if (!blasMetaData)
    return false;
  if (gutils->isConstantInstruction(const_cast<CallInst *>(CI)))
    return false;
  BlasInfo blas = *blasMetaData;
#define BLAS_RETURN_DIFF_USE
#include "BlasDiffUse.inc"
#undef BLAS_RETURN_DIFF_USE
  return false;
}

} // namespace DifferentialUseAnalysis
