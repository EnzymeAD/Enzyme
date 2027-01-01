//===- Expansion.cpp - floating-point expansions over FP32 ----------------===//
//
//                             Enzyme Project
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Expansion.h"
#include "Core/FPCore.h"
#include "Support/Diagnostics.h"
#include "Support/Options.h"
#include "Support/Utils.h"
#include "Targets/Target.h"
#include "Techniques/Precision/ExpansionModel.h"
#include "Techniques/Precision/ExpansionOps.h"
#include "Techniques/Precision/FormatMap.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Config/llvm-config.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Intrinsics.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Type.h"
#include "llvm/Support/raw_ostream.h"

#include <optional>
#include <string>
#include <utility>

using namespace llvm;

namespace poseidon {

namespace {

// The two components of a two-component expansion, the routines' pair.
struct PairValue {
  Value *hi;
  Value *lo;
};

// The arithmetic the routines of ExpansionRoutines.h are
// emitted with.
struct IRArith {
  using F32 = Value *;
  using F64 = Value *;
  using Bool = Value *;
  using Pair = PairValue;

  IRBuilder<> &B;

  Value *add(Value *a, Value *b, const char *name) {
    return B.CreateFAdd(a, b, name);
  }
  Value *sub(Value *a, Value *b, const char *name) {
    return B.CreateFSub(a, b, name);
  }
  Value *mul(Value *a, Value *b, const char *name) {
    return B.CreateFMul(a, b, name);
  }
  Value *div(Value *a, Value *b, const char *name) {
    return B.CreateFDiv(a, b, name);
  }
  Value *neg(Value *a, const char *name) { return B.CreateFNeg(a, name); }
  Value *fma(Value *a, Value *b, Value *c, const char *name) {
    return B.CreateIntrinsic(Intrinsic::fma, {B.getFloatTy()}, {a, b, c}, {},
                             name);
  }
  Value *sqrt(Value *a, const char *name) {
    return B.CreateIntrinsic(Intrinsic::sqrt, {B.getFloatTy()}, {a}, {}, name);
  }
  Value *fmaCall(Value *a, Value *b, Value *c, const char *name) {
    return B.CreateCall(declaration(Intrinsic::fma), {a, b, c}, name);
  }
  Value *sqrtCall(Value *a, const char *name) {
    return B.CreateCall(declaration(Intrinsic::sqrt), {a}, name);
  }
  Value *constant(double v) { return ConstantFP::get(B.getFloatTy(), v); }
  Value *equal(Value *a, Value *b, const char *name) {
    return B.CreateFCmpOEQ(a, b, name);
  }
  Value *both(Value *a, Value *b, const char *name) {
    return B.CreateAnd(a, b, name);
  }
  Value *select(Value *c, Value *t, Value *f, const char *name) {
    return B.CreateSelect(c, t, f, name);
  }
  Value *truncate(Value *v, const char *name) {
    return B.CreateFPTrunc(v, B.getFloatTy(), name);
  }
  Value *extend(Value *v, const char *name) {
    return B.CreateFPExt(v, B.getDoubleTy(), name);
  }

  Function *declaration(Intrinsic::ID id) {
    Module *M = B.GetInsertBlock()->getParent()->getParent();
    return Intrinsic::getOrInsertDeclaration(M, id, {B.getFloatTy()});
  }
};

// The emitter's expansions, for ExpansionOps.
struct IRExpansions {
  using Expansion = ExpansionValue;
  static unsigned size(const ExpansionValue &v) { return v.n(); }
  static Value *const *components(const ExpansionValue &v) {
    return v.x.data();
  }
  static Value **components(ExpansionValue &v) { return v.x.data(); }
  static ExpansionValue sized(unsigned n) {
    ExpansionValue r;
    r.x.resize(n);
    return r;
  }
};

using Ops = ExpansionOps<IRArith, IRExpansions>;

} // namespace

static Ops ops(IRBuilder<> &B) { return Ops(IRArith{B}); }

// The metadata on the FP64 restore of a pair, which a Dekker split recovers
// exactly.
static constexpr StringLiteral kPairJoin = "poseidon.pair.join";
// The metadata on the widened high component such a restore adds: passes may
// swap the operands of an addition.
static constexpr StringLiteral kPairHigh = "poseidon.pair.high";

// Only the component counts whose routines are transcribed exist.
static void checkComponents(unsigned n) {
  assert(n >= 2 && n <= 4 && "an FP32 expansion has 2, 3 or 4 components");
}

ExpansionValue emitExpansionAdd(IRBuilder<> &B, const ExpansionValue &a,
                                const ExpansionValue &b) {
  return ops(B).add(a, b);
}

ExpansionValue emitExpansionSub(IRBuilder<> &B, const ExpansionValue &a,
                                const ExpansionValue &b) {
  return ops(B).sub(a, b);
}

ExpansionValue emitExpansionMul(IRBuilder<> &B, const ExpansionValue &a,
                                const ExpansionValue &b) {
  return ops(B).mul(a, b);
}

ExpansionValue emitExpansionSqr(IRBuilder<> &B, const ExpansionValue &a) {
  return ops(B).sqr(a);
}

ExpansionValue emitExpansionDiv(IRBuilder<> &B, const ExpansionValue &a,
                                const ExpansionValue &b) {
  return ops(B).div(a, b);
}

ExpansionValue emitExpansionSqrt(IRBuilder<> &B, const ExpansionValue &a) {
  return ops(B).sqrt(a);
}

ExpansionValue emitExpansionNeg(IRBuilder<> &B, const ExpansionValue &a) {
  return ops(B).neg(a);
}

ExpansionValue emitExpansionFMA(IRBuilder<> &B, const ExpansionValue &a,
                                const ExpansionValue &b,
                                const ExpansionValue &c) {
  return ops(B).fma(a, b, c);
}

ExpansionValue emitExpansionFMASqr(IRBuilder<> &B, const ExpansionValue &a,
                                   const ExpansionValue &c) {
  return ops(B).fmaSqr(a, c);
}

ExpansionValue emitToExpansion(IRBuilder<> &B, Value *fpval, unsigned n) {
  checkComponents(n);
  const bool f32 = fpval->getType()->isFloatTy();
  assert((f32 || fpval->getType()->isDoubleTy()) &&
         "emitToExpansion: only f32/f64 sources");
  return f32 ? ops(B).fromF32(fpval, n) : ops(B).fromF64(fpval, n);
}

Value *emitExpansionToFP(IRBuilder<> &B, const ExpansionValue &v,
                         Type *targetTy) {
  if (targetTy->isFloatTy())
    return ops(B).toF32(v);
  assert(targetTy->isDoubleTy() && "emitExpansionToFP: only f32/f64 targets");
  Value *joined = ops(B).toF64(v);
  if (v.n() != 2)
    return joined;
  // foldExpansionRoundtrip folds only tagged restores.
  if (auto *I = dyn_cast<Instruction>(joined)) {
    MDNode *Tag = MDNode::get(I->getContext(), {});
    I->setMetadata(kPairJoin, Tag);
    if (auto *High = dyn_cast<Instruction>(I->getOperand(0)))
      High->setMetadata(kPairHigh, Tag);
  }
  return joined;
}

void DekkerSplit::replaceWith(Value *hiV, Value *loV) {
  hi->replaceAllUsesWith(hiV);
  lo->replaceAllUsesWith(loV);
  lo->eraseFromParent();
  los->eraseFromParent();
  hib->eraseFromParent();
  hi->eraseFromParent();
}

bool comparesToZero(const Use &U) {
  if (auto *FT = dyn_cast<FPTruncInst>(U.getUser()))
    return FT->getType()->isFloatTy() && !FT->use_empty() &&
           all_of(FT->uses(), comparesToZero);
  auto *C = dyn_cast<FCmpInst>(U.getUser());
  auto *Other =
      C ? dyn_cast<ConstantFP>(C->getOperand(1 - U.getOperandNo())) : nullptr;
  return Other && Other->isZero();
}

bool matchDekkerSplits(Value *V, bool allowZeroCompare,
                       SmallVectorImpl<DekkerSplit> &splits) {
  splits.clear();
  SmallVector<FPTruncInst *, 4> his;
  SmallVector<BinaryOperator *, 4> loss;
  for (Use &U : V->uses()) {
    if (allowZeroCompare && comparesToZero(U))
      continue;
    auto *FT = dyn_cast<FPTruncInst>(U.getUser());
    auto *BO = dyn_cast<BinaryOperator>(U.getUser());
    if (FT && FT->getType()->isFloatTy())
      his.push_back(FT);
    else if (BO && BO->getOpcode() == Instruction::FSub &&
             BO->getOperand(0) == V && BO->getType()->isDoubleTy())
      loss.push_back(BO);
    else
      return false;
  }
  if (his.empty() || his.size() != loss.size())
    return false;
  SmallPtrSet<FPTruncInst *, 4> paired;
  for (BinaryOperator *los : loss) {
    auto *hib = dyn_cast<FPExtInst>(los->getOperand(1));
    if (!hib || !hib->hasOneUse() || !los->hasOneUse())
      return false;
    auto *hi = dyn_cast<FPTruncInst>(hib->getOperand(0));
    auto *lo = dyn_cast<FPTruncInst>(*los->user_begin());
    if (!hi || !is_contained(his, hi) || !paired.insert(hi).second || !lo ||
        !lo->getType()->isFloatTy())
      return false;
    splits.push_back({hi, lo, hib, los});
  }
  return true;
}

bool isExpansionJoin(const Instruction &I, Value *&Hi, Value *&Lo) {
  if (!I.getMetadata(kPairJoin))
    return false;
  auto *WideHi = dyn_cast<FPExtInst>(I.getOperand(0));
  auto *WideLo = dyn_cast<FPExtInst>(I.getOperand(1));
  if (!WideHi || !WideLo)
    return false;
  if (!WideHi->getMetadata(kPairHigh))
    std::swap(WideHi, WideLo);
  if (!WideHi->getMetadata(kPairHigh) || WideLo->getMetadata(kPairHigh))
    return false;
  Hi = WideHi->getOperand(0);
  Lo = WideLo->getOperand(0);
  return Hi->getType()->isFloatTy() && Lo->getType()->isFloatTy();
}

// The fold hands on the components themselves; the roundtrip would first round
// hi + lo to FP64. Only joins tagged by emitExpansionToFP are folded.
bool foldExpansionRoundtrip(Function &F,
                            SmallVectorImpl<Value *> *foldedComponents,
                            bool print) {
  SmallVector<Instruction *> joins;
  for (Instruction &I : instructions(F))
    if (I.getMetadata(kPairJoin))
      joins.push_back(&I);

  bool changed = false;
  for (Instruction *J : joins) {
    Value *hiComponent = nullptr, *loComponent = nullptr;
    if (!isExpansionJoin(*J, hiComponent, loComponent))
      continue;
    auto *ehi = cast<FPExtInst>(J->getOperand(0));
    auto *elo = cast<FPExtInst>(J->getOperand(1));
    SmallVector<DekkerSplit, 1> splits;
    if (!matchDekkerSplits(J, /*allowZeroCompare=*/false, splits) ||
        splits.size() != 1)
      continue;

    splits.front().replaceWith(hiComponent, loComponent);
    if (foldedComponents) {
      foldedComponents->push_back(hiComponent);
      foldedComponents->push_back(loComponent);
    }
    if (J->use_empty()) {
      J->eraseFromParent();
      if (ehi->use_empty())
        ehi->eraseFromParent();
      if (elo->use_empty())
        elo->eraseFromParent();
    }
    changed = true;
  }
  if (changed && print)
    llvm::errs()
        << "[poseidon] folded df64 join/split roundtrips at the staging "
           "boundary in "
        << F.getName() << '\n';
  return changed;
}

namespace {

// A loop-carried incoming of the component phis `phis`, resolved once the
// subgraph is converted: the accumulator phi and the accumulation feeding it
// are mutually dependent, and resolving the back edge eagerly would collapse
// the phi to a single double.
struct DeferredPhiIn {
  SmallVector<PHINode *, 4> phis;
  Value *incoming;
  BasicBlock *block;
};

} // namespace

// In insertion order: the restores of the replaced values are emitted by
// iterating it, and several can share one insertion point.
using ExpansionMap = MapVector<Value *, ExpansionValue>;

// The name of component c of a carried phi of n components.
static const char *componentPhiName(unsigned n, unsigned c) {
  if (n == 2)
    return c == 0 ? "pair.phi.hi" : "pair.phi.lo";
  return "expansion.phi";
}

// The phi `phi` carried as n component phis, recorded in `expansionMap`; an
// incoming not converted yet is a loop back edge, left in `deferred`.
static ExpansionValue expandPhi(IRBuilder<> &B, PHINode *phi, unsigned n,
                                ExpansionMap &expansionMap,
                                SmallVectorImpl<DeferredPhiIn> &deferred) {
  IRBuilder<> phiB(phi);
  unsigned nIn = phi->getNumIncomingValues();
  ExpansionValue result;
  SmallVector<PHINode *, 4> phis;
  for (unsigned c = 0; c < n; ++c) {
    PHINode *component =
        phiB.CreatePHI(B.getFloatTy(), nIn, componentPhiName(n, c));
    phis.push_back(component);
    result.x.push_back(component);
  }
  expansionMap[phi] = result;
  for (unsigned i = 0; i < nIn; ++i) {
    Value *in = phi->getIncomingValue(i);
    BasicBlock *inBB = phi->getIncomingBlock(i);
    if (auto jt = expansionMap.find(in); jt != expansionMap.end()) {
      for (unsigned c = 0; c < n; ++c)
        phis[c]->addIncoming(jt->second.x[c], inBB);
    } else if (isa<ConstantFP>(in)) {
      ExpansionValue inExpansion = emitToExpansion(B, in, n);
      for (unsigned c = 0; c < n; ++c)
        phis[c]->addIncoming(inExpansion.x[c], inBB);
    } else {
      deferred.push_back({phis, in, inBB});
    }
  }
  return result;
}

// The expansion of `op`: its converted value, a carried phi, or the split of a
// constant or of a value from outside the subgraph.
static ExpansionValue
getOrSplitOperand(IRBuilder<> &B, Value *op, unsigned n,
                  ExpansionMap &expansionMap,
                  SmallVectorImpl<DeferredPhiIn> &deferred) {
  if (auto it = expansionMap.find(op); it != expansionMap.end())
    return it->second;
  if (auto *phi = dyn_cast<PHINode>(op))
    return expandPhi(B, phi, n, expansionMap, deferred);
  return emitToExpansion(B, op, n);
}

// I as an n-component expansion, or none for an operation without a routine.
// A wider expansion converts an operand repeated in I once and squares a
// product of it; a pair converts each read and multiplies.
static ExpansionValue
emitExpansionForInstruction(IRBuilder<> &B, Instruction *I, unsigned n,
                            ExpansionMap &expansionMap,
                            SmallVectorImpl<DeferredPhiIn> &deferred) {
  auto operand = [&](Value *op) {
    return getOrSplitOperand(B, op, n, expansionMap, deferred);
  };
  const bool shareRepeated = n != 2;
  unsigned opcode = I->getOpcode();

  if (auto *BO = dyn_cast<BinaryOperator>(I)) {
    const bool sameOperand =
        shareRepeated && BO->getOperand(0) == BO->getOperand(1);
    ExpansionValue lhs = operand(BO->getOperand(0));
    ExpansionValue rhs = sameOperand ? lhs : operand(BO->getOperand(1));
    switch (opcode) {
    case Instruction::FAdd:
      return emitExpansionAdd(B, lhs, rhs);
    case Instruction::FSub:
      return emitExpansionSub(B, lhs, rhs);
    case Instruction::FMul:
      return sameOperand ? emitExpansionSqr(B, lhs)
                         : emitExpansionMul(B, lhs, rhs);
    case Instruction::FDiv:
      return emitExpansionDiv(B, lhs, rhs);
    default:
      break;
    }
  }

  if (isa<UnaryOperator>(I) && opcode == Instruction::FNeg) {
    ExpansionValue x = operand(I->getOperand(0));
    return emitExpansionNeg(B, x);
  }

  if (auto *CI = dyn_cast<CallInst>(I)) {
    if (!CI->getCalledFunction())
      return ExpansionValue{};

    const std::string name = fpcoreName(*CI);

    if (name == "sqrt") {
      ExpansionValue x = operand(CI->getArgOperand(0));
      return emitExpansionSqrt(B, x);
    }
    if (name == "fma") {
      const bool sameFactor =
          shareRepeated && CI->getArgOperand(0) == CI->getArgOperand(1);
      ExpansionValue a = operand(CI->getArgOperand(0));
      ExpansionValue b = sameFactor ? a : operand(CI->getArgOperand(1));
      ExpansionValue c = operand(CI->getArgOperand(2));
      return sameFactor ? emitExpansionFMASqr(B, a, c)
                        : emitExpansionFMA(B, a, b, c);
    }
  }

  return ExpansionValue{};
}

Value *restoreOutside(Instruction *I, function_ref<bool(Instruction *)> inside,
                      function_ref<Value *(IRBuilder<> &)> restore) {
  SmallVector<Use *, 4> outside;
  for (Use &U : I->uses()) {
    auto *userI = dyn_cast<Instruction>(U.getUser());
    if (!userI || !inside(userI))
      outside.push_back(&U);
  }
  if (outside.empty())
    return nullptr;
  IRBuilder<> RestoreB =
      builderAt(I->getParent(), std::next(BasicBlock::iterator(I)));
  Value *restored = restore(RestoreB);
  assert(restored->getType() == I->getType() &&
         "a restore has the type of the value it restores");
  for (Use *U : outside)
    U->set(restored);
  return restored;
}

void testOperandsForZeroIn(ArrayRef<Instruction *> changed, Type *Ty) {
  const SmallPtrSet<const Value *, 16> inside(changed.begin(), changed.end());
  SetVector<Value *> operands;
  for (Instruction *I : changed)
    for (Value *operand : I->operands())
      if (operand->getType()->isFloatingPointTy() && !isa<Constant>(operand) &&
          !inside.contains(operand))
        operands.insert(operand);
  std::optional<DominatorTree> DT;
  for (Value *operand : operands) {
    SmallVector<Use *, 2> tests;
    SmallPtrSet<const Use *, 8> readers;
    for (Use &U : operand->uses())
      if (inside.contains(U.getUser()))
        readers.insert(&U);
      else if (isa<FCmpInst>(U.getUser()) && comparesToZero(U))
        tests.push_back(&U);
    for (Use *U : tests) {
      auto *cmp = cast<FCmpInst>(U->getUser());
      if (!DT)
        DT.emplace(*cmp->getFunction());
      SmallVector<Use *, 2> guards;
      for (Use &result : cmp->uses())
        if (onlyGuards(result, readers, *DT))
          guards.push_back(&result);
      if (guards.empty())
        continue;
      auto *guarding = cmp;
      if (guards.size() < cmp->getNumUses()) {
        guarding = cast<FCmpInst>(cmp->clone());
        guarding->insertBefore(cmp->getIterator());
        for (Use *guard : guards)
          guard->set(guarding);
      }
      const unsigned i = U->getOperandNo();
      guarding->setOperand(1 - i, ConstantFP::getZero(Ty));
      guarding->setOperand(i, IRBuilder<>(guarding).CreateFPTrunc(
                                  operand, Ty, "poseidon.fpcast"));
    }
  }
}

// Gives every use of a converted instruction outside the conversion the
// instruction's restore, recorded in `restoredValues` if given.
static void restoreExternalUses(ExpansionMap &expansionMap,
                                const SmallPtrSetImpl<Instruction *> &changed,
                                DenseMap<Value *, Value *> *restoredValues) {
  for (auto &KV : expansionMap) {
    auto *I = dyn_cast<Instruction>(KV.first);
    if (!I || !changed.count(I))
      continue;
    const ExpansionValue &v = KV.second;
    Value *restored = restoreOutside(
        I,
        [&](Instruction *U) {
          return expansionMap.count(U) && changed.count(U);
        },
        [&](IRBuilder<> &B) { return emitExpansionToFP(B, v, I->getType()); });
    if (restored && restoredValues)
      (*restoredValues)[I] = restored;
  }
}

// The carried FP64 phis that stay beside their components: a reader outside
// the conversion may get from them a value that was neither converted nor is
// held exactly by n components.
static SetVector<PHINode *> phisToKeep(const ExpansionMap &expansionMap,
                                       unsigned n) {
  auto isExact = [&](Value *in) {
    if (auto *C = dyn_cast<ConstantFP>(in)) {
      const double v = C->getValueAPF().convertToDouble();
      return expansionToF64(expansionFromF64(v, n)) == v;
    }
    return expansionMap.count(in) != 0;
  };
  SetVector<PHINode *> kept;
  for (auto &[val, v] : expansionMap) {
    auto *phi = dyn_cast<PHINode>(val);
    if (!phi || !phi->getType()->isDoubleTy() ||
        all_of(phi->users(), [&](User *U) { return expansionMap.count(U); }))
      continue;
    // The phis the reader's value may come through, all of them carried.
    SetVector<PHINode *> sources;
    sources.insert(phi);
    bool exact = true;
    for (size_t i = 0; i < sources.size(); ++i)
      for (Value *in : sources[i]->incoming_values()) {
        exact &= isExact(in);
        if (auto *source = dyn_cast<PHINode>(in))
          sources.insert(source);
      }
    if (!exact)
      kept.insert(sources.begin(), sources.end());
  }
  return kept;
}

// Replaces each other FP64 phi carried as an expansion by one restore of its
// components: restoring it per use would collapse the expansion every
// iteration.
static void restoreCarriedPhis(ExpansionMap &expansionMap,
                               const SetVector<PHINode *> &kept,
                               DenseMap<Value *, Value *> *restoredValues) {
  SmallVector<PHINode *, 8> carriedPhis;
  for (auto &[val, v] : expansionMap)
    if (auto *phi = dyn_cast<PHINode>(val))
      if (!v.x.empty() && phi->getType()->isDoubleTy() && !kept.contains(phi))
        carriedPhis.push_back(phi);
  for (PHINode *phi : carriedPhis) {
    // NOLINTNEXTLINE(enzyme-first-non-phi): ahead of the debug records
    BasicBlock::iterator at = phi->getParent()->getFirstNonPHIIt();
    IRBuilder<> RB = builderAt(phi->getParent(), at);
    Value *restored = emitExpansionToFP(RB, expansionMap[phi], phi->getType());
    phi->replaceAllUsesWith(restored);
    if (restoredValues)
      (*restoredValues)[phi] = restored;
  }
  for (PHINode *phi : carriedPhis)
    phi->eraseFromParent();
}

void applyExpansion(unsigned n, ArrayRef<Instruction *> instsToChange,
                    DenseMap<Value *, Value *> *restoredValues,
                    SmallVectorImpl<Value *> *components, bool print) {
  checkComponents(n);
  SmallPtrSet<Instruction *, 8> changed(instsToChange.begin(),
                                        instsToChange.end());
  ExpansionMap expansionMap;
  SmallVector<DeferredPhiIn, 16> deferred;

  // The emitted operations carry no fast-math flags, whatever the replaced
  // instruction had: an error-free transformation is exact only when every
  // operation is rounded as written.
  for (Instruction *I : instsToChange) {
    IRBuilder<> B(I);
    ExpansionValue v =
        emitExpansionForInstruction(B, I, n, expansionMap, deferred);
    if (v.x.empty()) {
      if (print)
        llvm::errs() << "[poseidon] expansion: unsupported instruction, "
                        "skipping: "
                     << *I << '\n';
      continue;
    }
    expansionMap[I] = v;
    if (components)
      components->append(v.x.begin(), v.x.end());
  }

  // Resolving one back-edge incoming may carry a nested phi, which defers
  // another.
  while (!deferred.empty()) {
    DeferredPhiIn d = deferred.pop_back_val();
    // A phi has one value per block, however many edges lead from it.
    if (int i = d.phis.front()->getBasicBlockIndex(d.block); i >= 0) {
      for (PHINode *phi : d.phis)
        phi->addIncoming(phi->getIncomingValue(i), d.block);
      continue;
    }
    IRBuilder<> predB(d.block->getTerminator());
    ExpansionValue inExpansion =
        getOrSplitOperand(predB, d.incoming, n, expansionMap, deferred);
    for (unsigned c = 0; c < n; ++c)
      d.phis[c]->addIncoming(inExpansion.x[c], d.block);
  }

  SmallVector<Instruction *, 8> expanded;
  copy_if(instsToChange, std::back_inserter(expanded),
          [&](Instruction *I) { return expansionMap.count(I); });
  if (!expanded.empty())
    testOperandsForZeroIn(expanded,
                          Type::getFloatTy(expanded.front()->getContext()));

  const SetVector<PHINode *> kept = phisToKeep(expansionMap, n);
  restoreExternalUses(expansionMap, changed, restoredValues);
  for (Instruction *I : reverse(instsToChange)) {
    if (!expansionMap.count(I))
      continue;
    if (!I->use_empty()) {
      assert(restoredValues && restoredValues->count(I) &&
             "every reader of an expanded instruction is expanded or reads "
             "its restore");
      I->replaceAllUsesWith((*restoredValues)[I]);
    }
    I->eraseFromParent();
  }
  restoreCarriedPhis(expansionMap, kept, restoredValues);
}

#if LLVM_VERSION_MAJOR < 24
// Before LLVM 24 fast contraction and fast-math attributes also reach
// operations without flags, so expansion code is not rounded as written there:
// why for F, if so.
static std::optional<std::string> fastFPReason(const Function &F) {
  SmallVector<StringRef, 4> attrs;
#if LLVM_VERSION_MAJOR < 22
  attrs.append({"unsafe-fp-math", "approx-func-fp-math"}); // read up to LLVM 21
#endif
#if LLVM_VERSION_MAJOR < 23
  attrs.append({"no-nans-fp-math", "no-infs-fp-math"}); // read up to LLVM 22
#endif
  for (StringRef attr : attrs)
    if (F.getFnAttribute(attr).getValueAsString() == "true")
      return ("the function carries \"" + attr +
              "\"=\"true\", which this LLVM applies to every floating-point "
              "operation of the function, with fast-math flags or without")
          .str();
  for (const Instruction &I : instructions(F))
    if (isa<FPMathOperator>(I) && I.getFastMathFlags().allowContract()) {
      const auto *CI = dyn_cast<CallInst>(&I);
      const Function *callee = CI ? CI->getCalledFunction() : nullptr;
      return ("its floating-point operations carry 'contract' (the first " +
              (callee ? callee->getName() : StringRef(I.getOpcodeName())) +
              "), as under -ffp-contract=fast or -ffast-math, with which this "
              "LLVM's code generator also fuses multiply-add pairs that carry "
              "no flag")
          .str();
    }
  return std::nullopt;
}
#endif

Expected<bool> expansionsRoundedAsWritten(const Options &O, Function &F,
                                          bool hasSubgraphs) {
  bool expansionSafe = true;
#if LLVM_VERSION_MAJOR < 24
  if (O.Candidates.EnablePrecision && O.Candidates.PrecisionExpansions &&
      Target::of(F).isDevice() && hasSubgraphs) {
    const std::optional<std::string> reason = fastFPReason(F);
    expansionSafe = !reason;
    if (reason) {
      diagnose(F,
               "floating-point expansions are not proposed: " + *reason +
                   "; compile with -ffp-contract=on or -ffp-contract=off, "
                   "without -ffast-math",
               DS_Warning);
      if (O.Model.StrictMode)
        return userError(F, "strict mode: site '" + F.getName() +
                                "': " + *reason +
                                "; floating-point expansions need "
                                "-ffp-contract=on or -ffp-contract=off");
    }
  }
#endif
  return expansionSafe;
}

} // namespace poseidon
