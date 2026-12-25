//===- RelativeError.cpp - first-order error of formats in a site ---------===//
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "RelativeError.h"
#include "Precision.h"
#include "Support/Diagnostics.h"
#include "Support/Utils.h"
#include "Targets/MathLibrary.h"
#include "Targets/Target.h"

#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/CFG.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Intrinsics.h"

#include <algorithm>
#include <cmath>

using namespace llvm;

namespace poseidon {

unsigned significandBits(NumberFormat f) {
  if (unsigned n = expansionComponents(f))
    return 24 * n;
  switch (f) {
  case NumberFormat::FP64:
    return 53;
  case NumberFormat::FP80:
    return 64;
  case NumberFormat::FP128:
    return 113;
  default:
    break;
  }
  const NumberFormatInfo &info = formatOf(f);
  assert(info.Semantics && "a format the pass rounds to has semantics");
  return APFloat::semanticsPrecision(info.Semantics());
}

// The format whose exponent range `f` has: an expansion's is its components'.
static const NumberFormatInfo &rangeFormat(NumberFormat f) {
  return expansionComponents(f) ? formatOf(NumberFormat::FP32) : formatOf(f);
}

bool overflowsIn(NumberFormat f, const FPNode &value) {
  const NumberFormatInfo &info = rangeFormat(f);
  std::optional<std::pair<double, double>> range = value.profiledRange();
  return range && info.Semantics &&
         std::max(std::fabs(range->first), std::fabs(range->second)) >
             APFloat::getLargest(info.Semantics()).convertToDouble();
}

// Whether `f` has its whole precision at the profiled magnitudes of `value`:
// where the last component of an expansion is in the normal range too.
static bool inNormalRange(NumberFormat f, const FPNode &value) {
  const NumberFormatInfo &info = rangeFormat(f);
  if (!info.Semantics)
    return true;
  const unsigned components = expansionComponents(f);
  const double normal = std::ldexp(
      APFloat::getSmallestNormalized(info.Semantics()).convertToDouble(),
      components ? 24 * (components - 1) : 0);
  std::optional<double> least = value.leastMagnitude();
  return value.profiledRange() && !overflowsIn(f, value) &&
         !(least && *least < normal);
}

bool holdsLiteral(NumberFormat f, const ConstantFP &C) {
  APFloat v = C.getValueAPF();
  bool inexact = false;
  v.convert(rangeFormat(f).LLVMType(C.getContext())->getFltSemantics(),
            APFloat::rmNearestTiesToEven, &inexact);
  return !inexact;
}

double relativeRoundingMoment(NumberFormat f, const FPNode &value) {
  if (!inNormalRange(f, value))
    return 1.0;
  double u = std::ldexp(1.0, -int(significandBits(f)));
  return u * u / 3.0;
}

double roundingCost(NumberFormat f, const FPNode &value, double sqSens,
                    double sqGrad, double sqSensSubnormal) {
  // An infinity is no error of first order, however little depends on `value`.
  if (overflowsIn(f, value))
    return std::numeric_limits<double>::infinity();
  const NumberFormatInfo &info = rangeFormat(f);
  double moment = relativeRoundingMoment(f, value);
  if (moment < 1.0 || !info.Semantics || !value.profiledRange())
    return moment * sqSens;
  const fltSemantics &sem = info.Semantics();
  double u = std::ldexp(1.0, -int(significandBits(f)));
  double least = APFloat::getSmallestNormalized(sem).convertToDouble();
  double lost = sqSens;
  if (!std::isnan(sqGrad))
    lost = std::min(lost, least * least * sqGrad);
  if (!std::isnan(sqSensSubnormal) &&
      least <= std::numeric_limits<float>::min())
    lost = std::min(lost, sqSensSubnormal +
                              (expansionComponents(f)
                                   // The first component alone holds the rest.
                                   ? std::ldexp(sqSens, -2 * 24)
                                   : 0.0));
  return u * u / 3.0 * sqSens + lost;
}

double roundingCost(NumberFormat f, const FPNode &value) {
  return roundingCost(f, value, value.sqSens, value.sqGrad,
                      value.sqSensSubnormal);
}

// How an operation uses its FP operand `i`: as a factor of a product or a
// quotient, whose relative error it passes on, as a term of a sum, whose
// error it passes on, or as a factor of the product an fma adds, which passes
// its relative error on to a term of a sum.
enum class OperandUse { Factor, Term, TermFactor, Other };
static OperandUse operandUse(const Instruction &I, unsigned i) {
  switch (I.getOpcode()) {
  case Instruction::FMul:
  case Instruction::FDiv:
  case Instruction::FNeg:
    return OperandUse::Factor;
  case Instruction::FAdd:
  case Instruction::FSub:
    return OperandUse::Term;
  default:
    break;
  }
  if (auto *II = dyn_cast<IntrinsicInst>(&I)) {
    switch (II->getIntrinsicID()) {
    case Intrinsic::fma:
    case Intrinsic::fmuladd:
      return i < 2 ? OperandUse::TermFactor : OperandUse::Term;
    case Intrinsic::sqrt:
    case Intrinsic::fabs:
    case Intrinsic::minnum:
    case Intrinsic::maxnum:
    case Intrinsic::copysign:
      return OperandUse::Factor;
    default:
      break;
    }
  }
  // A math library fma is the intrinsic's sum of a product; a call that
  // returns one of its operands or their square root passes a relative error
  // on unamplified.
  if (auto *CI = dyn_cast<CallInst>(&I))
    if (Function *callee = CI->getCalledFunction()) {
      StringRef name = callee->getName();
      if (name.ends_with("fma") || name.ends_with("fmaf"))
        return i < 2 ? OperandUse::TermFactor : OperandUse::Term;
      for (StringRef base : {"sqrt", "fabs", "fmin", "fmax", "copysign"})
        if (name.ends_with(base) || name.ends_with(base.str() + "f"))
          return OperandUse::Factor;
      // hypot moves by at most the relative error of an operand, and cos and
      // sin, whose slopes are at most 1, by at most the operand's error.
      StringRef fn = mathFunctionOf(name);
      if (fn == "hypot")
        return OperandUse::Factor;
      if (fn == "cos" || fn == "sin")
        return OperandUse::Term;
    }
  return OperandUse::Other;
}

// Whether `I` returns an operand, up to its sign: its result is an operand or
// its magnitude at every execution, and passes no other operand's error on.
static bool returnsOperand(const Instruction &I) {
  if (I.getOpcode() == Instruction::FNeg)
    return true;
  if (auto *II = dyn_cast<IntrinsicInst>(&I))
    return is_contained({Intrinsic::fabs, Intrinsic::minnum, Intrinsic::maxnum,
                         Intrinsic::copysign},
                        II->getIntrinsicID());
  if (auto *CI = dyn_cast<CallInst>(&I))
    if (Function *callee = CI->getCalledFunction())
      for (StringRef base : {"fabs", "fmin", "fmax", "copysign"})
        if (callee->getName().ends_with(base) ||
            callee->getName().ends_with(base.str() + "f"))
          return true;
  return false;
}

LoopInfo &ReadErrors::loops() {
  if (!LI) {
    DT.emplace(*G.F);
    LI.emplace(*DT);
  }
  return *LI;
}

// The object `Pointer` points into, however long the chain of its offsets.
static const Value *objectOf(const Value *Pointer) {
  return getUnderlyingObject(Pointer, /*MaxLookup=*/0);
}

const ReadErrors::Accesses &ReadErrors::accessesOf(const Value *Object) {
  if (Memory.empty()) {
    for (Instruction &I : instructions(*G.F)) {
      if (auto *Load = dyn_cast<LoadInst>(&I))
        Memory[objectOf(Load->getPointerOperand())].Loads.push_back(Load);
      else if (auto *Store = dyn_cast<StoreInst>(&I))
        Memory[objectOf(Store->getPointerOperand())].Writes.push_back(Store);
      else if (auto *RMW = dyn_cast<AtomicRMWInst>(&I))
        Memory[objectOf(RMW->getPointerOperand())].Writes.push_back(RMW);
      else if (auto *Set = dyn_cast<AnyMemIntrinsic>(&I))
        Memory[objectOf(Set->getRawDest())].Writes.push_back(Set);
    }
  }
  return Memory.find(Object)->second;
}

bool ReadErrors::variesIn(const Loop &L, const Value *V) {
  auto [It, New] = Varying.try_emplace(&L);
  SmallPtrSet<const Value *, 32> &Set = It->second;
  if (!New)
    return Set.contains(V);

  SmallVector<const Instruction *, 32> Work;
  auto add = [&](const Instruction *I) {
    if (Set.insert(I).second)
      Work.push_back(I);
  };
  for (const PHINode &P : L.getHeader()->phis())
    add(&P);
  for (const BasicBlock *BB : L.blocks())
    for (const Instruction &I : *BB)
      if (auto *Load = dyn_cast<LoadInst>(&I)) {
        if (any_of(accessesOf(objectOf(Load->getPointerOperand())).Writes,
                   [&](const Instruction *W) { return L.contains(W); }))
          add(Load);
      } else if (I.mayWriteToMemory()) {
        add(&I);
      }
  while (!Work.empty())
    for (const User *U : Work.pop_back_val()->users())
      if (auto *I = cast<Instruction>(U); L.contains(I))
        add(I);
  return Set.contains(V);
}

bool ReadErrors::addsUpIn(const Loop &L, Instruction *I) {
  // The values computed from the read. Memory that each iteration of `L` writes
  // elsewhere holds the results of all of them, and what comes from there is
  // told apart by the load it comes from.
  DenseMap<Instruction *, const LoadInst *> Seen;
  SmallVector<Instruction *, 16> Work;
  auto reach = [&](Instruction *V, const LoadInst *From) {
    auto [It, New] = Seen.try_emplace(V, From);
    if (!New && (It->second || !From))
      return;
    It->second = From;
    Work.push_back(V);
  };
  // Whether what `Load` reads reaches the value `Store` writes, both in `L`.
  auto feeds = [&](LoadInst *Load, const StoreInst *Store) {
    SmallPtrSet<const Instruction *, 16> Visited;
    SmallVector<const Instruction *, 16> Next{Load};
    while (!Next.empty())
      for (const User *U : Next.pop_back_val()->users()) {
        if (U == Store)
          return true;
        auto *Reader = cast<Instruction>(U);
        if (L.contains(Reader) && Reader->getType()->isFPOrFPVectorTy() &&
            Visited.insert(Reader).second)
          Next.push_back(Reader);
      }
    return false;
  };
  reach(I, nullptr);
  while (!Work.empty()) {
    Instruction *V = Work.pop_back_val();
    const LoadInst *From = Seen.lookup(V);
    for (User *U : V->users()) {
      auto *Reader = cast<Instruction>(U);
      // After `L` only the value of its last iteration is read.
      if (!From && !L.contains(Reader))
        continue;
      if (isa<AtomicRMWInst>(Reader))
        return true;
      if (isa<PHINode>(Reader) &&
          (From ? loops().isLoopHeader(Reader->getParent())
                : Reader->getParent() == L.getHeader()))
        return true;
      if (auto *Store = dyn_cast<StoreInst>(Reader)) {
        const Value *Object = objectOf(Store->getPointerOperand());
        const Accesses &At = accessesOf(Object);
        const bool Apart = From || variesIn(L, Store->getPointerOperand());
        // A local array that `L` also writes otherwise starts anew in each
        // iteration.
        const bool Anew = isa<AllocaInst>(Object) &&
                          any_of(At.Writes, [&](const Instruction *W) {
                            return L.contains(W) && W != Store;
                          });
        for (LoadInst *Load : At.Loads) {
          if (!Apart && !L.contains(Load))
            continue;
          if (!Apart && !Anew && feeds(Load, Store))
            return true;
          reach(Load, Apart ? Load : nullptr);
        }
        continue;
      }
      if (!Reader->getType()->isFPOrFPVectorTy())
        continue;
      if (From && any_of(Reader->operands(), [&](const Use &Other) {
            auto It = Seen.find(dyn_cast<Instruction>(Other));
            return It != Seen.end() && It->second && It->second != From;
          }))
        return true;
      reach(Reader, From);
    }
  }
  return false;
}

bool ReadErrors::roundsAlikeIn(const Loop &L, Instruction *I,
                               const FPNode &node, Value *V, NumberFormat f) {
  if (!variesIn(L, V))
    return true;
  // The digits of a term below the last place of a sum are cut off alike each
  // time the same term is added to a value of that last place.
  if (V != I || !node.profiledRange() || expansionComponents(f))
    return false;
  auto cutOff = [&](const Value *Term) {
    if (variesIn(L, Term))
      return false;
    auto *C = dyn_cast<ConstantFP>(Term);
    if (!C)
      return true;
    auto [lower, upper] = *node.profiledRange();
    const double sum = std::max(std::fabs(lower), std::fabs(upper));
    if (sum == 0.0)
      return false;
    const double lastPlace =
        std::ldexp(1.0, std::ilogb(sum) - int(significandBits(f)) + 1);
    return std::fmod(C->getValueAPF().convertToDouble(), lastPlace) != 0.0;
  };
  if (I->getOpcode() == Instruction::FAdd ||
      I->getOpcode() == Instruction::FSub)
    return cutOff(I->getOperand(0)) || cutOff(I->getOperand(1));
  // Fused, it cuts off the digits of the exact product too.
  auto *II = dyn_cast<IntrinsicInst>(I);
  return II && II->getIntrinsicID() == Intrinsic::fmuladd &&
         !Target::of(*I->getModule()).isDevice() &&
         cutOff(II->getArgOperand(2));
}

double ReadErrors::repeats(Instruction *I, FPNode *node, Value *V,
                           NumberFormat f) {
  const double runs = G.blockRuns.lookup(I->getParent());
  double times = 1.0, most = 1.0;
  for (const Loop *L = loops().getLoopFor(I->getParent()); L;
       L = L->getParentLoop()) {
    if (!roundsAlikeIn(*L, I, *node, V, f) || !addsUpIn(*L, I))
      continue;
    double entered = 0.0;
    for (BasicBlock *from : predecessors(L->getHeader()))
      if (!L->contains(from))
        entered += G.blockRuns.lookup(from);
    if (entered == 0.0)
      continue;
    // The profile counts the iterations of a loop with an operation of its own
    // alone; those of another are at most the runs of `I`.
    const bool counted = any_of(L->blocks(), [&](const BasicBlock *BB) {
      return loops().getLoopFor(BB) == L &&
             any_of(*BB, [&](const Instruction &O) {
               const FPNode *N =
                   G.valueToNodeMap.lookup(const_cast<Instruction *>(&O));
               return N && N->executions;
             });
    });
    times *= std::max(
        1.0, (counted ? G.blockRuns.lookup(L->getHeader()) : runs) / entered);
    most = std::max(most, runs / entered);
  }
  times = std::min(times, most);
  if (times == 1.0)
    return times;
  // (sum |s|)^2 / sum s^2 is the number of reads that count: few where the
  // later iterations take over the result, whose adjoint is 0 or decays.
  double count = 0.0;
  if (node->sqSens > 0.0)
    count = std::max(count, node->sens * node->sens / node->sqSens);
  if (node->measuredSqGrad > 0.0)
    count = std::max(count, node->grad * node->grad / node->measuredSqGrad);
  return count > 0.0 ? std::min(times, std::max(1.0, count)) : times;
}

// The largest profiled magnitude of `V`.
static std::optional<double> magnitude(const FPGraph &G, Value *V) {
  if (auto *C = dyn_cast<ConstantFP>(V))
    return std::fabs(C->getValueAPF().convertToDouble());
  FPNode *N = G.valueToNodeMap.lookup(V);
  if (std::optional<std::pair<double, double>> range =
          N ? N->profiledRange() : std::nullopt)
    return std::max(std::fabs(range->first), std::fabs(range->second));
  return std::nullopt;
}

OperandMoment ReadErrors::of(Instruction *I, FPNode *node, unsigned i) {
  auto magnitude = [&](Value *V) { return poseidon::magnitude(G, V); };
  auto lacks = [](const char *record) {
    OperandMoment none;
    none.missing = record;
    return none;
  };
  OperandUse use = operandUse(*I, i);
  if (use == OperandUse::Other)
    return {};
  const double sqGrad = node->measuredSqGrad;
  if (use == OperandUse::Factor) {
    // An operation whose result is at most c times x in magnitude has a
    // result below the range where x is, if c <= 1.
    std::optional<double> atMost;
    if (I->getOpcode() == Instruction::FMul)
      atMost = magnitude(I->getOperand(1 - i));
    else if (returnsOperand(*I))
      atMost = 1.0;
    if (!atMost)
      return {node->sqSens};
    return {node->sqSens, sqGrad * *atMost * *atMost,
            *atMost <= 1.0 ? node->sqSensSubnormal
                           : std::numeric_limits<double>::quiet_NaN()};
  }
  if (std::isnan(sqGrad))
    return lacks("SumSqGrad");
  // The bound on sum g^2 t^2 over the executions, with t the term the
  // rounding perturbs: the operand, or for an fma factor the product it
  // adds.
  double bound = 1.0;
  for (const auto &[k, term] : enumerate(fpOperands(*I))) {
    if (k != i && (use == OperandUse::Term || k > 1))
      continue;
    std::optional<double> m = magnitude(term);
    if (!m)
      return lacks("operand range");
    bound *= *m;
  }
  double moment = sqGrad * bound * bound;
  if (use == OperandUse::Term)
    return {moment, sqGrad};
  const double other = *magnitude(I->getOperand(1 - i));
  // a * b = r - c, so sum g^2 (a b)^2 <= 2 (SumSqSens(r) + M_c) with M_c a
  // bound on sum g^2 c^2 over the fma's executions.
  Value *addend = I->getOperand(2);
  auto profiledSens = [&](Value *V) -> std::optional<double> {
    FPNode *N = G.valueToNodeMap.lookup(V);
    if (!isa<Instruction>(V) || !N || std::isnan(N->sqSens))
      return std::nullopt;
    return N->sqSens;
  };
  auto isZero = [](Value *V) {
    auto *C = dyn_cast<ConstantFP>(V);
    return C && C->isZero();
  };
  std::optional<double> addendMoment;
  auto *addendInst = dyn_cast<Instruction>(addend);
  if (isZero(addend)) {
    addendMoment = 0.0;
    ++parts.addendZero;
  } else if (auto *P = dyn_cast<PHINode>(addend);
             P && P->hasOneUse() &&
             loops().getLoopFor(P->getParent()) ==
                 loops().getLoopFor(I->getParent())) {
    // P executes at most once per execution of the fma, its only use. An
    // incoming value that is computed anew each time it comes in reaches P,
    // sharing P's gradient, on each of its executions with a nonzero gradient
    // when P is its only use, or when P heads the loop, the value comes round
    // the loop, and its other uses lie outside the loop (they read only the
    // last execution, which leaves the loop instead). Its SumSqSens then bounds
    // its share of P's sum.
    const Loop *L = loops().getLoopFor(P->getParent());
    bool header = L && L->getHeader() == P->getParent();
    double sum = 0.0;
    bool bounded = true;
    for (auto [in, from] : zip(P->incoming_values(), P->blocks())) {
      if (isZero(in))
        continue;
      std::optional<double> sens = profiledSens(in);
      const Loop *around = loops().getLoopFor(from);
      bool shares =
          sens && (!around || around->contains(cast<Instruction>(in))) &&
          (in->hasOneUse() ||
           (header && L->contains(from) && all_of(in->users(), [&](User *U) {
              return U == P || !L->contains(cast<Instruction>(U));
            })));
      if (!shares) {
        bounded = false;
        break;
      }
      sum += *sens;
    }
    if (bounded) {
      addendMoment = sum;
      ++parts.addendCarried;
    }
  } else if (addendInst && addendInst->hasOneUse() &&
             addendInst->getParent() == I->getParent()) {
    // Executed once per execution of the fma, its only use, whose gradient
    // it shares.
    if ((addendMoment = profiledSens(addend)))
      ++parts.addendOwn;
  }
  if (!addendMoment) {
    std::optional<double> m = magnitude(addend);
    if (!m)
      return lacks("operand range");
    addendMoment = sqGrad * *m * *m;
    ++parts.addendRange;
  }
  return {std::min(moment, 2.0 * (node->sqSens + *addendMoment)),
          sqGrad * other * other};
}

bool canVanish(const Instruction &I, unsigned i, NumberFormat f,
               const FPNode *node) {
  if (I.getOpcode() != Instruction::FDiv || i != 1 || !node)
    return false;
  const NumberFormatInfo &info = rangeFormat(f);
  std::optional<double> least = node->leastMagnitude();
  return least && info.Semantics &&
         *least < std::sqrt(APFloat::getSmallestNormalized(info.Semantics())
                                .convertToDouble());
}

Expected<double> relativeAccuracyCost(const PrecisionCandidate &candidate,
                                      const Subgraph &SG, FPGraph &G,
                                      MapVector<FPNode *, double> &perOutput,
                                      RelativeCostParts &parts,
                                      bool WholeSite) {
  MapVector<FPNode *, NumberFormat> lowered;
  for (const FormatChange &ch : candidate.changes)
    if (ch.newType != ch.oldType)
      for (FPLLValue *node : ch.nodes)
        lowered[node] = ch.newType;
  auto formatAt = [&](Value *V, FPNode *node) {
    if (auto *it = lowered.find(node); it != lowered.end())
      return it->second;
    const NumberFormatInfo *info = formatOf(V->getType());
    assert(info && "an FP operand has a format");
    return info->Kind;
  };
  auto missing = [](const Instruction &I, StringRef what) {
    return userError(I, "-poseidon-error-sum=relative needs the " + what +
                            " of this operation, which the profile does not "
                            "record; re-run profile generation");
  };

  // Whether `f` holds `V`, a value of the format `from`: as a literal, or by
  // its significand and, where its exponents reach less far, the profiled
  // range.
  auto exactIn = [](Value *V, const FPNode *node, NumberFormat from,
                    NumberFormat f) {
    if (auto *C = dyn_cast<ConstantFP>(V); C && holdsLiteral(f, *C))
      return true;
    if (significandBits(from) > significandBits(f))
      return false;
    const NumberFormatInfo &narrow = rangeFormat(f), &wide = rangeFormat(from);
    if (!narrow.Semantics ||
        (wide.Semantics && APFloat::semanticsMaxExponent(narrow.Semantics()) >=
                               APFloat::semanticsMaxExponent(wide.Semantics())))
      return true;
    return node && inNormalRange(f, *node);
  };
  // Whether `V` is a loop-carried value or a select every incoming value of
  // which is a literal `f` holds exactly, an operation the candidate computes
  // in `f`, or such a value in turn: it holds values of `f` alone, and
  // reading it in `f` rounds nothing.
  auto carriedIn = [&](Value *V, NumberFormat f) {
    SmallPtrSet<PHINode *, 4> seen;
    SmallVector<Value *, 4> work{V};
    while (!work.empty()) {
      Value *X = work.pop_back_val();
      if (auto *P = dyn_cast<PHINode>(X)) {
        if (seen.insert(P).second)
          append_range(work, P->incoming_values());
        continue;
      }
      if (auto *S = dyn_cast<SelectInst>(X)) {
        work.push_back(S->getTrueValue());
        work.push_back(S->getFalseValue());
        continue;
      }
      if (auto *C = dyn_cast<ConstantFP>(X); C && holdsLiteral(f, *C))
        continue;
      auto *it = lowered.find(G.valueToNodeMap.lookup(X));
      if (it == lowered.end() || it->second != f)
        return false;
    }
    return isa<PHINode, SelectInst>(V);
  };
  ReadErrors reads(G, parts);
  // The cost of rounding the result of `node` to `f`, in every use of it.
  auto resultCost = [&](NumberFormat f, FPNode *node) {
    auto *I = cast<Instruction>(cast<FPLLValue>(node)->value);
    return reads.repeats(I, node, I, f) * roundingCost(f, *node);
  };

  // The reads of each value the candidate converts to a narrower format, with
  // the accuracy cost of the conversion at each alone.
  struct ConvertedRead {
    FPNode *node;
    std::optional<double> cost;
    bool byRange;
  };
  struct Conversion {
    FPNode *src;
    NumberFormat f;
    SmallVector<ConvertedRead, 4> reads;
  };
  MapVector<std::pair<Value *, unsigned>, Conversion> conversions;
  MapVector<FPNode *, double> charged;
  for (auto &[node, f] : lowered) {
    auto *I = cast<Instruction>(cast<FPLLValue>(node)->value);
    if (std::isnan(node->sqSens))
      return missing(*I, "SumSqSens");
    double rho = relativeRoundingMoment(f, *node);
    double own = resultCost(f, node);
    charged[node] += own;
    parts.own += own;
    for (const auto &[i, operand] : enumerate(fpOperands(*I))) {
      FPNode *src = G.valueToNodeMap.lookup(operand);
      if (exactIn(operand, src, formatAt(operand, src), f) ||
          carriedIn(operand, f))
        continue;
      if (WholeSite && canVanish(*I, i, f, src))
        return std::numeric_limits<double>::infinity();
      OperandMoment read = reads.of(I, node, i);
      // Without a record of the operand, nothing else bounds its rounding.
      const bool recorded =
          src && !std::isnan(src->sqSens) && isa<Instruction>(operand);
      if (!recorded && read.missing)
        return missing(*I, read.missing);
      std::optional<double> cost;
      if (read.moment)
        cost = reads.repeats(I, node, operand, f) *
               (src ? roundingCost(f, *src, *read.moment, read.sqGrad,
                                   read.subnormal)
                    : rho * *read.moment);
      conversions
          .try_emplace({operand, unsigned(f)},
                       Conversion{recorded ? src : nullptr, f, {}})
          .first->second.reads.push_back(
              {node, cost,
               !recorded && operandUse(*I, i) != OperandUse::Factor});
    }
  }
  // Every other operation rounds in its written format, as in the baseline
  // the cost is compared with.
  for (Instruction *I : SG.operations) {
    FPNode *node = G.valueToNodeMap.lookup(I);
    const NumberFormatInfo *info = formatOf(I->getType());
    if (!node || !info || lowered.count(node))
      continue;
    if (std::isnan(node->sqSens))
      return missing(*I, "SumSqSens");
    double c = roundingCost(info->Kind, *node);
    charged[node] += c;
    parts.asWritten += c;
  }
  // A converted value's rounding reaches the outputs through its reads in the
  // narrower format alone: the second moment of the sum of their terms, which
  // Minkowski's inequality bounds by the square of the sum of the reads' root
  // costs, and which is the producer's own when they are all its uses.
  for (auto &[key, C] : conversions) {
    bool exact = C.src && C.reads.size() == key.first->getNumUses();
    double roots = 0.0;
    for (const ConvertedRead &read : C.reads)
      roots = read.cost ? roots + std::sqrt(*read.cost)
                        : std::numeric_limits<double>::infinity();
    if (double c = exact ? resultCost(C.f, C.src) : 0.0;
        exact && c <= roots * roots) {
      charged[C.reads.front().node] += c;
      parts.firstOrder += c;
      continue;
    }
    if (std::isinf(roots))
      return std::numeric_limits<double>::infinity();
    // Charged at the reads in proportion to their root costs.
    for (const ConvertedRead &read : C.reads) {
      double c = roots * std::sqrt(*read.cost);
      charged[read.node] += c;
      (read.byRange ? parts.bound : parts.firstOrder) += c;
    }
  }

  // The outputs whose operand trees within the subgraph hold each operation.
  DenseMap<FPNode *, SmallVector<FPNode *, 2>> reachedBy;
  for (Instruction *out : SG.outputs) {
    FPNode *outNode = G.valueToNodeMap.lookup(out);
    SmallPtrSet<Instruction *, 32> seen;
    SmallVector<Instruction *, 32> work{out};
    while (!work.empty()) {
      Instruction *I = work.pop_back_val();
      if (!SG.operations.count(I) || !seen.insert(I).second)
        continue;
      reachedBy[G.valueToNodeMap.lookup(I)].push_back(outNode);
      for (Value *operand : fpOperands(*I))
        if (auto *OI = dyn_cast<Instruction>(operand))
          work.push_back(OI);
    }
  }
  double total = 0.0;
  for (Instruction *out : SG.outputs)
    perOutput[G.valueToNodeMap.lookup(out)] = 0.0;
  for (auto &[node, cost] : charged) {
    // An operation nothing reads feeds none.
    const SmallVector<FPNode *, 2> &outs = reachedBy[node];
    if (outs.empty())
      continue;
    for (FPNode *out : outs)
      perOutput[out] += cost / outs.size();
    total += cost;
  }
  return total;
}

} // namespace poseidon
