//===- RecognizeRuntimeShape.cpp - runtime-shape product recognition ------===//
//
//                             Enzyme Project
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Recognition of dense GEMMs with runtime dimensions
// (runtime-shape products): thread-parallel reduction nests whose extents
// and leading dimensions are expressions over the kernel's launch values,
// whose contraction may be split across several reduction loops (an unrolled
// constant-trip outer level), and whose row and column indices may run in
// block-strided thread loops or combine a thread index with the block index.
//
// SCEV does not distribute a non-constant multiplier over a sum, so a
// difference such as (3i+1)*n - 3i*n does not fold. Addresses are expanded
// into integer polynomials over SCEV atoms (Polynomial) instead, on which such
// comparisons are exact; every dimension is either derived or the site is
// refused.
//
//===----------------------------------------------------------------------===//

#include "MatmulInternal.h"
#include "Polynomial.h"
#include "Profile/ProfileReader.h"
#include "Recognize.h"
#include "Sites/Canonicalize.h"
#include "Support/Options.h"
#include "Support/Utils.h"
#include "Targets/Target.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/Twine.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/PostDominators.h"
#include "llvm/Analysis/ScalarEvolution.h"
#include "llvm/Analysis/ScalarEvolutionExpressions.h"
#include "llvm/IR/BasicBlock.h"
#include "llvm/IR/CFG.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/PatternMatch.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <map>
#include <optional>
#include <string>
#include <vector>

using namespace llvm;
using namespace llvm::PatternMatch;

namespace poseidon {

// A parameter of the optimized body, or a field of a by-value aggregate
// parameter: a value the host can read at the launch.
static LaunchRef launchValueOf(const Value *v) {
  if (auto *Arg = dyn_cast<Argument>(v))
    return {(int)Arg->getArgNo(), -1};
  return launchFieldOf(v);
}

/// Why the host cannot read the launch value `v` (at `r`) as a dimension or an
/// assumed-equal operand, which it loads as an i32: a narrower integer would be
/// read past its end, and a wider one would lose the bits it reads past 32,
/// which the library call's int dimensions could not take anyway. None when it
/// can.
static std::optional<std::string> hostReadRefusal(const Value *v,
                                                  const LaunchRef &r) {
  auto *T = dyn_cast<IntegerType>(v->getType());
  if (T && T->getBitWidth() == 32)
    return std::nullopt;
  std::string what = T ? ", an i" + std::to_string(T->getBitWidth()) + ","
                       : ", which is not an integer,";
  return launchRefString(r, "param") + what +
         " but the host reads each launch value as an i32";
}

// A GEMM dimension is usable only if it is one monomial over launch values of
// the optimized body plus a constant, mul*v0*v1*... + add, which the host-side
// stub rewrite evaluates from the launch arguments.
static Expected<RuntimeDim> runtimeDimOf(const Polynomial &p,
                                         const AtomTable &A) {
  RuntimeDim out;
  bool haveTerm = false;
  for (auto &kv : p.t) {
    if (kv.second < -kMaxDimConstant || kv.second > kMaxDimConstant)
      return refuse("a GEMM dimension has the constant " +
                    std::to_string(kv.second) +
                    ", out of the range a library-call dimension takes");
    if (kv.first.empty()) {
      out.add = kv.second;
      continue;
    }
    if (kv.first.size() > kMaxDimFactors)
      return refuse("a GEMM dimension is a product of " +
                    std::to_string(kv.first.size()) +
                    " launch values, more than the " +
                    std::to_string(kMaxDimFactors) + " a descriptor holds");
    if (haveTerm)
      return refuse("a GEMM dimension is not expressible as mul*arg+add: value "
                    "depends on more than one runtime term");
    for (unsigned a : kv.first) {
      const SCEV *S = A.byId[a];
      auto *U = S ? dyn_cast<SCEVUnknown>(S) : nullptr;
      LaunchRef r = U ? launchValueOf(U->getValue()) : LaunchRef{};
      if (r.param < 0)
        return refuse("a GEMM dimension is not expressible as mul*arg+add: "
                      "value depends on a term that is not a parameter of the "
                      "optimized body or a field of one passed by value");
      if (std::optional<std::string> refusal =
              hostReadRefusal(U->getValue(), r))
        return refuse("a GEMM dimension depends on " + *refusal);
      out.factors.push_back(r);
    }
    // In launch order rather than in the order the atoms were met.
    llvm::sort(out.factors);
    out.mul = kv.second;
    haveTerm = true;
  }
  return out;
}

/// The launch value `p` is, when it is exactly one (coefficient 1, no
/// constant); none when it is not one; an error when the host cannot read it.
static Expected<std::optional<LaunchRef>>
singleLaunchValue(const Polynomial &p, const AtomTable &A) {
  if (p.t.size() != 1 || p.t.begin()->first.size() != 1 ||
      p.t.begin()->second != 1)
    return std::nullopt;
  const SCEV *S = A.byId[p.t.begin()->first[0]];
  auto *U = S ? dyn_cast<SCEVUnknown>(S) : nullptr;
  LaunchRef r = U ? launchValueOf(U->getValue()) : LaunchRef{};
  if (r.param < 0 || !U->getType()->isIntegerTy())
    return std::nullopt;
  if (std::optional<std::string> refusal = hostReadRefusal(U->getValue(), r))
    return refuse(*refusal);
  return r;
}

// The axis of a block dimension, zero-extended where the index arithmetic uses
// it; -1 for any other value.
static int blockDimAxis(const Value *v) {
  if (auto *Z = dyn_cast<ZExtInst>(v))
    v = Z->getOperand(0);
  LaunchGeometry g = launchGeometryOf(v);
  return g.Kind == LaunchValue::BlockDim ? g.Axis : -1;
}

namespace {

// An index the rows or columns run along: the launch index `launch`, or, in a
// block-strided thread loop, launch + blockDim.thread * iteration. Either
// numbers its extent densely from 0.
struct IndexSource {
  LaunchIndex launch;
  bool strided = false;
  // Whether only a thread whose first index is below the extent gets here.
  bool entered = true;
  Polynomial form;                   // the index's symbolic value
  Polynomial extent;                 // the exclusive bound of its values
  unsigned unitAtom = ~0u;           // the atom whose multiple is form's alone
  SmallVector<unsigned, 4> ownAtoms; // atoms that must not survive extraction
  std::string name;
};

/// `p` as coef * idx.form + rest, with `rest` free of every atom of `idx`.
struct IndexSplit {
  Polynomial coef, rest;
};

} // namespace

/// Peels the index `idx` out of an address polynomial; none when `p` is not
/// coef * idx.form + rest: the address is not a matrix subscript in `idx`.
static std::optional<IndexSplit> splitIndex(const Polynomial &p,
                                            const IndexSource &idx) {
  std::optional<AtomSplit> s = divideByAtom(p, idx.unitAtom);
  if (!s)
    return std::nullopt;
  IndexSplit out{s->quotient, p - s->quotient * idx.form};
  for (unsigned a : idx.ownAtoms)
    if (out.rest.contains(a))
      return std::nullopt;
  return out;
}

namespace {

// One member of the contraction chain. The operand addresses are kept as full
// SCEVs: a two-level index arrives as an integer add-recurrence under a cast,
// sext(i32 {{...}<i-loop>,+,1}<p-loop>), not as a pointer add-recurrence of
// the reduction loop. The reduction byte step is recovered from the
// polynomial expansion instead (the coefficient of the reduction loop's
// iteration counter), which is exact for every cast shape.
struct ChainMember {
  Loop *L = nullptr;
  PHINode *phi = nullptr;
  Instruction *fma = nullptr;
  Instruction *fmul = nullptr;
  LoadInst *aLoad = nullptr;
  LoadInst *bLoad = nullptr;
  const SCEV *aAddr = nullptr, *bAddr = nullptr;
  const SCEV *trip = nullptr;
  Value *init = nullptr;
};

} // namespace

namespace {
/// A loop for (index = ...; index < bound; index += blockDim.axis).
struct StridedThreadLoop {
  Value *index;
  Value *bound;
  int axis;
};
} // namespace

/// The loop `L` as one that adds blockDim.k to its index until that reaches the
/// bound, and leaves nowhere else; none when it is not one.
static std::optional<StridedThreadLoop> matchStridedLoop(const Loop *L) {
  BasicBlock *latch = L->getLoopLatch();
  if (!latch || L->getExitingBlock() != latch)
    return std::nullopt;
  Instruction *br = latch->getTerminator();
  Value *cond;
  if (!match(br,
             m_Br(m_Value(cond), m_Specific(L->getHeader()), m_BasicBlock())))
    return std::nullopt;
  auto *cmp = dyn_cast<ICmpInst>(cond);
  if (!cmp)
    return std::nullopt;
  auto pred = cmp->getPredicate();
  if (pred != ICmpInst::ICMP_SLT && pred != ICmpInst::ICMP_ULT)
    return std::nullopt;
  auto *nextIdx = dyn_cast<BinaryOperator>(cmp->getOperand(0));
  if (!nextIdx || nextIdx->getOpcode() != Instruction::Add)
    return std::nullopt;
  int a0 = blockDimAxis(nextIdx->getOperand(0));
  int a1 = blockDimAxis(nextIdx->getOperand(1));
  if ((a0 < 0) == (a1 < 0))
    return std::nullopt; // need exactly one blockDim operand
  return StridedThreadLoop{a0 >= 0 ? nextIdx->getOperand(1)
                                   : nextIdx->getOperand(0),
                           cmp->getOperand(1), a0 >= 0 ? a0 : a1};
}

// Completes `idx`, whose form is set, with the atoms it is made of.
static void finishIndex(IndexSource &idx, const AtomTable &A) {
  const Polynomial unit =
      idx.launch.thread >= 0
          ? A.geometry(LaunchValue::ThreadIndex, idx.launch.thread)
          : A.geometry(LaunchValue::BlockIndex, idx.launch.block);
  idx.unitAtom = unit.t.begin()->first[0];
  for (const auto &term : idx.form.t)
    for (unsigned a : term.first)
      if (!A.byId[a] || A.geometryOf(a).Kind != LaunchValue::BlockDim)
        idx.ownAtoms.push_back(a);
}

// The number of values the index takes in the profiled launch; none when the
// header does not fix it.
static std::optional<unsigned> profileExtent(const IndexSource &idx,
                                             const SiteProfileHeader &hdr) {
  int64_t c = 0;
  if (idx.extent.isConstant(&c))
    return (unsigned)c;
  if (idx.strided)
    return std::nullopt;
  const LaunchIndex &at = idx.launch;
  return (at.block < 0 ? 1 : hdr.maxGridDim[at.block]) *
         (at.thread < 0 ? 1 : hdr.maxBlockDim[at.thread]);
}

namespace {

/// What the steps recognizing one contraction chain share: the chain, the
/// atoms its addresses are expanded over, and the index sources the product's
/// rows and columns run along. Atoms are numbered in the order the steps meet
/// them, which orders every polynomial, so the steps run in a fixed order.
struct ChainAnalysis {
  ChainAnalysis(ScalarEvolution &SE, ArrayRef<ChainMember> chain)
      : SE(SE), chain(chain) {}
  ScalarEvolution &SE;
  ArrayRef<ChainMember> chain;
  AtomTable atoms;
  SmallVector<IndexSource, 4> indices;
  /// Per member, the atom of its reduction loop's iteration counter.
  SmallVector<unsigned, 8> redCounter;

  Expected<Polynomial> expand(const SCEV *S) { return atoms.expand(SE, S); }
};

/// The address polynomial of each member's two operands at reduction index 0,
/// and the operands' byte steps along the reduction, which all members share.
struct OperandAddresses {
  SmallVector<Polynomial, 8> at[2];
  int64_t step[2] = {0, 0};
};

/// An address split over every index source: a coefficient per source and
/// the base the sources leave.
struct AddressSplit {
  SmallVector<Polynomial, 4> coef;
  Polynomial base;
};

/// The store of the product and the fadd that accumulates into it, if any.
struct OutputStore {
  StoreInst *store = nullptr;
  Instruction *epilogue = nullptr;
};

/// One side's index sources fused into one matrix index.
struct FusedIndex {
  Polynomial unitStride, extent;
  SmallVector<unsigned, 2> order;
};

/// Which operand is A and how the product is laid out, in bytes.
struct Orientation {
  bool aIsOp0;
  Polynomial lda, rows, ldb, cols, ldc;
  SmallVector<unsigned, 2> rowOrder, colOrder;
  bool bColMajor;
};

/// The product's shape at profile scale, and the profile counts it is
/// reconstructed from.
struct ProfileShape {
  unsigned M = 0, N = 0, K = 0;
  /// Per-CTA tile of the product, the size the accuracy model simulates.
  unsigned tileM = 0, tileN = 0;
  unsigned launches = 0, ctaPerLaunch = 0;
  uint64_t macs = 0;
};

/// A recognized chain: its library-call handle and its profile-scale shape.
struct RecognizedChain {
  RuntimeGemmHandle H;
  ProfileShape profile;
};

} // namespace

/// Appends to `out` the compares that hold where `cond` is `holds`, each with
/// whether it is true there: `cond` itself, the conjuncts of a logical and that
/// holds, or the disjuncts of a logical or that fails. False when a part of
/// `cond` is not a compare.
static bool holdingCompares(Value *cond, bool holds,
                            SmallVectorImpl<std::pair<ICmpInst *, bool>> &out) {
  Value *x, *y;
  if (holds ? match(cond, m_LogicalAnd(m_Value(x), m_Value(y)))
            : match(cond, m_LogicalOr(m_Value(x), m_Value(y)))) {
    bool lhs = holdingCompares(x, holds, out);
    return holdingCompares(y, holds, out) && lhs;
  }
  auto *cmp = dyn_cast<ICmpInst>(cond);
  if (!cmp)
    return false;
  out.push_back({cmp, holds});
  return true;
}

/// The exclusive bound `cmp`, true where it is `holds`, puts on the value of
/// its first operand: from a less-than, C + 1 from value <= C, and 1 from value
/// == 0 on a value that is not negative, the forms LLVM gives a bound by a
/// constant. None when it is no bound; an error for a value held to a nonzero
/// constant, one plane of the index, which the library call cannot place.
static Expected<std::optional<Polynomial>>
guardBound(ChainAnalysis &C, const ICmpInst &cmp, bool holds) {
  const ICmpInst::Predicate pred =
      holds ? cmp.getPredicate() : cmp.getInversePredicate();
  if (ICmpInst::isLT(pred)) {
    Expected<Polynomial> bound = C.expand(C.SE.getSCEV(cmp.getOperand(1)));
    if (bound)
      return std::move(*bound);
    consumeError(bound.takeError());
    return std::nullopt;
  }
  auto *constant = dyn_cast<ConstantInt>(cmp.getOperand(1));
  if (!constant || !(ICmpInst::isLE(pred) || pred == ICmpInst::ICMP_EQ))
    return std::nullopt;
  if (pred == ICmpInst::ICMP_EQ && !constant->isZero())
    return refuse("the contraction runs only where a launch index equals " +
                  Twine(constant->getSExtValue()) +
                  ", one plane of the index, which the library call does not "
                  "place");
  if (constant->getValue().uge(kMaxDimConstant))
    return std::nullopt;
  return Polynomial::constant((int64_t)constant->getZExtValue() + 1);
}

/// Records the bound `cmp`, true where it is `holds`, puts on a launch index.
/// Whether it is such a bound: a new index source, or the entry guard of a
/// strided loop.
static Expected<bool> addGuardIndex(ChainAnalysis &C, const ICmpInst &cmp,
                                    bool holds) {
  Expected<Polynomial> form = C.expand(C.SE.getSCEV(cmp.getOperand(0)));
  if (!form) {
    consumeError(form.takeError());
    return false;
  }
  std::optional<LaunchIndex> launch = C.atoms.launchIndexOf(*form);
  if (!launch)
    return false;
  Expected<std::optional<Polynomial>> bound = guardBound(C, cmp, holds);
  if (!bound)
    return bound.takeError();
  int64_t c = 1;
  if (!*bound || ((*bound)->isConstant(&c) && (c <= 0 || c > kMaxDimConstant)))
    return false;
  // A guard of an index with another bound than the one it has makes a second
  // source of that index, which collectIndexSources refuses.
  for (IndexSource &prev : C.indices)
    if (prev.launch == *launch && prev.extent == **bound) {
      prev.entered = true;
      return true;
    }
  IndexSource idx;
  idx.launch = *launch;
  idx.form = std::move(*form);
  idx.extent = std::move(**bound);
  idx.name = "guarded";
  finishIndex(idx, C.atoms);
  C.indices.push_back(idx);
  return true;
}

/// Finds the index sources of the contraction: the block-strided thread loops
/// around it and the guards of a launch index against a bound that `store`,
/// where the product goes, is reached through. The library call writes every
/// element of the product, so nothing else may decide whether `store` runs.
static Error collectIndexSources(ChainAnalysis &C, StoreInst *store,
                                 const DominatorTree &DT, const LoopInfo &LI) {
  ScalarEvolution &SE = C.SE;
  Loop *around = LI.getLoopFor(store->getParent());
  if (llvm::any_of(C.chain, [&](const ChainMember &m) {
        return m.L->getParentLoop() != around;
      }))
    return refuse("the contraction and its store run in different loops");
  for (Loop *L = around; L; L = L->getParentLoop()) {
    std::optional<StridedThreadLoop> S = matchStridedLoop(L);
    if (!S)
      return refuse("the contraction repeats in a loop that is not a "
                    "block-strided thread loop");
    IndexSource idx;
    Expected<Polynomial> form = C.expand(SE.getSCEV(S->index));
    if (!form)
      return refuse("cannot expand a strided-thread-loop index or its bound (" +
                    toString(form.takeError()) + ")");
    Expected<Polynomial> extent = C.expand(SE.getSCEV(S->bound));
    if (!extent)
      return refuse("cannot expand a strided-thread-loop index or its bound (" +
                    toString(extent.takeError()) + ")");
    idx.launch.thread = S->axis;
    idx.strided = true;
    idx.form = std::move(*form);
    idx.extent = std::move(*extent);
    const Polynomial first = C.atoms.formOf(idx.launch);
    int64_t bound = 0;
    if (first.isZero() ||
        !(idx.form == first + C.atoms.geometry(LaunchValue::BlockDim, S->axis) *
                                  Polynomial::atom(C.atoms.counter(L))) ||
        (idx.extent.isConstant(&bound) &&
         (bound <= 0 || bound > kMaxDimConstant)))
      return refuse("the contraction repeats in a loop that is not a "
                    "block-strided thread loop");
    idx.name = ("tid." + Twine("xyz"[S->axis]) + "-strided").str();
    finishIndex(idx, C.atoms);
    // A thread index the compile bounds below the extent needs no guard.
    idx.entered =
        bound &&
        SE.getUnsignedRangeMax(C.atoms.byId[idx.unitAtom]).ult((uint64_t)bound);
    C.indices.push_back(idx);
  }
  // A gate is an index bound when every compare it holds is one.
  Error plane = Error::success();
  const bool reached = reachedThroughGates(
      store->getParent(), DT, PostDominatorTree(*store->getFunction()),
      [&](Value *cond, bool holds) {
        SmallVector<std::pair<ICmpInst *, bool>, 2> compares;
        bool isBound = holdingCompares(cond, holds, compares);
        for (auto [cmp, cmpHolds] : compares) {
          Expected<bool> bound = addGuardIndex(C, *cmp, cmpHolds);
          if (!bound) {
            plane = joinErrors(std::move(plane), bound.takeError());
            return false;
          }
          isBound &= *bound;
        }
        return isBound;
      });
  if (plane)
    return plane;
  if (!reached)
    return refuse("the output store is gated by a condition that is not a "
                  "bound of the product's indices");
  if (C.indices.empty())
    return refuse("no thread/CTA index source dominates the contraction");
  if (llvm::any_of(C.indices, [](const IndexSource &i) { return !i.entered; }))
    return refuse("a thread whose index is past the bound of its loop enters "
                  "the loop");
  // Two indices on one axis of the threads or blocks do not run through every
  // pair of their values.
  for (unsigned i = 0; i < C.indices.size(); ++i)
    for (unsigned j = i + 1; j < C.indices.size(); ++j) {
      const LaunchIndex &x = C.indices[i].launch, &y = C.indices[j].launch;
      if ((x.block >= 0 && x.block == y.block) ||
          (x.thread >= 0 && x.thread == y.thread))
        return refuse("two index sources share a launch axis");
    }
  return Error::success();
}

/// Each member's operand addresses at reduction index 0 and their byte steps
/// along the reduction, the coefficient of the member's iteration counter.
static Expected<OperandAddresses> operandAddresses(ChainAnalysis &C) {
  const unsigned R = C.chain.size();
  for (unsigned r = 0; r < R; ++r)
    C.redCounter.push_back(C.atoms.counter(C.chain[r].L));
  OperandAddresses ops;
  for (unsigned r = 0; r < R; ++r) {
    int64_t step[2];
    const SCEV *addr[2] = {C.chain[r].aAddr, C.chain[r].bAddr};
    Polynomial full[2];
    for (unsigned o = 0; o < 2; ++o) {
      Expected<Polynomial> p = C.expand(addr[o]);
      if (!p)
        return refuse("cannot expand an operand address (" +
                      toString(p.takeError()) + ")");
      full[o] = std::move(*p);
    }
    std::optional<AtomSplit> split[2];
    for (unsigned o = 0; o < 2; ++o)
      if (!(split[o] = divideByAtom(full[o], C.redCounter[r])))
        return refuse("an operand address is not affine in the reduction "
                      "index");
    for (unsigned o = 0; o < 2; ++o)
      if (!split[o]->quotient.isConstant(&step[o]) || !step[o])
        return refuse("an operand's reduction-axis byte stride is zero or not "
                      "a compile-time constant");
    if (r == 0) {
      ops.step[0] = step[0];
      ops.step[1] = step[1];
    }
    if (step[0] != ops.step[0] || step[1] != ops.step[1])
      return refuse("chain members disagree on the reduction-axis byte stride");
    for (unsigned o = 0; o < 2; ++o)
      ops.at[o].push_back(split[o]->rest);
    for (unsigned q = 0; q < R; ++q)
      if (q != r && (ops.at[0][r].contains(C.redCounter[q]) ||
                     ops.at[1][r].contains(C.redCounter[q])))
        return refuse("an operand address mixes two members' reduction "
                      "indices");
  }
  return ops;
}

/// The reduction length every member runs.
static Expected<Polynomial> reductionLength(ChainAnalysis &C) {
  Expected<Polynomial> trip = C.expand(C.chain[0].trip);
  if (!trip)
    return refuse("cannot expand the reduction trip count (" +
                  toString(trip.takeError()) + ")");
  for (unsigned r = 1; r < C.chain.size(); ++r) {
    Expected<Polynomial> t = C.expand(C.chain[r].trip);
    if (!t || !(*t == *trip)) {
      if (!t)
        consumeError(t.takeError());
      return refuse("chain members have different reduction lengths");
    }
  }
  return trip;
}

/// Whether `a` and `b` are equal, or a launch value and another launch value,
/// or with `withConstant` a constant, that the dense reading needs equal and
/// nothing here can prove so (e.g. a captured tensor's extent and the loop
/// bound next to it), which joins the assumed equalities of `note` for the
/// dispatch to check at the launch. An error when the host cannot read a launch
/// value.
static Expected<bool> sameOrAssumed(const Polynomial &a, const Polynomial &b,
                                    const AtomTable &A, GemmBodyNote &note,
                                    bool withConstant) {
  if (a == b)
    return true;
  const Polynomial *value = &a, *other = &b;
  if (withConstant && a.isConstant())
    std::swap(value, other);
  Expected<std::optional<LaunchRef>> x = singleLaunchValue(*value, A);
  if (!x)
    return x.takeError();
  if (!*x)
    return false;
  int64_t c = 0;
  if (withConstant && other->isConstant(&c)) {
    if (c <= 0 || c > kMaxDimConstant)
      return false;
    std::pair<LaunchRef, int64_t> eq{**x, c};
    if (!llvm::is_contained(note.assumedConstant, eq))
      note.assumedConstant.push_back(eq);
    return true;
  }
  Expected<std::optional<LaunchRef>> y = singleLaunchValue(*other, A);
  if (!y)
    return y.takeError();
  if (!*y)
    return false;
  std::pair<LaunchRef, LaunchRef> eq = std::minmax(**x, **y);
  if (!llvm::is_contained(note.assumedEqual, eq))
    note.assumedEqual.push_back(eq);
  return true;
}

/// Whether the dense reading takes more assumed equalities than a descriptor
/// holds.
static Error checkAssumedCount(const GemmBodyNote &note) {
  const size_t n =
      std::max(note.assumedEqual.size(), note.assumedConstant.size());
  if (n <= kMaxAssumedEqual)
    return Error::success();
  return refuse("the dense reading assumes " + std::to_string(n) +
                " launch values equal to others or to constants, more than "
                "the " +
                std::to_string(kMaxAssumedEqual) + " a descriptor holds");
}

/// Checks that the members flatten into one reduction index: member r starts
/// exactly r * trip elements after member 0 in both operands.
static Error flattenMembers(const ChainAnalysis &C, const OperandAddresses &ops,
                            const Polynomial &trip, GemmBodyNote &note) {
  for (unsigned r = 1; r < C.chain.size(); ++r) {
    auto notContiguous = [&] {
      return refuse("chain member " + std::to_string(r) +
                    " is not contiguous with member 0 along the reduction "
                    "axis, so the two contraction levels do not flatten into "
                    "one index");
    };
    std::optional<Polynomial> along[2];
    for (unsigned o = 0; o < 2; ++o)
      if (!(along[o] = divideExactly(ops.at[o][r] - ops.at[o][0],
                                     (int64_t)r * ops.step[o])))
        return notContiguous();
    for (unsigned o = 0; o < 2; ++o) {
      Expected<bool> same =
          sameOrAssumed(*along[o], trip, C.atoms, note, /*withConstant=*/false);
      if (!same)
        return refuse("chain member " + std::to_string(r) +
                      " is contiguous with member 0 only under an equality "
                      "the host cannot check: " +
                      toString(same.takeError()));
      if (!*same)
        return notContiguous();
    }
  }
  return checkAssumedCount(note);
}

/// `p` split over every index source in turn; none when one does not split.
static std::optional<AddressSplit> splitAll(const Polynomial &p,
                                            ArrayRef<IndexSource> indices) {
  AddressSplit out;
  Polynomial cur = p;
  for (const IndexSource &idx : indices) {
    std::optional<IndexSplit> s = splitIndex(cur, idx);
    if (!s)
      return std::nullopt;
    out.coef.push_back(s->coef);
    cur = s->rest;
  }
  out.base = cur;
  return out;
}

/// Whether the edge from `from` to `to` is taken only where `trip`, a loop's
/// trip count, is not positive: the edge of the branch that skips the loop.
static bool takenWithoutIterations(ScalarEvolution &SE, AtomTable &atoms,
                                   const Polynomial &trip,
                                   const DominatorTree &DT,
                                   const BasicBlock *from,
                                   const BasicBlock *to) {
  // Whether `cmp` implies trip <= 0: x <= y does for trip = x - y.
  auto implied = [&](const ICmpInst &cmp, bool holds) {
    Expected<Polynomial> x = atoms.expand(SE, SE.getSCEV(cmp.getOperand(0)));
    Expected<Polynomial> y = atoms.expand(SE, SE.getSCEV(cmp.getOperand(1)));
    if (!x || !y) {
      consumeError(joinErrors(x.takeError(), y.takeError()));
      return false;
    }
    const ICmpInst::Predicate pred =
        holds ? cmp.getPredicate() : cmp.getInversePredicate();
    if (pred == ICmpInst::ICMP_NE)
      return false;
    const Polynomial less = *x - *y, one = Polynomial::constant(1);
    if (pred == ICmpInst::ICMP_EQ)
      return trip == less || trip == *y - *x;
    const Polynomial bound =
        ICmpInst::isLT(pred) || ICmpInst::isLE(pred) ? less : *y - *x;
    return trip == (ICmpInst::isStrictPredicate(pred) ? bound + one : bound);
  };
  for (const DomTreeNode *N = DT.getNode(from); N; N = N->getIDom()) {
    const BasicBlock *BB = N->getBlock();
    Value *cond;
    const Instruction *br = BB->getTerminator();
    if (!match(br, m_Br(m_Value(cond), m_BasicBlock(), m_BasicBlock())) ||
        br->getSuccessor(0) == br->getSuccessor(1))
      continue;
    for (unsigned s = 0; s < 2; ++s) {
      const BasicBlock *succ = br->getSuccessor(s);
      if (!(BB == from && succ == to) &&
          !DT.dominates(BasicBlockEdge(BB, succ), from))
        continue;
      SmallVector<std::pair<ICmpInst *, bool>, 2> compares;
      holdingCompares(cond, /*holds=*/s == 0, compares);
      if (llvm::any_of(compares, [&](const auto &c) {
            return implied(*c.first, c.second);
          }))
        return true;
    }
  }
  return false;
}

/// Whether `V` is what the accumulator of `m` holds after its loop, the value
/// it starts from where the loop has no iteration.
static bool holdsAccumulator(const Value *V, const ChainMember &m,
                             ScalarEvolution &SE, const DominatorTree &DT) {
  AtomTable atoms;
  Expected<Polynomial> trip = atoms.expand(SE, m.trip);
  if (!trip) {
    consumeError(trip.takeError());
    return holdsValue(V, m.fma, DT);
  }
  return holdsValue(V, m.fma, DT, [&](const PHINode &P, unsigned i) {
    const Value *in = P.getIncomingValue(i);
    return (in == m.init || isPositiveZeroSeed(in)) &&
           takenWithoutIterations(SE, atoms, *trip, DT, P.getIncomingBlock(i),
                                  P.getParent());
  });
}

/// The store of the final accumulator, or of one fadd that adds it to the
/// element stored to.
static Expected<OutputStore> findOutputStore(ArrayRef<ChainMember> chain,
                                             ScalarEvolution &SE,
                                             const DominatorTree &DT) {
  // The chain's own phis/fmas are internal recurrences, not consumers.
  SmallPtrSet<const Value *, 24> internal;
  for (const ChainMember &m : chain) {
    internal.insert(m.fma);
    internal.insert(m.phi);
    if (m.fmul)
      internal.insert(m.fmul);
  }
  OutputStore out;
  SmallVector<Value *, 8> wl{chain.back().fma};
  SmallPtrSet<Value *, 16> seen;
  while (!wl.empty()) {
    Value *v = wl.pop_back_val();
    if (!seen.insert(v).second)
      continue;
    for (User *U : v->users()) {
      if (internal.count(U))
        continue;
      if (auto *S = dyn_cast<StoreInst>(U)) {
        if (S->getValueOperand() != v)
          return refuse("the accumulator is used as a store ADDRESS");
        if (out.store && out.store != S)
          return refuse("the accumulator reaches more than one store");
        out.store = S;
        continue;
      }
      auto *I = dyn_cast<Instruction>(U);
      if (!I)
        continue;
      if (isa<CastInst>(I))
        return refuse("the accumulator is converted before it is stored, and "
                      "the library call stores it as computed");
      if (isa<PHINode>(I)) {
        wl.push_back(I);
        continue;
      }
      if (I->getOpcode() == Instruction::FAdd && !out.epilogue) {
        out.epilogue = I;
        wl.push_back(I);
        continue;
      }
      return refuse("the accumulator has a consumer that is not a store or a "
                    "single accumulating fadd (fused epilogue: not a "
                    "library-call GEMM)");
    }
  }
  if (!out.store)
    return refuse("no store consumes the accumulator");
  const Value *stored = out.store->getValueOperand();
  const ChainMember &last = chain.back();
  if (!out.epilogue) {
    if (!holdsAccumulator(stored, last, SE, DT))
      return refuse("the output store writes another value where the "
                    "contraction does not run");
    return out;
  }
  if (!holdsValue(stored, out.epilogue, DT))
    return refuse("the output store writes another value where the "
                  "accumulating fadd does not run");
  const Value *x = out.epilogue->getOperand(0),
              *y = out.epilogue->getOperand(1);
  if (!holdsAccumulator(x, last, SE, DT))
    std::swap(x, y);
  if (!holdsAccumulator(x, last, SE, DT))
    return refuse("the accumulating fadd adds another value where the "
                  "contraction does not run");
  auto *ld = dyn_cast<LoadInst>(y);
  if (!ld || ld->getPointerOperand() != out.store->getPointerOperand())
    return refuse("the epilogue fadd does not add the output element itself "
                  "(C = alpha*A*B + beta*C with beta != 1 is not "
                  "representable)");
  return out;
}

/// The output address split over the index sources.
static Expected<AddressSplit> outputAddress(ChainAnalysis &C,
                                            StoreInst *store) {
  Expected<Polynomial> cPoly =
      C.expand(C.SE.getSCEV(store->getPointerOperand()));
  if (!cPoly)
    return refuse("cannot expand the output address (" +
                  toString(cPoly.takeError()) + ")");
  for (unsigned counter : C.redCounter)
    if (cPoly->contains(counter))
      return refuse("the output address moves with the reduction index");
  std::optional<AddressSplit> split = splitAll(*cPoly, C.indices);
  if (!split)
    return refuse("the output address is not affine in the recognized index "
                  "sources");
  return std::move(*split);
}

/// `p` divided by `d`, a single term; none when `d` is not one term or does not
/// divide every term of `p`.
static std::optional<Polynomial> divideByTerm(const Polynomial &p,
                                              const Polynomial &d) {
  if (d.t.size() != 1)
    return std::nullopt;
  Polynomial q = p;
  for (unsigned atom : d.t.begin()->first) {
    std::optional<AtomSplit> s = divideByAtom(q, atom);
    if (!s || !s->rest.isZero())
      return std::nullopt;
    q = std::move(s->quotient);
  }
  return divideExactly(q, d.t.begin()->second);
}

/// Fuses a side's (one or two) index sources into one matrix index: the slow
/// index's stride must be the fast one's times the fast extent, which is what
/// makes the pair a dense numbering of one matrix dimension. Failing an exact
/// match, the ratio of the strides may be assumed equal to the fast extent, as
/// sameOrAssumed assumes, recorded in `note`.
static Expected<std::optional<FusedIndex>>
fuseIndices(ArrayRef<unsigned> ids, ArrayRef<Polynomial> coef,
            ArrayRef<IndexSource> indices, const AtomTable &A,
            GemmBodyNote &note, bool fuseAssumed) {
  if (ids.size() == 1)
    return FusedIndex{coef[ids[0]], indices[ids[0]].extent, {ids[0]}};
  auto fused = [&](unsigned fast, unsigned slow) {
    return FusedIndex{
        coef[fast], indices[fast].extent * indices[slow].extent, {fast, slow}};
  };
  for (unsigned f = 0; f < 2; ++f) {
    unsigned fast = ids[f], slow = ids[1 - f];
    if (coef[fast] * indices[fast].extent == coef[slow])
      return fused(fast, slow);
  }
  if (!fuseAssumed)
    return std::nullopt;
  for (unsigned f = 0; f < 2; ++f) {
    unsigned fast = ids[f], slow = ids[1 - f];
    std::optional<Polynomial> ratio = divideByTerm(coef[slow], coef[fast]);
    if (!ratio)
      continue;
    Expected<bool> same = sameOrAssumed(*ratio, indices[fast].extent, A, note,
                                        /*withConstant=*/true);
    if (!same)
      return same.takeError();
    if (*same)
      return fused(fast, slow);
  }
  return std::nullopt;
}

/// Partitions the index sources by the operand they move, fuses each side into
/// one matrix index, and orients the product so that the output is
/// column-major.
static Expected<Orientation>
orient(ArrayRef<IndexSource> indices, const AddressSplit &op0,
       const AddressSplit &op1, const AddressSplit &out,
       const OperandAddresses &ops, int64_t elemSize, const AtomTable &A,
       GemmBodyNote &note, bool fuseAssumed) {
  // Which group is "M" is not decided here: both assignments describe the
  // same product (one is the transpose of the other).
  SmallVector<unsigned, 2> g0, g1;
  for (unsigned i = 0; i < indices.size(); ++i) {
    bool in0 = !op0.coef[i].isZero(), in1 = !op1.coef[i].isZero(),
         inC = !out.coef[i].isZero();
    if (!in0 && !in1 && !inC) {
      // The threads at 0 pass a guard by a constant whatever the launch is.
      int64_t extent = 0;
      if (!indices[i].extent.isConstant(&extent) ||
          (extent > 1 && note.beta != 0))
        return refuse("an index that moves nothing decides how often the "
                      "product runs");
      continue;
    }
    if (in0 && in1)
      return refuse("an index moves BOTH operands: this is not a matrix "
                    "product");
    if (!inC)
      return refuse("an index moves an operand but not the output: the "
                    "contraction is not fully reduced");
    (in0 ? g0 : g1).push_back(i);
  }
  if (g0.empty() || g1.empty())
    return refuse("could not separate the two operands' free indices");
  if (g0.size() > 2 || g1.size() > 2)
    return refuse("more than two fused indices on one side (unsupported; "
                  "refusing to guess the fusion order)");

  auto fuse = [&](ArrayRef<unsigned> ids, ArrayRef<Polynomial> coef) {
    return fuseIndices(ids, coef, indices, A, note, fuseAssumed);
  };
  Expected<std::optional<FusedIndex>> f0 = fuse(g0, op0.coef);
  if (!f0)
    return f0.takeError();
  Expected<std::optional<FusedIndex>> f1 =
      *f0 ? fuse(g1, op1.coef) : std::optional<FusedIndex>();
  if (!f1)
    return f1.takeError();
  if (!*f0 || !*f1)
    return refuse("an operand's two free indices are not a dense fused "
                  "numbering (stride/extent mismatch)");
  Expected<std::optional<FusedIndex>> c0 = fuse((*f0)->order, out.coef);
  if (!c0)
    return c0.takeError();
  Expected<std::optional<FusedIndex>> c1 = std::optional<FusedIndex>();
  if (*c0 && (*c0)->order == (*f0)->order)
    c1 = fuse((*f1)->order, out.coef);
  if (!c1)
    return c1.takeError();
  if (!*c1 || (*c1)->order != (*f1)->order)
    return refuse("the output does not use the same fused numbering as the "
                  "operands");
  if (Error E = checkAssumedCount(note))
    return std::move(E);

  // Canonical orientation: the index group that is contiguous in the output is
  // M, which makes the output column-major with ldc = M, the form every host
  // GEMM entry point takes, and makes the choice independent of source order.
  int64_t k0 = 0, k1 = 0;
  bool op0IsRow = (*c0)->unitStride.isConstant(&k0) && k0 == elemSize;
  bool op1IsRow = (*c1)->unitStride.isConstant(&k1) && k1 == elemSize;
  if (op0IsRow == op1IsRow)
    return refuse("no operand's free index is contiguous in the output (or "
                  "both are), so the output is not a dense M x Ncols matrix");
  const bool aIsOp0 = op0IsRow;
  const FusedIndex &row = aIsOp0 ? **f0 : **f1, &col = aIsOp0 ? **f1 : **f0;
  Orientation O{
      aIsOp0,         row.unitStride, row.extent,
      col.unitStride, col.extent,     (aIsOp0 ? *c1 : *c0)->unitStride,
      row.order,      col.order,      false};
  const int64_t aStep = ops.step[aIsOp0 ? 0 : 1];
  const int64_t bStep = ops.step[aIsOp0 ? 1 : 0];

  // A must be K-contiguous: the host runtimes read A as an M x K row-major
  // block (aColMajor == 0). If the other operand were the K-contiguous one the
  // product would have to be emitted transposed, which is not implemented.
  if (aStep != elemSize)
    return refuse("the operand carrying the output's contiguous index is not "
                  "contiguous along the reduction axis; emitting this product "
                  "would require the transposed orientation, which is not "
                  "implemented");
  O.bColMajor = (bStep == elemSize);
  if (!O.bColMajor) {
    // K-strided B: the reduction step is ldb and the column step must be one
    // element.
    int64_t cs = 0;
    if (!O.ldb.isConstant(&cs) || cs != elemSize)
      return refuse("B is K-strided but its column step is not one element");
    O.ldb = Polynomial::constant(bStep);
  }
  return O;
}

/// Fills the extents and leading dimensions of `note`, in elements, and the
/// indices the launch has to have a thread for every value of.
static Error runtimeDims(const ChainAnalysis &C, const Orientation &O,
                         const Polynomial &kPoly, int64_t elemSize,
                         GemmBodyNote &note) {
  std::optional<Polynomial> lda = divideExactly(O.lda, elemSize);
  std::optional<Polynomial> ldb =
      lda ? divideExactly(O.ldb, elemSize) : std::nullopt;
  std::optional<Polynomial> ldc =
      ldb ? divideExactly(O.ldc, elemSize) : std::nullopt;
  if (!ldc)
    return refuse("a leading dimension is not a whole number of elements");
  const Polynomial *dims[kNumGemmDims];
  dims[DimM] = &O.rows;
  dims[DimNcols] = &O.cols;
  dims[DimK] = &kPoly;
  dims[DimLda] = &*lda;
  dims[DimLdb] = &*ldb;
  dims[DimLdc] = &*ldc;
  for (unsigned i = 0; i < kNumGemmDims; ++i) {
    Expected<RuntimeDim> d = runtimeDimOf(*dims[i], C.atoms);
    if (!d)
      return d.takeError();
    note.dims[i] = std::move(*d);
  }
  // A strided loop reaches its bound from any launch, and every launch has a
  // thread at 0.
  for (unsigned i : concat<const unsigned>(O.rowOrder, O.colOrder)) {
    const IndexSource &idx = C.indices[i];
    if (idx.strided || idx.extent == Polynomial::constant(1))
      continue;
    Expected<RuntimeDim> bound = runtimeDimOf(idx.extent, C.atoms);
    if (!bound)
      return bound.takeError();
    note.covered.push_back({idx.launch, std::move(*bound)});
  }
  return Error::success();
}

/// The product's shape at profile scale. Column extents must be fixed by the
/// launch geometry (a CTA span, or a compile-time bound); the row extent then
/// follows exactly from the profiled execution counts. A missing count refuses
/// the site.
static Expected<ProfileShape>
profileShape(const ChainAnalysis &C, const SiteProfileHeader &hdr,
             const ProfileMap &prof, const Orientation &O,
             const Instruction *epilogue, const Polynomial &trip,
             const Polynomial &kPoly) {
  ProfileShape P;
  P.ctaPerLaunch = std::max(1u, hdr.maxGridDim[0]) *
                   std::max(1u, hdr.maxGridDim[1]) *
                   std::max(1u, hdr.maxGridDim[2]);
  if (!hdr.launchCount || hdr.launchCount % P.ctaPerLaunch)
    return refuse("profile header launch count is not a whole number of "
                  "grids");
  P.launches = (unsigned)(hdr.launchCount / P.ctaPerLaunch);

  uint64_t profNcols = 1;
  for (unsigned i : O.colOrder) {
    std::optional<unsigned> e = profileExtent(C.indices[i], hdr);
    if (!e || *e == 0)
      return refuse("the profile does not fix the extent of a column index "
                    "(launch geometry gives no bound for " +
                    C.indices[i].name + ")");
    profNcols *= *e;
  }

  for (const ChainMember &m : C.chain) {
    std::optional<size_t> slot = slotOf(m.fma);
    if (!slot)
      return refuse("a chain member's fma carries no profile index");
    auto it = prof.find(*slot);
    if (it == prof.end() || it->second.exec == 0)
      return refuse("a chain member's fma has no profiled execution count");
    P.macs += it->second.exec;
  }

  uint64_t rowsTimesCols = 0;
  if (epilogue) {
    auto it = prof.end();
    if (std::optional<size_t> slot = slotOf(epilogue))
      it = prof.find(*slot);
    if (it == prof.end() || it->second.exec == 0)
      return refuse("the accumulating epilogue has no profiled execution "
                    "count, and it is the only exact source for the row "
                    "extent");
    const uint64_t profEpilogue = it->second.exec;
    if (profEpilogue % P.launches)
      return refuse("profiled epilogue count is not a whole number of "
                    "launches");
    rowsTimesCols = profEpilogue / P.launches;
  } else {
    // beta == 0: no epilogue to count, so K must be a compile-time trip count.
    int64_t tripConst = 0;
    if (!trip.isConstant(&tripConst) || tripConst <= 0)
      return refuse("no accumulating epilogue and a runtime reduction length: "
                    "the profile cannot fix M and K separately");
    uint64_t k = (uint64_t)C.chain.size() * (uint64_t)tripConst;
    if (P.macs % ((uint64_t)P.launches * k))
      return refuse("profiled MAC count is not divisible by launches*K");
    rowsTimesCols = P.macs / ((uint64_t)P.launches * k);
  }
  if (rowsTimesCols == 0 || rowsTimesCols % profNcols)
    return refuse("profiled output-element count " +
                  std::to_string(rowsTimesCols) +
                  " is not a multiple of the reconstructed column count " +
                  std::to_string(profNcols));
  P.N = (unsigned)profNcols;
  P.M = (unsigned)(rowsTimesCols / profNcols);
  uint64_t denom = (uint64_t)P.launches * rowsTimesCols;
  if (!denom || P.macs % denom)
    return refuse("profiled MAC count is not divisible by launches*M*Ncols");
  P.K = (unsigned)(P.macs / denom);
  if (!P.M || !P.N || !P.K)
    return refuse("a reconstructed profile-scale extent is zero");

  // Per-CTA tile: drop the index factors that are spread across blocks.
  uint64_t colSpread = 1, rowSpread = 1;
  for (unsigned i : O.colOrder)
    if (C.indices[i].launch.block >= 0) {
      std::optional<unsigned> e = profileExtent(C.indices[i], hdr);
      if (!e || !*e)
        return refuse("cannot size the per-CTA column tile");
      colSpread *= *e;
    }
  for (unsigned i : O.rowOrder)
    if (C.indices[i].launch.block >= 0) {
      std::optional<unsigned> e = profileExtent(C.indices[i], hdr);
      if (!e || !*e)
        return refuse("cannot size the per-CTA row tile");
      rowSpread *= *e;
    }
  if (!colSpread || !rowSpread || P.N % colSpread || P.M % rowSpread)
    return refuse("the product does not divide evenly into per-CTA tiles");
  P.tileN = (unsigned)(P.N / colSpread);
  P.tileM = (unsigned)(P.M / rowSpread);
  if (!P.tileM || !P.tileN)
    return refuse("a per-CTA tile extent is zero");
  // Cross-check the symbolic K against the profile when K is compile-time.
  int64_t kc = 0;
  if (kPoly.isConstant(&kc) && kc > 0 && (unsigned)kc != P.K)
    return refuse("compile-time K (" + std::to_string(kc) +
                  ") disagrees with the profiled reduction length (" +
                  std::to_string(P.K) + ")");
  return P;
}

/// Reconstructs one contraction chain into a library-call handle and its
/// profile-scale shape. Nothing is defaulted: every field is either derived or
/// the chain is refused, with the reason as the error.
static Expected<RecognizedChain>
analyzeChain(Function &F, ScalarEvolution &SE, const DominatorTree &DT,
             const LoopInfo &LI, const SiteProfileHeader &hdr,
             const ProfileMap &prof, ArrayRef<ChainMember> chain,
             bool fuseAssumed) {
  const DataLayout &DL = F.getParent()->getDataLayout();
  Type *eltTy = chain[0].aLoad->getType();
  const int64_t elemSize = (int64_t)DL.getTypeAllocSize(eltTy).getFixedValue();
  for (const ChainMember &m : chain)
    if (m.aLoad->getType() != eltTy || m.bLoad->getType() != eltTy)
      return refuse("chain members disagree on element type");
  // A runtime-shape product has no realization but the library call.
  if (std::optional<std::string> why =
          libraryElementRefusal(matrixFormatOf(eltTy)))
    return refuse(*why);

  ChainAnalysis C(SE, chain);
  RecognizedChain out;
  RuntimeGemmHandle &H = out.H;
  GemmBodyNote &note = H.library;
  Expected<OutputStore> store = findOutputStore(chain, SE, DT);
  if (!store)
    return store.takeError();
  // C = A*B + beta*C.
  note.beta = store->epilogue ? 1.0 : 0.0;
  if (Error E = collectIndexSources(C, store->store, DT, LI))
    return std::move(E);
  Expected<OperandAddresses> ops = operandAddresses(C);
  if (!ops)
    return ops.takeError();
  Expected<Polynomial> trip = reductionLength(C);
  if (!trip)
    return trip.takeError();
  if (Error E = flattenMembers(C, *ops, *trip, note))
    return std::move(E);
  std::optional<AddressSplit> op0 = splitAll(ops->at[0][0], C.indices);
  std::optional<AddressSplit> op1 =
      op0 ? splitAll(ops->at[1][0], C.indices) : std::nullopt;
  if (!op1)
    return refuse("an operand address is not affine in the recognized index "
                  "sources");

  Expected<AddressSplit> cSplit = outputAddress(C, store->store);
  if (!cSplit)
    return cSplit.takeError();

  Expected<Orientation> O = orient(C.indices, *op0, *op1, *cSplit, *ops,
                                   elemSize, C.atoms, note, fuseAssumed);
  if (!O)
    return O.takeError();
  note.aColMajor = false;
  note.cColMajor = true; // by construction of the orientation
  note.bColMajor = O->bColMajor;
  const Polynomial kPoly = Polynomial::constant((int64_t)chain.size()) * *trip;
  if (Error E = runtimeDims(C, *O, kPoly, elemSize, note))
    return std::move(E);

  std::optional<LaunchRef> aRef =
      C.atoms.basePointer(O->aIsOp0 ? op0->base : op1->base);
  std::optional<LaunchRef> bRef =
      C.atoms.basePointer(O->aIsOp0 ? op1->base : op0->base);
  std::optional<LaunchRef> cRef = C.atoms.basePointer(cSplit->base);
  if (!aRef || !bRef || !cRef)
    return refuse("an operand does not root in a parameter of the optimized "
                  "body");
  if (*cRef == *aRef || *cRef == *bRef)
    return refuse("the product is stored to one of its operands, and the "
                  "library call takes no operand it writes");
  note.aParam = aRef->param;
  note.aOffset = aRef->offset;
  note.bParam = bRef->param;
  note.bOffset = bRef->offset;
  note.cParam = cRef->param;
  note.cOffset = cRef->offset;
  // A recognized nest is the whole body: the caller refuses a body with an
  // effect besides the product's store.
  note.standalone = true;
  H.cStore = store->store;
  H.epilogue = store->epilogue;
  for (const ChainMember &m : chain) {
    H.fmas.push_back(m.fma);
    H.fmuls.push_back(m.fmul);
    H.aLoads.push_back(O->aIsOp0 ? m.aLoad : m.bLoad);
  }

  Expected<ProfileShape> P =
      profileShape(C, hdr, prof, *O, store->epilogue, *trip, kPoly);
  if (!P)
    return P.takeError();
  if (std::optional<std::string> why =
          leadingDimRefusal(note, P->M, P->N, P->K))
    return refuse(*why);
  out.profile = *P;
  return std::move(out);
}

/// One reduction loop of a contraction chain: a closed fma/phi cycle over two
/// loads whose addresses are affine in the loop with constant byte steps. The
/// trip count may be a runtime value.
static Expected<ChainMember> matchChainMember(Loop *L, PHINode &phi,
                                              ScalarEvolution &SE,
                                              BasicBlock *latch) {
  Expected<ReductionCycle> rc = matchReductionCycle(L, phi, latch);
  if (!rc)
    return rc.takeError();
  if (std::optional<StringRef> shape = reductionLoopShapeRefusal(*L))
    return refuse(*shape);
  const SCEV *btc = SE.getBackedgeTakenCount(L);
  if (isa<SCEVCouldNotCompute>(btc))
    return refuse("backedge-taken count is not computable");
  ChainMember out;
  out.L = L;
  out.phi = &phi;
  out.fma = rc->fma;
  out.fmul = rc->fmul;
  out.aLoad = rc->aLoad;
  out.bLoad = rc->bLoad;
  out.aAddr = SE.getSCEV(rc->aLoad->getPointerOperand());
  out.bAddr = SE.getSCEV(rc->bLoad->getPointerOperand());
  out.trip = SE.getAddExpr(btc, SE.getOne(btc->getType()));
  out.init = phi.getIncomingValueForBlock(L->getLoopPreheader());
  return out;
}

// The members that continue another one, by index: `next` of the member each
// continues, -1 for none, and whether a member continues one. A member
// continues the one whose accumulator it starts from.
namespace {
struct ChainLinks {
  SmallVector<int, 8> next;
  SmallVector<bool, 8> continues;
};
} // namespace

static ChainLinks linkChains(ArrayRef<ChainMember> members, ScalarEvolution &SE,
                             const DominatorTree &DT) {
  const unsigned n = members.size();
  ChainLinks links;
  links.next.assign(n, -1);
  links.continues.assign(n, false);
  for (unsigned j = 0; j < n; ++j)
    for (unsigned i = 0; i < n; ++i)
      if (i != j && holdsAccumulator(members[j].init, members[i], SE, DT)) {
        links.next[i] = (int)j;
        links.continues[j] = true;
      }
  return links;
}

// The product `R` recognized in F from the reduction loops `chain`, as matmul
// `id`.
static RecognizedMatmul recognizedFromChain(const Options &O, const Function &F,
                                            ArrayRef<ChainMember> chain,
                                            RecognizedChain &&R, unsigned id) {
  const ProfileShape &P = R.profile;
  RecognizedMatmul am;
  am.id = id;
  // M/N are the per-CTA tile the accuracy model simulates; the full product
  // is globalM/globalN/globalK.
  am.M = P.tileM;
  am.N = P.tileN;
  am.K = P.K;
  am.globalM = P.M;
  am.globalN = P.N;
  am.globalK = P.K;
  am.gridCTAs = P.ctaPerLaunch;
  am.elemType = matrixFormatOf(chain[0].aLoad->getType());
  am.handle = std::move(R.H);
  am.outputValue = chain.back().fma;
  for (const ChainMember &m : chain)
    for (BasicBlock *BB : m.L->blocks())
      for (Instruction &I : *BB)
        am.footprint.insert(&I);
  if (Instruction *epilogue = am.runtimeGemm().epilogue)
    am.footprint.insert(epilogue);

  if (O.Diagnostics.Print) {
    const GemmBodyNote &g = am.runtimeGemm().library;
    llvm::errs() << "[poseidon] " << F.getName() << ": recognized GEMM from "
                 << chain.size() << " reduction loop(s)\n"
                 << "[poseidon]   C = A^T*B + beta*C  beta=" << g.beta << '\n'
                 << "[poseidon]   M=" << runtimeDimString(g.dims[DimM])
                 << "  Ncols=" << runtimeDimString(g.dims[DimNcols])
                 << "  K=" << runtimeDimString(g.dims[DimK]) << '\n'
                 << "[poseidon]   lda=" << runtimeDimString(g.dims[DimLda])
                 << "  ldb=" << runtimeDimString(g.dims[DimLdb])
                 << "  ldc=" << runtimeDimString(g.dims[DimLdc]) << '\n'
                 << "[poseidon]   aColMajor=" << (g.aColMajor ? 1 : 0)
                 << " bColMajor=" << (g.bColMajor ? 1 : 0)
                 << " cColMajor=" << (g.cColMajor ? 1 : 0)
                 << "  C=" << launchRefString({g.cParam, g.cOffset}, "param")
                 << " A=" << launchRefString({g.aParam, g.aOffset}, "param")
                 << " B=" << launchRefString({g.bParam, g.bOffset}, "param")
                 << '\n';
    for (const auto &[x, y] : g.assumedEqual)
      llvm::errs() << "[poseidon]   dense only if "
                   << launchRefString(x, "param")
                   << " == " << launchRefString(y, "param")
                   << " (checked at the launch)\n";
    for (const auto &[x, c] : g.assumedConstant)
      llvm::errs() << "[poseidon]   dense only if "
                   << launchRefString(x, "param") << " == " << c
                   << " (checked at the launch)\n";
    llvm::errs() << "[poseidon]   profile shape M=" << P.M << " Ncols=" << P.N
                 << " K=" << P.K << " (per-CTA tile " << P.tileM << 'x'
                 << P.tileN << ", launches=" << P.launches
                 << " CTAs/launch=" << P.ctaPerLaunch << " MACs=" << P.macs
                 << ")\n";
  }
  return am;
}

void findRuntimeShapeMatmuls(const Options &O, Function &F, ScalarEvolution &SE,
                             LoopInfo &LI,
                             const SiteProfileHeader &profileHeader,
                             const ProfileMap &prof,
                             SmallVectorImpl<RecognizedMatmul> &out) {
  assert(Target::of(F).isDevice() && "a runtime-shape product is device code");
  if (profileHeader.launchCount == 0) {
    if (O.Diagnostics.Print)
      llvm::errs()
          << "[poseidon] " << F.getName()
          << ": no profile header (launchCount=0); a runtime-shape "
             "product cannot be priced without one, so it is skipped\n";
    return;
  }

  // Loops a scalar-loop matmul in `out` already claims are left to it.
  SmallPtrSet<const Instruction *, 8> claimed;
  for (const RecognizedMatmul &am : out)
    if (am.isConstantShape())
      claimed.insert(am.scalarLoop().fma);

  DominatorTree DT(F);

  SmallVector<ChainMember, 8> members;
  forEachInnermostLoop(LI, [&](Loop *L) {
    BasicBlock *latch = L->getLoopLatch();
    if (!latch)
      return;
    for (PHINode &phi : L->getHeader()->phis()) {
      if (!phi.getType()->isFloatingPointTy())
        continue;
      Expected<ChainMember> m = matchChainMember(L, phi, SE, latch);
      if (m) {
        members.push_back(*m);
        continue;
      }
      std::string why = toString(m.takeError());
      if (O.Diagnostics.Print)
        llvm::errs() << "[poseidon]   reject phi in " << F.getName() << ": "
                     << why << ':' << phi << '\n';
    }
  });
  if (O.Diagnostics.Print)
    llvm::errs() << "[poseidon] " << F.getName() << ": " << members.size()
                 << " candidate reduction loop(s)\n";
  if (members.empty())
    return;

  const ChainLinks links = linkChains(members, SE, DT);

  unsigned nextId = static_cast<unsigned>(out.size());
  for (unsigned h = 0; h < members.size(); ++h) {
    if (links.continues[h])
      continue;
    if (!isPositiveZeroSeed(members[h].init)) {
      if (O.Diagnostics.Print)
        llvm::errs() << "[poseidon]   loop " << h
                     << " is a chain head whose accumulator does not start at "
                        "+0.0; not a fresh contraction\n";
      continue;
    }
    SmallVector<ChainMember, 8> chain;
    for (int c = (int)h; c >= 0; c = links.next[c])
      chain.push_back(members[c]);
    if (llvm::any_of(chain, [&](const ChainMember &m) {
          return claimed.contains(m.fma);
        }))
      continue;

    Expected<RecognizedChain> R = analyzeChain(
        F, SE, DT, LI, profileHeader, prof, chain, O.Matmul.FuseAssumed);
    // A library call replaces the whole launch.
    if (R && llvm::any_of(instructions(F), [&](const Instruction &I) {
          return &I != R->H.cStore && hasEffect(I);
        }))
      R = refuse("the body has an effect besides the product's store, which "
                 "the library call in place of its launch would lose");
    if (!R) {
      std::string why = toString(R.takeError());
      if (O.Diagnostics.Print)
        llvm::errs() << "[poseidon] " << F.getName() << ": reduction chain of "
                     << chain.size()
                     << " loop(s) is not a library-call runtime-shape product: "
                     << why << '\n';
      continue;
    }
    out.push_back(recognizedFromChain(O, F, chain, std::move(*R), nextId++));
  }
}

} // namespace poseidon
