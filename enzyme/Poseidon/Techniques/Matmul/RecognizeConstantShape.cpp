//===- RecognizeConstantShape.cpp - products in constant-trip reductions --===//
//
//                             Enzyme Project
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Core/NumberFormat.h"
#include "MatmulInternal.h"
#include "Polynomial.h"
#include "Profile/ProfileReader.h"
#include "Recognize.h"
#include "Sites/CallSites.h"
#include "Sites/Canonicalize.h"
#include "Support/Diagnostics.h"
#include "Support/Options.h"
#include "Support/Utils.h"
#include "Targets/Target.h"
#include "runtime/profile/ProfileFormat.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Analysis/AssumptionCache.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/PostDominators.h"
#include "llvm/Analysis/ScalarEvolution.h"
#include "llvm/Analysis/ScalarEvolutionExpressions.h"
#include "llvm/Analysis/TargetLibraryInfo.h"
#include "llvm/IR/BasicBlock.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/DataLayout.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instruction.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Operator.h"
#include "llvm/IR/PatternMatch.h"
#include "llvm/IR/Type.h"
#include "llvm/IR/Value.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/TargetParser/Triple.h"

#include <array>
#include <map>
#include <optional>
#include <string>

using namespace llvm;
using namespace llvm::PatternMatch;

namespace poseidon {

namespace {
// The address a thread reads or writes first, in bytes: `base`, which every
// thread of its block shares, and step[a] per unit of threadIdx.a.
struct ThreadAddress {
  std::array<int64_t, 3> step = {0, 0, 0};
  Polynomial base;
};
} // namespace

// `addr` as a ThreadAddress over `atoms`; an error when it moves with a thread
// index other than by a positive constant, or with a loop.
static Expected<ThreadAddress>
threadAddress(ScalarEvolution &SE, AtomTable &atoms, const SCEV *addr) {
  Expected<Polynomial> p = atoms.expand(SE, addr);
  if (!p)
    return p.takeError();
  ThreadAddress out;
  for (const auto &[term, coef] : p->t) {
    if (llvm::none_of(term, [&](unsigned a) {
          return !atoms.byId[a] ||
                 atoms.geometryOf(a).Kind == LaunchValue::ThreadIndex;
        })) {
      out.base.addTerm(term, coef);
      continue;
    }
    if (term.size() != 1 || !atoms.byId[term[0]] || coef <= 0)
      return refuse("it does not step by a positive constant per thread");
    out.step[atoms.geometryOf(term[0]).Axis] = coef;
  }
  return out;
}

// Tightens `bound` on the axis of `idx` to `ub` when `idx` is a global thread
// index, blockIdx.a * blockDim.a + threadIdx.a; an intra-block index would
// bound the tile, not the matrix.
static bool boundGlobalThreadIndex(ScalarEvolution &SE, Value *idx, uint64_t ub,
                                   ThreadIndexBounds &bound) {
  AtomTable atoms;
  Expected<Polynomial> form = atoms.expand(SE, SE.getSCEV(idx));
  if (!form) {
    consumeError(form.takeError());
    return false;
  }
  std::optional<LaunchIndex> launched = atoms.launchIndexOf(*form);
  if (!launched || launched->block < 0 || launched->block != launched->thread)
    return false;
  bound.tighten(launched->thread, ub);
  return true;
}

/// Folds `cond` into `bound` as the fact that it holds (`holds`) or fails: an
/// `and` that holds or an `or` that fails of compares of a global thread index
/// against a constant, a compare `(a | b) u< 2^n` of two of them included.
/// False when a leaf is not such a bound, so that a condition of any other form
/// is never taken for one.
static bool collectThreadIndexBounds(ScalarEvolution &SE, Value *cond,
                                     bool holds, ThreadIndexBounds &bound,
                                     unsigned depth = 0) {
  if (depth > 8)
    return false;
  if (auto *BO = dyn_cast<BinaryOperator>(cond)) {
    if ((BO->getOpcode() == Instruction::Or && !holds) ||
        (BO->getOpcode() == Instruction::And && holds))
      return collectThreadIndexBounds(SE, BO->getOperand(0), holds, bound,
                                      depth + 1) &&
             collectThreadIndexBounds(SE, BO->getOperand(1), holds, bound,
                                      depth + 1);
    return false;
  }
  auto *IC = dyn_cast<ICmpInst>(cond);
  if (!IC)
    return false;
  CmpInst::Predicate P = holds ? IC->getPredicate() : IC->getInversePredicate();
  Value *idx = IC->getOperand(0);
  const auto *cst = dyn_cast<ConstantInt>(IC->getOperand(1));
  if (!cst) {
    cst = dyn_cast<ConstantInt>(IC->getOperand(0));
    if (!cst)
      return false;
    idx = IC->getOperand(1);
    P = CmpInst::getSwappedPredicate(P);
  }
  if (cst->getValue().isNegative() || cst->getValue().getActiveBits() > 31)
    return false;
  uint64_t ub;
  switch (P) {
  case CmpInst::ICMP_SLT:
  case CmpInst::ICMP_ULT:
    ub = cst->getZExtValue();
    break;
  case CmpInst::ICMP_SLE:
  case CmpInst::ICMP_ULE:
    ub = cst->getZExtValue() + 1;
    break;
  default:
    return false;
  }
  if (ub == 0)
    return false;
  // (a | b) u< 2^n is how (a u< 2^n) && (b u< 2^n) folds.
  if (auto *Or = dyn_cast<BinaryOperator>(idx);
      Or && Or->getOpcode() == Instruction::Or && CmpInst::isUnsigned(P) &&
      isPowerOf2_64(ub))
    return boundGlobalThreadIndex(SE, Or->getOperand(0), ub, bound) &&
           boundGlobalThreadIndex(SE, Or->getOperand(1), ub, bound);
  return boundGlobalThreadIndex(SE, idx, ub, bound);
}

// The matrix index that steps by step[a] bytes per unit of threadIdx.a: one
// thread axis, or exactly two, byteOffset = unit * tid[fast] + unit * mult *
// tid[slow] (sum-factorized FEM contractions). Sets `unitByte` to the byte step
// of one unit of the index. An index of no axis, three axes, a non-divisible
// ratio or equal steps has fast axis Other.
static MatrixIndex classifyTidIndex(const std::array<int64_t, 3> &step,
                                    int64_t &unitByte) {
  unitByte = 0;
  MatrixIndex idx;
  idx.fast = TidAxis::Other;
  int lo = -1, hi = -1;
  for (int i = 0; i < 3; ++i) {
    if (step[i] == 0)
      continue;
    if (lo < 0 || step[i] < step[lo])
      lo = i;
    if (hi < 0 || step[i] > step[hi])
      hi = i;
  }
  const auto axes = 3 - llvm::count(step, 0);
  static const TidAxis kAxis[3] = {TidAxis::TidX, TidAxis::TidY, TidAxis::TidZ};
  if (axes == 1) {
    unitByte = step[lo];
    idx.fast = kAxis[lo];
    return idx;
  }
  if (axes != 2 || lo == hi || step[hi] % step[lo] != 0)
    return idx;
  idx.fast = kAxis[lo];
  idx.slow = kAxis[hi];
  idx.fuseMult = (unsigned)(step[hi] / step[lo]);
  unitByte = step[lo];
  return idx;
}

// The extension of the integer `v` to `wide`, distributed over the no-wrap
// arithmetic `v` is computed by: sext over nsw add, sub, mul and shl by a
// constant, zext over the nuw ones. Contract: `v` reaches the address of an
// executed load through an inbounds GEP. A wrap of any of these operations
// makes that address poison and the load undefined, so in every defined
// execution none wraps and the extension of the result equals the arithmetic
// on the extended operands. This makes the address of A[row * K + k] with int
// indices an affine function of k, which ScalarEvolution alone does not see.
static const SCEV *extendedIndex(ScalarEvolution &SE, Value *v, Type *wide,
                                 bool isSigned, unsigned depth = 0) {
  auto leaf = [&] {
    return isSigned ? SE.getSignExtendExpr(SE.getSCEV(v), wide)
                    : SE.getZeroExtendExpr(SE.getSCEV(v), wide);
  };
  auto *BO = dyn_cast<OverflowingBinaryOperator>(v);
  if (!BO || depth > 8 ||
      !(isSigned ? BO->hasNoSignedWrap() : BO->hasNoUnsignedWrap()))
    return leaf();
  auto operand = [&](unsigned i) {
    return extendedIndex(SE, BO->getOperand(i), wide, isSigned, depth + 1);
  };
  switch (BO->getOpcode()) {
  case Instruction::Add:
    return SE.getAddExpr(operand(0), operand(1));
  case Instruction::Sub:
    return SE.getMinusSCEV(operand(0), operand(1));
  case Instruction::Mul:
    return SE.getMulExpr(operand(0), operand(1));
  case Instruction::Shl:
    if (auto *C = dyn_cast<ConstantInt>(BO->getOperand(1));
        C && C->getValue().ult(wide->getIntegerBitWidth()))
      return SE.getMulExpr(operand(0),
                           SE.getConstant(APInt::getOneBitSet(
                               wide->getIntegerBitWidth(), C->getZExtValue())));
    return leaf();
  default:
    return leaf();
  }
}

// The address `ptr` of an executed load with the extended index of an
// inbounds GEP taken by extendedIndex.
static const SCEV *extendedAddress(ScalarEvolution &SE, const DataLayout &DL,
                                   Value *ptr, unsigned depth = 0) {
  auto *GEP = dyn_cast<GetElementPtrInst>(ptr);
  if (!GEP || depth > 8 || !GEP->isInBounds() || GEP->getNumIndices() != 1)
    return SE.getSCEV(ptr);
  auto *ext = dyn_cast<CastInst>(GEP->getOperand(1));
  if (!ext || !(isa<SExtInst>(ext) || isa<ZExtInst>(ext)) ||
      ext->getType() != DL.getIndexType(GEP->getType()))
    return SE.getSCEV(ptr);
  Type *idxTy = ext->getType();
  const SCEV *idx =
      extendedIndex(SE, ext->getOperand(0), idxTy, isa<SExtInst>(ext));
  const SCEV *size = SE.getConstant(
      idxTy, DL.getTypeAllocSize(GEP->getSourceElementType()).getFixedValue());
  return SE.getAddExpr(
      extendedAddress(SE, DL, GEP->getPointerOperand(), depth + 1),
      SE.getMulExpr(size, idx));
}

// The handle of the reduction `rc` of `L` when its operands index a matrix
// product: A steps by one element and B by whole elements along the
// reduction, and A's row and B's column are thread indices. An error saying
// why otherwise.
static Expected<ScalarLoopHandle> scalarLoopHandle(Loop *L,
                                                   const ReductionCycle &rc,
                                                   ScalarEvolution &SE,
                                                   const DataLayout &DL) {
  Type *phiTy = rc.aLoad->getType();
  LoadInst *aLoad = rc.aLoad;
  LoadInst *bLoad = rc.bLoad;

  // An address ScalarEvolution does not see as a recurrence of L may still
  // be one once its index's extension is distributed.
  auto address = [&](LoadInst *load) {
    const SCEV *S = SE.getSCEV(load->getPointerOperand());
    if (auto *rec = dyn_cast<SCEVAddRecExpr>(S); rec && rec->getLoop() == L)
      return S;
    return extendedAddress(SE, DL, load->getPointerOperand());
  };
  const SCEV *aAddr = address(aLoad);
  const SCEV *bAddr = address(bLoad);
  auto *aRec = dyn_cast<SCEVAddRecExpr>(aAddr);
  auto *bRec = dyn_cast<SCEVAddRecExpr>(bAddr);
  if (!aRec || !bRec || aRec->getLoop() != L || bRec->getLoop() != L)
    return refuse("an operand's address is not an affine function of the "
                  "loop's counter");
  auto *aStepC = dyn_cast<SCEVConstant>(aRec->getStepRecurrence(SE));
  auto *bStepC = dyn_cast<SCEVConstant>(bRec->getStepRecurrence(SE));
  if (!aStepC || !bStepC)
    return refuse("an operand's address does not step by a constant");
  int64_t aStrideByte = aStepC->getAPInt().getSExtValue();
  int64_t bStrideByte = bStepC->getAPInt().getSExtValue();

  // matmul A invariant
  int64_t srcByteSize = (int64_t)DL.getTypeAllocSize(phiTy).getFixedValue();
  if (aStrideByte != srcByteSize)
    return refuse("A does not step by one element along the reduction");
  // matmul B invariant
  if (bStrideByte <= 0 || bStrideByte % srcByteSize != 0)
    return refuse("B does not step by whole elements along the reduction");

  AtomTable atoms;
  Expected<ThreadAddress> aStart = threadAddress(SE, atoms, aRec->getStart());
  if (!aStart)
    return refuse("A's address is not a row of a matrix: " +
                  toString(aStart.takeError()));
  Expected<ThreadAddress> bStart = threadAddress(SE, atoms, bRec->getStart());
  if (!bStart)
    return refuse("B's address is not a column of a matrix: " +
                  toString(bStart.takeError()));
  int64_t aRowUnit = 0, bColUnit = 0;
  MatrixIndex aRow = classifyTidIndex(aStart->step, aRowUnit);
  MatrixIndex bCol = classifyTidIndex(bStart->step, bColUnit);
  if (!tidAxisIndex(aRow.fast) || !tidAxisIndex(bCol.fast))
    return refuse("A's row or B's column is not a thread index of one axis, "
                  "or of two");
  // On a shared axis a thread computes one element of a diagonal, not the
  // element of its row and its column.
  for (unsigned a = 0; a < 3; ++a)
    if (aStart->step[a] && bStart->step[a])
      return refuse("A's row and B's column run along one thread axis");

  // B's leading dimension is its step along the reduction when B is K-strided
  // (row-major), and its step per column when B is K-contiguous (col-major).
  const bool bIsRowMajor = bStrideByte != srcByteSize;
  if (bIsRowMajor && bColUnit != srcByteSize)
    return refuse("B is K-strided but its column step is not one element");

  ScalarLoopHandle h;
  h.preheader = L->getLoopPreheader();
  h.exitBB = L->getExitBlock();
  for (BasicBlock *BB : L->blocks())
    h.blocks.insert(BB);
  h.fma = rc.fma;
  h.fmul = rc.fmul;
  h.aPtr = aLoad->getPointerOperand();
  h.bPtr = bLoad->getPointerOperand();
  h.aStartSCEV = aRec->getStart();
  h.bStartSCEV = bRec->getStart();
  h.SE = &SE;
  h.aRow = aRow;
  h.bCol = bCol;
  h.aStrideByte = aStrideByte;
  h.bStrideByte = bStrideByte;
  h.aLeadingDimByte = aRowUnit;
  h.bLeadingDimByte = bIsRowMajor ? bStrideByte : bColUnit;
  return h;
}

static unsigned dimForAxis(const uint32_t (&dims)[3], TidAxis axis) {
  if (std::optional<unsigned> i = tidAxisIndex(axis))
    return dims[*i];
  return 0;
}

// Extent of a (possibly fused) matrix index: dim[fast], or dim[fast]*dim[slow]
// for a fused pair. The source's fusion multiplier must equal the profiled
// extent of the fast axis, otherwise the index is not a dense numbering of the
// block's threads; return 0 (unknown) in that case so the caller skips the
// site.
static unsigned extentForIndex(const Options &O, const uint32_t (&dims)[3],
                               const MatrixIndex &idx, StringRef what,
                               StringRef fname) {
  unsigned fastDim = dimForAxis(dims, idx.fast);
  if (!idx.fused())
    return fastDim;
  unsigned slowDim = dimForAxis(dims, idx.slow);
  if (fastDim == 0 || slowDim == 0)
    return 0;
  if (idx.fuseMult != fastDim) {
    if (O.Diagnostics.Print)
      llvm::errs() << "[poseidon] " << fname << ": fused " << what
                   << " index multiplier " << idx.fuseMult
                   << " does not match the profiled block extent " << fastDim
                   << " of its fast thread axis; the fused index is not a "
                      "dense numbering of the block's threads, so the "
                      "product is skipped rather than given a guessed "
                      "extent\n";
    return 0;
  }
  return fastDim * slowDim;
}

// Walk F's innermost scalar loops, invoking `cb` for each matmul-shaped
// reduction phi. The profile header is not consulted, so this also runs at
// profile generation.
static void forEachScalarLoopReduction(
    const Options &O, Function &F, ScalarEvolution &SE, LoopInfo &LI,
    function_ref<void(Loop *, ScalarLoopHandle &, NumberFormat, unsigned)> cb) {
  const DataLayout &DL = F.getParent()->getDataLayout();
  auto reject = [&](StringRef why) {
    if (O.Diagnostics.Print)
      llvm::errs() << "[poseidon] reject loop in " << F.getName() << ": " << why
                   << '\n';
  };
  forEachInnermostLoop(LI, [&](Loop *L) {
    BasicBlock *latch = L->getLoopLatch();
    if (!latch) {
      reject("the loop has no unique latch");
      return;
    }
    // Each header phi is tested independently, so a loop with several
    // reductions yields one matmul each; the loop's refusals are reported for
    // the phis that are products.
    std::optional<StringRef> shape = reductionLoopShapeRefusal(*L);
    unsigned trip = SE.getSmallConstantTripCount(L);
    for (PHINode &phi : L->getHeader()->phis()) {
      if (matrixFormatOf(phi.getType()) == NumberFormat::Invalid)
        continue;
      Expected<ReductionCycle> rc = matchReductionCycle(L, phi, latch);
      if (!rc) {
        consumeError(rc.takeError());
        continue;
      }
      Expected<ScalarLoopHandle> h = scalarLoopHandle(L, *rc, SE, DL);
      if (!h) {
        reject(toString(h.takeError()));
        continue;
      }
      if (shape) {
        reject(*shape);
        continue;
      }
      if (trip == 0) {
        reject("trip count is not a known constant");
        continue;
      }
      if (!isPositiveZeroSeed(
              phi.getIncomingValueForBlock(L->getLoopPreheader()))) {
        reject("the accumulator does not start at +0.0");
        continue;
      }
      cb(L, *h, matrixFormatOf(phi.getType()), trip);
    }
  });
}

void writeReductionTrips(const Options &O, Function &F, raw_ostream &OS) {
  Module &M = *F.getParent();
  if (!Target::of(M).hasInKernelMatrixRaise())
    return;
  if (F.isDeclaration())
    return;
  DominatorTree DT(F);
  LoopInfo LI(DT);
  AssumptionCache AC(F);
  TargetLibraryInfoImpl TLII(Triple(M.getTargetTriple()));
  TargetLibraryInfo TLI(TLII, &F);
  ScalarEvolution SE(F, TLI, AC, DT, LI);

  unsigned trips = 0;
  forEachScalarLoopReduction(
      O, F, SE, LI,
      [&](Loop *, ScalarLoopHandle &h, NumberFormat, unsigned trip) {
        if (std::optional<size_t> slot = slotOf(h.fma)) {
          OS << kProfileKeyReductionTrip << " = " << *slot << ' ' << trip
             << '\n';
          ++trips;
        }
      });
  if (O.Diagnostics.Print && trips)
    llvm::errs() << "[poseidon] recorded " << trips << " reduction trip(s) for "
                 << F.getName() << '\n';
}

// Strip LCSSA / single-value phis and casts from a stored value, testing
// whether it is `target`.
static bool valueReaches(const Value *v, const Value *target) {
  for (int guard = 0; v && guard < 16; ++guard) {
    if (v == target)
      return true;
    if (auto *P = dyn_cast<PHINode>(v)) {
      const Value *same = nullptr;
      bool ok = true;
      for (const Value *in : P->incoming_values()) {
        if (in == P)
          continue;
        if (!same)
          same = in;
        else if (same != in) {
          ok = false;
          break;
        }
      }
      if (ok && same) {
        v = same;
        continue;
      }
      return false;
    }
    if (auto *C = dyn_cast<CastInst>(v)) {
      v = C->getOperand(0);
      continue;
    }
    return false;
  }
  return false;
}

// The exclusive upper bound that the conditions gating the C store (outside the
// reduction loop) put on the global thread index of each axis, 0 for an axis
// they leave unbounded; none when one of them is not such a bound.
static std::optional<ThreadIndexBounds>
storeGuardBounds(Function &F, ScalarEvolution &SE, const RecognizedMatmul &m,
                 const StoreInst *cStore) {
  DominatorTree DT(F);
  const BasicBlock *SB = cStore->getParent();
  ThreadIndexBounds bound;
  for (BasicBlock &BB : F) {
    if (m.scalarLoop().blocks.count(&BB))
      continue;
    Instruction *T = BB.getTerminator();
    if (T->getNumSuccessors() < 2)
      continue;
    for (unsigned i = 0, e = T->getNumSuccessors(); i < e; ++i) {
      // The edge query rejects a duplicated edge on its own, so a two-way
      // branch to one block dominates nothing and contributes no fact.
      if (!DT.dominates(BasicBlockEdge(&BB, T->getSuccessor(i)), SB))
        continue;
      Value *Cond = nullptr;
      if (!match(T, m_Br(m_Value(Cond), m_BasicBlock(), m_BasicBlock())) ||
          !collectThreadIndexBounds(SE, Cond, /*holds=*/i == 0, bound))
        return std::nullopt;
    }
  }
  return bound;
}

// Per thread axis that moves the address `at`, the launch index it is part of:
// with blockIdx where the block moves the address as the thread does. None when
// the rest of the address is not where a pointer parameter points.
static std::optional<std::array<LaunchIndex, 3>>
launchIndicesOf(const AtomTable &atoms, const ThreadAddress &at) {
  std::array<LaunchIndex, 3> along;
  Polynomial base = at.base;
  for (int a = 0; a < 3; ++a) {
    if (!at.step[a])
      continue;
    along[a].thread = a;
    const Polynomial blockTerm = atoms.formOf({a, a}) - atoms.formOf({-1, a});
    Polynomial rest = base - Polynomial::constant(at.step[a]) * blockTerm;
    if (rest.t.size() >= base.t.size())
      continue;
    along[a].block = a;
    base = std::move(rest);
  }
  if (!atoms.basePointer(base))
    return std::nullopt;
  return along;
}

StoreInst *productStore(Function &F, const RecognizedMatmul &m) {
  for (Instruction &I : instructions(F))
    if (auto *S = dyn_cast<StoreInst>(&I);
        S && tracePointerRoot(S->getPointerOperand()).param >= 0 &&
        valueReaches(S->getValueOperand(), m.outputValue))
      return S;
  return nullptr;
}

std::optional<OutputExtents>
constantOutputExtents(const RecognizedMatmul &m, const ThreadIndexBounds &guard,
                      unsigned axM, unsigned axN) {
  if (!m.globalM || !m.globalN)
    return std::nullopt;
  const uint64_t K = m.K, profileK = m.globalK;
  // Rescaling by K / globalK is sound only for an extent that tracks matrix
  // order (equal to globalK at profile scale): rescaling any other fabricates
  // an extent, and a library call would read past its operand.
  if (K == profileK || (m.globalM == profileK && m.globalN == profileK))
    return OutputExtents{(unsigned)(m.globalM * K / profileK),
                         (unsigned)(m.globalN * K / profileK), false};
  if (guard.ub[axM] && guard.ub[axN])
    return OutputExtents{(unsigned)guard.ub[axM], (unsigned)guard.ub[axN],
                         true};
  return std::nullopt;
}

Expected<std::optional<GemmBodyNote>>
constantShapeLibraryNote(const Options &O, Function &F,
                         const RecognizedMatmul &m) {
  assert(m.isConstantShape() && "a constant-shape product");
  auto refuse = [&](const Twine &why) -> std::optional<GemmBodyNote> {
    if (O.Diagnostics.Print)
      llvm::errs() << "[poseidon] " << F.getName() << ": " << why << '\n';
    return std::nullopt;
  };
  GemmBodyNote note;

  // The raiser reports m.M/m.N as the per-block tile and m.K as the K-loop
  // trip, which for a full-reduction square GEMM is the global dim, so the
  // dispatch dimension is m.K. Require FP64, A contiguous along K, and B either
  // row-major K-strided by N or col-major (K-contiguous).
  const ScalarLoopHandle &h = m.scalarLoop();
  if (std::optional<std::string> why = libraryElementRefusal(m.elemType))
    return refuse(*why);
  int64_t K = (int64_t)m.K;
  if (m.K == ~0u || K <= 0)
    return refuse("the reduction length is not known");
  if (h.aStrideByte != 8)
    return refuse("A is not a row-major matrix of doubles");
  bool bColMajor;
  if (h.bStrideByte == 8)
    bColMajor = true;
  else if (h.bStrideByte == K * 8)
    bColMajor = false;
  else
    return refuse("B steps by " + Twine(h.bStrideByte) +
                  " bytes along the reduction, neither one double nor a row "
                  "of " +
                  Twine(K));
  std::optional<unsigned> axM = tidAxisIndex(h.aRow.fast);
  std::optional<unsigned> axN = tidAxisIndex(h.bCol.fast);
  if (!axM || !axN || *axM == *axN)
    return refuse("the product's rows and columns do not run along two thread "
                  "axes");

  LaunchRef aRoot = tracePointerRoot(h.aPtr);
  LaunchRef bRoot = tracePointerRoot(h.bPtr);
  note.aParam = aRoot.param;
  note.aOffset = aRoot.offset;
  note.bParam = bRoot.param;
  note.bOffset = bRoot.offset;
  if (note.aParam < 0 || note.bParam < 0)
    return refuse("an operand is not read through a pointer parameter");

  int storeCount = 0;
  StoreInst *lastArgStore = nullptr;
  for (Instruction &I : instructions(F))
    if (auto *S = dyn_cast<StoreInst>(&I);
        S && tracePointerRoot(S->getPointerOperand()).param >= 0) {
      storeCount++;
      lastArgStore = S;
    }
  StoreInst *cStore = productStore(F, m);
  // A fused body's stored value reaches the matmul result only through the
  // loop's lcssa accumulator, which valueReaches may miss; with exactly one
  // argument-rooted store, that store is the C store.
  if (!cStore && storeCount == 1)
    cStore = lastArgStore;
  if (!cStore)
    return refuse("no store of the product into a pointer parameter");
  LaunchRef cRoot = tracePointerRoot(cStore->getPointerOperand());
  note.cParam = cRoot.param;
  note.cOffset = cRoot.offset;
  if (note.cParam < 0)
    return refuse("the product is not stored through a pointer parameter");

  // Library call supports only a pure GEMM body: a self-overwriting library
  // dispatch cannot represent a fused epilogue that may read its own output, so
  // the stored value (modulo lcssa) must be an instruction inside the loop.
  {
    const Value *sv = cStore->getValueOperand();
    while (const auto *phi = dyn_cast<PHINode>(sv)) {
      if (phi->getNumIncomingValues() != 1)
        break;
      sv = phi->getIncomingValue(0);
    }
    const auto *svI = dyn_cast<Instruction>(sv);
    if (!svI || !h.blocks.count(svI->getParent()))
      return refuse("the value stored to C is not the product alone but an "
                    "expression of it computed after the loop");
  }

  std::optional<ThreadIndexBounds> guard =
      storeGuardBounds(F, *h.SE, m, cStore);
  if (!guard)
    return refuse("a condition gating the GEMM store is not a thread-index "
                  "bound");

  // Every dim must be deploy scale. Leading dims come from the handle (bytes
  // to elements).
  if (!m.globalM || !m.globalN)
    return refuse("the profile does not give the extent of the product's "
                  "rows and columns");
  std::optional<OutputExtents> extents =
      constantOutputExtents(m, *guard, *axM, *axN);
  if (!extents) {
    // A warning: the solver then picks among in-kernel candidates that may
    // be materially less accurate.
    diagnose(F,
             "no library call for " + F.getName() +
                 ": a non-square product at a changed deploy scale (profile "
                 "M/N/K = " +
                 Twine(m.globalM) + "/" + Twine(m.globalN) + "/" +
                 Twine(m.globalK) + ", deploy K = " + Twine(K) +
                 ") has no recoverable geometry; profile at the deploy shape",
             DS_Warning);
    if (O.Model.StrictMode)
      return userError(
          F, "strict mode: the library-call geometry of " + F.getName() +
                 " is unrecoverable for a non-square GEMM at a changed deploy "
                 "scale, so its candidate set would be reduced; profile at the "
                 "deploy shape, or leave out -poseidon-strict-mode");
    return std::nullopt;
  }
  const unsigned gM = extents->M, gNcols = extents->Ncols;
  if (extents->fromGuard) {
    // The host stub intersects the guard with the launch geometry,
    // min(crop, gridDim * blockDim).
    note.launchCrop = true;
    note.cropMAxis = (int)*axM;
    note.cropNAxis = (int)*axN;
    if (O.Diagnostics.Print)
      llvm::errs() << "[poseidon] recovered the deploy geometry of "
                   << F.getName() << ": M=" << gM << " Ncols=" << gNcols
                   << " K=" << K << " from the index guard on thread axes "
                   << *axM << '/' << *axN << '\n';
  }
  if (!note.launchCrop) {
    if (guard->ub[*axM] && guard->ub[*axM] < gM)
      return refuse("the GEMM store is gated by row < " +
                    Twine(guard->ub[*axM]) + ", which drops rows of the " +
                    Twine(gM) + " x " + Twine(gNcols) +
                    " product the library call writes");
    if (guard->ub[*axN] && guard->ub[*axN] < gNcols)
      return refuse("the GEMM store is gated by column < " +
                    Twine(guard->ub[*axN]) + ", which drops columns of the " +
                    Twine(gM) + " x " + Twine(gNcols) +
                    " product the library call writes");
  }

  // The call takes each operand from the start of its pointer parameter, and
  // the blocks of a launch have to continue its rows and columns.
  AtomTable atoms;
  std::array<ThreadAddress, 3> at;
  std::array<std::array<LaunchIndex, 3>, 3> along;
  const SCEV *starts[3] = {h.SE->getSCEV(cStore->getPointerOperand()),
                           h.aStartSCEV, h.bStartSCEV};
  for (unsigned i = 0; i < 3; ++i) {
    Expected<ThreadAddress> start = threadAddress(*h.SE, atoms, starts[i]);
    if (!start) {
      assert(i == 0 && "A and B were recognized by their start addresses");
      return refuse("the product's store address is not an element of C: " +
                    toString(start.takeError()));
    }
    at[i] = std::move(*start);
    std::optional<std::array<LaunchIndex, 3>> indices =
        launchIndicesOf(atoms, at[i]);
    if (!indices)
      return refuse("an operand of the product does not start where its "
                    "pointer parameter points");
    along[i] = *indices;
  }
  if (!(along[0][*axM] == along[1][*axM]) ||
      !(along[0][*axN] == along[2][*axN]))
    return refuse("the blocks of the launch do not continue the rows and "
                  "columns of A, B and C alike");

  // C's layout and leading dimension from the byte step of its store address
  // along the row and column thread axes: one element along the column axis is
  // row-major, along the row axis column-major.
  const std::array<int64_t, 3> &cStep = at[0].step;
  const unsigned axOther = 3 - *axM - *axN;
  constexpr int64_t elemBytes = 8;
  int64_t ldc = 0;
  if (cStep[axOther] == 0 && cStep[*axN] == elemBytes &&
      cStep[*axM] % elemBytes == 0 && cStep[*axM] / elemBytes >= gNcols) {
    note.cColMajor = false;
    ldc = cStep[*axM] / elemBytes;
  } else if (cStep[axOther] == 0 && cStep[*axM] == elemBytes &&
             cStep[*axN] % elemBytes == 0 && cStep[*axN] / elemBytes >= gM) {
    note.cColMajor = true;
    ldc = cStep[*axN] / elemBytes;
  } else {
    return refuse("the product's store address is not a row-major or "
                  "column-major element of C");
  }
  note.aColMajor = false;
  note.bColMajor = bColMajor;
  note.dims[DimM] = RuntimeDim::constant(gM);
  note.dims[DimNcols] = RuntimeDim::constant(gNcols);
  note.dims[DimK] = RuntimeDim::constant(K);
  note.dims[DimLda] =
      RuntimeDim::constant(h.aLeadingDimByte ? h.aLeadingDimByte / 8 : K);
  note.dims[DimLdb] =
      RuntimeDim::constant(h.bLeadingDimByte ? h.bLeadingDimByte / 8 : K);
  note.dims[DimLdc] = RuntimeDim::constant(ldc);
  if (llvm::any_of(note.dims,
                   [](const RuntimeDim &d) { return d.add > kMaxDimConstant; }))
    return refuse("a dimension of the product is out of the range of the "
                  "library call's int dimensions");
  // A library call takes the place of the launch of a body whose one effect
  // is the product's store; any other body's kernel is launched after it.
  note.standalone = llvm::all_of(instructions(F), [&](const Instruction &I) {
    return &I == cStore || !hasEffect(I);
  });
  // The kept launch runs after the call has written C, so it may not read C.
  if (!note.standalone && llvm::any_of(instructions(F), [&](Instruction &I) {
        auto *L = dyn_cast<LoadInst>(&I);
        return L &&
               tracePointerRoot(L->getPointerOperand()).param == note.cParam;
      }))
    return refuse("the body reads C, which the library call writes before "
                  "the kernel that does the body's other work runs");
  return note;
}

// The guards a thread passes on its way to `preheader`, which it reaches at
// most once: each block from the entry that `preheader` does not post-dominate
// branches on a thread-index bound, and only the edge where the bound holds
// leads there. Every thread that passes them reaches `preheader`. None when
// some thread skips it for another reason.
static std::optional<ThreadIndexBounds>
guardsBefore(Function &F, ScalarEvolution &SE, BasicBlock *preheader,
             const DominatorTree &DT, const PostDominatorTree &PDT,
             const LoopInfo &LI) {
  if (LI.getLoopFor(preheader))
    return std::nullopt;
  ThreadIndexBounds bound;
  BasicBlock *X = &F.getEntryBlock();
  while (!PDT.dominates(preheader, X)) {
    Value *cond = nullptr;
    BasicBlock *onTrue = nullptr, *onFalse = nullptr;
    if (LI.getLoopFor(X) ||
        !PatternMatch::match(
            X->getTerminator(),
            PatternMatch::m_Br(PatternMatch::m_Value(cond),
                               PatternMatch::m_BasicBlock(onTrue),
                               PatternMatch::m_BasicBlock(onFalse))))
      return std::nullopt;
    const bool viaTrue = DT.dominates(BasicBlockEdge(X, onTrue), preheader);
    const bool viaFalse = DT.dominates(BasicBlockEdge(X, onFalse), preheader);
    if (viaTrue == viaFalse ||
        !collectThreadIndexBounds(SE, cond, /*holds=*/viaTrue, bound))
      return std::nullopt;
    X = viaTrue ? onTrue : onFalse;
  }
  return bound;
}

// What the loop `L` does besides accumulating the product `fma`: an effect, or
// a value other than the product that is used after the loop. None when it
// does nothing else.
static std::optional<StringRef> workBesidesProduct(const Loop &L,
                                                   const Instruction &fma) {
  for (const BasicBlock *BB : L.blocks())
    for (const Instruction &I : *BB) {
      if (hasEffect(I))
        return "the reduction loop has an effect besides the product";
      if (&I != &fma && llvm::any_of(I.users(), [&](const User *U) {
            return !L.contains(cast<Instruction>(U));
          }))
        return "the reduction loop computes a value besides the product that "
               "is used after it";
    }
  return std::nullopt;
}

Error findConstantShapeMatmuls(const Options &O, Function &F,
                               ScalarEvolution &SE, LoopInfo &LI,
                               const SiteProfileHeader &profileHeader,
                               SmallVectorImpl<RecognizedMatmul> &out) {
  assert(O.Candidates.EnableMatmul &&
         "-poseidon-enable-matmul must be enabled");
  assert(Target::of(F).hasInKernelMatrixRaise() &&
         "findConstantShapeMatmuls expects GPU (NVPTX) target");

  // Without a profile header the launch geometry (and thus M, N) is unknown;
  // launchCount == 0 means the function was never exercised, so refuse to
  // guess.
  if (profileHeader.launchCount == 0) {
    if (O.Diagnostics.Print)
      llvm::errs() << "[poseidon] " << F.getName()
                   << ": no profile header (launchCount=0); skipping all "
                      "scalar-loop matmul candidates\n";
    return Error::success();
  }

  unsigned nextId = static_cast<unsigned>(out.size());

  // Profile-scale reduction lengths recorded at profile generation, keyed by
  // the fma's probe index.
  const std::map<size_t, unsigned> &redTrip = profileHeader.redTrip;
  Error MissingTrip = Error::success();
  DominatorTree DT(F);
  PostDominatorTree PDT(F);

  forEachScalarLoopReduction(
      O, F, SE, LI,
      [&](Loop *L, ScalarLoopHandle &h, NumberFormat eltKind, unsigned trip) {
        unsigned profM = extentForIndex(O, profileHeader.maxBlockDim, h.aRow,
                                        "A-row", F.getName());
        unsigned profN = extentForIndex(O, profileHeader.maxBlockDim, h.bCol,
                                        "B-col", F.getName());
        if (profM == 0 || profN == 0) {
          if (O.Diagnostics.Print)
            llvm::errs() << "[poseidon] " << F.getName()
                         << ": profile header reports zero extent for matmul's "
                            "row/col tid axis; skipping\n";
          return;
        }

        for (unsigned a = 0; a < 3; ++a)
          h.profiledBlock[a] = profileHeader.maxBlockDim[a];
        // The in-kernel raise puts block barriers and warp-wide tensor-core
        // calls in the preheader, so every thread of a block that raises has
        // to execute it exactly once. A thread that passes the loop's guards
        // does, and a block raises only when all of its threads pass them.
        std::optional<ThreadIndexBounds> guard =
            guardsBefore(F, SE, h.preheader, DT, PDT, LI);
        const bool wholeBlock = guard.has_value();
        if (wholeBlock)
          h.loopGuard = *guard;
        else if (O.Diagnostics.Print)
          llvm::errs() << "[poseidon] " << F.getName()
                       << ": not every thread of the block reaches the "
                          "reduction loop once, so it has no in-kernel raise\n";
        // A launch of another block shape than the profiled one runs the
        // loop, so the raise joins the loop's exit, and a block that raises
        // runs nothing of the loop.
        const bool exitFromLatch =
            h.exitBB->getSinglePredecessor() == L->getLoopLatch();
        if (std::optional<StringRef> work = workBesidesProduct(*L, *h.fma))
          h.otherWork = work->str();
        if (wholeBlock && O.Diagnostics.Print) {
          if (!exitFromLatch)
            llvm::errs() << "[poseidon] " << F.getName()
                         << ": the reduction loop's exit is entered from "
                            "outside the loop, so it has no in-kernel raise\n";
          else if (!h.otherWork.empty())
            llvm::errs() << "[poseidon] " << F.getName() << ": " << h.otherWork
                         << ", so it has no in-kernel raise\n";
        }
        h.inKernelRaisable = wholeBlock && exitFromLatch && h.otherWork.empty();

        RecognizedMatmul am;
        am.id = nextId++;
        am.M = profM;
        am.N = profN;
        am.K = trip;
        // gridDim x blockDim along the row/col axes is the full GEMM output,
        // the product of gridDim the CTA count; 0 when the profile has no
        // grid dimensions.
        {
          unsigned gM = dimForAxis(profileHeader.maxGridDim, h.aRow.fast);
          unsigned gN = dimForAxis(profileHeader.maxGridDim, h.bCol.fast);
          am.globalM = gM * profM;
          am.globalN = gN * profN;
          // A fused index lives entirely inside the CTA, so a grid axis sharing
          // its fast thread axis is a batch dimension, not an extension of this
          // index; report the global shape as unknown (0) rather than fabricate
          // one.
          if (h.aRow.fused() || h.bCol.fused()) {
            am.globalM = 0;
            am.globalN = 0;
          }
          uint32_t gx = profileHeader.maxGridDim[0],
                   gy = profileHeader.maxGridDim[1],
                   gz = profileHeader.maxGridDim[2];
          am.gridCTAs = gx ? gx * (gy ? gy : 1u) * (gz ? gz : 1u) : 0u;
        }
        am.elemType = eltKind;
        am.handle = h;
        am.outputValue = h.fma;
        auto tripIt = redTrip.find(requireSlot(h.fma));
        if (tripIt == redTrip.end()) {
          MissingTrip = joinErrors(
              std::move(MissingTrip),
              userError(*h.fma,
                        "the profile of " + F.getName() +
                            " records no reduction length for this matrix "
                            "product; re-run profile generation with "
                            "-poseidon-enable-matmul"));
          return;
        }
        am.globalK = tripIt->second;
        for (BasicBlock *BB : L->blocks())
          for (Instruction &I : *BB)
            am.footprint.insert(&I);

        out.push_back(std::move(am));
      });
  return MissingTrip;
}

} // namespace poseidon
