//===- Recognize.h - what both product recognizers use ----------*- C++ -*-===//
//
//                             Enzyme Project
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef POSEIDON_TECHNIQUES_MATMUL_RECOGNIZE_H
#define POSEIDON_TECHNIQUES_MATMUL_RECOGNIZE_H

#include "Matmul.h"
#include "Polynomial.h"
#include "Sites/CallSites.h"
#include "Targets/Target.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/Twine.h"
#include "llvm/Support/Error.h"

#include <map>
#include <optional>
#include <string>
#include <utility>

namespace llvm {
class BasicBlock;
class DominatorTree;
class Instruction;
class Loop;
class PHINode;
class PostDominatorTree;
class SCEV;
class ScalarEvolution;
class Value;
} // namespace llvm

namespace poseidon {

/// Why something is not the product a recognizer looks for.
llvm::Error refuse(const llvm::Twine &why);

/// The variables of the polynomials an address, bound or trip count expands
/// into: thread indices, loop counters, and values that are the same in every
/// thread of a block.
struct AtomTable {
  /// The value of each atom; null for a loop counter.
  llvm::SmallVector<const llvm::SCEV *, 16> byId;
  llvm::DenseMap<const llvm::SCEV *, unsigned> idOf;
  /// Two reads of one field or of one launch index are one atom: the value is
  /// the launch's either way.
  std::map<LaunchRef, unsigned> idOfField;
  std::map<std::pair<LaunchValue, int>, unsigned> idOfGeometry;
  llvm::DenseMap<const llvm::Loop *, unsigned> counterOf;

  /// The atom of `S`.
  unsigned id(const llvm::SCEV *S);
  /// The atom standing for the iteration counter of `L`.
  unsigned counter(const llvm::Loop *L);
  /// The IR value of atom `a`; null for a loop counter or an expression.
  const llvm::Value *valueOf(unsigned a) const;
  /// The launch geometry atom `a` is; Kind None for any other atom.
  LaunchGeometry geometryOf(unsigned a) const;

  /// `S` as a polynomial over this table's atoms, adding the atoms it meets.
  /// An add-recurrence is start + step * counter, so the parts a block-strided
  /// loop adds to an address can be checked against each other. A part that is
  /// no sum or product is one atom when the whole block agrees on it, and an
  /// error when it may differ between threads: no index is ever dropped.
  llvm::Expected<Polynomial> expand(llvm::ScalarEvolution &SE,
                                    const llvm::SCEV *S);

  /// The atom of a launch geometry value; 0 when none has been met.
  Polynomial geometry(LaunchValue kind, int axis) const;
  /// The value of `idx` in the atoms met so far; without the term of its block
  /// index when none of them is blockIdx.block * blockDim.thread.
  Polynomial formOf(const LaunchIndex &idx) const;
  /// The launch index `p` is; none when it is not exactly one, so that it may
  /// start elsewhere than at 0 or leave gaps.
  std::optional<LaunchIndex> launchIndexOf(const Polynomial &p) const;
  /// The launch value `p` is, when it is one pointer that roots in a parameter.
  std::optional<LaunchRef> basePointer(const Polynomial &p) const;
};

/// Whether every thread that passes the gates before `target` runs it, once per
/// iteration of the loops around it. A gate is a branch that decides whether
/// `target` runs; `accept` gets its condition and whether that holds where
/// `target` runs, and says whether it is a gate the caller allows.
bool reachedThroughGates(
    const llvm::BasicBlock *target, const llvm::DominatorTree &DT,
    const llvm::PostDominatorTree &PDT,
    llvm::function_ref<bool(llvm::Value *cond, bool holds)> accept);

/// Whether `V` is the value `I` computed last, through phis, on every edge into
/// each phi but the ones `skipped` allows to bring another value.
bool holdsValue(
    const llvm::Value *V, const llvm::Instruction *I,
    const llvm::DominatorTree &DT,
    llvm::function_ref<bool(const llvm::PHINode &, unsigned)> skipped =
        [](const llvm::PHINode &, unsigned) { return false; });

/// Why no library call takes `note` where the product is M x Ncols x K: a
/// constant leading dimension is below the extent it spans, as that of a
/// sliding window A[i + k] is. None when it can.
std::optional<std::string> leadingDimRefusal(const GemmBodyNote &note,
                                             int64_t M, int64_t Ncols,
                                             int64_t K);

} // namespace poseidon
#endif // POSEIDON_TECHNIQUES_MATMUL_RECOGNIZE_H
