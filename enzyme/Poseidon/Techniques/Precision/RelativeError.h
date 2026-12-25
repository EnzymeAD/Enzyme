//===- RelativeError.h - first-order error of formats in a site -----------===//
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// -poseidon-error-sum=relative: every rounding relative to the value rounded,
// weighted by the profiled sensitivity of the site's outputs to that value.
//
//===----------------------------------------------------------------------===//

#ifndef POSEIDON_TECHNIQUES_PRECISION_RELATIVE_ERROR_H
#define POSEIDON_TECHNIQUES_PRECISION_RELATIVE_ERROR_H

#include "Core/FPNode.h"
#include "Core/NumberFormat.h"

#include "llvm/ADT/MapVector.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/IR/Dominators.h"
#include "llvm/Support/Error.h"

#include <limits>
#include <optional>

namespace poseidon {

struct PrecisionCandidate;
struct Subgraph;

/// The significand bits of `f`.
unsigned significandBits(NumberFormat f);

/// The second moment of a rounding to `f` relative to the value rounded,
/// u^2 / 3 for its unit roundoff u, for a value whose profiled magnitudes lie
/// in `f`'s normal range; 1 (the whole value) for one that leaves it.
double relativeRoundingMoment(NumberFormat f, const FPNode &value);

/// The accuracy cost of rounding `value` to `f` at every execution of a use of
/// it, given the summed squares `sqSens` of (the use's gradient in the value x
/// value) and `sqGrad` of that gradient, and `sqSensSubnormal`, the part of
/// `sqSens` from values below a float's normal range (each NaN if not known). A
/// value below the normal range of `f` loses at most the least normal value,
/// whether it is flushed or kept as a subnormal, and at most itself: one that
/// underflows at some executions is not charged whole at all of them.
double roundingCost(NumberFormat f, const FPNode &value, double sqSens,
                    double sqGrad, double sqSensSubnormal);
/// The accuracy cost of rounding the result of `value` to `f`.
double roundingCost(NumberFormat f, const FPNode &value);

/// The parts of a relative accuracy cost: the lowered operations' own
/// rounding, converted values priced to first order, and converted values
/// priced by the range bound.
struct RelativeCostParts {
  double own = 0.0, firstOrder = 0.0, bound = 0.0, asWritten = 0.0;
  /// How the addend moments of the fmas whose factors are charged were bound:
  /// by its own SumSqSens, by its loop's carried values, as zero, or by its
  /// range.
  unsigned addendOwn = 0, addendCarried = 0, addendZero = 0, addendRange = 0;
};

/// A bound on sum (g d(r)/d(x) x)^2 over the executions of the operation
/// `node` computes, r, with g its gradient and x its operand `i`: how far a
/// relative rounding of x moves the output, and `sqGrad` one on sum
/// (g d(r)/d(x))^2, NaN without one; `subnormal`, one on the part of `moment`
/// from values of x below a float's normal range, NaN without one. No moment
/// when the operation has no such bound; `missing` names a profile record the
/// bound needs.
struct OperandMoment {
  std::optional<double> moment;
  double sqGrad = std::numeric_limits<double>::quiet_NaN();
  double subnormal = std::numeric_limits<double>::quiet_NaN();
  const char *missing = nullptr;
};

/// The operand moments of the operations of a site; how their bounds were
/// found is counted in `parts`.
class ReadErrors {
public:
  ReadErrors(FPGraph &G, RelativeCostParts &parts) : G(G), parts(parts) {}
  OperandMoment of(llvm::Instruction *I, FPNode *node, unsigned i);

private:
  llvm::LoopInfo &loops();

  FPGraph &G;
  RelativeCostParts &parts;
  std::optional<llvm::DominatorTree> DT;
  std::optional<llvm::LoopInfo> LI;
};

/// Whether operand `i` of `I`, the value of `node`, is a divisor that converted
/// to `f` can be zero where it is not: one the profile saw closer to zero than
/// half of `f`'s exponent range allows. A larger problem than the profiled one
/// has smaller values, and the first-order error says nothing about a division
/// by zero.
bool canVanish(const llvm::Instruction &I, unsigned i, NumberFormat f,
               const FPNode *node);

/// The accuracy cost of `candidate` under -poseidon-error-sum=relative, the
/// first-order second moment of the roundings of the program it makes: each
/// operation rounds relative to its own result in the format the candidate
/// computes it in, its written one if the candidate leaves it, weighted by the
/// operation's summed (gradient x value)^2; each value it converts to a
/// narrower format rounds relative to that value, charged at the operations
/// that read it converted: by the reader's sum for a factor, by the bound
/// SumSqGrad x max|term|^2 for a term, for a factor of an fma by the smaller of
/// that bound and 2 (SumSqSens(fma) + the addend's moment), and +inf (not
/// priced) for an operand of any other operation; the reads of one profiled
/// value combine by Minkowski's inequality, or as the producer's sum when they
/// are all its uses and that is smaller. Each rounding's cost goes to
/// `perOutput`, split evenly over the outputs whose operand trees hold the
/// operation it is charged at. With `WholeSite`, `candidate` has every change
/// to the site, and is +inf if it converts a divisor that canVanish.
llvm::Expected<double>
relativeAccuracyCost(const PrecisionCandidate &candidate, const Subgraph &SG,
                     FPGraph &G, llvm::MapVector<FPNode *, double> &perOutput,
                     RelativeCostParts &parts, bool WholeSite = false);

} // namespace poseidon
#endif // POSEIDON_TECHNIQUES_PRECISION_RELATIVE_ERROR_H
