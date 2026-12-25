//===- SitePrice.h - the price of a site with a strategy applied ----------===//
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The solver adds up units priced apart, which charges a conversion between two
// units whether or not both sides end in one format. Here a strategy is applied
// as a whole to a copy of the site, by the code that applies it to the site,
// and the copy is priced.
//
//===----------------------------------------------------------------------===//

#ifndef POSEIDON_SOLVE_SITE_PRICE_H
#define POSEIDON_SOLVE_SITE_PRICE_H

#include "Core/Unit.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/Support/Error.h"

#include <map>
#include <optional>
#include <utility>
#include <vector>

namespace llvm {
class BasicBlock;
class Function;
class Value;
} // namespace llvm

namespace poseidon {

class Session;
class SiteImage;
struct SiteProfileData;
struct SiteState;

/// The runs of the blocks of the site `F`: the count of a profiled operation of
/// the block or, in a block without one, that of the nearest dominating block
/// of the same loop or of the enclosing code. A block before every profiled
/// operation runs as often as the site is entered, by the profile's header, or
/// as the operation that runs most if the header does not say.
BlockRuns blockRuns(llvm::Function &F, const SiteProfileData &P);

/// Prices strategies over one site.
class SitePricer {
public:
  SitePricer(Session &S, SiteState &Site) : S(S), Site(Site) {}

  /// The change `Steps`, all of the site, make to what the profiled run spends
  /// in its arithmetic, in cost-model units: the simplified copy with them
  /// applied less the simplified copy as written, every operation priced by its
  /// row times the runs of its block, plus the price of the steps no copy can
  /// hold (SiteUnit::materializesInCopy). None when such a step is priced
  /// against others.
  llvm::Expected<std::optional<double>>
  costDelta(llvm::ArrayRef<SolutionStep> Steps);
  /// The price of the simplified copy as written, which costDelta is against.
  llvm::Expected<double> costAsWritten() { return costWith({}); }

private:
  /// The price of the simplified copy with `Steps` applied, memoized.
  llvm::Expected<double> costWith(llvm::ArrayRef<SolutionStep> Steps);
  llvm::Expected<double> price(llvm::ArrayRef<SolutionStep> Steps);

  Session &S;
  SiteState &Site;
  std::map<std::vector<std::pair<const OptimizationUnit *, size_t>>, double>
      Prices;
  /// The operations of the site as written, by opcode and callee, that are not
  /// ones a technique rewrites and that no row prices: every strategy leaves
  /// them, so they take no part in its price.
  llvm::DenseSet<std::pair<unsigned, const llvm::Value *>> Unpriced;
};

/// Applies `Steps`, whose units are the site's, to `At` and erases the
/// subgraphs they rewrite whole.
llvm::Error applySteps(SiteImage &At, llvm::ArrayRef<SolutionStep> Steps);

} // namespace poseidon
#endif // POSEIDON_SOLVE_SITE_PRICE_H
