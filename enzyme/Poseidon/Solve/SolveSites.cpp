//===- SolveSites.cpp - the DP over a solve's units -----------------------===//
//
//                             Enzyme Project
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "BuildIdentity.h"
#include "Core/Session.h"
#include "Core/Technique.h"
#include "Model/CostModel.h"
#include "Solve.h"
#include "Support/Diagnostics.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/StructuralHash.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/raw_ostream.h"

#include <string>
#include <vector>

using namespace llvm;

namespace poseidon {

// Pricing is also where candidates are dropped, and a table hit skips pricing,
// so the hit sees every candidate the table's positions were taken without; a
// cached step names its candidate as well as its position.
static std::string candidateKey(StringRef text) { return contentDigest(text); }

static std::optional<size_t> findCandidate(const SiteUnit &unit, size_t hint,
                                           StringRef key) {
  if (hint < unit.numCandidates() &&
      candidateKey(unit.candidateName(hint)) == key)
    return hint;
  std::optional<size_t> found;
  for (size_t i = 0; i < unit.numCandidates(); ++i) {
    if (candidateKey(unit.candidateName(i)) != key)
      continue;
    if (found)
      return std::nullopt;
    found = i;
  }
  return found;
}

namespace {
// A step of a cached frontier point: the unit by kind and position, and the
// candidate by position and, for a kind whose pricing drops candidates, by
// name.
struct StoredStep {
  std::string unit, candidateKey;
  size_t index = 0, candidate = 0;
};
bool fromJSON(const json::Value &V, StoredStep &S, json::Path P) {
  json::ObjectMapper O(V, P);
  return O && O.map("unit", S.unit) && O.map("index", S.index) &&
         O.map("candidate", S.candidate) &&
         O.mapOptional("candidate_key", S.candidateKey);
}
struct StoredPoint {
  DPCost cost = 0;
  double accuracyCost = 0.0;
  std::vector<StoredStep> steps;
};
bool fromJSON(const json::Value &V, StoredPoint &P, json::Path Path) {
  json::ObjectMapper O(V, Path);
  return O && O.map("cost", P.cost) && O.map("accuracy_cost", P.accuracyCost) &&
         O.map("steps", P.steps);
}
} // namespace

// The key holds everything the table is computed from, the code that prices
// and solves it included. The candidates are part of it although the inputs
// before them decide them: a Herbie search can end differently under the same
// inputs (a timeout). The entry is filed under the digest of the key without
// the compiler, so that a rebuilt compiler replaces the entries of the one
// before it.
static Error keySiteTable(Session &S, const SiteState &st,
                          ArrayRef<SiteUnit *> units, StringRef profilePath,
                          DPTable &table) {
  const Options &O = S.Opts;
  const Function &F = *st.F;
  CacheKey &key = table.key;
  std::string body;
  raw_string_ostream bodyOS(body);
  bodyOS << StructuralHash(F, /*DetailedHash=*/true);
  // StructuralHash does not see fast-math flags, and they change what a
  // rewrite costs.
  for (const Instruction &I : instructions(F))
    if (isa<FPMathOperator>(I)) {
      bodyOS << '|';
      I.getFastMathFlags().print(bodyOS);
    }
  key.addContent("function body", body);
  for (const Technique *T : techniques())
    T->addToTableKey(key);
  key.addContent("cost model", costModelRows(S.get<CostModelState>()));

  std::vector<std::string> profilePaths = {profilePath.str()};
  append_range(profilePaths, st.get<SolvedFrom>().outputPaths);
  std::string profiles;
  for (const std::string &path : profilePaths) {
    auto buf = MemoryBuffer::getFile(path);
    if (!buf)
      return userError(F, Twine("cannot read the profile ") + path +
                              " again to key the DP table of " + F.getName() +
                              " (" + buf.getError().message() +
                              "); a profile directory must not change while a "
                              "compile reads it.");
    profiles += contentDigest((*buf)->getBuffer()) + "\n";
  }
  key.addContent("profile", profiles);
  key.add("error sum", errorSumName(st.errorSum));

  for (const auto &[name, value] : solveFlagValues(O))
    key.add(("-" + name).str(), value);
  // Under a target a matrix product enters with its domain error, sampled
  // over another range by default.
  if (st.target > 0.0)
    key.add("matrix product error", "domain error");

  std::string candidates;
  raw_string_ostream os(candidates);
  for (const SiteUnit *unit : units) {
    os << unit->keyHeader() << '\n';
    for (size_t i = 0; i < unit->numCandidates(); ++i)
      os << "  " << unit->candidateName(i) << '\n';
  }
  key.addContent("candidate set", candidates);

  SmallString<128> path(O.Cache.Dir);
  sys::path::append(path, "dp_" + key.digest() + ".json");
  table.path = path.str().str();
  key.addCompiler(kPassIdentity);
  return Error::success();
}

// Binds the cached strategies `points` to `units`; false when a step names no
// candidate of this compile.
static bool bindPoints(ArrayRef<StoredPoint> points, ArrayRef<SiteUnit *> units,
                       CostMap &accuracy, SolutionMap &solutions) {
  auto bind = [&](const StoredStep &s) -> std::optional<SolutionStep> {
    for (SiteUnit *unit : units) {
      if (unit->info().letter != s.unit || unit->indexInKind() != s.index)
        continue;
      if (!unit->info().pricingDrops) {
        if (s.candidate < unit->numCandidates())
          return SolutionStep(unit, s.candidate);
        return std::nullopt;
      }
      if (auto i = findCandidate(*unit, s.candidate, s.candidateKey))
        return SolutionStep(unit, *i);
      return std::nullopt;
    }
    return std::nullopt;
  };
  for (const StoredPoint &point : points) {
    accuracy[point.cost] = point.accuracyCost;
    SmallVector<SolutionStep> &bound = solutions[point.cost];
    for (const StoredStep &s : point.steps) {
      std::optional<SolutionStep> step = bind(s);
      if (!step)
        return false;
      bound.push_back(*step);
    }
  }
  return true;
}

Expected<std::unique_ptr<DPTable>> lookupDPTable(Session &S,
                                                 const SiteState &st,
                                                 ArrayRef<SiteUnit *> units,
                                                 StringRef profilePath) {
  auto table = std::make_unique<DPTable>();
  if (Error E = keySiteTable(S, st, units, profilePath, *table))
    return std::move(E);
  const StringRef fnName = st.F->getName();
  CacheEntryRead read = readCacheEntry(table->path, table->key);
  std::vector<StoredPoint> points, uniform;
  json::Path::Root parsed;
  const json::Object *value = read.value ? read.value->getAsObject() : nullptr;
  const json::Value *frontier = value ? value->get("frontier") : nullptr;
  const json::Value *others = value ? value->get("uniform") : nullptr;
  if (read.value && (!frontier || !fromJSON(*frontier, points, parsed) ||
                     !others || !fromJSON(*others, uniform, parsed)))
    read.unreadable = "its table does not parse";
  else if (read.value && (!bindPoints(points, units, table->costToAccuracyMap,
                                      table->costToSolutionMap) ||
                          !bindPoints(uniform, units, table->uniformAccuracy,
                                      table->uniformSolutions)))
    read.unreadable = "a step names no candidate of this compile";
  if (!read.unreadable.empty()) {
    if (S.Opts.Diagnostics.Print)
      llvm::errs() << "[poseidon] DP cache entry for " << fnName
                   << " is unreadable (" << table->path << ": "
                   << read.unreadable << "); re-solving.\n";
    table->costToAccuracyMap.clear();
    table->costToSolutionMap.clear();
    table->uniformAccuracy.clear();
    table->uniformSolutions.clear();
    return table;
  }
  if (!read.differs.empty()) {
    if (S.Opts.Diagnostics.Print)
      llvm::errs() << "[poseidon] DP cache entry for " << fnName << ' '
                   << (read.differs == "format"
                           ? "was written in another cache format"
                           : "was solved for a different " + read.differs)
                   << "; re-solving.\n";
    return table;
  }
  if (!read.value)
    return table;
  table->baseline = value->getNumber("baseline_accuracy_cost");
  table->hit = true;
  return table;
}

// The strategies of `solutions` with their accuracy costs, as the cache keeps
// them.
static json::Array storedPoints(const CostMap &accuracy,
                                const SolutionMap &solutions) {
  json::Array points;
  for (const auto &[cost, accuracyCost] : accuracy) {
    json::Array steps;
    for (const SolutionStep &step : solutions.at(cost)) {
      const SiteUnit &unit = unitOf(step);
      json::Object stored{
          {"unit", unit.info().letter},
          {"index", static_cast<int64_t>(unit.indexInKind())},
          {"candidate", static_cast<int64_t>(step.candidateIndex)}};
      if (unit.info().pricingDrops)
        stored["candidate_key"] =
            candidateKey(unit.candidateName(step.candidateIndex));
      steps.push_back(std::move(stored));
    }
    points.push_back(json::Object{{"cost", cost},
                                  {"accuracy_cost", accuracyCost},
                                  {"steps", std::move(steps)}});
  }
  return points;
}

static void writeDPTable(const Options &O, const Function &F,
                         const DPTable &table, StringRef fnName,
                         const CostMap &costToAccuracyMap,
                         const SolutionMap &costToSolutionMap,
                         double baseline) {
  // llvm::json renders nan/inf as a bare `nan` token, which is not JSON. Refuse
  // to cache this function rather than drop entries: the loader treats a table
  // as a complete frontier, so a pruned one would change a later solve's
  // answer.
  unsigned nonFinite = 0;
  for (const auto &pair : costToAccuracyMap)
    if (!std::isfinite(pair.second))
      ++nonFinite;
  if (nonFinite) {
    if (O.Diagnostics.Print)
      llvm::errs() << "[poseidon] not caching the DP table for " << fnName
                   << ": " << nonFinite << " of " << costToAccuracyMap.size()
                   << " frontier points have a non-finite accuracy cost\n";
    return;
  }

  json::Object value{
      {"site", fnName},
      {"frontier", storedPoints(costToAccuracyMap, costToSolutionMap)},
      {"uniform", storedPoints(table.uniformAccuracy, table.uniformSolutions)}};
  if (std::isfinite(baseline))
    value["baseline_accuracy_cost"] = baseline;

  if (Error E = writeCacheEntry(table.path, table.key, std::move(value))) {
    diagnose(F,
             "cannot write the DP cache entry " + table.path + ": " +
                 toString(std::move(E)),
             DS_Warning);
    return;
  }
  if (O.Diagnostics.Print)
    llvm::errs() << "[poseidon] DP table for " << fnName << " cached to "
                 << table.path << '\n';
}

// A site tolerance is a per-operation relative rounding level, so everything
// the ratio is built from has to be measured. `at` is the site the error is
// reported at.
static Error checkToleranceInputs(const Function &at, StringRef siteName,
                                  double accScale, double baseline) {
  if (!(accScale > 0.0) || !std::isfinite(accScale)) {
    std::string scaleStr;
    llvm::raw_string_ostream(scaleStr) << accScale;
    return userError(at,
                     Twine("site ") + siteName +
                         " was given an accuracy tolerance but its profile "
                         "carries a total sensitivity of " +
                         scaleStr +
                         ", so no rewrite's modelled error can be expressed "
                         "as a per-operation relative level; re-run profile "
                         "generation for this site");
  }

  if (!std::isfinite(baseline))
    return userError(at,
                     Twine("site ") + siteName +
                         " was given an accuracy tolerance but its own "
                         "baseline accuracy cost is not finite, so no "
                         "candidate's modelled error can be placed on an "
                         "absolute scale; give the site a cost budget "
                         "instead of a tolerance, or re-run profile "
                         "generation if its profile is not of this program");
  return Error::success();
}

StringRef selectorName(SolveSelector selector) {
  switch (selector) {
  case SolveSelector::DP:
    return "dp";
  case SolveSelector::Joint:
    return "joint";
  case SolveSelector::Pinned:
    return "pinned";
  }
  llvm_unreachable("every selector has a name");
}

// Whether a budget or an accuracy target can select a frontier point of this
// accuracy cost. A point whose cost is not finite stays on the frontier when
// nothing cheaper beats it, and no selection takes it.
static bool selectable(double accCost) { return std::isfinite(accCost); }

// Whether the target or the budget admits a frontier point of this cost and
// accuracy cost.
using Admits = function_ref<bool(DPCost cost, double acc)>;

// The most accurate selectable point within the budget. The frontier's
// accuracy cost falls as its cost rises, so each selectable point is the
// one its own share selects.
static std::optional<DPCost> selectWithinBudget(const CostMap &frontier,
                                                Admits withinBudget) {
  std::optional<DPCost> best;
  for (const auto &[cost, acc] : frontier)
    if (withinBudget(cost, acc) && selectable(acc) &&
        (!best || acc < frontier.at(*best)))
      best = cost;
  return best;
}

// The selectable point whose modelled relative error is within the target:
// the cheapest one under -poseidon-tau-cheapest, else the most accurate one.
// Two costs that differ by less than the cheapest point's steps can be
// mispriced by (costTieBand) are a tie: of the points within the target that
// save cost and are no costlier than that, the most accurate is taken, the
// cheaper of two equally accurate ones.
static std::optional<DPCost> selectUnderTarget(const Options &O,
                                               const CostScale &scale,
                                               const CostMap &frontier,
                                               const SolutionMap &solutions,
                                               Admits withinTarget) {
  auto meets = [&](DPCost cost, double acc) {
    return selectable(acc) && withinTarget(cost, acc);
  };
  std::optional<DPCost> best;
  for (const auto &[cost, acc] : frontier) {
    if (!meets(cost, acc))
      continue;
    if (!best || (!O.Solver.TauCheapest && acc < frontier.at(*best)))
      best = cost;
  }
  if (!best || !O.Solver.TauCheapest || *best >= 0)
    return best;
  double band = 0.0;
  for (const SolutionStep &step : solutions.at(*best))
    band += step.unit->costTieBand(step.candidateIndex);
  std::optional<DPCost> width = scale.toDPCost(band);
  if (!width)
    return best;
  DPCost tied = *best;
  for (auto it = frontier.upper_bound(*best);
       it != frontier.end() && it->first < 0 && it->first <= *best + *width;
       ++it)
    if (meets(it->first, it->second) && it->second < frontier.at(tied))
      tied = it->first;
  if (tied != *best && O.Diagnostics.Print)
    llvm::errs() << "[poseidon] cost " << scale.share(tied) << " ties with "
                 << scale.share(*best)
                 << " within the measured prices' band; the more accurate "
                    "point is selected\n";
  return tied;
}

static void printDPTable(const CostScale &scale,
                         const CostMap &costToAccuracyMap,
                         const SolutionMap &costToSolutionMap) {
  llvm::errs() << "[poseidon] DP table:\n";
  for (const auto &pair : costToAccuracyMap) {
    llvm::errs() << "  computation cost " << scale.share(pair.first)
                 << ", accuracy cost " << pair.second << ", steps:\n";
    for (const SolutionStep &step : costToSolutionMap.at(pair.first))
      llvm::errs() << "    " << unitOf(step).choiceText(step.candidateIndex)
                   << '\n';
  }
}

// A frontier of one point either is the code as written, which no
// combination of candidates is cheaper or more accurate than, or is one
// solution that is no costlier and no less accurate than every other
// combination, the code as written included.
static void noteSinglePointFrontier(const SolutionMap &frontier,
                                    size_t numCandidates) {
  if (numCandidates == 0)
    return;
  const SmallVector<SolutionStep> &only = frontier.begin()->second;
  if (only.empty())
    llvm::errs() << "[poseidon] none of the " << numCandidates
                 << " candidate(s), alone or combined, is cheaper or more "
                    "accurate than the code as written, which is the only "
                    "frontier point.\n";
  else
    llvm::errs() << "[poseidon] the only frontier point is a solution of "
                 << only.size() << " step(s) from the " << numCandidates
                 << " candidate(s); it is no costlier and no less accurate "
                    "than the code as written and every other "
                    "combination.\n";
}

// Whether the frontier point `selected`, of accuracy cost `selectedAcc`,
// replaces the code as written once the site's memory traffic is priced. A
// point the selection preferred to the code as written for its cost is taken
// only when its arithmetic and its traffic combined cost less than the code as
// written's. The selection did not prefer it for its cost when the code as
// written was not selectable (it misses the target, or its cost the budget),
// or when the selection ranks by accuracy and the point is more accurate; such
// a point is taken whatever its time. `isAsWritten` says the point applies
// nothing.
static bool takesSelectedPoint(const Options &O, const SiteState &st,
                               StringRef names, const CostScale &scale,
                               DPCost selected, double selectedAcc,
                               bool isAsWritten, double tau,
                               bool asWrittenSelectable, SolveRecord *record) {
  const bool print = O.Diagnostics.Print;
  const SolvedFrom &from = st.get<SolvedFrom>();
  if (!from.trafficCost) {
    if (print)
      llvm::errs() << "[poseidon] " << names << ": memory traffic not priced, "
                   << from.noTrafficReason << "; the arithmetic decides\n";
    return true;
  }
  const StreamPrices &prices = *from.streamPrices;
  const double arith0 = st.profiledCost;
  const double arith = arith0 * (1.0 + scale.share(selected));
  const double memory = *from.trafficCost;
  const double before = prices.combine(arith0, memory);
  const double after = prices.combine(arith, memory);
  const bool rankedByAccuracy = tau <= 0.0 || !O.Solver.TauCheapest;
  const bool selectedForCost =
      asWrittenSelectable && !(rankedByAccuracy && selectedAcc < 0.0);
  const bool taken = isAsWritten || !selectedForCost || after < before;
  if (record)
    record->time = SolveRecord::Time{arith, before, after, taken};
  if (!print)
    return taken;
  const double speedup = before / after;
  llvm::errs() << "[poseidon] " << names << ": arithmetic " << arith0 << " -> "
               << arith << ", memory " << memory << ", combined (pnorm "
               << prices.PNorm << ") " << before << " -> " << after
               << ", modelled speedup " << speedup << ", band " << prices.Band
               << ": ";
  if (isAsWritten)
    llvm::errs() << "the code as written is selected\n";
  else if (!taken)
    llvm::errs() << "not cheaper than the code as written, which stays\n";
  else if (!(after < before))
    llvm::errs() << (tau > 0.0 || asWrittenSelectable
                         ? "taken for its accuracy\n"
                         : "taken for the cost budget, which the code as "
                           "written exceeds\n");
  else if (prices.withinBand(speedup))
    llvm::errs() << "taken, its modelled gain inside the band\n";
  else
    llvm::errs() << "taken\n";
  return taken;
}

SmallVector<OptimizationUnit *>
solveOrder(const Options &O, ArrayRef<ArrayRef<SiteUnit *>> units) {
  SmallVector<SmallVector<OptimizationUnit *>, 4> siteUnits;
  for (ArrayRef<SiteUnit *> site : units)
    siteUnits.emplace_back(site.begin(), site.end());
  SmallVector<ArrayRef<OptimizationUnit *>, 4> sites(siteUnits.begin(),
                                                     siteUnits.end());
  return O.Solver.EarlyPrune ? prunedOrder(sites) : exactOrder(sites);
}

// Adds the strategy `steps` to `solutions` at `cost` or, where another strategy
// is, at the next cost that is free; returns where.
static DPCost addStrategy(CostMap &accuracy, SolutionMap &solutions,
                          DPCost cost, double acc,
                          ArrayRef<SolutionStep> steps) {
  while (accuracy.count(cost))
    ++cost;
  accuracy[cost] = acc;
  solutions[cost].assign(steps.begin(), steps.end());
  return cost;
}

// The strategies that take one candidate, by name, in every unit that has it:
// the site in one format, or in one mix of two. The solver's sum charges each
// for conversions between its units that the emitted code does not have, so
// that few of them are on its frontier.
static void uniformStrategies(const CostScale &scale,
                              ArrayRef<OptimizationUnit *> order,
                              CostMap &accuracy, SolutionMap &solutions) {
  StringMap<size_t> index;
  std::vector<SmallVector<SolutionStep>> strategies;
  for (OptimizationUnit *unit : order) {
    const SiteUnit &U = *cast<SiteUnit>(unit);
    if (U.consumesFootprint() || !U.rewrittenOutputs().empty())
      continue;
    for (size_t i = 0; i < U.numCandidates(); ++i) {
      auto [it, fresh] =
          index.try_emplace(U.candidateName(i), strategies.size());
      if (fresh)
        strategies.emplace_back();
      strategies[it->second].push_back(SolutionStep(unit, i));
    }
  }
  for (const SmallVector<SolutionStep> &steps : strategies) {
    double cost = 0.0, acc = 0.0;
    for (auto [k, step] : enumerate(steps)) {
      ArrayRef<SolutionStep> prior = ArrayRef(steps).take_front(k);
      cost += step.unit->costDelta(step.candidateIndex, prior);
      acc += step.unit->errorDelta(step.candidateIndex, prior);
    }
    if (std::optional<DPCost> onScale = scale.toDPCost(cost);
        onScale && std::isfinite(acc))
      addStrategy(accuracy, solutions, *onScale, acc, steps);
  }
}

// The steps of `steps` that are of the site `st`.
static SmallVector<SolutionStep> stepsOf(ArrayRef<SolutionStep> steps,
                                         const SiteState &st) {
  SmallVector<SolutionStep> own;
  for (const SolutionStep &step : steps)
    if (&unitOf(step).site() == &st)
      own.push_back(step);
  return own;
}

// The accuracy cost of `steps`, which the units' changes sum to `sum`, with
// each site modelled as one computation where a technique can.
static Expected<double> wholeError(Session &S, ArrayRef<SiteState *> sites,
                                   ArrayRef<SolutionStep> steps, double sum) {
  double whole = 0.0;
  for (SiteState *st : sites) {
    std::optional<double> modelled;
    const SmallVector<SolutionStep> own = stepsOf(steps, *st);
    for (const Technique *T : techniques())
      if (!modelled) {
        Expected<std::optional<double>> error = T->strategyError(S, *st, own);
        if (!error)
          return error.takeError();
        modelled = *error;
      }
    if (!modelled)
      return sum;
    whole += *modelled;
  }
  return whole;
}

static bool sameStep(const SolutionStep &a, const SolutionStep &b) {
  return a.unit == b.unit && a.candidateIndex == b.candidateIndex;
}

// Prices the strategies in contention for a target by applying each to a copy
// of its sites: the -poseidon-whole-site-prices cheapest of the frontier that
// `withinTarget` admits, and those of `uniform` it admits, by their whole
// errors. Moves those that no other beats to their whole prices in `accuracy`
// and `solutions` and returns them, with the code as written if it is admitted;
// none when one of them has no whole price, and the solver's sums then stand.
// Records the prices by site in `record`.
static Expected<std::optional<CostMap>>
priceWholeSites(Session &S, ArrayRef<SiteState *> sites, const CostScale &scale,
                Admits withinTarget, const CostMap &uniform,
                const SolutionMap &uniformSolutions,
                ArrayRef<SmallVector<SolutionStep>> proposed, CostMap &accuracy,
                SolutionMap &solutions, SolveRecord *record) {
  const bool print = S.Opts.Diagnostics.Print;
  struct Contender {
    std::optional<DPCost> onFrontier;
    StringRef kind;
    DPCost sum;
    double acc;
    SmallVector<SolutionStep> steps;
    SmallVector<double, 1> bySite;
    double whole = 0.0;
  };
  SmallVector<Contender, 0> contenders;
  for (const auto &[cost, acc] : accuracy) {
    if (contenders.size() == S.Opts.Solver.WholeSitePrices)
      break;
    const SmallVector<SolutionStep> &steps = solutions.at(cost);
    if (steps.empty() || !selectable(acc))
      continue;
    Expected<double> error = wholeError(S, sites, steps, acc);
    if (!error)
      return error.takeError();
    if (withinTarget(cost, *error))
      contenders.push_back({cost, "", cost, *error, steps});
  }
  for (const auto &[cost, acc] : uniform) {
    const SmallVector<SolutionStep> &steps = uniformSolutions.at(cost);
    if (any_of(contenders, [&](const Contender &C) {
          return C.steps.size() == steps.size() &&
                 std::is_permutation(C.steps.begin(), C.steps.end(),
                                     steps.begin(), sameStep);
        }))
      continue;
    Expected<double> error = wholeError(S, sites, steps, acc);
    if (!error)
      return error.takeError();
    if (print)
      llvm::errs() << "[poseidon] uniform strategy of " << steps.size()
                   << " step(s): the units' errors sum to " << acc
                   << ", the whole site's is " << *error << '\n';
    if (std::isfinite(*error) && withinTarget(cost, *error))
      contenders.push_back({std::nullopt, ", uniform", cost, *error, steps});
  }
  for (const SmallVector<SolutionStep> &steps : proposed) {
    double sum = 0.0, acc = 0.0;
    for (auto [k, step] : enumerate(steps)) {
      ArrayRef<SolutionStep> prior = ArrayRef(steps).take_front(k);
      sum += step.unit->costDelta(step.candidateIndex, prior);
      acc += step.unit->errorDelta(step.candidateIndex, prior);
    }
    Expected<double> error = wholeError(S, sites, steps, acc);
    if (!error)
      return error.takeError();
    if (std::optional<DPCost> cost = scale.toDPCost(sum))
      contenders.push_back({std::nullopt, ", proposed", *cost, *error, steps});
  }

  std::vector<SitePricer> pricers;
  for (SiteState *st : sites)
    pricers.emplace_back(S, *st);
  auto sumsDecide = [&](const SiteState &st, const Twine &why) {
    if (print)
      llvm::errs() << "[poseidon] " << st.F->getName()
                   << ": strategies not priced over the whole site, since "
                   << why << "; the solver's sums decide\n";
    return std::optional<CostMap>();
  };
  double profiled = 0.0, whole = 0.0;
  SmallVector<double, 1> costs;
  for (auto [k, st] : enumerate(sites)) {
    if (contenders.empty())
      break;
    Expected<double> cost = pricers[k].costAsWritten();
    if (!cost)
      return sumsDecide(*st, toString(cost.takeError()));
    profiled += st->profiledCost;
    whole += *cost;
    costs.push_back(*cost);
  }
  // The frontier counts in shares of the profiled operations' cost, which
  // leaves out conversions and what the clean-up removes or duplicates.
  const double unit = whole > 0.0 ? profiled / whole : 1.0;
  for (Contender &C : contenders)
    for (auto [k, st] : enumerate(sites)) {
      Expected<std::optional<double>> delta =
          pricers[k].costDelta(stepsOf(C.steps, *st));
      if (!delta)
        return sumsDecide(*st, toString(delta.takeError()));
      if (!*delta || !scale.toDPCost(unit * **delta) ||
          !scale.toDPCost(C.whole + unit * **delta))
        return sumsDecide(*st, "a step of a strategy is priced against others");
      C.bySite.push_back(unit * **delta);
      C.whole += C.bySite.back();
    }

  for (const Contender &C : contenders)
    if (C.onFrontier) {
      accuracy.erase(*C.onFrontier);
      solutions.erase(*C.onFrontier);
    }
  CostMap priced;
  const auto asWritten = accuracy.find(0);
  const bool keepsOriginal =
      asWritten != accuracy.end() && withinTarget(0, 0.0);
  if (keepsOriginal)
    priced.insert(*asWritten);
  auto beaten = [&](const Contender &C) {
    if (keepsOriginal && C.whole >= 0.0 && C.acc >= 0.0)
      return true;
    return any_of(contenders, [&](const Contender &By) {
      return By.whole <= C.whole && By.acc <= C.acc &&
             (By.whole < C.whole || By.acc < C.acc || &By < &C);
    });
  };
  for (const Contender &C : contenders) {
    const DPCost whole = *scale.toDPCost(C.whole);
    if (print)
      llvm::errs() << "[poseidon] strategy of " << C.steps.size() << " step(s)"
                   << C.kind << ": the units' prices sum to "
                   << scale.share(C.sum) << ", the whole site costs "
                   << scale.share(whole) << '\n';
    if (beaten(C))
      continue;
    const DPCost at = addStrategy(accuracy, solutions, whole, C.acc, C.steps);
    priced[at] = C.acc;
    if (record)
      for (auto [k, st] : enumerate(sites)) {
        SolveRecord::WholePrice &price = record->wholePrices[st];
        price.asWritten = *scale.toDPCost(unit * costs[k]);
        price.changes[at] = *scale.toDPCost(C.bySite[k]);
      }
  }
  return std::optional<CostMap>(std::move(priced));
}

// The -poseidon-print summary of the frontier of a solve over `units`.
static void printFrontier(const CostScale &scale,
                          const CostMap &costToAccuracyMap,
                          const SolutionMap &costToSolutionMap,
                          ArrayRef<ArrayRef<SiteUnit *>> units) {
  size_t numCandidates = 0;
  double compositions = 1.0;
  for (ArrayRef<SiteUnit *> site : units)
    for (const SiteUnit *unit : site) {
      numCandidates += unit->numCandidates();
      if (!unit->consumesFootprint())
        // +1 for the "do nothing" possibility
        compositions *= unit->numCandidates() + 1;
    }
  llvm::errs() << "[poseidon] Critical computation cost range: ["
               << scale.share(costToAccuracyMap.begin()->first) << ", "
               << scale.share(costToAccuracyMap.rbegin()->first) << "]\n";
  llvm::errs() << "[poseidon] DP table contains " << costToAccuracyMap.size()
               << " entries.\n";
  if (costToAccuracyMap.size() == 1)
    noteSinglePointFrontier(costToSolutionMap, numCandidates);
  llvm::errs() << "[poseidon] Total candidate compositions: " << compositions
               << '\n';
  if (costToSolutionMap.count(0) && costToSolutionMap.at(0).empty())
    llvm::errs() << "[poseidon] the no-op solution (cost budget used 0) is "
                    "Pareto-optimal\n";
}

// The -poseidon-print report of the point `best` the target `tau`, or the
// budget when `tau` is 0, selected from the frontier of the solve of `names`,
// whose accuracy costs are in moment `moment`; none when nothing was selected.
static void printSelection(StringRef names, double tau, double accScale,
                           double baseline, ErrorMoment moment,
                           const CostScale &scale,
                           const CostMap &costToAccuracyMap,
                           std::optional<DPCost> best) {
  if (tau > 0.0) {
    if (!best) {
      double bestAchievable = std::numeric_limits<double>::infinity();
      for (const auto &pair : costToAccuracyMap)
        bestAchievable = std::min(bestAchievable, pair.second);
      llvm::errs() << "[poseidon] No solution found that meets accuracy "
                      "tolerance "
                   << tau << "; the best relative accuracy in the DP table "
                   << "is "
                   << relativeError(baseline + bestAchievable, accScale, moment)
                   << '\n';
      return;
    }
    const double accCost = costToAccuracyMap.at(*best);
    llvm::errs() << "[poseidon] " << names << ": tau=" << tau
                 << " S=" << accScale << " A0=" << baseline
                 << " selected cost=" << scale.share(*best)
                 << " accCost=" << accCost << " rel="
                 << relativeError(baseline + accCost, accScale, moment) << '\n';
    return;
  }
  if (!best) {
    llvm::errs() << "[poseidon] No solution found within the computation "
                    "cost budget\n";
    return;
  }
  llvm::errs() << "[poseidon] Minimum accuracy cost within budget: "
               << costToAccuracyMap.at(*best) << '\n';
  llvm::errs() << "[poseidon] Computation cost budget used: "
               << scale.share(*best) << '\n';
}

Expected<SmallVector<SolutionStep>>
solveSites(Session &S, ArrayRef<SiteState *> sites,
           ArrayRef<ArrayRef<SiteUnit *>> units, const CostScale &scale,
           double accScale, double tau, bool joint, SolveRecord *record) {
  const Options &O = S.Opts;
  const bool print = O.Diagnostics.Print;
  // Only a single site's table is cached: the key names one site's candidates.
  DPTable *table = sites.size() == 1
                       ? sites.front()->get<SolvedFrom>().table.get()
                       : nullptr;

  std::string names;
  const ErrorMoment moment = sites.front()->moment();
  for (SiteState *st : sites) {
    assert(st->moment() == moment && "the sites of one solve share a moment");
    if (!names.empty())
      names += ",";
    names += st->F->getName().str();
  }

  if (print) {
    llvm::errs() << "[poseidon] Starting accuracy DP solver";
    if (joint)
      llvm::errs() << " over " << sites.size() << " site(s)";
    llvm::errs() << " with cost budget: " << O.Solver.CostBudget << " of "
                 << (joint ? "their" : "the site's") << " profiled cost\n";
    if (tau > 0.0)
      llvm::errs() << "[poseidon] Per-operation relative error tolerance: "
                   << tau << '\n';
  }

  CostMap costToAccuracyMap;
  SolutionMap costToSolutionMap;
  const bool loadedFromCache = table && table->hit;
  unsigned unpriced = 0;
  // The modelled error of the code as written. The DP table is relative to it
  // (costToAccuracyMap[0] == 0) while a tolerance is an absolute level.
  double baseline = 0.0;
  CostMap uniform;
  SolutionMap uniformSolutions;
  if (loadedFromCache) {
    costToAccuracyMap = table->costToAccuracyMap;
    costToSolutionMap = table->costToSolutionMap;
    uniform = table->uniformAccuracy;
    uniformSolutions = table->uniformSolutions;
    baseline =
        table->baseline.value_or(std::numeric_limits<double>::quiet_NaN());
    if (print)
      llvm::errs() << "[poseidon] Cache entry for " << names
                   << " found. Loaded DP tables from cache.\n";
  } else {
    if (print)
      llvm::errs() << "[poseidon] Solving the DP for " << names << ".\n";

    for (SiteState *st : sites)
      for (const Technique *T : techniques())
        baseline += T->baseline(*st, unpriced);
    costToAccuracyMap[0] = 0;
    costToSolutionMap[0] = {};

    // The exact solve is the default. The pruned one compares partial
    // solutions that both constrain a later unit, which may price them
    // differently (a precision unit is priced against the rewrites chosen on
    // its subgraph), so its frontier can miss points the exact solve finds.
    const SmallVector<OptimizationUnit *> all = solveOrder(O, units);
    SmallVector<OptimizationUnit *> weighed = all;
    erase_if(weighed, [](OptimizationUnit *unit) {
      const Subgraph *of = cast<SiteUnit>(unit)->subgraphOf();
      return of && of->lone;
    });
    Error searched =
        !O.Solver.EarlyPrune
            ? solveExact(weighed, scale, costToAccuracyMap, costToSolutionMap,
                         /*progress=*/print)
            : solvePruned(weighed, scale, costToAccuracyMap, costToSolutionMap,
                          /*progress=*/print);
    if (searched)
      return std::move(searched);
    for (ArrayRef<SiteUnit *> site : units)
      for (SiteUnit *unit : site)
        if (Error E = unit->takePricingError())
          return std::move(E);

    uniformStrategies(scale, all, uniform, uniformSolutions);
    for (ArrayRef<SiteUnit *> site : units)
      for (SiteUnit *unit : site)
        if (Error E = unit->takePricingError())
          return std::move(E);

    if (table) {
      table->uniformAccuracy = uniform;
      table->uniformSolutions = uniformSolutions;
      writeDPTable(O, *sites.front()->F, *table, names, costToAccuracyMap,
                   costToSolutionMap, baseline);
    }
  }

  if (O.Diagnostics.PrintDPTable)
    printDPTable(scale, costToAccuracyMap, costToSolutionMap);

  if (print)
    printFrontier(scale, costToAccuracyMap, costToSolutionMap, units);

  if (tau > 0.0) {
    if (unpriced && print)
      llvm::errs() << "[poseidon] " << names << ": " << unpriced
                   << " subgraph output(s) carry no priced candidate, so the "
                      "baseline below covers only the priced ones and the "
                      "reported relative error is a lower bound.\n";
    if (Error E =
            checkToleranceInputs(*sites.front()->F, names, accScale, baseline))
      return std::move(E);
  }
  const DPCost budget = tau > 0.0 ? 0 : scale.fromShare(O.Solver.CostBudget);
  auto admits = [&](DPCost cost, double acc) {
    return tau > 0.0 ? relativeError(baseline + acc, accScale, moment) <= tau
                     : cost <= budget;
  };
  std::optional<CostMap> whole;
  if (tau > 0.0 && O.Solver.TauCheapest && O.Solver.WholeSitePrices) {
    SmallVector<SmallVector<SolutionStep>> proposed;
    if (sites.size() == 1) {
      const BlockRuns &runs = sites.front()->blockRuns;
      for (const Technique *T : techniques())
        if (Error E = T->proposeStrategies(
                S, *sites.front(),
                [&](const BasicBlock *BB) { return runs.lookup(BB); },
                [&](double error) { return admits(0, error); }, proposed))
          return std::move(E);
    }
    Expected<std::optional<CostMap>> priced =
        priceWholeSites(S, sites, scale, admits, uniform, uniformSolutions,
                        proposed, costToAccuracyMap, costToSolutionMap, record);
    if (!priced)
      return priced.takeError();
    whole = std::move(*priced);
  }
  const std::optional<DPCost> best =
      tau > 0.0
          ? selectUnderTarget(O, scale, whole ? *whole : costToAccuracyMap,
                              costToSolutionMap, admits)
          : selectWithinBudget(costToAccuracyMap, admits);
  if (record) {
    record->selector = joint ? SolveSelector::Joint : SolveSelector::DP;
    record->fromCache = loadedFromCache;
    record->table = costToAccuracyMap;
    record->solutions = costToSolutionMap;
    record->baseline = baseline;
  }
  if (record)
    for (const auto &[cost, acc] : costToAccuracyMap)
      record->verdicts[cost] = cost == best        ? PointVerdict::Selected
                               : !selectable(acc)  ? PointVerdict::Unselectable
                               : admits(cost, acc) ? PointVerdict::Outranked
                                                   : PointVerdict::Excluded;

  if (print)
    printSelection(names, tau, accScale, baseline, moment, scale,
                   costToAccuracyMap, best);
  if (!best)
    return SmallVector<SolutionStep>();

  assert(costToSolutionMap.count(*best) && "every frontier point has a "
                                           "solution");
  if (record)
    record->selected = *best;
  // The selector's own test of the code as written, the frontier point of
  // cost 0 and accuracy cost 0.
  const bool asWrittenSelectable = admits(0, 0.0);
  // A gain smaller than the uncertainty of the prices it is made of is no
  // reason to give up the code as written.
  const double gain = -scale.share(*best);
  if (tau > 0.0 && O.Solver.MinGain > 0.0 && asWrittenSelectable &&
      !costToSolutionMap.at(*best).empty() &&
      costToAccuracyMap.at(*best) >= 0.0 && gain < O.Solver.MinGain) {
    if (record)
      record->belowMinGain = true;
    if (print)
      llvm::errs() << "[poseidon] " << names << ": modelled gain " << gain
                   << " of " << (joint ? "their" : "the site's")
                   << " cost, no more accurate than as written, "
                      "is below -poseidon-min-gain="
                   << O.Solver.MinGain << "; the code as written stays\n";
    return SmallVector<SolutionStep>();
  }
  if (joint) {
    if (print)
      llvm::errs() << "[poseidon] " << names
                   << ": memory traffic not priced in a joint solve; the "
                      "arithmetic decides\n";
    return costToSolutionMap.at(*best);
  }
  if (!takesSelectedPoint(O, *sites.front(), names, scale, *best,
                          costToAccuracyMap.at(*best),
                          costToSolutionMap.at(*best).empty(), tau,
                          asWrittenSelectable, record))
    return SmallVector<SolutionStep>();
  return costToSolutionMap.at(*best);
}

} // namespace poseidon
