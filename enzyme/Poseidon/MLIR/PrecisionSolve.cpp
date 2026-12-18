//===- PrecisionSolve.cpp - Precision units on Poseidon's solver ----------===//
//
// Part of the Poseidon Project, under the Apache License v2.0 with LLVM
// Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "PrecisionSolve.h"

#include "Core/NumberFormat.h"
#include "Core/Unit.h"
#include "Model/CostTable.h"
#include "Solve/DP.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Matchers.h"

#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/Support/MemoryBuffer.h"

#include <cmath>
#include <limits>

using namespace mlir;
using namespace mlir::poseidon;

namespace {

// The cost-table row of the FPCore operator `fpcore` of arity `arity`.
std::string costRow(StringRef fpcore, unsigned arity) {
  if (fpcore == "-")
    return arity == 1 ? "fneg" : "fsub";
  return llvm::StringSwitch<std::string>(fpcore)
      .Case("+", "fadd")
      .Case("*", "fmul")
      .Case("/", "fdiv")
      .Case("fmax", "maxnum")
      .Case("fmin", "minnum")
      .Default(fpcore.str());
}

// The cost of one element converted from f64 to f32 and from f32 to f64.
struct ConversionPrice {
  double narrowed, widened;
};

// A candidate of a precision unit: f32, or pairs of f32, which keep the
// unit's inputs and outputs in f64. Its cost is the change of the unit's ops,
// and for pairs of the splits of its inputs and the sums of its outputs.
struct PrecisionCandidate {
  bool paired;
  double error, cost;
};

// A precision unit with its candidates. The cost change of f32 is that of
// its ops and of the conversions narrowing it adds or removes given which of
// its neighbors with a lower index are in f32, so that the changes in index
// order sum to the change of the whole strategy.
class PrecisionUnit final : public ::poseidon::OptimizationUnit {
public:
  PrecisionUnit(
      unsigned index, const FormatGraph &graph,
      SmallVector<PrecisionCandidate, 2> candidates,
      const ConversionPrice &price,
      const llvm::DenseMap<const OptimizationUnit *, unsigned> &indexOf,
      double quantum, PrecisionSum sum)
      : index(index), graph(graph), candidates(std::move(candidates)),
        price(price), indexOf(indexOf), quantum(quantum), sum(sum) {}

  const PrecisionCandidate &candidate(size_t i) const { return candidates[i]; }

  StringRef kindName() const override { return "precision unit"; }
  size_t numCandidates() const override { return candidates.size(); }

  double costDelta(size_t i,
                   ArrayRef<::poseidon::SolutionStep> prior) override {
    double delta = candidates[i].cost;
    if (!candidates[i].paired) {
      llvm::SmallDenseSet<unsigned, 8> narrowed;
      for (const ::poseidon::SolutionStep &step : prior)
        if (!static_cast<const PrecisionUnit *>(step.unit)
                 ->candidate(step.candidateIndex)
                 .paired)
          narrowed.insert(indexOf.at(step.unit));
      Conversions change = graph.conversionChange(
          index, [&](unsigned u) { return narrowed.contains(u); });
      delta +=
          change.narrowed * price.narrowed + change.widened * price.widened;
    }
    return std::round(delta / quantum) * quantum;
  }
  double errorDelta(size_t i, ArrayRef<::poseidon::SolutionStep>) override {
    double error = candidates[i].error;
    return sum == PrecisionSum::RootSumSquare ? error * error : error;
  }

  bool pricedAlone() const override {
    ArrayRef<unsigned> neighbors = graph.neighbors(index);
    return neighbors.empty() || neighbors.front() > index;
  }
  bool pricedAgainst(const OptimizationUnit &earlier) const override {
    unsigned other = indexOf.at(&earlier);
    return other < index && llvm::is_contained(graph.neighbors(index), other);
  }
  bool consumesFootprint() const override { return false; }
  bool footprintOverlaps(const OptimizationUnit &) const override {
    return false;
  }
  bool rewritesSameOutputAs(const OptimizationUnit &) const override {
    return false;
  }

private:
  unsigned index;
  const FormatGraph &graph;
  SmallVector<PrecisionCandidate, 2> candidates;
  const ConversionPrice &price;
  const llvm::DenseMap<const OptimizationUnit *, unsigned> &indexOf;
  // The cost changes are rounded to multiples of this.
  double quantum;
  PrecisionSum sum;
};

} // namespace

FailureOr<PrecisionFrontier> mlir::poseidon::solvePrecision(
    func::FuncOp func, const ChainOpTable &table, ArrayRef<Chain> units,
    ArrayRef<std::string> names, const FormatGraph &graph,
    const llvm::StringMap<PrecisionProfile> &profile,
    const PrecisionSolveOptions &options) {
  auto fail = [&](const Twine &message) {
    return func.emitError() << "poseidon-rewrite: " << message;
  };
  ::poseidon::CostModelState model;
  if (llvm::Error error = ::poseidon::loadCostModel(model, options.costModel))
    return fail("cost-model: " + llvm::toString(std::move(error)));
  const auto &wide = ::poseidon::formatOf(::poseidon::NumberFormat::FP64);
  const auto &narrow = ::poseidon::formatOf(::poseidon::NumberFormat::FP32);
  auto cost = [&](StringRef row, StringRef type) -> FailureOr<double> {
    std::optional<double> found = ::poseidon::lookupCost(model, row, type);
    if (!found)
      return fail("cost model " + ::poseidon::costModelPath(model) +
                  " has no row " + row + "," + type);
    return *found;
  };
  std::string toNarrow =
      ("fptrunc_" + wide.CostType + "_to_" + narrow.CostType).str();
  std::string toWide =
      ("fpext_" + narrow.CostType + "_to_" + wide.CostType).str();
  FailureOr<double> truncCost = cost(toNarrow, wide.CostType);
  if (failed(truncCost))
    return failure();
  FailureOr<double> extCost = cost(toWide, narrow.CostType);
  if (failed(extCost))
    return failure();
  ConversionPrice price{*truncCost, *extCost};

  // The cost of the ops `build` adds to a block of `arguments`, which are
  // dropped with it: each by its cost-table row in its type, a conversion by
  // the conversion's; a constant costs nothing.
  auto priceBuilt =
      [&](const FPCoreDialectInterface &vocabulary, TypeRange arguments,
          llvm::function_ref<void(LimbBuilder &, ArrayRef<Value>)> build)
      -> FailureOr<double> {
    Block block;
    Location loc = UnknownLoc::get(func.getContext());
    SmallVector<Value> values;
    for (Type type : arguments)
      values.push_back(block.addArgument(type, loc));
    OpBuilder builder(func.getContext());
    builder.setInsertionPointToEnd(&block);
    LimbBuilder limbs(builder, loc, vocabulary);
    build(limbs, values);
    double total = 0.0;
    for (Operation &op : block) {
      if (op.getNumOperands() == 0)
        continue;
      FloatType from = elementType(op.getOperand(0));
      FloatType to = elementType(op.getResult(0));
      FailureOr<double> priced;
      if (const FPCoreOp *fpcore = table.forOp(&op).op)
        priced = cost(costRow(fpcore->fpcore, fpcore->arity),
                      (to.isF64() ? wide : narrow).CostType);
      else if (op.getNumOperands() == 1 && from != to)
        priced = from.isF64() ? *truncCost : *extCost;
      else
        return fail("cannot price " + op.getName().getStringRef() +
                    " in pairs of f32");
      if (failed(priced))
        return failure();
      total += *priced;
    }
    return total;
  };
  MLIRContext *context = func.getContext();
  auto scalar = [&](Type element) {
    return RankedTensorType::get({}, element);
  };
  Type f32 = scalar(Float32Type::get(context));
  Type f64 = scalar(Float64Type::get(context));
  // The cost of one element of each op, split input and summed output in
  // pairs of f32, by vocabulary.
  llvm::DenseMap<std::pair<const FPCoreDialectInterface *, const FPCoreOp *>,
                 double>
      pairOpCost;
  llvm::DenseMap<const FPCoreDialectInterface *, std::pair<double, double>>
      pairEnds;

  llvm::StringMap<double> unitCostOf;
  if (!options.unitCosts.empty()) {
    llvm::ErrorOr<std::unique_ptr<llvm::MemoryBuffer>> file =
        llvm::MemoryBuffer::getFile(options.unitCosts);
    if (!file)
      return fail("unit-costs " + options.unitCosts +
                  ": cannot read: " + file.getError().message());
    llvm::Expected<llvm::json::Value> json =
        llvm::json::parse((*file)->getBuffer());
    if (!json)
      return fail("unit-costs " + options.unitCosts + ": " +
                  llvm::toString(json.takeError()));
    const llvm::json::Object *named = json->getAsObject();
    if (!named)
      return fail("unit-costs " + options.unitCosts + ": not a JSON object");
    for (const auto &[name, value] : *named) {
      std::optional<double> number = value.getAsNumber();
      if (!number)
        return fail("unit-costs " + options.unitCosts + ": " + name.str() +
                    " is not a number");
      unitCostOf[name.str()] = *number;
    }
  }

  constexpr double roundoff = 0x1p-24;
  double unitCost = 0.0;
  SmallVector<SmallVector<PrecisionCandidate, 2>> candidates;
  SmallVector<double> narrowCost, pairCost;
  llvm::json::Object unitsJson;
  for (auto [u, chain] : llvm::enumerate(units)) {
    const std::string &name = names[u];
    auto measured = profile.find(name);
    if (measured == profile.end())
      return fail("profile has no precision profile of " + name);
    const PrecisionProfile &p = measured->second;
    const FPCoreDialectInterface &vocabulary =
        *table.forOp(chain.ops.front()).vocabulary;
    bool paired = options.pairs && pairable(chain, table);
    double wideCost = 0.0, narrowOps = 0.0, pairOps = 0.0;
    llvm::json::Object kinds;
    for (Operation *op : chain.ops) {
      const FPCoreOp &fpcore = *table.forOp(op).op;
      std::string row = costRow(fpcore.fpcore, fpcore.arity);
      llvm::json::Value &count = kinds[row];
      count = count.getAsInteger().value_or(0) + 1;
      FailureOr<double> inWide = cost(row, wide.CostType);
      if (failed(inWide))
        return failure();
      FailureOr<double> inNarrow = cost(row, narrow.CostType);
      if (failed(inNarrow))
        return failure();
      int64_t elements =
          cast<RankedTensorType>(op->getResult(0).getType()).getNumElements();
      wideCost += *inWide * elements;
      narrowOps += *inNarrow * elements;
      if (!paired)
        continue;
      auto [it, inserted] = pairOpCost.try_emplace({&vocabulary, &fpcore});
      if (inserted) {
        SmallVector<Type> arguments(2 * fpcore.arity, f32);
        FailureOr<double> priced = priceBuilt(
            vocabulary, arguments,
            [&](LimbBuilder &limbs, ArrayRef<Value> values) {
              SmallVector<Limbs, 2> operands;
              for (unsigned i : llvm::seq(fpcore.arity))
                operands.push_back({values[2 * i], values[2 * i + 1]});
              pairOp(limbs, fpcore, operands);
            });
        if (failed(priced))
          return failure();
        it->second = *priced;
      }
      pairOps += it->second * elements;
    }
    if (paired) {
      auto [ends, inserted] = pairEnds.try_emplace(&vocabulary);
      if (inserted) {
        FailureOr<double> split = priceBuilt(
            vocabulary, {f64}, [&](LimbBuilder &limbs, ArrayRef<Value> values) {
              limbs.split(values[0], Float32Type::get(context));
            });
        FailureOr<double> widen = priceBuilt(
            vocabulary, {f32, f32},
            [&](LimbBuilder &limbs, ArrayRef<Value> values) {
              limbs.widen({values[0], values[1]}, Float64Type::get(context));
            });
        if (failed(split) || failed(widen))
          return failure();
        ends->second = {*split, *widen};
      }
      for (Value input : llvm::make_first_range(chain.inputs))
        if (!matchPattern(input, m_Constant()))
          pairOps += ends->second.first *
                     cast<RankedTensorType>(input.getType()).getNumElements();
      for (Value output : chain.outputs)
        pairOps += ends->second.second *
                   cast<RankedTensorType>(output.getType()).getNumElements();
    }
    unitCost += wideCost;
    auto given = unitCostOf.find(name);
    narrowCost.push_back(given != unitCostOf.end() ? given->second
                                                   : narrowOps - wideCost);
    if (given != unitCostOf.end())
      unitCostOf.erase(given);
    pairCost.push_back(pairOps - wideCost);

    if (paired && options.error == PrecisionError::Measured &&
        !(p.sumSqErrPair && p.nonFinitePair))
      return fail("profile has no SumSqErrPair and NonFinitePair of " + name);
    if (options.error == PrecisionError::Projected &&
        !(p.meanSqSignedErr &&
          (!paired || (p.meanSqSignedErrPair && p.nonFinitePair))))
      return fail("profile has no MeanSqSignedErr" +
                  std::string(paired ? ", MeanSqSignedErrPair and "
                                       "NonFinitePair"
                                     : "") +
                  " of " + name);
    int64_t elements = 0;
    for (Value output : chain.outputs)
      elements += cast<RankedTensorType>(output.getType()).getNumElements();
    bool overflows = p.maxAbsValue > std::numeric_limits<float>::max();
    auto predicted =
        [&](double u, std::optional<double> sumSqErr,
            std::optional<double> meanSqSignedErr,
            std::optional<double> nonFinite) -> std::optional<double> {
      std::optional<double> error;
      switch (options.error) {
      case PrecisionError::Measured:
        if (*nonFinite == 0)
          error = std::sqrt(*sumSqErr);
        break;
      case PrecisionError::Projected:
        if (*nonFinite == 0)
          error = std::sqrt(*meanSqSignedErr);
        break;
      case PrecisionError::Bound:
        if (!overflows)
          error = u * std::sqrt(p.sumSqBound);
        break;
      case PrecisionError::Coarse:
        if (!overflows)
          error = u * p.maxAbsValue * p.maxAbsAdjoint *
                  std::sqrt(static_cast<double>(elements));
        break;
      }
      if (error && !std::isfinite(*error))
        error.reset();
      return error;
    };
    std::optional<double> narrowError =
        predicted(roundoff, p.sumSqErr, p.meanSqSignedErr, p.nonFinite);
    std::optional<double> pairError;
    if (paired)
      pairError = predicted(roundoff * roundoff, p.sumSqErrPair,
                            p.meanSqSignedErrPair, p.nonFinitePair);
    SmallVector<PrecisionCandidate, 2> &offered = candidates.emplace_back();
    if (narrowError)
      offered.push_back({false, *narrowError, narrowCost.back()});
    if (pairError)
      offered.push_back({true, *pairError, pairCost.back()});
    // Each output with the location of its op and the number of the unit's
    // ops it is computed from.
    llvm::SmallPtrSet<Operation *, 32> inUnit(chain.ops.begin(),
                                              chain.ops.end());
    llvm::json::Array outputs;
    for (Value output : chain.outputs) {
      llvm::SmallPtrSet<Operation *, 32> cone;
      SmallVector<Operation *> worklist = {output.getDefiningOp()};
      while (!worklist.empty()) {
        Operation *op = worklist.pop_back_val();
        if (!inUnit.contains(op) || !cone.insert(op).second)
          continue;
        for (Value operand : op->getOperands())
          if (Operation *def = operand.getDefiningOp())
            worklist.push_back(def);
      }
      outputs.push_back(
          llvm::json::Object{{"loc", locationText(output.getLoc())},
                             {"ops", static_cast<int64_t>(cone.size())}});
    }
    auto orNull = [](std::optional<double> x) {
      return x ? llvm::json::Value(*x) : nullptr;
    };
    unitsJson[name] = llvm::json::Object{
        {"error", orNull(narrowError)},
        {"cost", narrowCost.back()},
        {"error_f32x2", orNull(pairError)},
        {"cost_f32x2", paired ? llvm::json::Value(pairCost.back()) : nullptr},
        {"ops", static_cast<int64_t>(chain.ops.size())},
        {"kinds", std::move(kinds)},
        {"outputs", std::move(outputs)},
        {"result", feedsResult(chain, table)},
        {"nonfinite_adjoint", p.nonFiniteAdjoint},
        {"loc", locationText(chain.ops.front()->getLoc())}};
  }
  if (!unitCostOf.empty())
    return fail("unit-costs " + options.unitCosts + ": no unit " +
                unitCostOf.begin()->first());
  if (!(unitCost > 0.0))
    return fail("the precision units of @" + func.getSymName() +
                " cost nothing in f64");

  double quantum = std::ldexp(1.0, std::ilogb(unitCost) - 12);
  ::poseidon::CostScale scale(unitCost);
  llvm::DenseMap<const ::poseidon::OptimizationUnit *, unsigned> indexOf;
  std::vector<std::unique_ptr<PrecisionUnit>> owned;
  SmallVector<::poseidon::OptimizationUnit *> site;
  for (unsigned u : llvm::seq<unsigned>(0, units.size())) {
    owned.push_back(
        std::make_unique<PrecisionUnit>(u, graph, std::move(candidates[u]),
                                        price, indexOf, quantum, options.sum));
    indexOf[owned.back().get()] = u;
    site.push_back(owned.back().get());
  }
  ::poseidon::CostMap costs{{0, 0.0}};
  ::poseidon::SolutionMap solutions{{0, {}}};
  ArrayRef<::poseidon::OptimizationUnit *> sites[] = {site};
  llvm::Error solved =
      options.solver == PrecisionSolver::Exact
          ? ::poseidon::solveExact(::poseidon::exactOrder(sites), scale, costs,
                                   solutions, /*progress=*/false)
          : ::poseidon::solvePruned(::poseidon::prunedOrder(sites), scale,
                                    costs, solutions, /*progress=*/false);
  if (solved)
    return fail(llvm::toString(std::move(solved)));

  // A point's cost, recomputed for the whole strategy without rounding.
  Conversions none = graph.conversions([](unsigned) { return false; });
  auto strategyCost = [&](const llvm::BitVector &narrowed,
                          const llvm::BitVector &paired) {
    Conversions all =
        graph.conversions([&](unsigned u) { return narrowed.test(u); });
    double total = (all.narrowed - none.narrowed) * price.narrowed +
                   (all.widened - none.widened) * price.widened;
    for (unsigned u : narrowed.set_bits())
      total += narrowCost[u];
    for (unsigned u : paired.set_bits())
      total += pairCost[u];
    return total;
  };
  PrecisionFrontier result;
  llvm::json::Array frontier;
  for (auto [c, error] : costs) {
    if (options.sum == PrecisionSum::RootSumSquare)
      error = std::sqrt(error);
    if (!result.points.empty() && !(error < result.points.back().error))
      continue;
    llvm::BitVector narrowed(units.size()), paired(units.size());
    llvm::json::Object chosen;
    for (const ::poseidon::SolutionStep &step : solutions.at(c)) {
      unsigned u = indexOf.at(step.unit);
      bool pair = static_cast<const PrecisionUnit *>(step.unit)
                      ->candidate(step.candidateIndex)
                      .paired;
      (pair ? paired : narrowed).set(u);
      chosen[names[u]] =
          pair ? (narrow.Dtype + "x2").str() : narrow.Dtype.str();
    }
    PrecisionPoint &point = result.points.emplace_back(
        PrecisionPoint{strategyCost(narrowed, paired), error,
                       std::move(narrowed), std::move(paired)});
    frontier.push_back(
        llvm::json::Object{{"cost", point.cost},
                           {"solver_cost", scale.share(c) * unitCost},
                           {"error", error},
                           {"choices", std::move(chosen)}});
  }
  result.json =
      llvm::json::Object{{"function", func.getSymName()},
                         {"cost_model", ::poseidon::costModelPath(model)},
                         {"unit_cost", unitCost},
                         {"units", std::move(unitsJson)},
                         {"frontier", std::move(frontier)}};
  return result;
}
