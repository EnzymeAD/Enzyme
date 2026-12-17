//===- PoseidonRewrite.cpp - Rewrite elementwise FP chains ----------------===//
//
// Part of the Poseidon Project, under the Apache License v2.0 with LLVM
// Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The poseidon-rewrite pass: chains of elementwise ops on floating-point
// tensors, of the dialects that have an FPCoreDialectInterface, are written as
// FPCore, rewritten by Herbie, and replaced by the rewrite.
//
//===----------------------------------------------------------------------===//

#include "Chains.h"
#include "FPCoreInterface.h"
#include "HerbieResults.h"
#include "Passes.h"
#include "Support/Options.h"
#include "Techniques/Algebraic/HerbieRun.h"

#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Support/xxhash.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <mutex>
#include <random>
#include <string>
#include <vector>

namespace mlir::poseidon {
#define GEN_PASS_DEF_POSEIDONREWRITEPASS
#include "Passes.h.inc"
} // namespace mlir::poseidon

using namespace mlir;

#define DEBUG_TYPE "poseidon-rewrite"
// Debug output, each line marked as this pass's.
#define DBGS() (llvm::dbgs() << "[" DEBUG_TYPE "] ")

namespace {

// Both this pass's namespace, mlir::poseidon, and the Herbie runner's,
// ::poseidon, would answer to `poseidon` here.
namespace poseidon = mlir::poseidon;
namespace herbie = ::poseidon;
using poseidon::Chain;
using poseidon::ChainOpTable;
using poseidon::splatValue;

// `v` as an FPCore number, in its own precision's digits: 17 for f64 and 9
// for f32, enough to read back as the same value.
void printNumber(const APFloat &v, raw_ostream &os) {
  if (v.isNaN()) {
    os << "NAN";
    return;
  }
  if (v.isInfinity()) {
    os << (v.isNegative() ? "(- INFINITY)" : "INFINITY");
    return;
  }
  SmallString<32> text;
  v.toString(text);
  // FPCore writes the exponent with a lower-case e.
  std::replace(text.begin(), text.end(), 'E', 'e');
  os << text;
}

// Prints the FPCore expression `value` computes in terms of the chain's
// inputs. A value used twice is written out twice: FPCore expressions are
// trees.
void printExpr(Value value, const Chain &chain, const ChainOpTable &table,
               raw_ostream &os) {
  Operation *def = value.getDefiningOp();
  if (!def || !chain.ops.contains(def)) {
    if (std::optional<APFloat> literal = splatValue(value))
      printNumber(*literal, os);
    else
      os << "x" << chain.inputs.lookup(value);
    return;
  }
  os << "(" << table.forOp(def).op->fpcore << " ";
  llvm::interleave(
      def->getOperands(), os,
      [&](Value operand) { printExpr(operand, chain, table, os); }, " ");
  os << ")";
}

// One Herbie problem: the output as a function of the chain's inputs.
// `name` comes back in Herbie's results and says which output a rewrite is
// for; `pre`, when not empty, is the core's :pre.
std::string renderFPCore(Value output, const Chain &chain,
                         const ChainOpTable &table, StringRef name,
                         StringRef pre) {
  std::string core;
  llvm::raw_string_ostream os(core);
  os << "(FPCore (";
  llvm::interleave(
      llvm::seq<size_t>(0, chain.inputs.size()), os,
      [&](size_t i) { os << "x" << i; }, " ");
  Type element = cast<RankedTensorType>(output.getType()).getElementType();
  os << llvm::formatv(") :name \"{0}\" :precision {1} ", name,
                      element.isF64() ? "binary64" : "binary32");
  if (!pre.empty())
    os << ":pre " << pre << " ";
  printExpr(output, chain, table, os);
  os << ")";
  return core;
}

// The input an FPCore variable names, as renderFPCore names them: 3 for "x3".
std::optional<unsigned> inputIndex(StringRef name) {
  unsigned i;
  if (!name.consume_front("x") || name.getAsInteger(10, i))
    return std::nullopt;
  return i;
}

// Herbie's comparisons.
std::optional<poseidon::FPCoreComparison> comparison(StringRef name) {
  using Comparison = poseidon::FPCoreComparison;
  return llvm::StringSwitch<std::optional<Comparison>>(name)
      .Case("<", Comparison::LT)
      .Case("<=", Comparison::LE)
      .Case(">", Comparison::GT)
      .Case(">=", Comparison::GE)
      .Case("==", Comparison::EQ)
      .Case("!=", Comparison::NE)
      .Default(std::nullopt);
}

// Builds Herbie expressions as ops of one vocabulary on tensors of one type.
// `inputs[i]` is the value of the FPCore variable xi, or null where that input
// cannot be used at the insertion point.
class ExprBuilder {
public:
  ExprBuilder(const poseidon::FPCoreDialectInterface &vocabulary,
              RankedTensorType type, ArrayRef<Value> inputs)
      : vocabulary(vocabulary), type(type), inputs(inputs) {}

  // Whether `e` can be built; when it cannot, says why in `why`. Checked
  // before building so that a candidate that cannot be built leaves no ops
  // behind. `boolean` is whether `e` is a condition (an `if`'s first
  // argument).
  LogicalResult canBuild(const poseidon::HerbieExpr &e, raw_ostream &why,
                         bool boolean = false) const {
    using Kind = poseidon::HerbieExpr::Kind;
    StringRef element = type.getElementType().isF64() ? "f64" : "f32";
    if (!e.precision.empty() && e.precision != element) {
      why << "computes in " << e.precision << ", not " << element;
      return failure();
    }
    if (boolean) {
      bool comparing = e.kind == Kind::Op && comparison(e.name);
      bool joining = e.kind == Kind::Op && (e.name == "and" || e.name == "or");
      if (!comparing && !joining) {
        why << "not a condition";
        return failure();
      }
      if (e.args.size() != 2) {
        why << "'" << e.name << "' with other than two operands";
        return failure();
      }
      return canBuildAll(e.args, why, /*boolean=*/joining);
    }
    switch (e.kind) {
    case Kind::Var: {
      std::optional<unsigned> i = inputIndex(e.name);
      if (!i || *i >= inputs.size()) {
        why << "unknown variable " << e.name;
        return failure();
      }
      if (!inputs[*i]) {
        why << e.name << " is defined after the chain's output";
        return failure();
      }
      return success();
    }
    case Kind::Number:
      if (!poseidon::literalValue(e.name, semantics())) {
        why << "unreadable literal " << e.name;
        return failure();
      }
      return success();
    case Kind::Op:
      if (e.name == "if") {
        if (e.args.size() != 3) {
          why << "'if' with other than three operands";
          return failure();
        }
        if (failed(canBuild(e.args[0], why, /*boolean=*/true)))
          return failure();
        return canBuildAll(ArrayRef(e.args).drop_front(), why,
                           /*boolean=*/false);
      }
      if (forFPCore(e.name, e.args.size()))
        return canBuildAll(e.args, why, /*boolean=*/false);
      why << "no MLIR op computes '" << e.name << "' of " << e.args.size()
          << " operand(s)";
      return failure();
    }
    llvm_unreachable("unknown HerbieExpr kind");
  }

  // Builds `e`, which canBuild accepted, at the rewriter's insertion point.
  // Everything one builder builds is at one insertion point, so a literal
  // built once can be used again.
  Value build(IRRewriter &rewriter, Location loc,
              const poseidon::HerbieExpr &e) {
    using Kind = poseidon::HerbieExpr::Kind;
    if (e.kind == Kind::Var)
      return inputs[*inputIndex(e.name)];
    if (e.kind == Kind::Number) {
      // A tensor whose every element is the literal: a splat constant.
      APFloat value = *poseidon::literalValue(e.name, semantics());
      auto splat = DenseElementsAttr::get(type, ArrayRef(value));
      Value &constant = constants[splat];
      if (!constant)
        constant = vocabulary.buildConstant(rewriter, loc, splat);
      return constant;
    }
    SmallVector<Value> args;
    for (const poseidon::HerbieExpr &arg : e.args)
      args.push_back(build(rewriter, loc, arg));
    // Conditions are tensors of i1, compared and selected element by element.
    if (std::optional<poseidon::FPCoreComparison> predicate =
            comparison(e.name))
      return vocabulary.buildCompare(rewriter, loc, *predicate, args[0],
                                     args[1]);
    if (e.name == "and")
      return vocabulary.buildAnd(rewriter, loc, args[0], args[1]);
    if (e.name == "or")
      return vocabulary.buildOr(rewriter, loc, args[0], args[1]);
    if (e.name == "if")
      return vocabulary.buildSelect(rewriter, loc, args[0], args[1], args[2]);
    return poseidon::buildFPCoreOp(rewriter, loc,
                                   *forFPCore(e.name, args.size()), args);
  }

private:
  const poseidon::FPCoreDialectInterface &vocabulary;
  RankedTensorType type;
  ArrayRef<Value> inputs;
  llvm::DenseMap<Attribute, Value> constants;

  const poseidon::FPCoreOp *forFPCore(StringRef fpcore, size_t arity) const {
    return poseidon::lookupFPCoreOp(vocabulary, type.getContext(), fpcore,
                                    arity);
  }

  const llvm::fltSemantics &semantics() const {
    return cast<FloatType>(type.getElementType()).getFloatSemantics();
  }

  LogicalResult canBuildAll(ArrayRef<poseidon::HerbieExpr> args,
                            raw_ostream &why, bool boolean) const {
    for (const poseidon::HerbieExpr &arg : args)
      if (failed(canBuild(arg, why, boolean)))
        return failure();
    return success();
  }
};

// The chain's inputs that ops placed just before `output`'s op can use: an
// input of the chain is defined before some op of the chain, not necessarily
// before this one.
SmallVector<Value> usableInputs(const Chain &chain, Value output) {
  Operation *at = output.getDefiningOp();
  SmallVector<Value> usable;
  for (Value input : llvm::make_first_range(chain.inputs)) {
    Operation *def = input.getDefiningOp();
    bool before =
        !def || def->getBlock() != at->getBlock() || def->isBeforeInBlock(at);
    usable.push_back(before ? input : Value());
  }
  return usable;
}

// The range of one input of a core over a run, as poseidon-profile measures
// it.
struct InputRange {
  double min, max;
};

// What poseidon-profile measures of one core.
struct CoreProfile {
  llvm::StringMap<InputRange> ranges;
  double sumSens, sumGrad, sumAbsGrad, nonFinite;
};

using Profile = llvm::StringMap<CoreProfile>;

// A number in the profile, or a value JSON has no number for.
std::optional<double> readNumber(const llvm::json::Value *value) {
  if (!value)
    return std::nullopt;
  if (std::optional<double> number = value->getAsNumber())
    return number;
  return llvm::StringSwitch<std::optional<double>>(
             value->getAsString().value_or(""))
      .Case("inf", std::numeric_limits<double>::infinity())
      .Case("-inf", -std::numeric_limits<double>::infinity())
      .Case("nan", std::numeric_limits<double>::quiet_NaN())
      .Default(std::nullopt);
}

std::optional<Profile> parseProfile(StringRef text, std::string &error) {
  llvm::Expected<llvm::json::Value> json = llvm::json::parse(text);
  if (!json) {
    error = llvm::toString(json.takeError());
    return std::nullopt;
  }
  const llvm::json::Object *cores = json->getAsObject();
  if (!cores) {
    error = "not a JSON object";
    return std::nullopt;
  }
  Profile profile;
  for (const auto &[name, value] : *cores) {
    const llvm::json::Object *core = value.getAsObject();
    const llvm::json::Object *ranges =
        core ? core->getObject("ranges") : nullptr;
    const llvm::json::Object *sensitivity =
        core ? core->getObject("sensitivity") : nullptr;
    if (!ranges || !sensitivity) {
      error =
          name.str() + " is not an object of \"ranges\" and \"sensitivity\"";
      return std::nullopt;
    }
    CoreProfile &measured = profile[name];
    for (const auto &[input, bounds] : *ranges) {
      const llvm::json::Array *pair = bounds.getAsArray();
      std::optional<double> min, max;
      if (pair && pair->size() == 2) {
        min = readNumber(&(*pair)[0]);
        max = readNumber(&(*pair)[1]);
      }
      if (!min || !max) {
        error = name.str() + " " + input.str() + " is not [min, max]";
        return std::nullopt;
      }
      measured.ranges[input] = {*min, *max};
    }
    for (auto [statistic, field] :
         {std::make_pair("SumSens", &CoreProfile::sumSens),
          std::make_pair("SumGrad", &CoreProfile::sumGrad),
          std::make_pair("SumAbsGrad", &CoreProfile::sumAbsGrad),
          std::make_pair("NonFinite", &CoreProfile::nonFinite)}) {
      std::optional<double> number = readNumber(sensitivity->get(statistic));
      if (!number) {
        error = name.str() + " has no " + statistic;
        return std::nullopt;
      }
      measured.*field = *number;
    }
  }
  return profile;
}

// `v` rounded to `semantics`, as an FPCore number.
std::string numberText(double v, const llvm::fltSemantics &semantics) {
  APFloat value(v);
  bool losesInfo;
  value.convert(semantics, APFloat::rmNearestTiesToEven, &losesInfo);
  std::string text;
  llvm::raw_string_ostream os(text);
  printNumber(value, os);
  return text;
}

struct PoseidonRewrite
    : public poseidon::impl::PoseidonRewritePassBase<PoseidonRewrite> {
  using PoseidonRewritePassBase::PoseidonRewritePassBase;

  using Answers = llvm::StringMap<poseidon::HerbieAnswer>;

  // Nothing below is kept in the pass between functions: a pass in a pipeline
  // that another pass builds and runs may be set up from several threads at
  // once, so each run reads the options and builds what it needs itself.

  // Herbie's answers by core name, read from herbie-results.
  FailureOr<Answers> readAnswers(func::FuncOp func) const {
    std::string error;
    std::optional<std::string> json =
        poseidon::readHerbieResults(herbieResults, error);
    std::optional<Answers> parsed;
    if (json)
      parsed = poseidon::parseHerbieResults(*json, error);
    if (!parsed) {
      func.emitError() << "poseidon-rewrite: herbie-results " << herbieResults
                       << ": " << error;
      return failure();
    }
    return std::move(*parsed);
  }

  FailureOr<Profile> readProfile(func::FuncOp func) const {
    std::string error;
    std::optional<Profile> parsed;
    llvm::ErrorOr<std::unique_ptr<llvm::MemoryBuffer>> file =
        llvm::MemoryBuffer::getFile(profile);
    if (!file)
      error = "cannot read: " + file.getError().message();
    else
      parsed = parseProfile((*file)->getBuffer(), error);
    if (!parsed)
      return func.emitError()
             << "poseidon-rewrite: profile " << profile << ": " << error;
    return std::move(*parsed);
  }

  // The :pre of core `name`: each of its inputs within its range. None, after
  // a warning, when an input takes a single value or a value that is not
  // finite: a range Herbie cannot sample.
  FailureOr<std::optional<std::string>>
  precondition(func::FuncOp func, const CoreProfile &measured, StringRef name,
               const Chain &chain, Value output) const {
    const llvm::fltSemantics &semantics =
        cast<FloatType>(
            cast<RankedTensorType>(output.getType()).getElementType())
            .getFloatSemantics();
    SmallVector<std::string> bounds;
    for (unsigned i : llvm::seq<unsigned>(0, chain.inputs.size())) {
      std::string input = "x" + std::to_string(i);
      auto range = measured.ranges.find(input);
      if (range == measured.ranges.end())
        return func.emitError() << "poseidon-rewrite: profile " << profile
                                << ": no range for " << input << " of " << name;
      auto [lo, hi] = range->second;
      std::string min = numberText(lo, semantics);
      std::string max = numberText(hi, semantics);
      if (!(lo < hi) || !std::isfinite(lo) || !std::isfinite(hi)) {
        emitWarning(output.getLoc())
            << "poseidon-rewrite: " << name << ": " << input << " ranges over ["
            << min << ", " << max << "]; left as is";
        return std::optional<std::string>();
      }
      bounds.push_back(
          llvm::formatv("(<= {0} {1} {2})", min, input, max).str());
    }
    if (bounds.size() <= 1)
      return std::optional<std::string>(bounds.empty() ? "" : bounds.front());
    return std::optional<std::string>("(and " + llvm::join(bounds, " ") + ")");
  }

  // How run-herbie runs Herbie: the runner's options, which are the LLVM
  // plugin's, and the platform Herbie searches against.
  struct HerbieSetup {
    herbie::Options options;
    herbie::HerbiePlatform platform;
  };

  FailureOr<HerbieSetup> herbieSetup(func::FuncOp func) const {
    HerbieSetup setup;
    // What is not set here is as the LLVM plugin runs Herbie by default.
    herbie::Options &opts = setup.options;
    opts.Herbie.Binary = herbieBinary.getValue();
    if (herbie::herbieProgram(opts.Herbie).empty())
      return func.emitError()
             << "poseidon-rewrite: run-herbie without herbie-binary, and no "
                "Herbie was configured at build time";
    // A platform given as a file is passed as its path, and its contents are
    // part of the cache key; otherwise it is a name Herbie knows.
    setup.platform.Name = "default";
    StringRef platform = herbiePlatform.getValue();
    if (platform.contains('/') || platform.ends_with(".rkt")) {
      setup.platform.Path = platform.str();
      setup.platform.Digest = herbie::readFileDigest(platform);
      if (setup.platform.Digest.empty())
        return func.emitError() << "poseidon-rewrite: herbie-platform "
                                << platform << ": cannot read";
    } else if (!platform.empty()) {
      setup.platform.Name = platform.str();
    }
    opts.Model.RandomSeed = herbieSeed;
    // One budget for the function, which each core's own timeout is also
    // held to.
    opts.Herbie.SubgraphTimeout = herbieTimeout;
    opts.Herbie.Threads = herbieThreads;
    opts.Cache.Dir = herbieCache.getValue();
    return setup;
  }

  // Runs Herbie on one function's cores. Its answers by core name; none when
  // it ran out of time; failure when it could not run.
  FailureOr<Answers> askHerbie(func::FuncOp func,
                               const std::vector<std::string> &cores,
                               const HerbieSetup &setup) const {
    llvm::Expected<herbie::HerbieRunResult> asked = [&] {
      // One function at a time: Herbie already spreads one function's cores
      // over herbie-threads processes.
      static std::mutex herbieLock;
      std::lock_guard<std::mutex> guard(herbieLock);
      herbie::HerbieBinaryDigests digests;
      return herbie::runHerbie(cores, setup.options, setup.platform,
                               /*TaylorTerms=*/std::nullopt,
                               ("@" + func.getSymName()).str(), digests);
    }();
    if (!asked) {
      func.emitError() << "poseidon-rewrite: "
                       << llvm::toString(asked.takeError());
      return failure();
    }
    const herbie::HerbieRunResult &run = *asked;
    switch (run.Result) {
    case herbie::HerbieRunResult::Outcome::Ok:
      break;
    case herbie::HerbieRunResult::Outcome::Timeout:
      func.emitWarning() << "poseidon-rewrite: Herbie ran out of time ("
                         << herbieTimeout << " s); left as is";
      return Answers();
    case herbie::HerbieRunResult::Outcome::Crashed:
      func.emitWarning() << "poseidon-rewrite: Herbie crashed (" << run.Crash
                         << "); left as is";
      return Answers();
    case herbie::HerbieRunResult::Outcome::Failed:
      func.emitError() << "poseidon-rewrite: could not run Herbie ("
                       << herbie::herbieProgram(setup.options.Herbie)
                       << "): " << run.Failure;
      return failure();
    }
    if (!run.Warning.empty())
      func.emitWarning() << "poseidon-rewrite: " << run.Warning;
    std::string error;
    std::optional<Answers> parsed =
        poseidon::parseHerbieResults(run.ResultsJson, error);
    if (!parsed) {
      func.emitError() << "poseidon-rewrite: Herbie's results: " << error;
      return failure();
    }
    return std::move(*parsed);
  }

  // One output and the rewrite chosen for it.
  struct Rewrite {
    Value output;
    poseidon::HerbieExpr expr;
    SmallVector<Value> inputs;
  };

  // Chooses one of the candidates Herbie returned for core `name` that can be
  // built, as `choice` says. None when Herbie has no answer or none can be
  // built.
  std::optional<Rewrite> choose(const ChainOpTable &table, const Answers &known,
                                StringRef name, const Chain &chain,
                                Value output) const {
    auto it = known.find(name);
    if (it == known.end()) {
      LLVM_DEBUG(DBGS() << name << ": Herbie has no result\n");
      return std::nullopt;
    }
    const poseidon::HerbieAnswer &answer = it->second;
    LLVM_DEBUG(
        DBGS() << name << ": Herbie's status " << answer.status << ", "
               << answer.candidates.size() << " candidate(s), original error "
               << llvm::format("%g", answer.initialErrorBits) << " bits\n");

    // The rewrite is built in the vocabulary of the op it replaces.
    SmallVector<Value> inputs = usableInputs(chain, output);
    ExprBuilder builder(*table.forOp(output.getDefiningOp()).vocabulary,
                        cast<RankedTensorType>(output.getType()), inputs);
    SmallVector<
        std::pair<const poseidon::HerbieCandidate *, poseidon::HerbieExpr>>
        buildable;
    for (const poseidon::HerbieCandidate &candidate : answer.candidates) {
      // Why the candidate cannot be built, when it cannot: unparseable, or no
      // ops for it.
      std::string why;
      std::optional<poseidon::HerbieExpr> expr =
          poseidon::parseHerbieExpr(candidate.expr, why);
      llvm::raw_string_ostream whyOS(why);
      bool canBuild = expr && succeeded(builder.canBuild(*expr, whyOS));
      LLVM_DEBUG(DBGS() << "  " << llvm::format("%g", candidate.errorBits)
                        << " bits, cost " << llvm::format("%g", candidate.cost)
                        << ": " << candidate.expr
                        << (canBuild ? "" : " [cannot build: " + why + "]")
                        << "\n");
      if (canBuild)
        buildable.emplace_back(&candidate, std::move(*expr));
    }
    if (buildable.empty()) {
      LLVM_DEBUG(DBGS() << "  no candidate can be built; left as is\n");
      return std::nullopt;
    }

    size_t pick = 0;
    switch (choice) {
    case poseidon::CandidateChoice::Random: {
      // The draw depends on the seed and the core's name only, so a run makes
      // the same choices whatever order the functions are processed in.
      // std::mt19937_64's output is fixed by the C++ standard, unlike the std
      // distributions, so the choice is the same with any standard library.
      std::mt19937_64 rng(seed ^ llvm::xxh3_64bits(name));
      pick = rng() % buildable.size();
      break;
    }
    case poseidon::CandidateChoice::MostAccurate: {
      // A candidate Herbie gave no error for comes last.
      auto rank = [](const poseidon::HerbieCandidate *candidate) {
        return std::make_tuple(std::isnan(candidate->errorBits),
                               candidate->errorBits, candidate->cost);
      };
      pick = llvm::min_element(buildable,
                               [&](const auto &a, const auto &b) {
                                 return rank(a.first) < rank(b.first);
                               }) -
             buildable.begin();
      break;
    }
    }
    LLVM_DEBUG(buildable[pick].second.print(DBGS() << "  chose "));
    LLVM_DEBUG(llvm::dbgs() << "\n");
    return Rewrite{output, std::move(buildable[pick].second),
                   std::move(inputs)};
  }

  void runOnOperation() override {
    func::FuncOp func = getOperation();
    // The chain ops, as this function's context names them.
    ChainOpTable table(&getContext());
    SmallVector<Chain> chains = poseidon::findChains(func, table);

    std::optional<Profile> measured;
    if (!profile.empty()) {
      FailureOr<Profile> read = readProfile(func);
      if (failed(read))
        return signalPassFailure();
      measured = std::move(*read);
    }

    // One core per chain output, named after the function and the output's
    // position in it, except where the profile says that Herbie cannot sample
    // it or that no result depends on it.
    struct Core {
      const Chain *chain;
      Value output;
      std::string name;
    };
    SmallVector<Core> sent;
    std::vector<std::string> cores;
    unsigned index = 0;
    for (const Chain &chain : chains)
      for (Value output : chain.outputs) {
        std::string name = poseidon::coreName(func, index++);
        const CoreProfile *core = nullptr;
        std::string pre;
        if (measured) {
          auto it = measured->find(name);
          if (it == measured->end()) {
            func.emitError() << "poseidon-rewrite: profile " << profile
                             << ": no profile of " << name;
            return signalPassFailure();
          }
          core = &it->second;
          if (core->sumAbsGrad == 0 && core->nonFinite == 0) {
            emitRemark(output.getLoc())
                << "poseidon-rewrite: " << name
                << ": no result depends on it; left as is";
            continue;
          }
          FailureOr<std::optional<std::string>> stated =
              precondition(func, *core, name, chain, output);
          if (failed(stated))
            return signalPassFailure();
          if (!*stated)
            continue;
          pre = std::move(**stated);
        }
        cores.push_back(renderFPCore(output, chain, table, name, pre));
        if (remarkFPCore) {
          emitRemark(output.getLoc()) << cores.back();
          if (core)
            emitRemark(output.getLoc()) << llvm::formatv(
                "poseidon-rewrite: {0}: SumSens {1}, SumGrad {2}, SumAbsGrad "
                "{3}, NonFinite {4}",
                name, llvm::format("%g", core->sumSens),
                llvm::format("%g", core->sumGrad),
                llvm::format("%g", core->sumAbsGrad),
                llvm::format("%g", core->nonFinite));
        }
        sent.push_back({&chain, output, std::move(name)});
      }

    // Herbie's answers: read from herbie-results, or Herbie run now. Neither
    // asked for, the chains are only found.
    std::optional<Answers> answers;
    if (!herbieResults.empty()) {
      FailureOr<Answers> read = readAnswers(func);
      if (failed(read))
        return signalPassFailure();
      answers = std::move(*read);
    } else if (runHerbie) {
      FailureOr<HerbieSetup> setup = herbieSetup(func);
      if (failed(setup))
        return signalPassFailure();
      if (!cores.empty()) {
        FailureOr<Answers> asked = askHerbie(func, cores, *setup);
        if (failed(asked))
          return signalPassFailure();
        answers = std::move(*asked);
      }
    }
    if (!answers)
      return;

    // First decide every rewrite, then change the IR, so that what is
    // decided is about the function as it came in.
    SmallVector<Rewrite> rewrites;
    for (const Core &core : sent)
      if (std::optional<Rewrite> rewrite =
              choose(table, *answers, core.name, *core.chain, core.output))
        rewrites.push_back(std::move(*rewrite));
    if (rewrites.empty())
      return;

    // Each rewrite is built just before the op that computed the output, where
    // every input it uses is already defined, and takes over all of the
    // output's uses.
    IRRewriter rewriter(&getContext());
    for (Rewrite &rewrite : rewrites) {
      Operation *old = rewrite.output.getDefiningOp();
      rewriter.setInsertionPoint(old);
      ExprBuilder builder(*table.forOp(old).vocabulary,
                          cast<RankedTensorType>(rewrite.output.getType()),
                          rewrite.inputs);
      Value replacement = builder.build(rewriter, old->getLoc(), rewrite.expr);
      rewriter.replaceAllUsesWith(rewrite.output, replacement);
    }

    // The chains' old ops that nothing uses any more, and then the splat
    // constants only they used. Last to first, so that an op's users are gone
    // before it is looked at.
    llvm::SetVector<Operation *> literals;
    for (Chain &chain : chains)
      for (Operation *op : llvm::reverse(chain.ops)) {
        if (!op->use_empty())
          continue;
        for (Value operand : op->getOperands())
          if (splatValue(operand))
            literals.insert(operand.getDefiningOp());
        rewriter.eraseOp(op);
      }
    for (Operation *literal : literals)
      if (literal->use_empty())
        rewriter.eraseOp(literal);
  }
};

} // namespace
