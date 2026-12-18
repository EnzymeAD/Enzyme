//===- PoseidonProfile.cpp - Profile the cores of elementwise FP chains ---===//
//
// Part of the Poseidon Project, under the Apache License v2.0 with LLVM
// Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The poseidon-profile pass: functions return the range of each input of the
// cores poseidon-rewrite writes and the sensitivity of the function's results
// to each core, which a run turns into poseidon-rewrite's profile.
//
//===----------------------------------------------------------------------===//

#include "Chains.h"
#include "FPCoreInterface.h"
#include "Passes.h"
#include "Precision.h"

#include "Dialect/Ops.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/TypeUtilities.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallPtrSet.h"

#include <limits>
#include <string>

namespace mlir::poseidon {
#define GEN_PASS_DEF_POSEIDONPROFILEPASS
#include "Passes.h.inc"
} // namespace mlir::poseidon

using namespace mlir;

namespace {

namespace poseidon = mlir::poseidon;

struct Core {
  const poseidon::Chain *chain;
  Value output;
  std::string name;
};

// The attributes of a result that profiles core `core`: its name and
// `labels`.
DictionaryAttr profileAttrs(OpBuilder &builder, StringRef core,
                            ArrayRef<std::pair<StringRef, StringRef>> labels) {
  SmallVector<NamedAttribute> entries = {
      builder.getNamedAttr("poseidon.core", builder.getStringAttr(core))};
  for (auto [name, value] : labels)
    entries.push_back(builder.getNamedAttr(name, builder.getStringAttr(value)));
  return builder.getDictionaryAttr(entries);
}

// A tensor of `type` whose every element is `value`.
Value splat(OpBuilder &builder, Location loc,
            const poseidon::FPCoreDialectInterface &vocabulary,
            RankedTensorType type, double value) {
  return vocabulary.buildConstant(
      builder, loc,
      DenseElementsAttr::get(
          type, builder.getFloatAttr(type.getElementType(), value)));
}

// The seed of the adjoint of the `index`th floating-point result `result`.
using Seed = llvm::function_ref<Value(Value result, unsigned index)>;

// The adjoint of each core's output: the derivative of the sum of the
// elements of all of `func`'s floating-point results, each times its seed,
// with respect to the output, as its uses outside its chain read it; every
// seed is 1 without `seed`. Built as Enzyme's reverse mode of a clone of
// `func` in which those uses read output + d, for a new argument d per core,
// at d = 0.
FailureOr<SmallVector<Value>>
buildAdjoints(func::FuncOp func, ArrayRef<Core> cores,
              const poseidon::FPCoreDialectInterface &vocabulary,
              const poseidon::FPCoreOp &add, SymbolTable &symbols,
              OpBuilder &builder, Seed seed = nullptr) {
  MLIRContext *context = func.getContext();
  Location loc = func.getLoc();
  SmallVector<Type> results;
  SmallVector<unsigned> resultIndices;
  SmallVector<Attribute> returned;
  for (auto [i, type] : llvm::enumerate(func.getResultTypes())) {
    Type element = getElementTypeOrSelf(type);
    if (isa<ComplexType>(element))
      return func.emitError() << "poseidon-profile: result " << i << " of @"
                              << func.getSymName() << " is complex";
    if (!isa<FloatType>(element)) {
      returned.push_back(enzyme::ActivityAttr::get(
          context, enzyme::Activity::enzyme_constnoneed));
      continue;
    }
    if (!isa<RankedTensorType>(type))
      return func.emitError() << "poseidon-profile: result " << i << " of @"
                              << func.getSymName() << " is not a ranked tensor";
    results.push_back(type);
    resultIndices.push_back(i);
    returned.push_back(enzyme::ActivityAttr::get(
        context, enzyme::Activity::enzyme_activenoneed));
  }

  IRMapping mapping;
  auto perturbed = cast<func::FuncOp>(func->clone(mapping));
  perturbed.setSymName((func.getSymName() + ".poseidon.perturbed").str());
  perturbed.setPrivate();
  symbols.insert(perturbed);

  unsigned numArgs = func.getNumArguments();
  SmallVector<unsigned> positions(cores.size(), numArgs);
  SmallVector<Type> types;
  for (const Core &core : cores)
    types.push_back(core.output.getType());
  SmallVector<DictionaryAttr> argAttrs(cores.size(),
                                       builder.getDictionaryAttr({}));
  SmallVector<Location> locs(cores.size(), loc);
  if (failed(perturbed.insertArguments(positions, types, argAttrs, locs)))
    return failure();

  OpBuilder inside(context);
  for (auto [i, core] : llvm::enumerate(cores)) {
    llvm::SmallPtrSet<Operation *, 16> chainOps;
    for (Operation *op : core.chain->ops)
      chainOps.insert(mapping.lookup(op->getResult(0)).getDefiningOp());
    Value output = mapping.lookup(core.output);
    inside.setInsertionPointAfterValue(output);
    Value read =
        poseidon::buildFPCoreOp(inside, output.getLoc(), add,
                                {output, perturbed.getArgument(numArgs + i)});
    output.replaceUsesWithIf(read, [&](OpOperand &use) {
      return use.getOwner() != read.getDefiningOp() &&
             !chainOps.contains(use.getOwner());
    });
  }

  SmallVector<Value> inputs(func.getArguments());
  SmallVector<Attribute> activity(
      numArgs,
      enzyme::ActivityAttr::get(context, enzyme::Activity::enzyme_const));
  for (Type type : types) {
    inputs.push_back(
        splat(builder, loc, vocabulary, cast<RankedTensorType>(type), 0.0));
    activity.push_back(
        enzyme::ActivityAttr::get(context, enzyme::Activity::enzyme_active));
  }
  Operation *terminator = func.getBody().front().getTerminator();
  for (auto [i, type] : llvm::zip_equal(resultIndices, results))
    inputs.push_back(seed ? seed(terminator->getOperand(i), i)
                          : splat(builder, loc, vocabulary,
                                  cast<RankedTensorType>(type), 1.0));
  auto adjoints = enzyme::AutoDiffOp::create(
      builder, loc, types, perturbed.getSymName(), inputs,
      builder.getArrayAttr(activity), builder.getArrayAttr(returned),
      /*width=*/1, /*strong_zero=*/false, /*atomic_add=*/false);
  return SmallVector<Value>(adjoints.getResults());
}

// Appends `results`, each with its attributes, to the results of `func`.
LogicalResult appendResults(func::FuncOp func, ArrayRef<Value> results,
                            ArrayRef<DictionaryAttr> attrs) {
  func.walk([&](func::ReturnOp ret) {
    ret->insertOperands(ret->getNumOperands(), results);
  });
  SmallVector<unsigned> positions(results.size(), func.getNumResults());
  return func.insertResults(positions, ValueRange(results).getTypes(), attrs);
}

LogicalResult profile(func::FuncOp func, const poseidon::ChainOpTable &table,
                      SymbolTable &symbols) {
  SmallVector<poseidon::Chain> chains = poseidon::findChains(func, table);
  if (chains.empty())
    return success();
  if (!SymbolTable::symbolKnownUseEmpty(func, symbols.getOp()))
    return func.emitError() << "poseidon-profile: @" << func.getSymName()
                            << " has callers, which take no more results";

  // Only there is a value defined at every return; a chain there reads only
  // values defined there.
  Block &entry = func.getBody().front();
  SmallVector<Core> cores;
  unsigned index = 0;
  for (const poseidon::Chain &chain : chains)
    for (Value output : chain.outputs) {
      std::string name = poseidon::coreName(func, index++);
      if (output.getParentBlock() != &entry)
        return emitError(output.getLoc())
               << "poseidon-profile: " << name
               << " is not defined in the entry block of @"
               << func.getSymName();
      cores.push_back({&chain, output, std::move(name)});
    }

  MLIRContext *context = func.getContext();
  const poseidon::FPCoreDialectInterface &vocabulary =
      *table.forOp(cores.front().output.getDefiningOp()).vocabulary;
  SmallVector<const poseidon::FPCoreOp *, 3> ops;
  for (auto [fpcore, arity] : {std::make_pair("+", 2), std::make_pair("*", 2),
                               std::make_pair("fabs", 1)}) {
    ops.push_back(poseidon::lookupFPCoreOp(vocabulary, context, fpcore, arity));
    if (!ops.back())
      return func.emitError()
             << "poseidon-profile: no op computes '" << fpcore
             << "' in the vocabulary of @" << func.getSymName();
  }
  const poseidon::FPCoreOp &add = *ops[0], &mul = *ops[1], &fabs = *ops[2];

  OpBuilder builder = OpBuilder::atBlockTerminator(&entry);
  FailureOr<SmallVector<Value>> adjoints =
      buildAdjoints(func, cores, vocabulary, add, symbols, builder);
  if (failed(adjoints))
    return failure();

  // Each input is reduced once, however many cores read it.
  llvm::DenseMap<Value, std::pair<Value, Value>> reduced;
  SmallVector<Value> results;
  SmallVector<DictionaryAttr> attrs;
  for (auto [core, adjoint] : llvm::zip_equal(cores, *adjoints)) {
    for (auto [input, i] : core.chain->inputs) {
      std::string variable = "x" + std::to_string(i);
      auto [it, inserted] = reduced.try_emplace(input);
      if (inserted) {
        // A 0-d tensor is its own least and greatest element.
        int64_t rank = cast<RankedTensorType>(input.getType()).getRank();
        if (rank == 0)
          it->second = {input, input};
        else
          it->second = {vocabulary.buildReduce(builder, input.getLoc(),
                                               poseidon::FPCoreReduction::Min,
                                               input, poseidon::allDims(rank)),
                        vocabulary.buildReduce(builder, input.getLoc(),
                                               poseidon::FPCoreReduction::Max,
                                               input, poseidon::allDims(rank))};
      }
      for (auto [value, bound] : {std::make_pair(it->second.first, "min"),
                                  std::make_pair(it->second.second, "max")}) {
        results.push_back(value);
        attrs.push_back(profileAttrs(
            builder, core.name,
            {{"poseidon.bound", bound}, {"poseidon.input", variable}}));
      }
    }

    // The statistics LLVM Poseidon's profiler folds from an instruction's
    // value v and adjoint g at each execution, here each element, where both
    // are finite: SumSens = sum |g v|, SumGrad = sum g, SumAbsGrad = sum |g|.
    // NonFinite counts the elements left out where g is not 0, so that a
    // SumAbsGrad of 0 says that no result depends on the output only when
    // NonFinite is 0 too.
    Value output = core.output;
    Location loc = output.getLoc();
    auto type = cast<RankedTensorType>(output.getType());
    Value zero = splat(builder, loc, vocabulary, type, 0.0);
    Value inf = splat(builder, loc, vocabulary, type,
                      std::numeric_limits<double>::infinity());
    auto finite = [&](Value magnitude) {
      return vocabulary.buildCompare(
          builder, loc, poseidon::FPCoreComparison::LT, magnitude, inf);
    };
    Value magnitude = poseidon::buildFPCoreOp(builder, loc, fabs, adjoint);
    Value counted = vocabulary.buildAnd(
        builder, loc, finite(magnitude),
        finite(poseidon::buildFPCoreOp(builder, loc, fabs, output)));
    auto total = [&](Value x) {
      if (type.getRank() == 0)
        return x;
      return vocabulary.buildReduce(builder, loc,
                                    poseidon::FPCoreReduction::Sum, x,
                                    poseidon::allDims(type.getRank()));
    };
    auto sum = [&](Value x) {
      return total(vocabulary.buildSelect(builder, loc, counted, x, zero));
    };
    Value sens = poseidon::buildFPCoreOp(
        builder, loc, fabs,
        poseidon::buildFPCoreOp(builder, loc, mul, {adjoint, output}));
    auto nonFinite = [&](Value adjoint) {
      Value influenced = vocabulary.buildSelect(
          builder, loc,
          vocabulary.buildCompare(builder, loc, poseidon::FPCoreComparison::NE,
                                  adjoint, zero),
          splat(builder, loc, vocabulary, type, 1.0), zero);
      return total(
          vocabulary.buildSelect(builder, loc, counted, zero, influenced));
    };
    for (auto [value, statistic] :
         {std::make_pair(sum(sens), "SumSens"),
          std::make_pair(sum(adjoint), "SumGrad"),
          std::make_pair(sum(magnitude), "SumAbsGrad"),
          std::make_pair(nonFinite(adjoint), "NonFinite")}) {
      results.push_back(value);
      attrs.push_back(profileAttrs(builder, core.name,
                                   {{"poseidon.sensitivity", statistic}}));
    }
  }

  return appendResults(func, results, attrs);
}

// For each precision unit of `func`, what poseidon-rewrite prices its f32
// candidate's error from: with g the adjoint of an output and v its value,
// e the output computed with the unit in f32 from its inputs rounded to f32,
// minus v, over the elements of the unit's outputs, SumSqErr = sum (g e)^2
// over the elements where g e is finite, and SumSqErr@k the same over the kth
// output alone where the unit has more than one; NonFinite, the number of the
// others where g and v are finite and g is not 0; NonFiniteAdjoint, the
// number where g is not finite; SumSqBound = sum (g v)^2 where g v is finite;
// MaxAbsValue and MaxAbsAdjoint, the greatest finite |v| and |g|. With
// `pairs`, SumSqErrPair and NonFinitePair are SumSqErr and NonFinite of the
// unit in pairs of f32 where those can compute it; MeanSqSignedErr(Pair) the
// square of the sum of g e where finite, averaged over `probes` seeds; of each
// op of the units `opsOf` names, SumSqBound%i is SumSqBound of its result
// alone. The units are those `split` gives. Each result is seeded with random
// signs over the l2 norm of its finite elements, and 0 where it is not finite,
// so that g^2 estimates the sum over the results of the squared column of the
// Jacobian of the result over its norm, and a difference of values does not
// cancel in it.
LogicalResult profilePrecision(func::FuncOp func,
                               const poseidon::ChainOpTable &table,
                               SymbolTable &symbols, bool pairs,
                               StringRef split, ArrayRef<std::string> opsOf,
                               unsigned probes) {
  poseidon::PrecisionSplit cut;
  if (failed(poseidon::readPrecisionSplit(func, split, cut)))
    return failure();
  FailureOr<poseidon::PrecisionUnits> found =
      poseidon::findPrecisionUnits(func, table, cut);
  if (failed(found))
    return failure();
  ArrayRef<poseidon::Chain> units = found->chains;
  ArrayRef<std::string> names = found->names;
  if (units.empty())
    return success();
  if (!SymbolTable::symbolKnownUseEmpty(func, symbols.getOp()))
    return func.emitError() << "poseidon-profile: @" << func.getSymName()
                            << " has callers, which take no more results";
  if (!func.getBody().hasOneBlock())
    return func.emitError() << "poseidon-profile: @" << func.getSymName()
                            << " has more than one block";

  SmallVector<Core> cores;
  for (auto [u, chain] : llvm::enumerate(units))
    for (Value output : chain.outputs)
      cores.push_back({&chain, output, names[u]});
  // Then each op of the units `opsOf` names, for the error of its own result.
  size_t unitCores = cores.size();
  for (auto [u, chain] : llvm::enumerate(units))
    if (llvm::is_contained(opsOf, names[u]))
      for (Operation *op : chain.ops)
        cores.push_back({&chain, op->getResult(0), names[u]});
  for (StringRef name : opsOf)
    if (!llvm::is_contained(names, name))
      return func.emitError() << "poseidon-profile: ops-of: no unit " << name;

  MLIRContext *context = func.getContext();
  const poseidon::FPCoreDialectInterface &vocabulary =
      *table.forOp(units.front().ops.front()).vocabulary;
  SmallVector<const poseidon::FPCoreOp *, 6> ops;
  for (auto [fpcore, arity] :
       {std::make_pair("+", 2), std::make_pair("-", 2), std::make_pair("*", 2),
        std::make_pair("/", 2), std::make_pair("sqrt", 1),
        std::make_pair("fabs", 1)}) {
    ops.push_back(poseidon::lookupFPCoreOp(vocabulary, context, fpcore, arity));
    if (!ops.back())
      return func.emitError()
             << "poseidon-profile: no op computes '" << fpcore
             << "' in the vocabulary of @" << func.getSymName();
  }
  const poseidon::FPCoreOp &add = *ops[0], &sub = *ops[1], &mul = *ops[2],
                           &div = *ops[3], &sqrt = *ops[4], &fabs = *ops[5];
  Block &entry = func.getBody().front();
  OpBuilder builder = OpBuilder::atBlockTerminator(&entry);
  auto apply = [&](Location loc, const poseidon::FPCoreOp &op,
                   ValueRange operands) {
    return poseidon::buildFPCoreOp(builder, loc, op, operands);
  };
  auto total = [&](Location loc, poseidon::FPCoreReduction reduction, Value x) {
    int64_t rank = cast<RankedTensorType>(x.getType()).getRank();
    if (rank == 0)
      return x;
    return vocabulary.buildReduce(builder, loc, reduction, x,
                                  poseidon::allDims(rank));
  };

  auto finiteAt = [&](Location loc, Value x) {
    auto type = cast<RankedTensorType>(x.getType());
    return vocabulary.buildCompare(
        builder, loc, poseidon::FPCoreComparison::LT, apply(loc, fabs, x),
        splat(builder, loc, vocabulary, type,
              std::numeric_limits<double>::infinity()));
  };
  // An element of a result that is not finite has the seed 0 and is left out
  // of the result's norm.
  unsigned probe = 0;
  auto seed = [&](Value result, unsigned index) -> Value {
    Location loc = result.getLoc();
    auto type = cast<RankedTensorType>(result.getType());
    auto scalar = RankedTensorType::get({}, type.getElementType());
    Value finite = finiteAt(loc, result);
    Value zeros = splat(builder, loc, vocabulary, type, 0.0);
    Value kept = vocabulary.buildSelect(builder, loc, finite, result, zeros);
    Value norm = apply(loc, sqrt,
                       total(loc, poseidon::FPCoreReduction::Sum,
                             apply(loc, mul, {kept, kept})));
    Value zero = splat(builder, loc, vocabulary, scalar, 0.0);
    Value weight = vocabulary.buildSelect(
        builder, loc,
        vocabulary.buildCompare(builder, loc, poseidon::FPCoreComparison::EQ,
                                norm, zero),
        zero,
        apply(loc, div, {splat(builder, loc, vocabulary, scalar, 1.0), norm}));
    if (type.getRank() != 0)
      weight = vocabulary.buildBroadcast(builder, loc, weight, type, {});
    return vocabulary.buildSelect(
        builder, loc, finite,
        apply(loc, mul,
              {vocabulary.buildRandomSigns(
                   builder, loc, type,
                   (static_cast<uint64_t>(probe) << 32) | index),
               weight}),
        zeros);
  };
  FailureOr<SmallVector<Value>> adjoints =
      buildAdjoints(func, cores, vocabulary, add, symbols, builder, seed);
  if (failed(adjoints))
    return failure();
  // The adjoints of the unit outputs under further independent seeds.
  SmallVector<SmallVector<Value>> probed;
  for (probe = 1; probe < probes; ++probe) {
    FailureOr<SmallVector<Value>> more =
        buildAdjoints(func, ArrayRef(cores).take_front(unitCores), vocabulary,
                      add, symbols, builder, seed);
    if (failed(more))
      return failure();
    probed.push_back(std::move(*more));
  }

  FloatType f32 = Float32Type::get(context);
  FloatType f64 = Float64Type::get(context);
  SmallVector<Value> results;
  SmallVector<DictionaryAttr> attrs;
  const Value *adjoint = adjoints->begin();
  for (auto [u, chain] : llvm::enumerate(units)) {
    const poseidon::FPCoreDialectInterface &own =
        *table.forOp(chain.ops.front()).vocabulary;
    // The unit in f32, from its inputs and constants rounded to f32.
    llvm::DenseMap<Value, Value> narrow;
    auto narrowed = [&](Value value) -> Value {
      Value &known = narrow[value];
      if (known)
        return known;
      DenseFPElementsAttr dense;
      if (matchPattern(value, m_Constant(&dense)))
        known = own.buildConstant(builder, value.getLoc(),
                                  poseidon::roundedToF32(dense));
      else
        known = own.buildConvert(builder, value.getLoc(), value, f32);
      return known;
    };
    for (Operation *op : chain.ops) {
      SmallVector<Value> operands =
          llvm::map_to_vector(op->getOperands(), narrowed);
      narrow[op->getResult(0)] = poseidon::buildFPCoreOp(
          builder, op->getLoc(), *table.forOp(op).op, operands);
    }

    // The unit in pairs of f32, from its inputs split into two f32.
    llvm::DenseMap<Value, poseidon::Limbs> inPairs;
    bool paired = pairs && poseidon::pairable(chain, table);
    poseidon::LimbBuilder limbs(builder, chain.ops.front()->getLoc(), own);
    if (paired)
      for (Operation *op : chain.ops) {
        SmallVector<poseidon::Limbs, 2> operands;
        for (Value operand : op->getOperands()) {
          auto [it, inserted] = inPairs.try_emplace(operand);
          if (inserted)
            it->second = limbs.split(operand, f32);
          operands.push_back(it->second);
        }
        inPairs[op->getResult(0)] =
            poseidon::pairOp(limbs, *table.forOp(op).op, operands);
      }

    Value sumSqErr, nonFinite, nonFiniteAdjoint, sumSqBound, maxAbsValue,
        maxAbsAdjoint, sumSqErrPair, nonFinitePair;
    SmallVector<Value> sumSqErrOutputs;
    // Of each probe, the sum of g e, and of g e in pairs of f32.
    SmallVector<Value> signedErr(probes), signedErrPair(probes);
    Location unitLoc = chain.ops.front()->getLoc();
    auto accumulate = [&](Value &into, Value value, bool greatest) {
      if (!into)
        into = value;
      else if (greatest)
        into = vocabulary.buildSelect(
            builder, unitLoc,
            vocabulary.buildCompare(
                builder, unitLoc, poseidon::FPCoreComparison::GT, into, value),
            into, value);
      else
        into = apply(unitLoc, add, {into, value});
    };
    for (Value output : chain.outputs) {
      size_t position = adjoint - adjoints->begin();
      Value g = *adjoint++;
      auto adjointOf = [&](unsigned k) {
        return k == 0 ? g : probed[k - 1][position];
      };
      Location loc = output.getLoc();
      auto type = cast<RankedTensorType>(output.getType());
      Value zero = splat(builder, loc, vocabulary, type, 0.0);
      Value one = splat(builder, loc, vocabulary, type, 1.0);
      auto finite = [&](Value x) { return finiteAt(loc, x); };
      auto sum = [&](Value x) {
        return total(loc, poseidon::FPCoreReduction::Sum, x);
      };
      auto squaresWhere = [&](Value counted, Value x) {
        return sum(vocabulary.buildSelect(builder, loc, counted,
                                          apply(loc, mul, {x, x}), zero));
      };
      Value e = apply(
          loc, sub,
          {own.buildConvert(builder, loc, narrow.lookup(output), f64), output});
      Value ge = apply(loc, mul, {g, e});
      Value counted = finite(ge);
      sumSqErrOutputs.push_back(squaresWhere(counted, ge));
      accumulate(sumSqErr, sumSqErrOutputs.back(), false);
      Value gFinite = finite(g), vFinite = finite(output);
      Value influenced = vocabulary.buildSelect(
          builder, loc,
          vocabulary.buildAnd(
              builder, loc, vocabulary.buildAnd(builder, loc, gFinite, vFinite),
              vocabulary.buildCompare(builder, loc,
                                      poseidon::FPCoreComparison::NE, g, zero)),
          one, zero);
      auto uncounted = [&](Value counted) {
        return sum(
            vocabulary.buildSelect(builder, loc, counted, zero, influenced));
      };
      accumulate(nonFinite, uncounted(counted), false);
      auto signedWhere = [&](Value x) {
        return sum(vocabulary.buildSelect(builder, loc, finite(x), x, zero));
      };
      for (unsigned k : llvm::seq(probes))
        accumulate(signedErr[k],
                   signedWhere(apply(loc, mul, {adjointOf(k), e})), false);
      if (paired) {
        Value ePair =
            apply(loc, sub, {limbs.widen(inPairs.lookup(output), f64), output});
        Value gePair = apply(loc, mul, {g, ePair});
        Value countedPair = finite(gePair);
        accumulate(sumSqErrPair, squaresWhere(countedPair, gePair), false);
        accumulate(nonFinitePair, uncounted(countedPair), false);
        for (unsigned k : llvm::seq(probes))
          accumulate(signedErrPair[k],
                     signedWhere(apply(loc, mul, {adjointOf(k), ePair})),
                     false);
      }
      accumulate(nonFiniteAdjoint,
                 sum(vocabulary.buildSelect(builder, loc, gFinite, zero, one)),
                 false);
      Value gv = apply(loc, mul, {g, output});
      accumulate(sumSqBound, squaresWhere(finite(gv), gv), false);
      auto greatestWhere = [&](Value condition, Value x) {
        return total(loc, poseidon::FPCoreReduction::Max,
                     vocabulary.buildSelect(builder, loc, condition,
                                            apply(loc, fabs, x), zero));
      };
      accumulate(maxAbsValue, greatestWhere(vFinite, output), true);
      accumulate(maxAbsAdjoint, greatestWhere(gFinite, g), true);
    }
    auto meanSquare = [&](ArrayRef<Value> sums) -> Value {
      if (!sums.front())
        return nullptr;
      Value total;
      for (Value s : sums)
        accumulate(total, apply(unitLoc, mul, {s, s}), false);
      auto scalar = cast<RankedTensorType>(total.getType());
      return apply(unitLoc, div,
                   {total, splat(builder, unitLoc, vocabulary, scalar,
                                 static_cast<double>(probes))});
    };
    Value meanSqSignedErr = meanSquare(signedErr),
          meanSqSignedErrPair = meanSquare(signedErrPair);
    const std::string &name = names[u];
    for (auto [value, statistic] :
         {std::make_pair(sumSqErr, "SumSqErr"),
          std::make_pair(nonFinite, "NonFinite"),
          std::make_pair(nonFiniteAdjoint, "NonFiniteAdjoint"),
          std::make_pair(sumSqBound, "SumSqBound"),
          std::make_pair(maxAbsValue, "MaxAbsValue"),
          std::make_pair(maxAbsAdjoint, "MaxAbsAdjoint"),
          std::make_pair(sumSqErrPair, "SumSqErrPair"),
          std::make_pair(nonFinitePair, "NonFinitePair"),
          std::make_pair(meanSqSignedErr, "MeanSqSignedErr"),
          std::make_pair(meanSqSignedErrPair, "MeanSqSignedErrPair")}) {
      if (!value)
        continue;
      results.push_back(value);
      attrs.push_back(
          profileAttrs(builder, name, {{"poseidon.precision", statistic}}));
    }
    if (sumSqErrOutputs.size() > 1)
      for (auto [k, value] : llvm::enumerate(sumSqErrOutputs)) {
        results.push_back(value);
        attrs.push_back(profileAttrs(
            builder, name,
            {{"poseidon.precision", "SumSqErr@" + std::to_string(k)}}));
      }
  }
  // Of each op of the units opsOf names, with v its result, g that result's
  // adjoint and e the op in f32 from its operands rounded to f32, minus v:
  // SumSqBound%i = sum (g v)^2 where g v is finite, and SignedErr%i = sum g e
  // where g e is finite.
  for (const Core &core : ArrayRef(cores).drop_front(unitCores)) {
    Value g = *adjoint++;
    Value v = core.output;
    Operation *op = v.getDefiningOp();
    Location loc = v.getLoc();
    auto type = cast<RankedTensorType>(v.getType());
    Value zero = splat(builder, loc, vocabulary, type, 0.0);
    auto sumWhereFinite = [&](Value x) {
      return total(
          loc, poseidon::FPCoreReduction::Sum,
          vocabulary.buildSelect(builder, loc, finiteAt(loc, x), x, zero));
    };
    Value gv = apply(loc, mul, {g, v});
    const poseidon::FPCoreDialectInterface &own = *table.forOp(op).vocabulary;
    SmallVector<Value> operands;
    for (Value operand : op->getOperands()) {
      DenseFPElementsAttr dense;
      operands.push_back(
          matchPattern(operand, m_Constant(&dense))
              ? own.buildConstant(builder, loc, poseidon::roundedToF32(dense))
              : own.buildConvert(builder, loc, operand, f32));
    }
    Value e = apply(
        loc, sub,
        {own.buildConvert(builder, loc,
                          poseidon::buildFPCoreOp(
                              builder, loc, *table.forOp(op).op, operands),
                          f64),
         v});
    std::string index = std::to_string(llvm::find(core.chain->ops, op) -
                                       core.chain->ops.begin());
    for (auto [value, statistic] :
         {std::make_pair(sumWhereFinite(apply(loc, mul, {gv, gv})),
                         "SumSqBound%" + index),
          std::make_pair(sumWhereFinite(apply(loc, mul, {g, e})),
                         "SignedErr%" + index)}) {
      results.push_back(value);
      attrs.push_back(profileAttrs(builder, core.name,
                                   {{"poseidon.precision", statistic}}));
    }
  }
  return appendResults(func, results, attrs);
}

struct PoseidonProfile
    : public poseidon::impl::PoseidonProfilePassBase<PoseidonProfile> {
  using PoseidonProfilePassBase::PoseidonProfilePassBase;

  void runOnOperation() override {
    ModuleOp module = getOperation();
    poseidon::ChainOpTable table(&getContext());
    SymbolTable symbols(module);
    // The functions as they came in, not the clones profiling adds.
    SmallVector<func::FuncOp> funcs(module.getOps<func::FuncOp>());
    for (func::FuncOp func : funcs)
      if (!func.isExternal() &&
          failed(precision ? profilePrecision(func, table, symbols, pairs,
                                              split, opsOf, probes)
                           : profile(func, table, symbols)))
        return signalPassFailure();
  }
};

} // namespace
