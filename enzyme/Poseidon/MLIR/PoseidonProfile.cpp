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

#include "Dialect/Ops.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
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

// The adjoint of each core's output: the derivative of the sum of the
// elements of all of `func`'s floating-point results with respect to the
// output, as its uses outside its chain read it. Built as Enzyme's reverse
// mode of a clone of `func` in which those uses read output + d, for a new
// argument d per core, at d = 0.
FailureOr<SmallVector<Value>>
buildAdjoints(func::FuncOp func, ArrayRef<Core> cores,
              const poseidon::FPCoreDialectInterface &vocabulary,
              const poseidon::FPCoreOp &add, SymbolTable &symbols,
              OpBuilder &builder) {
  MLIRContext *context = func.getContext();
  Location loc = func.getLoc();
  SmallVector<Type> results;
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
  for (Type type : results)
    inputs.push_back(
        splat(builder, loc, vocabulary, cast<RankedTensorType>(type), 1.0));
  auto adjoints = enzyme::AutoDiffOp::create(
      builder, loc, types, perturbed.getSymName(), inputs,
      builder.getArrayAttr(activity), builder.getArrayAttr(returned),
      /*width=*/1, /*strong_zero=*/false, /*atomic_add=*/false);
  return SmallVector<Value>(adjoints.getResults());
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

  func.walk([&](func::ReturnOp ret) {
    ret->insertOperands(ret->getNumOperands(), results);
  });
  SmallVector<unsigned> positions(results.size(), func.getNumResults());
  return func.insertResults(positions, ValueRange(results).getTypes(), attrs);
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
      if (!func.isExternal() && failed(profile(func, table, symbols)))
        return signalPassFailure();
  }
};

} // namespace
