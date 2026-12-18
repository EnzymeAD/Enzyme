//===- Precision.cpp - Chains computed in a narrower float type -----------===//
//
// Part of the Poseidon Project, under the Apache License v2.0 with LLVM
// Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Precision.h"

#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/TypeUtilities.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"

using namespace mlir;
using namespace mlir::poseidon;

static bool isF64Tensor(Type type) {
  auto tensor = dyn_cast<RankedTensorType>(type);
  return tensor && tensor.hasStaticShape() && tensor.getElementType().isF64();
}

static bool isConstant(Value value) {
  return matchPattern(value, m_Constant());
}

bool mlir::poseidon::pairable(const Chain &chain, const ChainOpTable &table) {
  return llvm::all_of(chain.ops, [&](Operation *op) {
    const FPCoreOp &fpcore = *table.forOp(op).op;
    if (fpcore.arity == 1)
      return fpcore.fpcore == "-";
    return fpcore.arity == 2 &&
           llvm::is_contained({"+", "-", "*", "/"}, fpcore.fpcore);
  });
}

Limbs mlir::poseidon::pairOp(LimbBuilder &limbs, const FPCoreOp &op,
                             ArrayRef<Limbs> operands) {
  if (op.arity == 1)
    return limbs.negate(operands[0]);
  if (op.fpcore == "*")
    return limbs.multiply(operands[0], operands[1]);
  if (op.fpcore == "/")
    return limbs.divide(operands[0], operands[1]);
  return limbs.combine(op, operands[0], operands[1]);
}

void mlir::poseidon::computeInPairs(ArrayRef<Chain> units,
                                    const ChainOpTable &table,
                                    const llvm::BitVector &paired) {
  for (unsigned u : paired.set_bits()) {
    const Chain &chain = units[u];
    Operation *first = chain.ops.front();
    MLIRContext *context = first->getContext();
    FloatType f32 = Float32Type::get(context);
    FloatType f64 = Float64Type::get(context);
    OpBuilder builder(first);
    LimbBuilder limbs(builder, first->getLoc(), *table.forOp(first).vocabulary);
    llvm::DenseMap<Value, Limbs> pairs;
    SmallVector<std::pair<Value, Value>> widened;
    for (Operation *op : chain.ops) {
      builder.setInsertionPoint(op);
      SmallVector<Limbs, 2> operands;
      for (Value operand : op->getOperands()) {
        auto [it, inserted] = pairs.try_emplace(operand);
        if (inserted)
          it->second = limbs.split(operand, f32);
        operands.push_back(it->second);
      }
      Value result = op->getResult(0);
      pairs[result] = pairOp(limbs, *table.forOp(op).op, operands);
      if (llvm::is_contained(chain.outputs, result)) {
        builder.setInsertionPointAfter(op);
        widened.emplace_back(result, limbs.widen(pairs[result], f64));
      }
    }
    for (auto [output, value] : widened)
      output.replaceAllUsesWith(value);
    for (Operation *op : llvm::reverse(chain.ops))
      op->erase();
  }
}

static APFloat toF32(APFloat value) {
  bool losesInfo;
  value.convert(APFloat::IEEEsingle(), APFloat::rmNearestTiesToEven,
                &losesInfo);
  return value;
}

// Whether every element of the constant `value` is a float that f32 holds
// exactly.
static bool exactInF32(Value value) {
  DenseFPElementsAttr dense;
  if (!matchPattern(value, m_Constant(&dense)))
    return false;
  auto exact = [](APFloat element) {
    bool losesInfo;
    element.convert(APFloat::IEEEsingle(), APFloat::rmNearestTiesToEven,
                    &losesInfo);
    return !losesInfo;
  };
  if (dense.isSplat())
    return exact(dense.getSplatValue<APFloat>());
  return llvm::all_of(dense.getValues<APFloat>(), exact);
}

std::string mlir::poseidon::locationText(Location loc) {
  std::string text;
  llvm::raw_string_ostream os(text);
  loc.print(os);
  return text;
}

DenseElementsAttr mlir::poseidon::roundedToF32(DenseFPElementsAttr dense) {
  FloatType f32 = Float32Type::get(dense.getContext());
  auto type = cast<RankedTensorType>(dense.getType()).clone(f32);
  if (dense.isSplat())
    return DenseElementsAttr::get(
        type, ArrayRef(toF32(dense.getSplatValue<APFloat>())));
  return dense.mapValues(f32, [](const APFloat &element) {
    return toF32(element).bitcastToAPInt();
  });
}

SmallVector<Chain>
mlir::poseidon::findPrecisionChains(func::FuncOp func,
                                    const ChainOpTable &table) {
  Block &entry = func.getBody().front();
  SmallVector<Chain> chains;
  for (Chain &chain : findChains(func, table, /*minOps=*/1))
    if (chain.ops.front()->getBlock() == &entry &&
        isF64Tensor(chain.ops.front()->getResult(0).getType()))
      chains.push_back(std::move(chain));
  return chains;
}

FailureOr<PrecisionUnits>
mlir::poseidon::findPrecisionUnits(func::FuncOp func, const ChainOpTable &table,
                                   const PrecisionSplit &split) {
  PrecisionUnits units;
  llvm::StringSet<> found;
  for (auto [i, chain] : llvm::enumerate(findPrecisionChains(func, table))) {
    std::string name = precisionUnitName(func, i);
    auto listed = split.find(name);
    if (listed == split.end()) {
      units.chains.push_back(std::move(chain));
      units.names.push_back(std::move(name));
      continue;
    }
    found.insert(name);
    llvm::SmallPtrSet<Operation *, 32> sensitive;
    SmallVector<Operation *> worklist;
    for (unsigned index : listed->second) {
      if (index >= chain.ops.size())
        return func.emitError()
               << "poseidon: split: " << name << " has " << chain.ops.size()
               << " ops, not " << index + 1;
      worklist.push_back(chain.ops[index]);
    }
    while (!worklist.empty()) {
      Operation *op = worklist.pop_back_val();
      if (!sensitive.insert(op).second)
        continue;
      for (Operation *user : op->getUsers())
        if (chain.ops.contains(user))
          worklist.push_back(user);
    }
    if (sensitive.size() == chain.ops.size()) {
      units.chains.push_back(std::move(chain));
      units.names.push_back(std::move(name));
      continue;
    }
    SmallVector<Operation *> first, rest;
    for (Operation *op : chain.ops)
      (sensitive.contains(op) ? first : rest).push_back(op);
    units.chains.push_back(makeChain(first));
    units.names.push_back(name + ".s");
    units.chains.push_back(makeChain(rest));
    units.names.push_back(name + ".r");
  }
  for (const auto &entry : split)
    if (!found.contains(entry.first()))
      return func.emitError() << "poseidon: split: no unit " << entry.first();
  return units;
}

LogicalResult mlir::poseidon::readPrecisionSplit(func::FuncOp func,
                                                 StringRef path,
                                                 PrecisionSplit &split) {
  if (path.empty())
    return success();
  auto fail = [&]() {
    return func.emitError() << "poseidon: split " << path << ": ";
  };
  llvm::ErrorOr<std::unique_ptr<llvm::MemoryBuffer>> file =
      llvm::MemoryBuffer::getFile(path);
  if (!file)
    return fail() << "cannot read: " << file.getError().message();
  llvm::Expected<llvm::json::Value> json =
      llvm::json::parse((*file)->getBuffer());
  if (!json)
    return fail() << llvm::toString(json.takeError());
  const llvm::json::Object *named = json->getAsObject();
  if (!named)
    return fail() << "not a JSON object";
  std::string prefix = (func.getSymName() + "/").str();
  for (const auto &[name, value] : *named) {
    if (!StringRef(name).starts_with(prefix))
      continue;
    const llvm::json::Array *indices = value.getAsArray();
    if (!indices)
      return fail() << name.str() << " is not a list";
    SmallVector<unsigned> &ops = split[name.str()];
    for (const llvm::json::Value &index : *indices) {
      std::optional<int64_t> number = index.getAsInteger();
      if (!number || *number < 0)
        return fail() << name.str() << " has an index that is not one";
      ops.push_back(*number);
    }
  }
  return success();
}

bool mlir::poseidon::feedsResult(const Chain &chain,
                                 const ChainOpTable &table) {
  SmallVector<Value> worklist(chain.outputs);
  llvm::SmallPtrSet<Operation *, 8> seen;
  while (!worklist.empty()) {
    Value value = worklist.pop_back_val();
    for (OpOperand &use : value.getUses()) {
      Operation *owner = use.getOwner();
      if (owner->hasTrait<OpTrait::IsTerminator>() &&
          isa<func::FuncOp>(owner->getParentOp()))
        return true;
      auto carried = table.carriedOperands(owner);
      if (carried &&
          llvm::is_contained(carried->first, use.getOperandNumber()) &&
          seen.insert(owner).second)
        llvm::append_range(worklist, owner->getResults());
    }
  }
  return false;
}

std::string mlir::poseidon::precisionUnitName(func::FuncOp func,
                                              unsigned index) {
  return llvm::formatv("{0}/c{1}", func.getSymName(), index).str();
}

FormatGraph::FormatGraph(func::FuncOp func, const ChainOpTable &table,
                         ArrayRef<Chain> units)
    : units(units), affected(units.size()), near(units.size()) {
  for (auto [u, chain] : llvm::enumerate(units)) {
    unitVocabulary.push_back(table.forOp(chain.ops.front()).vocabulary);
    for (Operation *op : chain.ops)
      unitOf[op] = u;
  }
  Block &entry = func.getBody().front();
  auto addNode = [&](Value value, Kind kind, unsigned index) {
    if (!isF64Tensor(value.getType()) || isConstant(value))
      return;
    nodeOf[value] = nodes.size();
    nodes.push_back({value,
                     cast<RankedTensorType>(value.getType()).getNumElements(),
                     kind, index});
  };
  for (BlockArgument arg : entry.getArguments())
    addNode(arg, Kind::Fixed, 0);
  llvm::DenseMap<Operation *, unsigned> carrierOf;
  for (Operation &op : entry) {
    if (auto unit = unitOf.find(&op); unit != unitOf.end()) {
      addNode(op.getResult(0), Kind::Unit, unit->second);
      continue;
    }
    auto carried = table.carriedOperands(&op);
    bool carries =
        carried &&
        llvm::all_of(carried->first,
                     [&](unsigned i) {
                       return isF64Tensor(op.getOperand(i).getType());
                     }) &&
        llvm::all_of(op.getResults(), [](Value result) {
          return !isa<FloatType>(getElementTypeOrSelf(result)) ||
                 isF64Tensor(result.getType());
        });
    if (!carries) {
      for (Value result : op.getResults())
        addNode(result, Kind::Fixed, 0);
      continue;
    }
    Carrier carrier{&op, carried->second, std::move(carried->first), {}, true,
                    {}};
    for (unsigned i : carrier.carried) {
      Value operand = op.getOperand(i);
      if (isConstant(operand)) {
        carrier.narrowable &= exactInF32(operand);
        continue;
      }
      unsigned node = nodeOf.at(operand);
      carrier.data.push_back(node);
      if (nodes[node].producer == Kind::Unit)
        carrier.upstream.push_back(nodes[node].index);
      else if (nodes[node].producer == Kind::Carrier)
        llvm::append_range(carrier.upstream,
                           carriers[nodes[node].index].upstream);
    }
    carrier.narrowable &= !carrier.data.empty();
    if (!carrier.narrowable)
      carrier.upstream.clear();
    llvm::sort(carrier.upstream);
    carrier.upstream.erase(llvm::unique(carrier.upstream),
                           carrier.upstream.end());
    carrierOf[&op] = carriers.size();
    carriers.push_back(std::move(carrier));
    for (Value result : op.getResults())
      addNode(result, Kind::Carrier, carriers.size() - 1);
  }

  for (auto [n, node] : llvm::enumerate(nodes)) {
    SmallVector<unsigned> deps;
    if (node.producer == Kind::Unit)
      deps.push_back(node.index);
    else if (node.producer == Kind::Carrier)
      llvm::append_range(deps, carriers[node.index].upstream);
    for (OpOperand &use : node.value.getUses()) {
      Operation *owner = use.getOwner();
      if (auto unit = unitOf.find(owner); unit != unitOf.end()) {
        node.uses.push_back({&use, Kind::Unit, unit->second});
        deps.push_back(unit->second);
        continue;
      }
      auto carrier = carrierOf.find(owner);
      if (carrier != carrierOf.end() &&
          llvm::is_contained(carriers[carrier->second].carried,
                             use.getOperandNumber())) {
        node.uses.push_back({&use, Kind::Carrier, carrier->second});
        llvm::append_range(deps, carriers[carrier->second].upstream);
        continue;
      }
      node.uses.push_back({&use, Kind::Fixed, 0});
    }
    llvm::sort(deps);
    deps.erase(llvm::unique(deps), deps.end());
    for (unsigned u : deps) {
      affected[u].push_back(n);
      llvm::append_range(near[u], deps);
    }
  }
  for (auto [u, list] : llvm::enumerate(near)) {
    llvm::sort(list);
    list.erase(llvm::unique(list), list.end());
    llvm::erase(list, u);
  }
}

bool FormatGraph::narrow(unsigned node, Narrowed narrowed,
                         llvm::DenseMap<unsigned, bool> &memo) const {
  switch (nodes[node].producer) {
  case Kind::Fixed:
    return false;
  case Kind::Unit:
    return narrowed(nodes[node].index);
  case Kind::Carrier:
    return carrierNarrow(nodes[node].index, narrowed, memo);
  }
  llvm_unreachable("unknown producer kind");
}

bool FormatGraph::carrierNarrow(unsigned carrier, Narrowed narrowed,
                                llvm::DenseMap<unsigned, bool> &memo) const {
  if (auto known = memo.find(carrier); known != memo.end())
    return known->second;
  const Carrier &c = carriers[carrier];
  bool result = c.narrowable && llvm::all_of(c.data, [&](unsigned node) {
                  return narrow(node, narrowed, memo);
                });
  memo[carrier] = result;
  return result;
}

Conversions
FormatGraph::nodeConversions(unsigned node, Narrowed narrowed,
                             llvm::DenseMap<unsigned, bool> &memo) const {
  bool isNarrow = narrow(node, narrowed, memo);
  bool wantNarrow = false, wantWide = false;
  for (const Use &use : nodes[node].uses) {
    bool wants = use.kind == Kind::Unit
                     ? narrowed(use.index)
                     : use.kind == Kind::Carrier &&
                           carrierNarrow(use.index, narrowed, memo);
    (wants ? wantNarrow : wantWide) = true;
  }
  Conversions result;
  if (isNarrow && wantWide)
    result.widened = nodes[node].elements;
  if (!isNarrow && wantNarrow)
    result.narrowed = nodes[node].elements;
  return result;
}

Conversions FormatGraph::conversionChange(unsigned unit,
                                          Narrowed narrowed) const {
  auto without = [&](unsigned u) { return u != unit && narrowed(u); };
  auto with = [&](unsigned u) { return u == unit || narrowed(u); };
  llvm::DenseMap<unsigned, bool> memoWithout, memoWith;
  Conversions change;
  for (unsigned node : affected[unit]) {
    Conversions before = nodeConversions(node, without, memoWithout);
    Conversions after = nodeConversions(node, with, memoWith);
    change.narrowed += after.narrowed - before.narrowed;
    change.widened += after.widened - before.widened;
  }
  return change;
}

Conversions FormatGraph::conversions(Narrowed narrowed) const {
  llvm::DenseMap<unsigned, bool> memo;
  Conversions total;
  for (unsigned node : llvm::seq<unsigned>(0, nodes.size())) {
    Conversions c = nodeConversions(node, narrowed, memo);
    total.narrowed += c.narrowed;
    total.widened += c.widened;
  }
  return total;
}

void FormatGraph::materialize(const llvm::BitVector &bits) {
  auto narrowed = [&](unsigned u) { return bits.test(u); };
  llvm::DenseMap<unsigned, bool> memo;
  auto vocabularyOf = [&](Kind kind, unsigned index) {
    return kind == Kind::Unit ? unitVocabulary[index]
                              : carriers[index].vocabulary;
  };

  // What each use wants and which constants narrowed ops read, decided before
  // any type changes.
  struct Change {
    OpOperand *operand;
    unsigned node;
    bool narrow;
    const FPCoreDialectInterface *vocabulary;
  };
  SmallVector<Change> changes;
  for (auto [n, node] : llvm::enumerate(nodes)) {
    bool isNarrow = narrow(n, narrowed, memo);
    for (const Use &use : node.uses) {
      bool wants = use.kind == Kind::Unit
                       ? narrowed(use.index)
                       : use.kind == Kind::Carrier &&
                             carrierNarrow(use.index, narrowed, memo);
      if (wants == isNarrow)
        continue;
      changes.push_back({use.operand, static_cast<unsigned>(n), wants,
                         wants ? vocabularyOf(use.kind, use.index)
                               : vocabularyOf(node.producer, node.index)});
    }
  }
  SmallVector<Operation *> retyped;
  SmallVector<std::pair<OpOperand *, const FPCoreDialectInterface *>> constants;
  for (auto [u, chain] : llvm::enumerate(units)) {
    if (!narrowed(u))
      continue;
    for (Operation *op : chain.ops) {
      retyped.push_back(op);
      for (OpOperand &operand : op->getOpOperands())
        if (isConstant(operand.get()))
          constants.emplace_back(&operand, unitVocabulary[u]);
    }
  }
  for (auto [k, carrier] : llvm::enumerate(carriers)) {
    if (!carrierNarrow(k, narrowed, memo))
      continue;
    retyped.push_back(carrier.op);
    for (unsigned i : carrier.carried) {
      OpOperand &operand = carrier.op->getOpOperand(i);
      if (isConstant(operand.get()))
        constants.emplace_back(&operand, carrier.vocabulary);
    }
  }
  if (retyped.empty())
    return;

  MLIRContext *context = retyped.front()->getContext();
  FloatType f32 = Float32Type::get(context);
  FloatType f64 = Float64Type::get(context);
  for (Operation *op : retyped)
    for (Value result : op->getResults())
      if (isF64Tensor(result.getType()))
        result.setType(cast<RankedTensorType>(result.getType()).clone(f32));

  OpBuilder builder(context);
  llvm::DenseMap<std::pair<unsigned, unsigned>, Value> converted;
  for (const Change &change : changes) {
    Value &conversion = converted[{change.node, change.narrow}];
    if (!conversion) {
      Value value = nodes[change.node].value;
      builder.setInsertionPointAfterValue(value);
      conversion = change.vocabulary->buildConvert(
          builder, value.getLoc(), value, change.narrow ? f32 : f64);
    }
    change.operand->set(conversion);
  }

  llvm::DenseMap<Value, Value> narrowConstants;
  SmallVector<Operation *> stale;
  for (auto [operand, vocabulary] : constants) {
    Value constant = operand->get();
    Value &narrowConstant = narrowConstants[constant];
    if (!narrowConstant) {
      DenseFPElementsAttr dense;
      bool matched = matchPattern(constant, m_Constant(&dense));
      assert(matched && "a constant operand is a constant");
      (void)matched;
      builder.setInsertionPointAfterValue(constant);
      narrowConstant = vocabulary->buildConstant(builder, constant.getLoc(),
                                                 roundedToF32(dense));
      stale.push_back(constant.getDefiningOp());
    }
    operand->set(narrowConstant);
  }
  for (Operation *op : stale)
    if (op->use_empty())
      op->erase();
}
