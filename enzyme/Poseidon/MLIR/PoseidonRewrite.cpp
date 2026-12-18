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
// FPCore, rewritten by Herbie, and replaced by the rewrite. Rules over sum
// reductions propose further rewrites, which the program that runs the pass
// measures and names in choices.
//
//===----------------------------------------------------------------------===//

#include "Chains.h"
#include "FPCoreInterface.h"
#include "HerbieResults.h"
#include "Limbs.h"
#include "Passes.h"
#include "Precision.h"
#include "Support/Options.h"
#include "Techniques/Algebraic/HerbieRun.h"

#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"

#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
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
using mlir::poseidon::elementType;
using mlir::poseidon::LimbBuilder;
using mlir::poseidon::Limbs;
using mlir::poseidon::Representation;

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

// Reads a value that an earlier rewrite may have replaced.
using Resolve = llvm::function_ref<Value(Value)>;

// Computes the value of a rule's root in the given representation, at the
// builder's insertion point, from the values the rule matched.
using BuildRule =
    std::function<Limbs(OpBuilder &, Location, Resolve, Representation)>;

// What a rule matched: the value `root` computes, in `vocabulary`, and how
// to compute it another way; `footprint` holds the ops that may become
// unused. `limbs` is whether it can be computed in more than one limb.
struct RuleMatch {
  Value root;
  const poseidon::FPCoreDialectInterface *vocabulary;
  SmallVector<Operation *> footprint;
  BuildRule build;
  bool limbs = true;
};

// A representation relative to the root's type: limbs of that type (Same)
// or of the vocabulary's next wider one (Wider).
struct Rung {
  enum { Same, Wider } type;
  unsigned limbs;
};

const Rung sameType[] = {{Rung::Same, 1}};

// The representations of a candidate that computes in more precision than
// the root's type, in this order, which is the order the candidates are
// listed and a tie between them is broken in: the wider type, as these
// candidates were before they had rungs; pairs and triples of the root's
// type; pairs of the wider type. Limbs are of f32 or f64 only.
const Rung ladder[] = {
    {Rung::Wider, 1}, {Rung::Same, 2}, {Rung::Same, 3}, {Rung::Wider, 2}};

// A rule's candidate, in each of `rungs` where its type exists; `through`
// keeps the value in its representation through the add and subtract ops
// that consume it, rounding after them, and is offered only where one does.
struct RuleCandidate {
  StringRef name;
  ArrayRef<Rung> rungs;
  bool through = false;
};

// The vocabulary's op for `fpcore` of `arity` operands, of `root`'s context.
const poseidon::FPCoreOp *
fpcoreOp(const poseidon::FPCoreDialectInterface &vocabulary, Operation *root,
         StringRef fpcore, unsigned arity) {
  return poseidon::lookupFPCoreOp(vocabulary, root->getContext(), fpcore,
                                  arity);
}

// Whether `op` is the vocabulary's + or - of two operands.
bool isAddOrSubtract(const ChainOpTable &table, Operation *op) {
  poseidon::ChainOp chainOp = table.forOp(op);
  return chainOp.op && chainOp.op->arity == 2 &&
         (chainOp.op->fpcore == "+" || chainOp.op->fpcore == "-");
}

// Whether a rule can build on a reduction: a tensor of static shape, which a
// broadcast can be built to, is reduced.
bool isStatic(const poseidon::FPCoreReduce &reduce) {
  return cast<RankedTensorType>(reduce.operands.front().getType())
      .hasStaticShape();
}

// The reduction of `kind` `value` is the result of, as `vocabulary` reads
// it, with the op that computes it.
std::optional<std::pair<poseidon::FPCoreReduce, Operation *>>
reductionOf(const poseidon::FPCoreDialectInterface &vocabulary, Value value,
            poseidon::FPCoreReduction kind) {
  Operation *def = value.getDefiningOp();
  if (!def)
    return std::nullopt;
  std::optional<poseidon::FPCoreReduce> reduce = vocabulary.matchReduce(def);
  if (!reduce || reduce->kind != kind || !isStatic(*reduce))
    return std::nullopt;
  return std::make_pair(std::move(*reduce), def);
}

// The factors whose elementwise product `reduce` sums: its operands, or the
// operands of the vocabulary's multiply op that computes its one operand,
// which is then added to `footprint`.
SmallVector<Value> factorsOf(const poseidon::FPCoreReduce &reduce,
                             const ChainOpTable &table,
                             const poseidon::FPCoreOp *mul,
                             SmallVectorImpl<Operation *> &footprint) {
  Operation *def = reduce.operands.size() == 1
                       ? reduce.operands.front().getDefiningOp()
                       : nullptr;
  if (!def || table.forOp(def).op != mul)
    return llvm::to_vector(reduce.operands);
  footprint.push_back(def);
  return llvm::to_vector(def->getOperands());
}

// What the rules are told by the pass's options.
struct RuleOptions {
  unsigned unrolledSumMinTerms;
  uint64_t limbProductMaxTerms;
};

// sum(a) - sum(b) as sum(a - b), and sum(a) + sum(b) as sum(a + b), for a
// and b of one type summed over the same dimensions; a and b may be products,
// as a sum's are.
std::optional<RuleMatch> matchMergeSums(Operation *root,
                                        const ChainOpTable &table,
                                        const RuleOptions &) {
  if (!isAddOrSubtract(table, root))
    return std::nullopt;
  poseidon::ChainOp chainOp = table.forOp(root);
  const poseidon::FPCoreDialectInterface &vocabulary = *chainOp.vocabulary;
  auto lhs = reductionOf(vocabulary, root->getOperand(0),
                         poseidon::FPCoreReduction::Sum);
  auto rhs = reductionOf(vocabulary, root->getOperand(1),
                         poseidon::FPCoreReduction::Sum);
  const poseidon::FPCoreOp *mul = fpcoreOp(vocabulary, root, "*", 2);
  if (!lhs || !rhs || !mul || lhs->first.dims != rhs->first.dims ||
      lhs->first.operands.front().getType() !=
          rhs->first.operands.front().getType())
    return std::nullopt;
  SmallVector<Operation *> footprint = {root, lhs->second, rhs->second};
  SmallVector<Value> lhsFactors = factorsOf(lhs->first, table, mul, footprint);
  SmallVector<Value> rhsFactors = factorsOf(rhs->first, table, mul, footprint);
  const poseidon::FPCoreOp *combine = chainOp.op;
  return RuleMatch{
      root->getResult(0), &vocabulary, std::move(footprint),
      [&vocabulary, combine, lhsFactors = std::move(lhsFactors),
       rhsFactors = std::move(rhsFactors),
       dims = lhs->first.dims](OpBuilder &builder, Location loc,
                               Resolve resolve, Representation representation) {
        LimbBuilder limbs(builder, loc, vocabulary);
        Limbs a = limbs.product(llvm::map_to_vector(lhsFactors, resolve),
                                representation);
        Limbs b = limbs.product(llvm::map_to_vector(rhsFactors, resolve),
                                representation);
        return limbs.sum(limbs.combine(*combine, a, b), dims);
      }};
}

// A sum, of a tensor or of the elementwise product of several, a product
// that the vocabulary's multiply op computes included.
std::optional<RuleMatch> matchSum(Operation *root, const ChainOpTable &table,
                                  const RuleOptions &) {
  auto matched = table.matchReduce(root);
  if (!matched || matched->first.kind != poseidon::FPCoreReduction::Sum ||
      !isStatic(matched->first))
    return std::nullopt;
  const poseidon::FPCoreDialectInterface &vocabulary = *matched->second;
  const poseidon::FPCoreOp *mul = fpcoreOp(vocabulary, root, "*", 2);
  if (!mul)
    return std::nullopt;
  SmallVector<Operation *> footprint = {root};
  SmallVector<Value> factors = factorsOf(matched->first, table, mul, footprint);
  return RuleMatch{
      root->getResult(0), &vocabulary, std::move(footprint),
      [&vocabulary, factors = std::move(factors), dims = matched->first.dims](
          OpBuilder &builder, Location loc, Resolve resolve,
          Representation representation) {
        LimbBuilder limbs(builder, loc, vocabulary);
        return limbs.sum(limbs.product(llvm::map_to_vector(factors, resolve),
                                       representation),
                         dims);
      }};
}

// A contraction with free dimensions, of tensors of static shape. In more
// than one limb, its terms are each operand broadcast to the result's shape
// times the contracted extent, multiplied exactly and summed in limbs: only
// up to limb-product-max-terms terms.
std::optional<RuleMatch> matchContraction(Operation *root,
                                          const ChainOpTable &table,
                                          const RuleOptions &options) {
  const poseidon::FPCoreDialectInterface *vocabulary =
      table.contractionVocabulary(root);
  if (!vocabulary || !llvm::all_of(root->getOperandTypes(), [](Type type) {
        return cast<RankedTensorType>(type).hasStaticShape();
      }))
    return std::nullopt;
  RankedTensorType terms = vocabulary->getContractionTermsType(root);
  return RuleMatch{
      root->getResult(0),
      vocabulary,
      {root},
      [vocabulary, root, lhs = root->getOperand(0), rhs = root->getOperand(1)](
          OpBuilder &builder, Location loc, Resolve resolve,
          Representation representation) -> Limbs {
        LimbBuilder limbs(builder, loc, *vocabulary);
        Value a = limbs.convert(resolve(lhs), representation.element);
        Value b = limbs.convert(resolve(rhs), representation.element);
        if (representation.limbs == 1)
          return {vocabulary->buildContraction(builder, loc, root, a, b,
                                               representation.element)};
        auto [aTerms, bTerms] =
            vocabulary->buildContractionTerms(builder, loc, root, a, b);
        int64_t rank =
            cast<RankedTensorType>(root->getResult(0).getType()).getRank();
        int64_t termsRank = cast<RankedTensorType>(aTerms.getType()).getRank();
        return limbs.sum(limbs.product({aTerms, bTerms}, representation),
                         llvm::to_vector(llvm::seq(rank, termsRank)));
      },
      static_cast<uint64_t>(terms.getNumElements()) <=
          options.limbProductMaxTerms};
}

// A sum over windows of a tensor of static shape.
std::optional<RuleMatch> matchWindowSum(Operation *root,
                                        const ChainOpTable &table,
                                        const RuleOptions &) {
  auto matched = table.matchWindowSum(root);
  if (!matched ||
      !cast<RankedTensorType>(matched->first.getType()).hasStaticShape())
    return std::nullopt;
  const poseidon::FPCoreDialectInterface *vocabulary = matched->second;
  return RuleMatch{
      root->getResult(0),
      vocabulary,
      {root},
      [vocabulary, root, summed = matched->first](
          OpBuilder &builder, Location loc, Resolve resolve,
          Representation representation) -> Limbs {
        LimbBuilder limbs(builder, loc, *vocabulary);
        Limbs value = limbs.lift(resolve(summed), representation);
        if (representation.limbs == 1)
          return {vocabulary->buildWindowSum(builder, loc, root, value[0])};
        return Limbs(vocabulary->buildWindowSum(
            builder, loc, root, value, LimbBuilder::combiner(*vocabulary)));
      }};
}

// A tree of add and subtract ops of one vocabulary and block, each but the
// root used once, by another; its terms are their other operands. A term
// computed by a multiply op used only there is a product, whose factors are
// what the term reads.
std::optional<RuleMatch> matchUnrolledSum(Operation *root,
                                          const ChainOpTable &table,
                                          const RuleOptions &options) {
  if (!isAddOrSubtract(table, root))
    return std::nullopt;
  const poseidon::FPCoreDialectInterface *vocabulary =
      table.forOp(root).vocabulary;
  const poseidon::FPCoreOp *mul = fpcoreOp(*vocabulary, root, "*", 2);
  if (!mul)
    return std::nullopt;
  // The op of the tree's vocabulary and block that computes `value`, when
  // `value` has no other use.
  auto usedOnce = [&](Value value) -> Operation * {
    Operation *def = value.getDefiningOp();
    if (!def || def->getBlock() != root->getBlock() || !value.hasOneUse() ||
        table.forOp(def).vocabulary != vocabulary)
      return nullptr;
    return def;
  };
  // A root inside a larger tree is that tree's.
  if (usedOnce(root->getResult(0))) {
    Operation *user = *root->getUsers().begin();
    if (user->getBlock() == root->getBlock() && isAddOrSubtract(table, user) &&
        table.forOp(user).vocabulary == vocabulary)
      return std::nullopt;
  }
  llvm::SmallPtrSet<Operation *, 16> sums = {root}, products;
  SmallVector<Operation *> footprint = {root};
  unsigned terms = 0;
  for (size_t i = 0; i < footprint.size(); ++i) {
    if (!sums.contains(footprint[i]))
      continue;
    for (Value operand : footprint[i]->getOperands()) {
      Operation *def = usedOnce(operand);
      if (def && isAddOrSubtract(table, def)) {
        sums.insert(def);
        footprint.push_back(def);
        continue;
      }
      ++terms;
      if (def && table.forOp(def).op == mul) {
        products.insert(def);
        footprint.push_back(def);
      }
    }
  }
  if (terms < options.unrolledSumMinTerms)
    return std::nullopt;
  return RuleMatch{root->getResult(0), vocabulary, footprint,
                   [&table, vocabulary, root, sums = std::move(sums),
                    products = std::move(products)](
                       OpBuilder &builder, Location loc, Resolve resolve,
                       Representation representation) {
                     LimbBuilder limbs(builder, loc, *vocabulary);
                     std::function<Limbs(Value)> build = [&](Value value) {
                       Operation *def = value.getDefiningOp();
                       if (sums.contains(def)) {
                         Limbs lhs = build(def->getOperand(0));
                         Limbs rhs = build(def->getOperand(1));
                         return limbs.combine(*table.forOp(def).op, lhs, rhs);
                       }
                       if (products.contains(def))
                         return limbs.product(
                             llvm::map_to_vector(def->getOperands(), resolve),
                             representation);
                       return limbs.lift(resolve(value), representation);
                     };
                     return build(root->getResult(0));
                   }};
}

// sqrt(sum(x * x)) as s * sqrt(sum((x / s) * (x / s))), with s the greatest
// |x| over the same dimensions, and 0 where s is 0, so that the squares
// neither overflow nor underflow.
std::optional<RuleMatch> matchScaledNorm(Operation *root,
                                         const ChainOpTable &table,
                                         const RuleOptions &) {
  poseidon::ChainOp chainOp = table.forOp(root);
  if (!chainOp.op || chainOp.op->fpcore != "sqrt" || chainOp.op->arity != 1)
    return std::nullopt;
  const poseidon::FPCoreDialectInterface &vocabulary = *chainOp.vocabulary;
  auto sum = reductionOf(vocabulary, root->getOperand(0),
                         poseidon::FPCoreReduction::Sum);
  if (!sum)
    return std::nullopt;
  const poseidon::FPCoreOp *mul = fpcoreOp(vocabulary, root, "*", 2);
  const poseidon::FPCoreOp *div = fpcoreOp(vocabulary, root, "/", 2);
  const poseidon::FPCoreOp *fabs = fpcoreOp(vocabulary, root, "fabs", 1);
  if (!mul || !div || !fabs)
    return std::nullopt;
  // The x whose squares are summed: by a contraction of x with itself, or by a
  // reduction of the vocabulary's product of x with itself.
  SmallVector<Operation *> footprint = {root, sum->second};
  ArrayRef<Value> operands = sum->first.operands;
  Value x;
  if (operands.size() == 2 && operands[0] == operands[1]) {
    x = operands[0];
  } else if (Operation *square =
                 operands.size() == 1 ? operands[0].getDefiningOp() : nullptr;
             square && table.forOp(square).op == mul &&
             square->getOperand(0) == square->getOperand(1)) {
    x = square->getOperand(0);
    footprint.push_back(square);
  } else {
    return std::nullopt;
  }
  const poseidon::FPCoreOp *sqrt = chainOp.op;
  auto build = [&vocabulary, mul, div, fabs, sqrt, x, dims = sum->first.dims](
                   OpBuilder &builder, Location loc, Resolve resolve,
                   Representation representation) {
    LimbBuilder limbs(builder, loc, vocabulary);
    Value value = limbs.convert(resolve(x), representation.element);
    auto tensorType = cast<RankedTensorType>(value.getType());
    Value scale = vocabulary.buildReduce(
        builder, loc, poseidon::FPCoreReduction::Max,
        poseidon::buildFPCoreOp(builder, loc, *fabs, value), dims);
    SmallVector<int64_t> kept;
    for (int64_t i : llvm::seq<int64_t>(0, tensorType.getRank()))
      if (!llvm::is_contained(dims, i))
        kept.push_back(i);
    Value scaled = poseidon::buildFPCoreOp(
        builder, loc, *div,
        {value,
         vocabulary.buildBroadcast(builder, loc, scale, tensorType, kept)});
    Value sum = vocabulary.buildReduce(
        builder, loc, poseidon::FPCoreReduction::Sum,
        poseidon::buildFPCoreOp(builder, loc, *mul, {scaled, scaled}), dims);
    Value norm = poseidon::buildFPCoreOp(
        builder, loc, *mul,
        {scale, poseidon::buildFPCoreOp(builder, loc, *sqrt, sum)});
    auto scaleType = cast<RankedTensorType>(scale.getType());
    Value zero = vocabulary.buildConstant(
        builder, loc,
        DenseElementsAttr::get(
            scaleType, builder.getFloatAttr(scaleType.getElementType(), 0)));
    return Limbs{vocabulary.buildSelect(
        builder, loc,
        vocabulary.buildCompare(builder, loc, poseidon::FPCoreComparison::EQ,
                                scale, zero),
        zero, norm)};
  };
  return RuleMatch{root->getResult(0), &vocabulary, std::move(footprint),
                   build};
}

// A rule: what it matches, and the candidates it builds from a match.
struct Rule {
  StringRef name;
  std::optional<RuleMatch> (*match)(Operation *, const ChainOpTable &,
                                    const RuleOptions &);
  RuleCandidate candidates[2];
};

// The rules, each tried at every op, in this order.
const Rule rules[] = {
    {"merge-sums",
     matchMergeSums,
     {{"merge-sums", sameType}, {"merge-sums-wide", ladder}}},
    {"sum",
     matchSum,
     {{"wide-accumulator", ladder}, {"wide-through", ladder, true}}},
    {"contraction",
     matchContraction,
     {{"wide-product", ladder}, {"wide-product-through", ladder, true}}},
    {"scaled-norm", matchScaledNorm, {{"scaled-norm", sameType}}},
    {"window-sum",
     matchWindowSum,
     {{"wide-accumulator", ladder}, {"wide-through", ladder, true}}},
    {"unrolled-sum",
     matchUnrolledSum,
     {{"wide-accumulator", ladder}, {"wide-through", ladder, true}}},
};

// A candidate a unit offers: its rule's candidate in one representation,
// named after it, with "-<limbs>x<type>" unless it is one limb.
struct OfferedCandidate {
  std::string name;
  Representation representation;
  bool through;
};

// A rule's rewrites of one value of a function, a unit of its own beside the
// cores: <function>/r<k>, counted in the order the ops are walked.
struct RuleUnit {
  std::string name;
  RuleMatch match;
  SmallVector<OfferedCandidate> candidates;
};

// The candidates `rule` offers for `match`: rung by rung, each of its
// candidates that has the rung, where the rung's type exists.
SmallVector<OfferedCandidate> offer(const Rule &rule, const RuleMatch &match,
                                    const ChainOpTable &table) {
  FloatType type = elementType(match.root);
  FloatType wider = match.vocabulary->getWiderFloatType(type);
  bool consumed = llvm::any_of(match.root.getUsers(), [&](Operation *u) {
    return isAddOrSubtract(table, u);
  });
  auto limbType = [](FloatType t) { return t && (t.isF32() || t.isF64()); };
  bool limbs = match.limbs && limbType(type) &&
               LimbBuilder::canBuild(*match.vocabulary, type.getContext());
  SmallVector<OfferedCandidate> offered;
  for (size_t i : llvm::seq<size_t>(0, std::size(ladder)))
    for (const RuleCandidate &candidate : rule.candidates) {
      if (i >= candidate.rungs.size() || (candidate.through && !consumed))
        continue;
      Rung rung = candidate.rungs[i];
      FloatType element = rung.type == Rung::Same ? type : wider;
      if (!element || (rung.limbs > 1 && !(limbs && limbType(element))))
        continue;
      std::string name = candidate.name.str();
      if (rung.limbs > 1) {
        llvm::raw_string_ostream os(name);
        os << "-" << rung.limbs << "x" << element;
      }
      offered.push_back(
          {std::move(name), {element, rung.limbs}, candidate.through});
    }
  return offered;
}

// The rule units of `func`: the ops whose result something uses, in pre-order,
// and at each the rules that match and offer a candidate there, in order.
// Only static shapes of floats.
SmallVector<RuleUnit> findRuleUnits(func::FuncOp func,
                                    const ChainOpTable &table,
                                    const RuleOptions &options) {
  SmallVector<RuleUnit> units;
  func.walk<WalkOrder::PreOrder>([&](Operation *op) {
    if (op->getNumResults() != 1 || op->use_empty())
      return;
    auto type = dyn_cast<RankedTensorType>(op->getResult(0).getType());
    if (!type || !type.hasStaticShape() ||
        !isa<FloatType>(type.getElementType()))
      return;
    for (const Rule &rule : rules) {
      std::optional<RuleMatch> match = rule.match(op, table, options);
      if (!match)
        continue;
      SmallVector<OfferedCandidate> offered = offer(rule, *match, table);
      if (offered.empty())
        continue;
      std::string name =
          llvm::formatv("{0}/r{1}", func.getSymName(), units.size()).str();
      LLVM_DEBUG(DBGS() << name << ": " << rule.name << " at " << *op << "\n");
      units.push_back({std::move(name), std::move(*match), std::move(offered)});
    }
  });
  return units;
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

// What poseidon-profile measures: of cores, and with precision=true, of
// precision units.
struct Profile {
  llvm::StringMap<CoreProfile> cores;
  llvm::StringMap<poseidon::PrecisionProfile> precision;
};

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
    if (const llvm::json::Object *precision =
            core ? core->getObject("precision") : nullptr) {
      poseidon::PrecisionProfile &measured = profile.precision[name];
      for (auto [statistic, field] :
           {std::make_pair("SumSqErr", &poseidon::PrecisionProfile::sumSqErr),
            std::make_pair("NonFinite", &poseidon::PrecisionProfile::nonFinite),
            std::make_pair("NonFiniteAdjoint",
                           &poseidon::PrecisionProfile::nonFiniteAdjoint),
            std::make_pair("SumSqBound",
                           &poseidon::PrecisionProfile::sumSqBound),
            std::make_pair("MaxAbsValue",
                           &poseidon::PrecisionProfile::maxAbsValue),
            std::make_pair("MaxAbsAdjoint",
                           &poseidon::PrecisionProfile::maxAbsAdjoint)}) {
        std::optional<double> number = readNumber(precision->get(statistic));
        if (!number) {
          error = name.str() + " has no " + statistic;
          return std::nullopt;
        }
        measured.*field = *number;
      }
      for (auto [statistic, field] :
           {std::make_pair("SumSqErrPair",
                           &poseidon::PrecisionProfile::sumSqErrPair),
            std::make_pair("NonFinitePair",
                           &poseidon::PrecisionProfile::nonFinitePair),
            std::make_pair("MeanSqSignedErr",
                           &poseidon::PrecisionProfile::meanSqSignedErr),
            std::make_pair("MeanSqSignedErrPair",
                           &poseidon::PrecisionProfile::meanSqSignedErrPair)})
        if (const llvm::json::Value *value = precision->get(statistic)) {
          measured.*field = readNumber(value);
          if (!(measured.*field)) {
            error = name.str() + ": " + statistic + " is not a number";
            return std::nullopt;
          }
        }
      continue;
    }
    const llvm::json::Object *ranges =
        core ? core->getObject("ranges") : nullptr;
    const llvm::json::Object *sensitivity =
        core ? core->getObject("sensitivity") : nullptr;
    if (!ranges || !sensitivity) {
      error = name.str() + " is not an object of \"ranges\" and "
                           "\"sensitivity\", or of \"precision\"";
      return std::nullopt;
    }
    CoreProfile &measured = profile.cores[name];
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

  struct Core {
    const Chain *chain;
    Value output;
    std::string name;
  };

  // One output and the rewrite chosen for it.
  struct Rewrite {
    Value output;
    poseidon::HerbieExpr expr;
    SmallVector<Value> inputs;
  };

  using Buildable = SmallVector<
      std::pair<const poseidon::HerbieCandidate *, poseidon::HerbieExpr>>;

  // The candidates of `answer`, Herbie's for the core of `output`, that can be
  // built, in Herbie's order.
  Buildable buildable(const ChainOpTable &table,
                      const poseidon::HerbieAnswer &answer, const Chain &chain,
                      Value output) const {
    // The rewrite is built in the vocabulary of the op it replaces.
    SmallVector<Value> inputs = usableInputs(chain, output);
    ExprBuilder builder(*table.forOp(output.getDefiningOp()).vocabulary,
                        cast<RankedTensorType>(output.getType()), inputs);
    Buildable buildable;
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
    return buildable;
  }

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
    Buildable buildable = this->buildable(table, answer, chain, output);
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
    case poseidon::CandidateChoice::Measured:
      llvm_unreachable("choice=measured builds what choices names");
    case poseidon::CandidateChoice::Solve:
      llvm_unreachable("choice=solve chooses precision units only");
    }
    LLVM_DEBUG(buildable[pick].second.print(DBGS() << "  chose "));
    LLVM_DEBUG(llvm::dbgs() << "\n");
    return Rewrite{output, std::move(buildable[pick].second),
                   usableInputs(chain, output)};
  }

  // Writes, to <candidates>/<function>.json, the candidates of each core
  // Herbie answered for that can be built: {"f/0": {"start": 25.1,
  // "candidates": [{"expr": "...", "error": 10.7, "cost": 3.2}, ...]}}, with
  // Herbie's error in bits of the core as written and of each candidate, and
  // the candidate's cost relative to the core's; and of each rule unit, its
  // rules' candidates, of which Herbie estimates nothing: {"f/r0": {"start":
  // null, "candidates": [{"expr": "merge-sums", "error": null, "cost": null},
  // ...]}}; and of each precision unit, its candidate f32, its number of ops,
  // whether it feeds a result and the location of its first op: {"f/c0":
  // {"start": null, "candidates": [{"expr": "f32", "error": null, "cost":
  // null}], "ops": 3, "result": true, "loc": "loc(unknown)"}}.
  LogicalResult writeCandidates(func::FuncOp func, const ChainOpTable &table,
                                const Answers &known, ArrayRef<Core> sent,
                                ArrayRef<RuleUnit> units,
                                ArrayRef<std::string> precision,
                                ArrayRef<Chain> precisionChains) const {
    llvm::json::Object cores;
    for (const Core &core : sent) {
      auto it = known.find(core.name);
      if (it == known.end())
        continue;
      llvm::json::Array listed;
      for (const auto &[candidate, expr] :
           buildable(table, it->second, *core.chain, core.output))
        listed.push_back(llvm::json::Object{{"expr", candidate->expr},
                                            {"error", candidate->errorBits},
                                            {"cost", candidate->cost}});
      cores[core.name] =
          llvm::json::Object{{"start", it->second.initialErrorBits},
                             {"candidates", std::move(listed)}};
    }
    for (const RuleUnit &unit : units) {
      llvm::json::Array listed;
      for (const OfferedCandidate &candidate : unit.candidates)
        listed.push_back(llvm::json::Object{
            {"expr", candidate.name}, {"error", nullptr}, {"cost", nullptr}});
      cores[unit.name] = llvm::json::Object{{"start", nullptr},
                                            {"candidates", std::move(listed)}};
    }
    for (auto [name, chain] : llvm::zip_equal(precision, precisionChains)) {
      llvm::json::Array candidates;
      for (StringRef format : {"f32", "f32x2"})
        if (format == "f32" || poseidon::pairable(chain, table))
          candidates.push_back(llvm::json::Object{
              {"expr", format}, {"error", nullptr}, {"cost", nullptr}});
      llvm::json::Object kinds;
      for (Operation *op : chain.ops) {
        const poseidon::FPCoreOp &fpcore = *table.forOp(op).op;
        llvm::json::Value &count =
            kinds[(fpcore.fpcore + "/" + Twine(fpcore.arity)).str()];
        count = count.getAsInteger().value_or(0) + 1;
      }
      cores[name] = llvm::json::Object{
          {"start", nullptr},
          {"candidates", std::move(candidates)},
          {"kinds", std::move(kinds)},
          {"ops", static_cast<int64_t>(chain.ops.size())},
          {"result", poseidon::feedsResult(chain, table)},
          {"loc", poseidon::locationText(chain.ops.front()->getLoc())}};
    }
    SmallString<128> path(candidates.getValue());
    std::error_code ec = llvm::sys::fs::create_directories(path);
    llvm::sys::path::append(path, func.getSymName() + ".json");
    std::optional<llvm::raw_fd_ostream> os;
    if (!ec)
      os.emplace(path, ec);
    if (ec)
      return func.emitError() << "poseidon-rewrite: candidates " << path
                              << ": cannot write: " << ec.message();
    *os << llvm::json::Value(std::move(cores));
    return success();
  }

  // Chooses the precision units of `func` with Poseidon's solver, writes its
  // frontier and builds the cheapest strategy within tolerance.
  LogicalResult
  solve(func::FuncOp func, const ChainOpTable &table, ArrayRef<Chain> chains,
        ArrayRef<std::string> names,
        const llvm::StringMap<poseidon::PrecisionProfile> *measured) const {
    if (!precisionUnits || !measured || !(tolerance > 0))
      return func.emitError() << "poseidon-rewrite: choice=solve needs "
                                 "precision-units, a profile and a positive "
                                 "tolerance";
    if (chains.empty())
      return success();
    poseidon::FormatGraph graph(func, table, chains);
    FailureOr<poseidon::PrecisionFrontier> solved = poseidon::solvePrecision(
        func, table, chains, names, graph, *measured,
        {costModel, precisionError, solver, errorSum, pairs, unitCosts});
    if (failed(solved))
      return failure();
    if (!frontier.empty()) {
      llvm::SmallString<256> path(frontier);
      std::error_code ec = llvm::sys::fs::create_directories(path);
      llvm::sys::path::append(path, func.getSymName() + ".json");
      std::optional<llvm::raw_fd_ostream> os;
      if (!ec)
        os.emplace(path, ec);
      if (ec)
        return func.emitError() << "poseidon-rewrite: frontier " << path
                                << ": cannot write: " << ec.message();
      *os << llvm::json::Value(std::move(solved->json));
    }
    const poseidon::PrecisionPoint *cheapest =
        llvm::find_if(solved->points, [&](const poseidon::PrecisionPoint &p) {
          return p.error <= tolerance;
        });
    graph.materialize(cheapest->narrowed);
    poseidon::computeInPairs(chains, table, cheapest->paired);
    return success();
  }

  // What choices names for `func`: a JSON object from the name of a core to
  // the expression to build, one of the candidates writeCandidates lists, or
  // from the name of a rule unit or a precision unit to one of its
  // candidates.
  struct Chosen {
    SmallVector<Rewrite> rewrites;
    // In the order of `units`.
    SmallVector<std::pair<const RuleUnit *, const OfferedCandidate *>> rules;
    // The precision units computed in f32, and in pairs of f32.
    llvm::BitVector narrowed, paired;
  };

  FailureOr<Chosen>
  chosen(func::FuncOp func, const ChainOpTable &table,
         const llvm::StringMap<std::pair<const Chain *, Value>> &all,
         ArrayRef<RuleUnit> units, ArrayRef<std::string> precision,
         ArrayRef<Chain> chains) const {
    auto fail = [&]() {
      return func.emitError()
             << "poseidon-rewrite: choices " << choices << ": ";
    };
    llvm::ErrorOr<std::unique_ptr<llvm::MemoryBuffer>> file =
        llvm::MemoryBuffer::getFile(choices);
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
    Chosen chosen;
    chosen.narrowed.resize(precision.size());
    chosen.paired.resize(precision.size());
    for (auto [i, name] : llvm::enumerate(precision)) {
      const llvm::json::Value *value = named->get(name);
      if (!value)
        continue;
      std::optional<StringRef> format = value->getAsString();
      if (format == "f32")
        chosen.narrowed.set(i);
      else if (format == "f32x2" && poseidon::pairable(chains[i], table))
        chosen.paired.set(i);
      else
        return fail() << name << ": the candidates here are f32"
                      << (poseidon::pairable(chains[i], table) ? " and f32x2"
                                                               : "");
    }
    for (const RuleUnit &unit : units) {
      const llvm::json::Value *value = named->get(unit.name);
      if (!value)
        continue;
      std::optional<StringRef> name = value->getAsString();
      const OfferedCandidate *candidate =
          llvm::find_if(unit.candidates, [&](const OfferedCandidate &c) {
            return c.name == name;
          });
      if (candidate == unit.candidates.end())
        return fail() << unit.name << ": cannot build "
                      << name.value_or("a non-string") << ": the candidates "
                      << "here are "
                      << llvm::join(
                             llvm::map_range(unit.candidates,
                                             [](const OfferedCandidate &c) {
                                               return c.name;
                                             }),
                             ", ");
      chosen.rules.emplace_back(&unit, candidate);
    }
    for (const auto &[key, value] : *named) {
      StringRef name = key;
      if (!name.starts_with(prefix) ||
          llvm::any_of(
              units, [&](const RuleUnit &unit) { return unit.name == name; }) ||
          llvm::is_contained(precision, name))
        continue;
      auto core = all.find(name);
      if (core == all.end())
        return fail() << "@" << func.getSymName() << " has no core " << name;
      std::optional<StringRef> text = value.getAsString();
      if (!text)
        return fail() << name << " is not an expression";
      auto [chain, output] = core->second;
      SmallVector<Value> inputs = usableInputs(*chain, output);
      ExprBuilder builder(*table.forOp(output.getDefiningOp()).vocabulary,
                          cast<RankedTensorType>(output.getType()), inputs);
      std::string why;
      std::optional<poseidon::HerbieExpr> expr =
          poseidon::parseHerbieExpr(*text, why);
      llvm::raw_string_ostream whyOS(why);
      if (!expr || failed(builder.canBuild(*expr, whyOS)))
        return fail() << name << ": cannot build " << *text << ": " << why;
      chosen.rewrites.push_back({output, std::move(*expr), std::move(inputs)});
    }
    return chosen;
  }

  void runOnOperation() override {
    func::FuncOp func = getOperation();
    // The chain ops, as this function's context names them.
    ChainOpTable table(&getContext());
    SmallVector<Chain> chains = poseidon::findChains(func, table);
    SmallVector<RuleUnit> units =
        findRuleUnits(func, table, {unrolledSumMinTerms, limbProductMaxTerms});
    SmallVector<Chain> precisionChains;
    SmallVector<std::string> precision;
    if (precisionUnits) {
      poseidon::PrecisionSplit cut;
      if (failed(poseidon::readPrecisionSplit(func, split, cut)))
        return signalPassFailure();
      FailureOr<poseidon::PrecisionUnits> found =
          poseidon::findPrecisionUnits(func, table, cut);
      if (failed(found))
        return signalPassFailure();
      precisionChains = std::move(found->chains);
      precision = std::move(found->names);
    }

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
    SmallVector<Core> sent;
    llvm::StringMap<std::pair<const Chain *, Value>> all;
    std::vector<std::string> cores;
    // A core is written out only for Herbie to run on or for a remark: the
    // text repeats a value at each of its uses, which can make it far larger
    // than the chain.
    bool render = remarkFPCore || (runHerbie && herbieResults.empty());
    unsigned index = 0;
    for (const Chain &chain : chains)
      for (Value output : chain.outputs) {
        std::string name = poseidon::coreName(func, index++);
        all[name] = {&chain, output};
        const CoreProfile *core = nullptr;
        std::string pre;
        if (measured && choice != poseidon::CandidateChoice::Solve) {
          auto it = measured->cores.find(name);
          if (it == measured->cores.end()) {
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
        if (render)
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
    if (!candidates.empty() &&
        (answers || !units.empty() || !precision.empty()) &&
        failed(writeCandidates(func, table, answers ? *answers : Answers(),
                               sent, units, precision, precisionChains)))
      return signalPassFailure();
    if (choice == poseidon::CandidateChoice::Solve) {
      if (failed(solve(func, table, precisionChains, precision,
                       measured ? &measured->precision : nullptr)))
        return signalPassFailure();
      return;
    }
    if (!choices.empty() && choice != poseidon::CandidateChoice::Measured) {
      func.emitError() << "poseidon-rewrite: choices is read with "
                          "choice=measured only";
      return signalPassFailure();
    }

    // First decide every rewrite, then change the IR, so that what is
    // decided is about the function as it came in. Rule units are built only
    // when choices names them.
    Chosen decided;
    if (choice == poseidon::CandidateChoice::Measured) {
      if (choices.empty())
        return;
      FailureOr<Chosen> named =
          chosen(func, table, all, units, precision, precisionChains);
      if (failed(named))
        return signalPassFailure();
      decided = std::move(*named);
      if (decided.narrowed.any() || decided.paired.any()) {
        if (!decided.rewrites.empty() || !decided.rules.empty()) {
          func.emitError() << "poseidon-rewrite: choices " << choices
                           << ": precision units are not chosen together "
                              "with other rewrites";
          return signalPassFailure();
        }
        poseidon::FormatGraph(func, table, precisionChains)
            .materialize(decided.narrowed);
        poseidon::computeInPairs(precisionChains, table, decided.paired);
        return;
      }
    } else {
      if (!answers)
        return;
      for (const Core &core : sent)
        if (std::optional<Rewrite> rewrite =
                choose(table, *answers, core.name, *core.chain, core.output))
          decided.rewrites.push_back(std::move(*rewrite));
    }
    if (decided.rewrites.empty() && decided.rules.empty())
      return;

    // Each rewrite is built just before the op that computed the output, where
    // every input it uses is already defined, and takes over all of the
    // output's uses. Herbie's first; then the rules', which read a value an
    // earlier rewrite replaced as replaced, so that rewrites of nested units
    // compose.
    IRRewriter rewriter(&getContext());
    llvm::DenseMap<Value, Value> replaced;
    for (Rewrite &rewrite : decided.rewrites) {
      Operation *old = rewrite.output.getDefiningOp();
      rewriter.setInsertionPoint(old);
      ExprBuilder builder(*table.forOp(old).vocabulary,
                          cast<RankedTensorType>(rewrite.output.getType()),
                          rewrite.inputs);
      Value replacement = builder.build(rewriter, old->getLoc(), rewrite.expr);
      rewriter.replaceAllUsesWith(rewrite.output, replacement);
      replaced[rewrite.output] = replacement;
    }

    // What may be left unused: the chains' old ops, the ops the chosen rules
    // replace, and what the rules built, which a later rewrite of the same
    // value leaves unused.
    llvm::SetVector<Operation *> stale;
    for (Chain &chain : chains)
      stale.insert(chain.ops.begin(), chain.ops.end());
    auto resolve = [&](Value value) {
      return replaced.lookup(value) ? replaced.lookup(value) : value;
    };
    // Builds the value `op` computes another way, just before it, and makes
    // it take over the uses of `op`'s result.
    auto replace = [&](Operation *op, function_ref<Value()> build) {
      Operation *previous = op->getPrevNode();
      rewriter.setInsertionPoint(op);
      Value replacement = build();
      for (Operation *built = previous ? previous->getNextNode()
                                       : &op->getBlock()->front();
           built != op; built = built->getNextNode())
        stale.insert(built);
      rewriter.replaceAllUsesWith(op->getResult(0), replacement);
      replaced[op->getResult(0)] = replacement;
      stale.insert(op);
      return replacement;
    };
    // The value in limbs each rounded one was rounded from, and the rounded
    // values of the Through candidates.
    llvm::DenseMap<Value, std::pair<Limbs, Representation>> limbsOf;
    SmallVector<Value> through;
    // The op each chosen rule's value is computed by, before any rounding,
    // and where its root was.
    SmallVector<std::pair<Operation *, Location>> computed;
    for (const auto &[unit, picked] : decided.rules) {
      const RuleMatch &match = unit->match;
      const OfferedCandidate *candidate = picked;
      Representation representation = candidate->representation;
      Operation *root = match.root.getDefiningOp();
      Location loc = root->getLoc();
      FloatType type = elementType(match.root);
      replace(root, [&] {
        Limbs value = match.build(rewriter, loc, resolve, representation);
        computed.emplace_back(value.front().getDefiningOp(), loc);
        if (representation == Representation{type, 1})
          return value.front();
        Value rounded =
            LimbBuilder(rewriter, loc, *match.vocabulary).round(value, type);
        limbsOf[rounded] = {value, representation};
        if (candidate->through)
          through.push_back(rounded);
        return rounded;
      });
      stale.insert(match.footprint.begin(), match.footprint.end());
    }
    // A Through value stays in its representation through the add and
    // subtract ops that consume it, and those that consume theirs: each is
    // computed again in it, its other operand lifted unless it was rounded
    // from the same representation, and its result rounded after it.
    while (!through.empty()) {
      Value rounded = through.pop_back_val();
      Representation representation = limbsOf.lookup(rounded).second;
      for (Operation *user : llvm::make_early_inc_range(rounded.getUsers())) {
        if (!isAddOrSubtract(table, user) || user->use_empty())
          continue;
        poseidon::ChainOp chainOp = table.forOp(user);
        replace(user, [&] {
          Location loc = user->getLoc();
          LimbBuilder limbs(rewriter, loc, *chainOp.vocabulary);
          SmallVector<Limbs, 2> operands;
          for (Value operand : user->getOperands()) {
            auto known = limbsOf.find(operand);
            operands.push_back(known != limbsOf.end() &&
                                       known->second.second == representation
                                   ? known->second.first
                                   : limbs.lift(operand, representation));
          }
          Limbs value = limbs.combine(*chainOp.op, operands[0], operands[1]);
          Value result = limbs.round(value, elementType(user->getResult(0)));
          limbsOf[result] = {value, representation};
          through.push_back(result);
          return result;
        });
      }
    }

    // The ops of `stale` that nothing uses any more, and then the splat
    // constants only they used. Last to first, so that an op's users are
    // looked at before it; an op is looked at again when a user goes.
    llvm::SmallPtrSet<Operation *, 32> erasable(stale.begin(), stale.end());
    llvm::SmallPtrSet<Operation *, 32> erased;
    SmallVector<Operation *> worklist = stale.takeVector();
    while (!worklist.empty()) {
      Operation *op = worklist.pop_back_val();
      if (!erasable.contains(op) || !op->use_empty())
        continue;
      erasable.erase(op);
      for (Value operand : op->getOperands())
        if (Operation *def = operand.getDefiningOp())
          if (erasable.contains(def) ||
              (splatValue(operand) && erasable.insert(def).second))
            worklist.push_back(def);
      erased.insert(op);
      rewriter.eraseOp(op);
    }

    // A rule whose root a core's rewrite, or a later rule's, replaced along
    // with the ops it reads was built for nothing.
    for (auto [rule, at] : llvm::zip_equal(decided.rules, computed))
      if (erased.contains(at.first))
        emitRemark(at.second)
            << "poseidon-rewrite: " << rule.first->name << ": "
            << rule.second->name
            << " not applied: another chosen rewrite replaces it";
  }
};

} // namespace
