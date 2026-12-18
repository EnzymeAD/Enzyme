//===- Limbs.h - Arithmetic on values in limbs ------------------*- C++ -*-===//
//
// Part of the Poseidon Project, under the Apache License v2.0 with LLVM
// Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Values as unevaluated sums of floats, and the arithmetic on them that
// poseidon-rewrite's candidates and precision units build.
//
//===----------------------------------------------------------------------===//

#ifndef POSEIDON_MLIR_LIMBS_H
#define POSEIDON_MLIR_LIMBS_H

#include "FPCoreInterface.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/TypeUtilities.h"

#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/MathExtras.h"

#include <cassert>
#include <cstdint>
#include <tuple>
#include <utility>

namespace mlir::poseidon {

// A value as the unevaluated sum of its limbs, the most significant first.
using Limbs = SmallVector<Value, 3>;

// How a candidate computes a value: as `limbs` floats of `element`.
struct Representation {
  FloatType element;
  unsigned limbs;

  bool operator==(const Representation &other) const {
    return element == other.element && limbs == other.limbs;
  }
};

// The element type of `value`, a tensor of floats.
inline FloatType elementType(Value value) {
  return cast<FloatType>(getElementTypeOrSelf(value));
}

// Builds arithmetic on values in limbs, at one insertion point, from the
// vocabulary's +, -, * and negation, and its fma where it has one. The
// error-free transformations and the networks for two and three limbs are
// those of MultiFloats.jl (mfadd, mfmul); the two-limb ones are also LLVM
// Poseidon's (Expansion.cpp) and Enzyme-JAX's multi-float-conversion's. A
// product is split as multi-float-conversion splits it where there is no fma.
class LimbBuilder {
public:
  LimbBuilder(OpBuilder &builder, Location loc,
              const FPCoreDialectInterface &vocabulary)
      : builder(builder), loc(loc), vocabulary(vocabulary),
        plusOp(lookup("+", 2)), minusOp(lookup("-", 2)),
        timesOp(lookup("*", 2)), negateOp(lookup("-", 1)),
        fmaOp(lookup("fma", 3)), divideOp(lookup("/", 2)) {}

  // Whether `vocabulary` has the ops limbs are computed with.
  static bool canBuild(const FPCoreDialectInterface &vocabulary,
                       MLIRContext *context) {
    return llvm::all_of(
        ArrayRef<std::pair<StringRef, unsigned>>{
            {"+", 2}, {"-", 2}, {"*", 2}, {"-", 1}},
        [&](auto op) {
          return lookupFPCoreOp(vocabulary, context, op.first, op.second);
        });
  }

  // `value` in `type`, converted once.
  Value convert(Value value, FloatType type) {
    if (elementType(value) == type)
      return value;
    Value &known = converted[{value, type}];
    if (!known)
      known = vocabulary.buildConvert(builder, loc, value, type);
    return known;
  }

  // `value` in `representation`: converted, and the limbs after the first 0.
  Limbs lift(Value value, Representation representation) {
    Limbs limbs = {convert(value, representation.element)};
    while (limbs.size() < representation.limbs)
      limbs.push_back(zero(limbs.front()));
    return limbs;
  }

  // `limbs` rounded to `type`: their sum, last to first, converted.
  // `value`, of a wider type than `type`, as two limbs of `type`: its
  // rounding and the rounding of what that leaves.
  Limbs split(Value value, FloatType type) {
    Value high = convert(value, type);
    Value rest = minus(value, convert(high, elementType(value)));
    return {high, convert(rest, type)};
  }

  // `limbs` in the wider `type`: each converted, then summed last to first.
  Value widen(const Limbs &limbs, FloatType type) {
    Value sum = convert(limbs.back(), type);
    for (Value limb : llvm::reverse(ArrayRef(limbs).drop_back()))
      sum = plus(convert(limb, type), sum);
    return sum;
  }

  Value round(const Limbs &limbs, FloatType type) {
    Value sum = limbs.back();
    for (Value limb : llvm::reverse(ArrayRef(limbs).drop_back()))
      sum = plus(limb, sum);
    return convert(sum, type);
  }

  // The product of `factors` in `representation`, each factor converted
  // once: in one limb, multiplied in order; in more, the first two
  // multiplied exactly.
  Limbs product(ArrayRef<Value> factors, Representation representation) {
    Value first = convert(factors.front(), representation.element);
    if (representation.limbs == 1) {
      for (Value factor : factors.drop_front())
        first = times(first, convert(factor, representation.element));
      return {first};
    }
    if (factors.size() == 1)
      return lift(first, representation);
    auto [p, e] = twoProd(first, convert(factors[1], representation.element));
    Limbs limbs = {p, e};
    while (limbs.size() < representation.limbs)
      limbs.push_back(zero(p));
    for (Value factor : factors.drop_front(2))
      limbs = multiply(limbs, lift(factor, representation));
    return limbs;
  }

  // mfadd of MultiFloats.jl.
  Limbs add(const Limbs &x, const Limbs &y) {
    assert(x.size() == y.size() && "adding values of different limbs");
    if (x.size() == 1)
      return {plus(x[0], y[0])};
    if (x.size() == 2) {
      auto [a, b] = twoSum(x[0], y[0]);
      auto [c, d] = twoSum(x[1], y[1]);
      std::tie(a, c) = fastTwoSum(a, c);
      b = plus(b, d);
      b = plus(b, c);
      std::tie(a, b) = fastTwoSum(a, b);
      return {a, b};
    }
    assert(x.size() == 3 && "more than three limbs");
    auto [a, b] = twoSum(x[0], y[0]);
    auto [c, d] = twoSum(x[1], y[1]);
    auto [e, f] = twoSum(x[2], y[2]);
    std::tie(a, c) = fastTwoSum(a, c);
    b = plus(b, f);
    std::tie(d, e) = twoSum(d, e);
    std::tie(a, d) = fastTwoSum(a, d);
    std::tie(b, c) = twoSum(b, c);
    c = plus(c, e);
    std::tie(c, d) = twoSum(c, d);
    std::tie(b, c) = twoSum(b, c);
    std::tie(a, b) = fastTwoSum(a, b);
    c = plus(c, d);
    std::tie(b, c) = fastTwoSum(b, c);
    std::tie(a, b) = fastTwoSum(a, b);
    std::tie(b, c) = fastTwoSum(b, c);
    return {a, b, c};
  }

  // `x` + `y` or `x` - `y`, as the + or - `op` computes them.
  Limbs combine(const FPCoreOp &op, const Limbs &x, const Limbs &y) {
    if (x.size() == 1)
      return {buildFPCoreOp(builder, loc, op, {x[0], y[0]})};
    return add(x, op.fpcore == "-" ? negate(y) : y);
  }

  // `x` / `y` in two limbs: the quotient of the leading limbs, corrected by
  // the quotient of the remainder.
  Limbs divide(const Limbs &x, const Limbs &y) {
    assert(x.size() == 2 && y.size() == 2 && "dividing other than two limbs");
    Value q = over(x[0], y[0]);
    Limbs rest = add(x, negate(multiply(y, {q, zero(q)})));
    std::tie(q, rest[0]) = fastTwoSum(q, over(rest[0], y[0]));
    return {q, rest[0]};
  }

  Limbs negate(const Limbs &x) {
    return llvm::map_to_vector<3>(x, [&](Value limb) {
      return buildFPCoreOp(builder, loc, *negateOp, limb);
    });
  }

  // mfmul of MultiFloats.jl.
  Limbs multiply(const Limbs &x, const Limbs &y) {
    assert(x.size() == y.size() && "multiplying values of different limbs");
    if (x.size() == 1)
      return {times(x[0], y[0])};
    if (x.size() == 2) {
      auto [p00, e00] = twoProd(x[0], y[0]);
      Value p01 = times(x[0], y[1]);
      Value p10 = times(x[1], y[0]);
      p01 = plus(p01, p10);
      e00 = plus(e00, p01);
      std::tie(p00, e00) = fastTwoSum(p00, e00);
      return {p00, e00};
    }
    assert(x.size() == 3 && "more than three limbs");
    auto [p00, e00] = twoProd(x[0], y[0]);
    auto [p01, e01] = twoProd(x[0], y[1]);
    auto [p10, e10] = twoProd(x[1], y[0]);
    Value p02 = times(x[0], y[2]);
    Value p11 = times(x[1], y[1]);
    Value p20 = times(x[2], y[0]);
    std::tie(p01, p10) = twoSum(p01, p10);
    e01 = plus(e01, e10);
    p02 = plus(p02, p20);
    std::tie(e00, p01) = twoSum(e00, p01);
    p02 = plus(p02, p11);
    std::tie(p00, e00) = fastTwoSum(p00, e00);
    p01 = plus(p01, p10);
    e01 = plus(e01, p02);
    p01 = plus(p01, e01);
    std::tie(e00, p01) = twoSum(e00, p01);
    std::tie(p00, e00) = fastTwoSum(p00, e00);
    std::tie(e00, p01) = fastTwoSum(e00, p01);
    std::tie(p00, e00) = fastTwoSum(p00, e00);
    return {p00, e00, p01};
  }

  // The body of a reduction of values in limbs: their sum.
  static auto combiner(const FPCoreDialectInterface &vocabulary) {
    return [&vocabulary](OpBuilder &builder, Location loc, ValueRange lhs,
                         ValueRange rhs) -> SmallVector<Value> {
      LimbBuilder limbs(builder, loc, vocabulary);
      return SmallVector<Value>(limbs.add(Limbs(lhs.begin(), lhs.end()),
                                          Limbs(rhs.begin(), rhs.end())));
    };
  }

  // The sum of `x` over `dims`: in one limb, the vocabulary's sum; in more, a
  // reduction of the limbs together whose body is `add`.
  Limbs sum(const Limbs &x, ArrayRef<int64_t> dims) {
    if (x.size() == 1)
      return {vocabulary.buildReduce(builder, loc, FPCoreReduction::Sum, x[0],
                                     dims)};
    return Limbs(
        vocabulary.buildSumReduce(builder, loc, x, dims, combiner(vocabulary)));
  }

private:
  OpBuilder &builder;
  Location loc;
  const FPCoreDialectInterface &vocabulary;
  const FPCoreOp *plusOp, *minusOp, *timesOp, *negateOp, *fmaOp, *divideOp;
  llvm::DenseMap<std::pair<Value, Type>, Value> converted;
  llvm::DenseMap<Type, Value> zeros, splitFactors;

  const FPCoreOp *lookup(StringRef fpcore, unsigned arity) const {
    return lookupFPCoreOp(vocabulary, builder.getContext(), fpcore, arity);
  }

  Value plus(Value a, Value b) {
    return buildFPCoreOp(builder, loc, *plusOp, {a, b});
  }
  Value minus(Value a, Value b) {
    return buildFPCoreOp(builder, loc, *minusOp, {a, b});
  }
  Value times(Value a, Value b) {
    return buildFPCoreOp(builder, loc, *timesOp, {a, b});
  }
  Value over(Value a, Value b) {
    assert(divideOp && "the vocabulary has no division");
    return buildFPCoreOp(builder, loc, *divideOp, {a, b});
  }

  // A tensor of `like`'s type whose every element is `value`.
  Value splat(Value like, const APFloat &value) {
    return vocabulary.buildConstant(
        builder, loc,
        DenseElementsAttr::get(cast<RankedTensorType>(like.getType()),
                               ArrayRef(value)));
  }

  Value zero(Value like) {
    Value &known = zeros[like.getType()];
    if (!known)
      known =
          splat(like, APFloat::getZero(elementType(like).getFloatSemantics()));
    return known;
  }

  std::pair<Value, Value> twoSum(Value a, Value b) {
    Value s = plus(a, b);
    Value aPrime = minus(s, b);
    Value bPrime = minus(s, aPrime);
    Value aErr = minus(a, aPrime);
    Value bErr = minus(b, bPrime);
    return {s, plus(aErr, bErr)};
  }

  std::pair<Value, Value> fastTwoSum(Value a, Value b) {
    Value s = plus(a, b);
    Value bPrime = minus(s, a);
    return {s, minus(b, bPrime)};
  }

  // a * b and its rounding error: by fma, or by Veltkamp's split of each
  // factor into halves whose products are exact (Dekker).
  std::pair<Value, Value> twoProd(Value a, Value b) {
    Value p = times(a, b);
    if (fmaOp)
      return {p,
              buildFPCoreOp(builder, loc, *fmaOp,
                            {a, b, buildFPCoreOp(builder, loc, *negateOp, p)})};
    auto [aHi, aLo] = split(a);
    auto [bHi, bLo] = split(b);
    Value p1 = times(aHi, bHi);
    Value p2 = times(aHi, bLo);
    Value p3 = times(aLo, bHi);
    Value p4 = times(aLo, bLo);
    Value err = plus(plus(minus(p1, p), plus(p2, p3)), p4);
    return {p, err};
  }

  // `a` as the sum of two halves of its significand, split at the
  // constant 2^ceil(p/2) + 1 for p bits.
  std::pair<Value, Value> split(Value a) {
    Value &factor = splitFactors[a.getType()];
    if (!factor) {
      const llvm::fltSemantics &semantics = elementType(a).getFloatSemantics();
      APFloat value(
          static_cast<double>((uint64_t(1) << llvm::divideCeil(
                                   APFloat::semanticsPrecision(semantics), 2)) +
                              1));
      bool losesInfo;
      value.convert(semantics, APFloat::rmNearestTiesToEven, &losesInfo);
      factor = splat(a, value);
    }
    Value c = times(a, factor);
    Value aBig = minus(c, a);
    Value aHi = minus(c, aBig);
    return {aHi, minus(a, aHi)};
  }
};

} // namespace mlir::poseidon

#endif // POSEIDON_MLIR_LIMBS_H
