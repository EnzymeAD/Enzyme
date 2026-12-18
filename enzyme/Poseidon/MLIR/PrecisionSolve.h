//===- PrecisionSolve.h - Precision units on Poseidon's solver --*- C++ -*-===//
//
// Part of the Poseidon Project, under the Apache License v2.0 with LLVM
// Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The precision units of a function as Poseidon's optimization units, priced
// by its cost table and solved by its DP.
//
//===----------------------------------------------------------------------===//

#ifndef POSEIDON_MLIR_PRECISIONSOLVE_H
#define POSEIDON_MLIR_PRECISIONSOLVE_H

#include "Precision.h"

#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/Support/JSON.h"

#include <optional>

namespace mlir::poseidon {

// What poseidon-profile precision=true measures of one precision unit.
struct PrecisionProfile {
  double sumSqErr, nonFinite, nonFiniteAdjoint, sumSqBound, maxAbsValue,
      maxAbsAdjoint;
  // Of a unit that pairs of f32 can compute.
  std::optional<double> sumSqErrPair, nonFinitePair;
  std::optional<double> meanSqSignedErr, meanSqSignedErrPair;
};

// How the error of a unit in f32 is predicted from its profile, with u the
// unit roundoff of f32 and N the elements of the unit's outputs: Measured,
// sqrt(SumSqErr); Projected, sqrt(MeanSqSignedErr); Bound, u sqrt(SumSqBound);
// Coarse, u MaxAbsValue MaxAbsAdjoint sqrt(N). Measured and Projected offer
// no candidate where NonFinite is not 0, the others where MaxAbsValue is
// beyond f32's range. In pairs of f32, the same from SumSqErrPair,
// MeanSqSignedErrPair and NonFinitePair, and with u^2 for u.
enum class PrecisionError { Measured, Projected, Bound, Coarse };

enum class PrecisionSolver { Exact, Pruned };

// How the errors of the units chosen combine: as independent errors, the root
// of the sum of their squares, or added up.
enum class PrecisionSum { RootSumSquare, Linear };

struct PrecisionSolveOptions {
  StringRef costModel;
  PrecisionError error;
  PrecisionSolver solver;
  PrecisionSum sum;
  // Whether units are also offered in pairs of f32.
  bool pairs;
  // A JSON file of the cost changes of f32 candidates that replace the
  // table's, by unit name; none if empty.
  StringRef unitCosts;
};

// A strategy on the frontier: its cost change in the cost table's unit, as
// the whole strategy prices, its predicted error, the units it computes in
// f32 and those it computes in pairs of f32.
struct PrecisionPoint {
  double cost, error;
  llvm::BitVector narrowed, paired;
};

struct PrecisionFrontier {
  // By increasing cost and decreasing error, to the empty strategy at cost 0
  // and error 0.
  SmallVector<PrecisionPoint> points;
  // The solve as JSON: {"function": ..., "cost_model": <path>, "unit_cost":
  // <the cost of the units' ops in f64>, "units": {<name>: {"error": ...,
  // "cost": <the change of its ops alone>, "error_f32x2": ..., "cost_f32x2":
  // ..., "ops": ..., "kinds": {<cost row>: <ops>}, "outputs": [{"loc": ...,
  // "ops": <the unit's ops it is computed from>}], "result": <whether it
  // feeds a result>, "loc": <the location of its first op>}}, "frontier":
  // [{"cost": ..., "solver_cost": <as the solver summed its rounded
  // changes>, "error": ..., "choices": {<name>: "f32" or "f32x2"}}]}. A
  // candidate a unit does not have has a null error.
  llvm::json::Object json;
};

// The frontier of the precision units `units` of `func` under `options`.
FailureOr<PrecisionFrontier>
solvePrecision(func::FuncOp func, const ChainOpTable &table,
               ArrayRef<Chain> units, ArrayRef<std::string> names,
               const FormatGraph &graph,
               const llvm::StringMap<PrecisionProfile> &profile,
               const PrecisionSolveOptions &options);

} // namespace mlir::poseidon

#endif // POSEIDON_MLIR_PRECISIONSOLVE_H
