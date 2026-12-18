// REQUIRES: poseidon-mlir
// RUN: %poseidon_mlir_opt --poseidon-profile="precision=true pairs=true" %s | FileCheck %s
// RUN: %poseidon_mlir_opt --poseidon-profile="precision=true probes=2" %s | FileCheck %s --check-prefix=PROBES

// With precision, poseidon-profile adds the precision statistics of each
// precision unit. Each result is seeded with random signs over the l2 norm of
// its finite elements, 0 for a norm of 0 and where it is not finite; each
// unit is computed again in f32 from its inputs and constants rounded to f32,
// and with pairs c0, of products and sums, in pairs of f32 from its inputs split into
// two f32, and their errors weighted by the unit's outputs' adjoints.
// CHECK-LABEL: func.func @carried
// CHECK-SAME:    -> (tensor<4xf64>, tensor<8xf64>,
// CHECK-SAME:    tensor<f64> {poseidon.core = "carried/c0", poseidon.precision = "SumSqErr"},
// CHECK-SAME:    tensor<f64> {poseidon.core = "carried/c0", poseidon.precision = "NonFinite"},
// CHECK-SAME:    tensor<f64> {poseidon.core = "carried/c0", poseidon.precision = "NonFiniteAdjoint"},
// CHECK-SAME:    tensor<f64> {poseidon.core = "carried/c0", poseidon.precision = "SumSqBound"},
// CHECK-SAME:    tensor<f64> {poseidon.core = "carried/c0", poseidon.precision = "MaxAbsValue"},
// CHECK-SAME:    tensor<f64> {poseidon.core = "carried/c0", poseidon.precision = "MaxAbsAdjoint"},
// CHECK-SAME:    tensor<f64> {poseidon.core = "carried/c0", poseidon.precision = "SumSqErrPair"},
// CHECK-SAME:    tensor<f64> {poseidon.core = "carried/c0", poseidon.precision = "NonFinitePair"},
// CHECK-SAME:    tensor<f64> {poseidon.core = "carried/c0", poseidon.precision = "MeanSqSignedErr"},
// CHECK-SAME:    tensor<f64> {poseidon.core = "carried/c0", poseidon.precision = "MeanSqSignedErrPair"},
// CHECK-SAME:    tensor<f64> {poseidon.core = "carried/c1", poseidon.precision = "SumSqErr"},
// CHECK-SAME:    tensor<f64> {poseidon.core = "carried/c1", poseidon.precision = "NonFinite"},
// CHECK-SAME:    tensor<f64> {poseidon.core = "carried/c1", poseidon.precision = "NonFiniteAdjoint"},
// CHECK-SAME:    tensor<f64> {poseidon.core = "carried/c1", poseidon.precision = "SumSqBound"},
// CHECK-SAME:    tensor<f64> {poseidon.core = "carried/c1", poseidon.precision = "MaxAbsValue"},
// CHECK-SAME:    tensor<f64> {poseidon.core = "carried/c1", poseidon.precision = "MaxAbsAdjoint"},
// CHECK-SAME:    tensor<f64> {poseidon.core = "carried/c1", poseidon.precision = "MeanSqSignedErr"})
// CHECK:         %[[SQRT:.*]] = math.sqrt %{{.*}} : tensor<4xf64>
// CHECK:         %[[ABS:.*]] = math.absf %[[SQRT]] : tensor<4xf64>
// CHECK:         %[[FIN:.*]] = arith.cmpf olt, %[[ABS]], %{{.*}} : tensor<4xf64>
// CHECK:         %[[KEPT:.*]] = arith.select %[[FIN]], %[[SQRT]], %[[ZEROS:.*]] : tensor<4xi1>, tensor<4xf64>
// CHECK:         %[[SQ:.*]] = arith.mulf %[[KEPT]], %[[KEPT]] : tensor<4xf64>
// CHECK:         %[[NORM2:.*]] = linalg.reduce ins(%[[SQ]] : tensor<4xf64>)
// CHECK:         %[[NORM:.*]] = math.sqrt %[[NORM2]] : tensor<f64>
// CHECK:         %[[ZERO:.*]] = arith.cmpf oeq, %[[NORM]], %{{.*}} : tensor<f64>
// CHECK:         %[[INV:.*]] = arith.divf %{{.*}}, %[[NORM]] : tensor<f64>
// CHECK:         %[[W:.*]] = arith.select %[[ZERO]], %{{.*}}, %[[INV]] : tensor<i1>, tensor<f64>
// CHECK:         %[[WB:.*]] = linalg.broadcast ins(%[[W]] : tensor<f64>)
// CHECK:         %[[SIGNS:.*]] = arith.constant dense<[-1.000000e+00, 1.000000e+00, 1.000000e+00, -1.000000e+00]> : tensor<4xf64>
// CHECK:         %[[SIGNED:.*]] = arith.mulf %[[SIGNS]], %[[WB]] : tensor<4xf64>
// CHECK:         %[[SEED0:.*]] = arith.select %[[FIN]], %[[SIGNED]], %[[ZEROS]] : tensor<4xi1>, tensor<4xf64>
// CHECK:         %[[G:.*]]:2 = enzyme.autodiff @carried.poseidon.perturbed(%arg0, %arg1, %{{.*}}, %{{.*}}, %[[SEED0]], %{{.*}})
// CHECK:         %[[X32:.*]] = arith.truncf %arg0 : tensor<8xf64> to tensor<8xf32>
// CHECK:         %[[K32:.*]] = arith.constant dense<1.000000e-01> : tensor<8xf32>
// CHECK:         %[[MUL32:.*]] = arith.mulf %[[X32]], %[[K32]] : tensor<8xf32>
// CHECK:         %[[ADD32:.*]] = arith.addf %[[MUL32]], %[[X32]] : tensor<8xf32>
// CHECK:         %[[XHI:.*]] = arith.truncf %arg0 : tensor<8xf64> to tensor<8xf32>
// CHECK:         %[[XHI64:.*]] = arith.extf %[[XHI]] : tensor<8xf32> to tensor<8xf64>
// CHECK:         %[[XREST:.*]] = arith.subf %arg0, %[[XHI64]] : tensor<8xf64>
// CHECK:         %[[XLO:.*]] = arith.truncf %[[XREST]] : tensor<8xf64> to tensor<8xf32>
// CHECK:         %[[ADD64:.*]] = arith.extf %[[ADD32]] : tensor<8xf32> to tensor<8xf64>
// CHECK:         %[[E:.*]] = arith.subf %[[ADD64]], %{{.*}} : tensor<8xf64>
// CHECK:         %[[GE:.*]] = arith.mulf %[[G]]#0, %[[E]] : tensor<8xf64>
// CHECK:         %[[LO64:.*]] = arith.extf %{{.*}} : tensor<8xf32> to tensor<8xf64>
// CHECK:         %[[HI64:.*]] = arith.extf %{{.*}} : tensor<8xf32> to tensor<8xf64>
// CHECK:         %[[PAIR:.*]] = arith.addf %[[HI64]], %[[LO64]] : tensor<8xf64>
// CHECK:         %[[EPAIR:.*]] = arith.subf %[[PAIR]], %{{.*}} : tensor<8xf64>
// CHECK:         arith.mulf %[[G]]#0, %[[EPAIR]] : tensor<8xf64>
// CHECK:         %[[S32:.*]] = arith.truncf %extracted_slice : tensor<4xf64> to tensor<4xf32>
// CHECK:         math.sqrt %[[S32]] : tensor<4xf32>
// CHECK:         return %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} :

// With probes=2, a second reverse pass from other random signs, whose
// adjoints only MeanSqSignedErr averages over.
// PROBES:        arith.constant dense<[-1.000000e+00, 1.000000e+00, 1.000000e+00, -1.000000e+00]> : tensor<4xf64>
// PROBES:        enzyme.autodiff @carried.poseidon.perturbed(
// PROBES:        arith.constant dense<[-1.000000e+00, -1.000000e+00, 1.000000e+00, -1.000000e+00]> : tensor<4xf64>
// PROBES:        enzyme.autodiff @carried.poseidon.perturbed_0(
func.func @carried(%x: tensor<8xf64>, %c: tensor<8xi1>) -> (tensor<4xf64>, tensor<8xf64>) {
  %k = arith.constant dense<0.1> : tensor<8xf64>
  %0 = arith.mulf %x, %k : tensor<8xf64>
  %1 = arith.addf %0, %x : tensor<8xf64>
  %z = arith.constant dense<0.0> : tensor<8xf64>
  %2 = arith.select %c, %1, %z : tensor<8xi1>, tensor<8xf64>
  %3 = tensor.extract_slice %2[0] [4] [1] : tensor<8xf64> to tensor<4xf64>
  %4 = math.sqrt %3 : tensor<4xf64>
  return %4, %1 : tensor<4xf64>, tensor<8xf64>
}
