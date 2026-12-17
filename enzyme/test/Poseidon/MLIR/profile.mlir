// REQUIRES: poseidon-mlir
// RUN: %poseidon_mlir_opt -split-input-file --poseidon-profile %s \
// RUN:   --verify-diagnostics | FileCheck %s

// poseidon-profile adds, for each core poseidon-rewrite would write, the
// least and greatest element of each of its inputs, and the sensitivity
// statistics of the core's output, as results. The output's adjoint comes
// from enzyme.autodiff of a clone of the function in which the output's uses
// outside its chain read it plus a new argument.

// Two cores of one chain, both reading x and y: each input is reduced once,
// and returned once per core. Core 0, the sqrt, is also read by the chain's
// add, which is not perturbed.
// CHECK-LABEL: func.func @two_outputs
// CHECK-SAME:    -> (tensor<8xf64>, tensor<8xf64>,
// CHECK-SAME:    tensor<f64> {poseidon.bound = "min", poseidon.core = "two_outputs/0", poseidon.input = "x0"},
// CHECK-SAME:    tensor<f64> {poseidon.bound = "max", poseidon.core = "two_outputs/0", poseidon.input = "x0"},
// CHECK-SAME:    tensor<f64> {poseidon.bound = "min", poseidon.core = "two_outputs/0", poseidon.input = "x1"},
// CHECK-SAME:    tensor<f64> {poseidon.bound = "max", poseidon.core = "two_outputs/0", poseidon.input = "x1"},
// CHECK-SAME:    tensor<f64> {poseidon.core = "two_outputs/0", poseidon.sensitivity = "SumSens"},
// CHECK-SAME:    tensor<f64> {poseidon.core = "two_outputs/0", poseidon.sensitivity = "SumGrad"},
// CHECK-SAME:    tensor<f64> {poseidon.core = "two_outputs/0", poseidon.sensitivity = "SumAbsGrad"},
// CHECK-SAME:    tensor<f64> {poseidon.core = "two_outputs/0", poseidon.sensitivity = "NonFinite"},
// CHECK-SAME:    tensor<f64> {poseidon.bound = "min", poseidon.core = "two_outputs/1", poseidon.input = "x0"},
// CHECK-SAME:    tensor<f64> {poseidon.bound = "max", poseidon.core = "two_outputs/1", poseidon.input = "x0"},
// CHECK-SAME:    tensor<f64> {poseidon.bound = "min", poseidon.core = "two_outputs/1", poseidon.input = "x1"},
// CHECK-SAME:    tensor<f64> {poseidon.bound = "max", poseidon.core = "two_outputs/1", poseidon.input = "x1"},
// CHECK-SAME:    tensor<f64> {poseidon.core = "two_outputs/1", poseidon.sensitivity = "SumSens"},
// CHECK-SAME:    tensor<f64> {poseidon.core = "two_outputs/1", poseidon.sensitivity = "SumGrad"},
// CHECK-SAME:    tensor<f64> {poseidon.core = "two_outputs/1", poseidon.sensitivity = "SumAbsGrad"},
// CHECK-SAME:    tensor<f64> {poseidon.core = "two_outputs/1", poseidon.sensitivity = "NonFinite"})
// CHECK:         %[[V0:.*]] = math.sqrt
// CHECK:         %[[V1:.*]] = arith.addf
// CHECK:         %[[D0:.*]] = arith.constant dense<0.000000e+00> : tensor<8xf64>
// CHECK:         %[[D1:.*]] = arith.constant dense<0.000000e+00> : tensor<8xf64>
// CHECK:         %[[SEED0:.*]] = arith.constant dense<1.000000e+00> : tensor<8xf64>
// CHECK:         %[[SEED1:.*]] = arith.constant dense<1.000000e+00> : tensor<8xf64>
// CHECK:         %[[G:.*]]:2 = enzyme.autodiff @two_outputs.poseidon.perturbed(%arg0, %arg1, %[[D0]], %[[D1]], %[[SEED0]], %[[SEED1]])
// CHECK-SAME:      activity = [#enzyme.activity<enzyme_const>, #enzyme.activity<enzyme_const>, #enzyme.activity<enzyme_active>, #enzyme.activity<enzyme_active>]
// CHECK-SAME:      ret_activity = [#enzyme.activity<enzyme_activenoneed>, #enzyme.activity<enzyme_activenoneed>]
// CHECK:         %[[INF:.*]] = arith.constant dense<0x7FF0000000000000> : tensor<f64>
// CHECK:         %[[XMIN:.*]] = linalg.reduce ins(%arg0 : tensor<8xf64>) outs(%[[INF]] : tensor<f64>) dimensions = [0]
// CHECK:           arith.minimumf
// CHECK:         %[[NINF:.*]] = arith.constant dense<0xFFF0000000000000> : tensor<f64>
// CHECK:         %[[XMAX:.*]] = linalg.reduce ins(%arg0 : tensor<8xf64>) outs(%[[NINF]] : tensor<f64>) dimensions = [0]
// CHECK:           arith.maximumf
// CHECK:         %[[YMIN:.*]] = linalg.reduce ins(%arg1
// CHECK:         %[[YMAX:.*]] = linalg.reduce ins(%arg1
// Only the elements where both the adjoint and the output are finite count.
// CHECK:         %[[ZERO:.*]] = arith.constant dense<0.000000e+00> : tensor<8xf64>
// CHECK:         %[[FINITE:.*]] = arith.constant dense<0x7FF0000000000000> : tensor<8xf64>
// CHECK:         %[[ABSG:.*]] = math.absf %[[G]]#0
// CHECK:         %[[GOK:.*]] = arith.cmpf olt, %[[ABSG]], %[[FINITE]]
// CHECK:         %[[ABSV:.*]] = math.absf %[[V0]]
// CHECK:         %[[VOK:.*]] = arith.cmpf olt, %[[ABSV]], %[[FINITE]]
// CHECK:         %[[OK:.*]] = arith.andi %[[GOK]], %[[VOK]]
// CHECK:         %[[GV:.*]] = arith.mulf %[[G]]#0, %[[V0]]
// CHECK:         %[[ABSGV:.*]] = math.absf %[[GV]]
// CHECK:         %[[SENS:.*]] = arith.select %[[OK]], %[[ABSGV]], %[[ZERO]]
// CHECK:         %[[ZERO0:.*]] = arith.constant dense<0.000000e+00> : tensor<f64>
// CHECK:         %[[SUMSENS:.*]] = linalg.reduce ins(%[[SENS]] : tensor<8xf64>) outs(%[[ZERO0]] : tensor<f64>) dimensions = [0]
// CHECK:           arith.addf
// CHECK:         %[[GRAD:.*]] = arith.select %[[OK]], %[[G]]#0, %[[ZERO]]
// CHECK:         %[[SUMGRAD:.*]] = linalg.reduce ins(%[[GRAD]]
// CHECK:         %[[ABSGRAD:.*]] = arith.select %[[OK]], %[[ABSG]], %[[ZERO]]
// CHECK:         %[[SUMABSGRAD:.*]] = linalg.reduce ins(%[[ABSGRAD]]
// The other elements count where the adjoint is not 0.
// CHECK:         %[[NZ:.*]] = arith.cmpf une, %[[G]]#0, %[[ZERO]]
// CHECK:         %[[ONE:.*]] = arith.constant dense<1.000000e+00> : tensor<8xf64>
// CHECK:         %[[INFLUENCED:.*]] = arith.select %[[NZ]], %[[ONE]], %[[ZERO]]
// CHECK:         %[[LEFTOUT:.*]] = arith.select %[[OK]], %[[ZERO]], %[[INFLUENCED]]
// CHECK:         %[[NONFINITE:.*]] = linalg.reduce ins(%[[LEFTOUT]]
// CHECK:         math.absf %[[G]]#1
// CHECK:         math.absf %[[V1]]
// CHECK:         %[[SUMSENS1:.*]] = linalg.reduce
// CHECK:         %[[SUMGRAD1:.*]] = linalg.reduce
// CHECK:         %[[SUMABSGRAD1:.*]] = linalg.reduce
// CHECK:         %[[NONFINITE1:.*]] = linalg.reduce
// CHECK-NOT:     linalg.reduce
// CHECK:         return %[[V0]], %[[V1]], %[[XMIN]], %[[XMAX]], %[[YMIN]], %[[YMAX]], %[[SUMSENS]], %[[SUMGRAD]], %[[SUMABSGRAD]], %[[NONFINITE]], %[[XMIN]], %[[XMAX]], %[[YMIN]], %[[YMAX]], %[[SUMSENS1]], %[[SUMGRAD1]], %[[SUMABSGRAD1]], %[[NONFINITE1]] :
func.func @two_outputs(%x: tensor<8xf64>, %y: tensor<8xf64>) -> (tensor<8xf64>, tensor<8xf64>) {
  %0 = arith.mulf %x, %y : tensor<8xf64>
  %1 = math.sqrt %0 : tensor<8xf64>
  %2 = arith.addf %1, %x : tensor<8xf64>
  return %1, %2 : tensor<8xf64>, tensor<8xf64>
}

// A 0-d tensor is its own range and its own sum. A splat constant is not an
// input.
// CHECK-LABEL: func.func @scalar
// CHECK-SAME:    -> (tensor<f32>, tensor<f32> {poseidon.bound = "min", poseidon.core = "scalar/0", poseidon.input = "x0"}, tensor<f32> {poseidon.bound = "max", poseidon.core = "scalar/0", poseidon.input = "x0"}, tensor<f32> {poseidon.core = "scalar/0", poseidon.sensitivity = "SumSens"}, tensor<f32> {poseidon.core = "scalar/0", poseidon.sensitivity = "SumGrad"}, tensor<f32> {poseidon.core = "scalar/0", poseidon.sensitivity = "SumAbsGrad"}, tensor<f32> {poseidon.core = "scalar/0", poseidon.sensitivity = "NonFinite"})
// CHECK-NOT:     linalg.reduce
// CHECK:         %[[SENS:.*]] = arith.select
// CHECK:         %[[GRAD:.*]] = arith.select
// CHECK:         %[[ABSGRAD:.*]] = arith.select
// CHECK:         arith.select
// CHECK:         %[[NONFINITE:.*]] = arith.select
// CHECK:         return %{{.*}}, %arg0, %arg0, %[[SENS]], %[[GRAD]], %[[ABSGRAD]], %[[NONFINITE]] :
func.func @scalar(%x: tensor<f32>) -> tensor<f32> {
  %one = arith.constant dense<1.0> : tensor<f32>
  %0 = arith.addf %one, %x : tensor<f32>
  %1 = math.log %0 : tensor<f32>
  return %1 : tensor<f32>
}

// A result that is not floating-point is not seeded.
// CHECK-LABEL: func.func @integer_result
// CHECK:         enzyme.autodiff @integer_result.poseidon.perturbed(%arg0, %arg1,
// CHECK-SAME:      ret_activity = [#enzyme.activity<enzyme_activenoneed>, #enzyme.activity<enzyme_constnoneed>]
func.func @integer_result(%x: tensor<4xf64>, %n: tensor<4xi32>) -> (tensor<4xf64>, tensor<4xi32>) {
  %0 = math.exp %x : tensor<4xf64>
  %1 = math.log %0 : tensor<4xf64>
  return %1, %n : tensor<4xf64>, tensor<4xi32>
}

// No chain, no new results.
// CHECK-LABEL: func.func @single_op
// CHECK-SAME:    -> tensor<4xf64> {
func.func @single_op(%x: tensor<4xf64>) -> tensor<4xf64> {
  %0 = math.exp %x : tensor<4xf64>
  return %0 : tensor<4xf64>
}

// The clones, after the functions: each core's output is read outside its
// chain as output + d.
// CHECK-LABEL: func.func private @two_outputs.poseidon.perturbed
// CHECK-SAME:    (%arg0: tensor<8xf64>, %arg1: tensor<8xf64>, %arg2: tensor<8xf64>, %arg3: tensor<8xf64>) -> (tensor<8xf64>, tensor<8xf64>)
// CHECK:         %[[P:.*]] = arith.mulf %arg0, %arg1
// CHECK:         %[[V0:.*]] = math.sqrt %[[P]]
// CHECK:         %[[R0:.*]] = arith.addf %[[V0]], %arg2
// CHECK:         %[[V1:.*]] = arith.addf %[[V0]], %arg0
// CHECK:         %[[R1:.*]] = arith.addf %[[V1]], %arg3
// CHECK:         return %[[R0]], %[[R1]]
// CHECK-LABEL: func.func private @scalar.poseidon.perturbed
// CHECK-LABEL: func.func private @integer_result.poseidon.perturbed

// -----

// expected-error@below {{poseidon-profile: @callee has callers, which take no more results}}
func.func @callee(%x: tensor<4xf64>) -> tensor<4xf64> {
  %0 = math.exp %x : tensor<4xf64>
  %1 = math.sqrt %0 : tensor<4xf64>
  return %1 : tensor<4xf64>
}

func.func @caller(%x: tensor<4xf64>) -> tensor<4xf64> {
  %0 = func.call @callee(%x) : (tensor<4xf64>) -> tensor<4xf64>
  return %0 : tensor<4xf64>
}

// -----

// expected-error@below {{poseidon-profile: result 1 of @scalar_result is not a ranked tensor}}
func.func @scalar_result(%x: tensor<4xf64>, %s: f64) -> (tensor<4xf64>, f64) {
  %0 = math.exp %x : tensor<4xf64>
  %1 = math.log %0 : tensor<4xf64>
  return %1, %s : tensor<4xf64>, f64
}
