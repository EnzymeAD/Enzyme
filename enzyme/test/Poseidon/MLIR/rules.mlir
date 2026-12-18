// REQUIRES: poseidon-mlir
// RUN: rm -rf %t && %poseidon_mlir_opt \
// RUN:   --poseidon-rewrite="choice=measured candidates=%t" %s -o /dev/null
// RUN: FileCheck %s --check-prefix=DIFFERENCE < %t/difference.json
// RUN: FileCheck %s --check-prefix=WIDENED < %t/widened.json
// RUN: FileCheck %s --check-prefix=ROWNORMS < %t/row_norms.json
// RUN: FileCheck %s --check-prefix=UNMATCHED < %t/unmatched.json
// RUN: %poseidon_mlir_opt \
// RUN:   --poseidon-rewrite="choice=measured choices=%S/Inputs/rules-choices.json" \
// RUN:   %s | FileCheck %s
// RUN: %poseidon_mlir_opt \
// RUN:   --poseidon-rewrite="choice=most-accurate herbie-results=%S/Inputs/choice_results.json" \
// RUN:   %s | FileCheck %s --check-prefix=UNBUILT
// RUN: not %poseidon_mlir_opt \
// RUN:   --poseidon-rewrite="choice=measured choices=%S/Inputs/rules-wrong.json" \
// RUN:   %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=WRONG

// A second candidate generator: rules over sum reductions, each match a unit
// of its own, <function>/r<k>, with the rules' candidates, of which Herbie
// estimates nothing. An f32 sum can accumulate in f64 and be rounded at once
// (wide-accumulator) or, where an add or subtract consumes it, after them
// (wide-through); a difference of two sums over the same dimensions can be
// one sum of the difference (merge-sums), also in f64 (merge-sums-wide). Each
// wide candidate is also offered in limbs, rung by rung: 2 and 3 f32 and
// 2 f64 for an f32 root, 2 and 3 f64 for an f64 one.
// DIFFERENCE: {"difference/r0":{"candidates":[{"cost":null,"error":null,"expr":"wide-accumulator"},{"cost":null,"error":null,"expr":"wide-through"},{"cost":null,"error":null,"expr":"wide-accumulator-2xf32"},{"cost":null,"error":null,"expr":"wide-through-2xf32"},{"cost":null,"error":null,"expr":"wide-accumulator-3xf32"},{"cost":null,"error":null,"expr":"wide-through-3xf32"},{"cost":null,"error":null,"expr":"wide-accumulator-2xf64"},{"cost":null,"error":null,"expr":"wide-through-2xf64"}],"start":null},"difference/r1":{"candidates":[{"cost":null,"error":null,"expr":"wide-accumulator"},{"cost":null,"error":null,"expr":"wide-through"},{"cost":null,"error":null,"expr":"wide-accumulator-2xf32"},{"cost":null,"error":null,"expr":"wide-through-2xf32"},{"cost":null,"error":null,"expr":"wide-accumulator-3xf32"},{"cost":null,"error":null,"expr":"wide-through-3xf32"},{"cost":null,"error":null,"expr":"wide-accumulator-2xf64"},{"cost":null,"error":null,"expr":"wide-through-2xf64"}],"start":null},"difference/r2":{"candidates":[{"cost":null,"error":null,"expr":"merge-sums"},{"cost":null,"error":null,"expr":"merge-sums-wide"},{"cost":null,"error":null,"expr":"merge-sums-wide-2xf32"},{"cost":null,"error":null,"expr":"merge-sums-wide-3xf32"},{"cost":null,"error":null,"expr":"merge-sums-wide-2xf64"}],"start":null}}
// A sum that no add or subtract consumes has no wide-through.
// WIDENED: {"widened/r0":{"candidates":[{"cost":null,"error":null,"expr":"wide-accumulator"},{"cost":null,"error":null,"expr":"wide-accumulator-2xf32"},{"cost":null,"error":null,"expr":"wide-accumulator-3xf32"},{"cost":null,"error":null,"expr":"wide-accumulator-2xf64"}],"start":null}}
// An f64 sum of squares has limbs, and is a norm.
// ROWNORMS: {"row_norms/r0":{"candidates":[{"cost":null,"error":null,"expr":"wide-accumulator-2xf64"},{"cost":null,"error":null,"expr":"wide-accumulator-3xf64"}],"start":null},"row_norms/r1":{"candidates":[{"cost":null,"error":null,"expr":"scaled-norm"}],"start":null}}
// Sums over different dimensions are units, but not merged.
// UNMATCHED: {"unmatched/r0":{"candidates":[{"cost":null,"error":null,"expr":"wide-accumulator-2xf64"},{"cost":null,"error":null,"expr":"wide-through-2xf64"},{"cost":null,"error":null,"expr":"wide-accumulator-3xf64"},{"cost":null,"error":null,"expr":"wide-through-3xf64"}],"start":null},"unmatched/r1":{"candidates":[{"cost":null,"error":null,"expr":"wide-accumulator-2xf64"},{"cost":null,"error":null,"expr":"wide-through-2xf64"},{"cost":null,"error":null,"expr":"wide-accumulator-3xf64"},{"cost":null,"error":null,"expr":"wide-through-3xf64"}],"start":null}}

// Only choices builds a rule: random and most-accurate leave them unbuilt.
// UNBUILT-LABEL: func.func @difference
// UNBUILT:         linalg.reduce ins(%arg0
// UNBUILT:         linalg.reduce ins(%arg1
// UNBUILT:         arith.subf %{{.*}}, %{{.*}} : tensor<f32>

// With choices, the rule choices names is built, and the ops it replaces are
// erased, with the splat constants only they used.
// CHECK-LABEL: func.func @difference
// CHECK-NEXT:    %[[D:.*]] = arith.subf %arg0, %arg1 : tensor<8xf32>
// CHECK-NEXT:    %[[ZERO:.*]] = arith.constant dense<0.000000e+00> : tensor<f32>
// CHECK-NEXT:    %[[S:.*]] = linalg.reduce ins(%[[D]] : tensor<8xf32>) outs(%[[ZERO]] : tensor<f32>) dimensions = [0]
// CHECK-NEXT:      (%[[E:.*]]: f32, %[[ACC:.*]]: f32) {
// CHECK-NEXT:        %[[T:.*]] = arith.addf %[[E]], %[[ACC]] : f32
// CHECK-NEXT:        linalg.yield %[[T]] : f32
// CHECK-NEXT:      }
// CHECK-NEXT:    return %[[S]]
func.func @difference(%a: tensor<8xf32>, %b: tensor<8xf32>) -> tensor<f32> {
  %zero = arith.constant dense<0.0> : tensor<f32>
  %sa = linalg.reduce ins(%a : tensor<8xf32>) outs(%zero : tensor<f32>) dimensions = [0]
    (%e: f32, %acc: f32) {
      %s = arith.addf %e, %acc : f32
      linalg.yield %s : f32
    }
  %sb = linalg.reduce ins(%b : tensor<8xf32>) outs(%zero : tensor<f32>) dimensions = [0]
    (%e: f32, %acc: f32) {
      %s = arith.addf %e, %acc : f32
      linalg.yield %s : f32
    }
  %d = arith.subf %sa, %sb : tensor<f32>
  return %d : tensor<f32>
}

// merge-sums-wide: the difference and its sum in f64, rounded once.
// CHECK-LABEL: func.func @merged_wide
// CHECK-NEXT:    %[[A:.*]] = arith.extf %arg0 : tensor<8xf32> to tensor<8xf64>
// CHECK-NEXT:    %[[B:.*]] = arith.extf %arg1 : tensor<8xf32> to tensor<8xf64>
// CHECK-NEXT:    %[[D:.*]] = arith.subf %[[A]], %[[B]] : tensor<8xf64>
// CHECK-NEXT:    %[[ZERO:.*]] = arith.constant dense<0.000000e+00> : tensor<f64>
// CHECK-NEXT:    %[[S:.*]] = linalg.reduce ins(%[[D]] : tensor<8xf64>) outs(%[[ZERO]] : tensor<f64>) dimensions = [0]
// CHECK-NEXT:      (%[[E:.*]]: f64, %[[ACC:.*]]: f64) {
// CHECK-NEXT:        %[[T:.*]] = arith.addf %[[E]], %[[ACC]] : f64
// CHECK-NEXT:        linalg.yield %[[T]] : f64
// CHECK-NEXT:      }
// CHECK-NEXT:    %[[N:.*]] = arith.truncf %[[S]] : tensor<f64> to tensor<f32>
// CHECK-NEXT:    return %[[N]]
func.func @merged_wide(%a: tensor<8xf32>, %b: tensor<8xf32>) -> tensor<f32> {
  %zero = arith.constant dense<0.0> : tensor<f32>
  %sa = linalg.reduce ins(%a : tensor<8xf32>) outs(%zero : tensor<f32>) dimensions = [0]
    (%e: f32, %acc: f32) {
      %s = arith.addf %e, %acc : f32
      linalg.yield %s : f32
    }
  %sb = linalg.reduce ins(%b : tensor<8xf32>) outs(%zero : tensor<f32>) dimensions = [0]
    (%e: f32, %acc: f32) {
      %s = arith.addf %e, %acc : f32
      linalg.yield %s : f32
    }
  %d = arith.subf %sa, %sb : tensor<f32>
  return %d : tensor<f32>
}

// wide-through on both sums: the subtraction, and the addition that consumes
// it, are computed in f64, the other operand widened, and rounded after them;
// the multiplication reads the difference rounded.
// CHECK-LABEL: func.func @through
// CHECK-NEXT:    %[[A:.*]] = arith.extf %arg0 : tensor<8xf32> to tensor<8xf64>
// CHECK-NEXT:    %[[ZA:.*]] = arith.constant dense<0.000000e+00> : tensor<f64>
// CHECK-NEXT:    %[[SA:.*]] = linalg.reduce ins(%[[A]] : tensor<8xf64>) outs(%[[ZA]] : tensor<f64>) dimensions = [0]
// CHECK-NEXT:      (%[[E:.*]]: f64, %[[ACC:.*]]: f64) {
// CHECK-NEXT:        %[[T:.*]] = arith.addf %[[E]], %[[ACC]] : f64
// CHECK-NEXT:        linalg.yield %[[T]] : f64
// CHECK-NEXT:      }
// CHECK-NEXT:    %[[B:.*]] = arith.extf %arg1 : tensor<8xf32> to tensor<8xf64>
// CHECK-NEXT:    %[[ZB:.*]] = arith.constant dense<0.000000e+00> : tensor<f64>
// CHECK-NEXT:    %[[SB:.*]] = linalg.reduce ins(%[[B]] : tensor<8xf64>) outs(%[[ZB]] : tensor<f64>) dimensions = [0]
// CHECK-NEXT:      (%[[E:.*]]: f64, %[[ACC:.*]]: f64) {
// CHECK-NEXT:        %[[T:.*]] = arith.addf %[[E]], %[[ACC]] : f64
// CHECK-NEXT:        linalg.yield %[[T]] : f64
// CHECK-NEXT:      }
// CHECK-NEXT:    %[[D:.*]] = arith.subf %[[SA]], %[[SB]] : tensor<f64>
// CHECK-NEXT:    %[[DN:.*]] = arith.truncf %[[D]] : tensor<f64> to tensor<f32>
// CHECK-NEXT:    %[[C:.*]] = arith.extf %arg2 : tensor<f32> to tensor<f64>
// CHECK-NEXT:    %[[P:.*]] = arith.addf %[[D]], %[[C]] : tensor<f64>
// CHECK-NEXT:    %[[PN:.*]] = arith.truncf %[[P]] : tensor<f64> to tensor<f32>
// CHECK-NEXT:    %[[M:.*]] = arith.mulf %[[DN]], %arg2 : tensor<f32>
// CHECK-NEXT:    return %[[PN]], %[[M]]
func.func @through(%a: tensor<8xf32>, %b: tensor<8xf32>, %c: tensor<f32>) -> (tensor<f32>, tensor<f32>) {
  %zero = arith.constant dense<0.0> : tensor<f32>
  %sa = linalg.reduce ins(%a : tensor<8xf32>) outs(%zero : tensor<f32>) dimensions = [0]
    (%e: f32, %acc: f32) {
      %s = arith.addf %e, %acc : f32
      linalg.yield %s : f32
    }
  %sb = linalg.reduce ins(%b : tensor<8xf32>) outs(%zero : tensor<f32>) dimensions = [0]
    (%e: f32, %acc: f32) {
      %s = arith.addf %e, %acc : f32
      linalg.yield %s : f32
    }
  %d = arith.subf %sa, %sb : tensor<f32>
  %t = arith.addf %d, %c : tensor<f32>
  %u = arith.mulf %d, %c : tensor<f32>
  return %t, %u : tensor<f32>, tensor<f32>
}

// CHECK-LABEL: func.func @widened
// CHECK-NEXT:    %[[W:.*]] = arith.extf %arg0 : tensor<4x8xf32> to tensor<4x8xf64>
// CHECK-NEXT:    %[[ZERO:.*]] = arith.constant dense<0.000000e+00> : tensor<4xf64>
// CHECK-NEXT:    %[[S:.*]] = linalg.reduce ins(%[[W]] : tensor<4x8xf64>) outs(%[[ZERO]] : tensor<4xf64>) dimensions = [1]
// CHECK-NEXT:      (%[[E:.*]]: f64, %[[ACC:.*]]: f64) {
// CHECK-NEXT:        %[[T:.*]] = arith.addf %[[E]], %[[ACC]] : f64
// CHECK-NEXT:        linalg.yield %[[T]] : f64
// CHECK-NEXT:      }
// CHECK-NEXT:    %[[N:.*]] = arith.truncf %[[S]] : tensor<4xf64> to tensor<4xf32>
// CHECK-NEXT:    return %[[N]]
func.func @widened(%a: tensor<4x8xf32>) -> tensor<4xf32> {
  %zero = arith.constant dense<0.0> : tensor<4xf32>
  %s = linalg.reduce ins(%a : tensor<4x8xf32>) outs(%zero : tensor<4xf32>) dimensions = [1]
    (%e: f32, %acc: f32) {
      %t = arith.addf %e, %acc : f32
      linalg.yield %t : f32
    }
  return %s : tensor<4xf32>
}

// A sum of sums too, here over one of two dimensions, in f64.
// CHECK-LABEL: func.func @row_sums
// CHECK-NEXT:    %[[P:.*]] = arith.addf %arg0, %arg1 : tensor<4x8xf64>
// CHECK-NEXT:    %[[ZERO:.*]] = arith.constant dense<0.000000e+00> : tensor<4xf64>
// CHECK-NEXT:    %[[S:.*]] = linalg.reduce ins(%[[P]] : tensor<4x8xf64>) outs(%[[ZERO]] : tensor<4xf64>) dimensions = [1]
// CHECK-NEXT:      (%[[E:.*]]: f64, %[[ACC:.*]]: f64) {
// CHECK-NEXT:        %[[T:.*]] = arith.addf %[[E]], %[[ACC]] : f64
// CHECK-NEXT:        linalg.yield %[[T]] : f64
// CHECK-NEXT:      }
// CHECK-NEXT:    return %[[S]]
func.func @row_sums(%a: tensor<4x8xf64>, %b: tensor<4x8xf64>) -> tensor<4xf64> {
  %zero = arith.constant dense<0.0> : tensor<4xf64>
  %sa = linalg.reduce ins(%a : tensor<4x8xf64>) outs(%zero : tensor<4xf64>) dimensions = [1]
    (%e: f64, %acc: f64) {
      %t = arith.addf %e, %acc : f64
      linalg.yield %t : f64
    }
  %sb = linalg.reduce ins(%b : tensor<4x8xf64>) outs(%zero : tensor<4xf64>) dimensions = [1]
    (%e: f64, %acc: f64) {
      %t = arith.addf %e, %acc : f64
      linalg.yield %t : f64
    }
  %r = arith.addf %sa, %sb : tensor<4xf64>
  return %r : tensor<4xf64>
}

// scaled-norm: sqrt(sum(x * x)) as s * sqrt(sum((x / s) * (x / s))), s the
// greatest |x| over the same dimensions, broadcast back over them, and 0
// where s is 0.
// CHECK-LABEL: func.func @row_norms
// CHECK-NEXT:    %[[A:.*]] = math.absf %arg0 : tensor<4x8xf64>
// CHECK-NEXT:    %[[NINF:.*]] = arith.constant dense<0xFFF0000000000000> : tensor<4xf64>
// CHECK-NEXT:    %[[M:.*]] = linalg.reduce ins(%[[A]] : tensor<4x8xf64>) outs(%[[NINF]] : tensor<4xf64>) dimensions = [1]
// CHECK-NEXT:      (%[[E:.*]]: f64, %[[ACC:.*]]: f64) {
// CHECK-NEXT:        %[[T:.*]] = arith.maximumf %[[E]], %[[ACC]] : f64
// CHECK-NEXT:        linalg.yield %[[T]] : f64
// CHECK-NEXT:      }
// CHECK-NEXT:    %[[EMPTY:.*]] = tensor.empty() : tensor<4x8xf64>
// CHECK-NEXT:    %[[B:.*]] = linalg.broadcast ins(%[[M]] : tensor<4xf64>) outs(%[[EMPTY]] : tensor<4x8xf64>) dimensions = [1]
// CHECK-NEXT:    %[[Q:.*]] = arith.divf %arg0, %[[B]] : tensor<4x8xf64>
// CHECK-NEXT:    %[[QQ:.*]] = arith.mulf %[[Q]], %[[Q]] : tensor<4x8xf64>
// CHECK-NEXT:    %[[ZERO:.*]] = arith.constant dense<0.000000e+00> : tensor<4xf64>
// CHECK-NEXT:    %[[S:.*]] = linalg.reduce ins(%[[QQ]] : tensor<4x8xf64>) outs(%[[ZERO]] : tensor<4xf64>) dimensions = [1]
// CHECK-NEXT:      (%[[E:.*]]: f64, %[[ACC:.*]]: f64) {
// CHECK-NEXT:        %[[T:.*]] = arith.addf %[[E]], %[[ACC]] : f64
// CHECK-NEXT:        linalg.yield %[[T]] : f64
// CHECK-NEXT:      }
// CHECK-NEXT:    %[[R:.*]] = math.sqrt %[[S]] : tensor<4xf64>
// CHECK-NEXT:    %[[N:.*]] = arith.mulf %[[M]], %[[R]] : tensor<4xf64>
// CHECK-NEXT:    %[[Z:.*]] = arith.constant dense<0.000000e+00> : tensor<4xf64>
// CHECK-NEXT:    %[[C:.*]] = arith.cmpf oeq, %[[M]], %[[Z]] : tensor<4xf64>
// CHECK-NEXT:    %[[SEL:.*]] = arith.select %[[C]], %[[Z]], %[[N]] : tensor<4xi1>, tensor<4xf64>
// CHECK-NEXT:    return %[[SEL]]
func.func @row_norms(%x: tensor<4x8xf64>) -> tensor<4xf64> {
  %zero = arith.constant dense<0.0> : tensor<4xf64>
  %sq = arith.mulf %x, %x : tensor<4x8xf64>
  %s = linalg.reduce ins(%sq : tensor<4x8xf64>) outs(%zero : tensor<4xf64>) dimensions = [1]
    (%e: f64, %acc: f64) {
      %t = arith.addf %acc, %e : f64
      linalg.yield %t : f64
    }
  %n = math.sqrt %s : tensor<4xf64>
  return %n : tensor<4xf64>
}

// Units may overlap: a rewrite reads only its own inputs, so any set of them
// builds a correct program. Here merge-sums replaces the difference that the
// widened sum of %a fed, and what the widening built is erased.
// CHECK-LABEL: func.func @shadowed
// CHECK-NEXT:    %[[D:.*]] = arith.subf %arg0, %arg1 : tensor<8xf32>
// CHECK-NEXT:    %[[ZERO:.*]] = arith.constant dense<0.000000e+00> : tensor<f32>
// CHECK-NEXT:    %[[S:.*]] = linalg.reduce ins(%[[D]] : tensor<8xf32>) outs(%[[ZERO]] : tensor<f32>) dimensions = [0]
// CHECK-NEXT:      (%[[E:.*]]: f32, %[[ACC:.*]]: f32) {
// CHECK-NEXT:        %[[T:.*]] = arith.addf %[[E]], %[[ACC]] : f32
// CHECK-NEXT:        linalg.yield %[[T]] : f32
// CHECK-NEXT:      }
// CHECK-NEXT:    return %[[S]]
func.func @shadowed(%a: tensor<8xf32>, %b: tensor<8xf32>) -> tensor<f32> {
  %zero = arith.constant dense<0.0> : tensor<f32>
  %sa = linalg.reduce ins(%a : tensor<8xf32>) outs(%zero : tensor<f32>) dimensions = [0]
    (%e: f32, %acc: f32) {
      %s = arith.addf %e, %acc : f32
      linalg.yield %s : f32
    }
  %sb = linalg.reduce ins(%b : tensor<8xf32>) outs(%zero : tensor<f32>) dimensions = [0]
    (%e: f32, %acc: f32) {
      %s = arith.addf %e, %acc : f32
      linalg.yield %s : f32
    }
  %d = arith.subf %sa, %sb : tensor<f32>
  return %d : tensor<f32>
}

// A rule reads a value a core's rewrite replaced as replaced: the merged sum
// subtracts %y from the core's rewrite 1 / (sqrt(x + 1) + sqrt(x)), not from
// the chain it replaced.
// CHECK-LABEL: func.func @composed
// CHECK-NEXT:    %[[ONE:.*]] = arith.constant dense<1.000000e+00> : tensor<8xf64>
// CHECK-NEXT:    %[[P:.*]] = arith.addf %arg0, %[[ONE]]
// CHECK-NEXT:    %[[Q:.*]] = math.sqrt %[[P]]
// CHECK-NEXT:    %[[R:.*]] = math.sqrt %arg0
// CHECK-NEXT:    %[[U:.*]] = arith.addf %[[Q]], %[[R]]
// CHECK-NEXT:    %[[V:.*]] = arith.divf %[[ONE]], %[[U]]
// CHECK-NEXT:    %[[D:.*]] = arith.subf %[[V]], %arg1 : tensor<8xf64>
// CHECK-NEXT:    %[[ZERO:.*]] = arith.constant dense<0.000000e+00> : tensor<f64>
// CHECK-NEXT:    %[[S:.*]] = linalg.reduce ins(%[[D]] : tensor<8xf64>) outs(%[[ZERO]] : tensor<f64>) dimensions = [0]
// CHECK-NEXT:      (%[[E:.*]]: f64, %[[ACC:.*]]: f64) {
// CHECK-NEXT:        %[[T:.*]] = arith.addf %[[E]], %[[ACC]] : f64
// CHECK-NEXT:        linalg.yield %[[T]] : f64
// CHECK-NEXT:      }
// CHECK-NEXT:    return %[[S]]
func.func @composed(%x: tensor<8xf64>, %y: tensor<8xf64>) -> tensor<f64> {
  %one = arith.constant dense<1.0> : tensor<8xf64>
  %zero = arith.constant dense<0.0> : tensor<f64>
  %0 = arith.addf %x, %one : tensor<8xf64>
  %1 = math.sqrt %0 : tensor<8xf64>
  %2 = math.sqrt %x : tensor<8xf64>
  %3 = arith.subf %1, %2 : tensor<8xf64>
  %s3 = linalg.reduce ins(%3 : tensor<8xf64>) outs(%zero : tensor<f64>) dimensions = [0]
    (%e: f64, %acc: f64) {
      %t = arith.addf %e, %acc : f64
      linalg.yield %t : f64
    }
  %sy = linalg.reduce ins(%y : tensor<8xf64>) outs(%zero : tensor<f64>) dimensions = [0]
    (%e: f64, %acc: f64) {
      %t = arith.addf %e, %acc : f64
      linalg.yield %t : f64
    }
  %d = arith.subf %s3, %sy : tensor<f64>
  return %d : tensor<f64>
}

// Sums over different dimensions are not merged.
// CHECK-LABEL: func.func @unmatched
// CHECK:         linalg.reduce ins(%arg0 : tensor<8x8xf64>) {{.*}} dimensions = [0]
// CHECK:         linalg.reduce ins(%arg0 : tensor<8x8xf64>) {{.*}} dimensions = [1]
// CHECK:         arith.subf
func.func @unmatched(%a: tensor<8x8xf64>) -> tensor<8xf64> {
  %zero = arith.constant dense<0.0> : tensor<8xf64>
  %s0 = linalg.reduce ins(%a : tensor<8x8xf64>) outs(%zero : tensor<8xf64>) dimensions = [0]
    (%e: f64, %acc: f64) {
      %t = arith.addf %e, %acc : f64
      linalg.yield %t : f64
    }
  %s1 = linalg.reduce ins(%a : tensor<8x8xf64>) outs(%zero : tensor<8xf64>) dimensions = [1]
    (%e: f64, %acc: f64) {
      %t = arith.addf %e, %acc : f64
      linalg.yield %t : f64
    }
  %d = arith.subf %s0, %s1 : tensor<8xf64>
  return %d : tensor<8xf64>
}

// wide-accumulator-2xf32: each element a pair (x, 0), the pairs summed by
// one reduction whose body is MultiFloats.jl's two-limb add, and the pair
// rounded as hi + lo.
// CHECK-LABEL: func.func @pair
// CHECK-NEXT:    %[[CONSTANT_0:.*]] = arith.constant dense<0.000000e+00> : tensor<8xf32>
// CHECK-NEXT:    %[[CONSTANT_1:.*]] = arith.constant dense<0.000000e+00> : tensor<f32>
// CHECK-NEXT:    %[[CONSTANT_2:.*]] = arith.constant dense<0.000000e+00> : tensor<f32>
// CHECK-NEXT:    %[[REDUCE_0:.*]]:2 = linalg.reduce ins(%arg0, %[[CONSTANT_0]] : tensor<8xf32>, tensor<8xf32>) outs(%[[CONSTANT_1]], %[[CONSTANT_2]] : tensor<f32>, tensor<f32>) dimensions = [0]
// CHECK-NEXT:      (%[[VAL_0:.*]]: f32, %[[VAL_1:.*]]: f32, %[[VAL_2:.*]]: f32, %[[VAL_3:.*]]: f32) {
// CHECK-NEXT:        %[[ADDF_0:.*]] = arith.addf %[[VAL_0]], %[[VAL_2]] : f32
// CHECK-NEXT:        %[[SUBF_0:.*]] = arith.subf %[[ADDF_0]], %[[VAL_2]] : f32
// CHECK-NEXT:        %[[SUBF_1:.*]] = arith.subf %[[ADDF_0]], %[[SUBF_0]] : f32
// CHECK-NEXT:        %[[SUBF_2:.*]] = arith.subf %[[VAL_0]], %[[SUBF_0]] : f32
// CHECK-NEXT:        %[[SUBF_3:.*]] = arith.subf %[[VAL_2]], %[[SUBF_1]] : f32
// CHECK-NEXT:        %[[ADDF_1:.*]] = arith.addf %[[SUBF_2]], %[[SUBF_3]] : f32
// CHECK-NEXT:        %[[ADDF_2:.*]] = arith.addf %[[VAL_1]], %[[VAL_3]] : f32
// CHECK-NEXT:        %[[SUBF_4:.*]] = arith.subf %[[ADDF_2]], %[[VAL_3]] : f32
// CHECK-NEXT:        %[[SUBF_5:.*]] = arith.subf %[[ADDF_2]], %[[SUBF_4]] : f32
// CHECK-NEXT:        %[[SUBF_6:.*]] = arith.subf %[[VAL_1]], %[[SUBF_4]] : f32
// CHECK-NEXT:        %[[SUBF_7:.*]] = arith.subf %[[VAL_3]], %[[SUBF_5]] : f32
// CHECK-NEXT:        %[[ADDF_3:.*]] = arith.addf %[[SUBF_6]], %[[SUBF_7]] : f32
// CHECK-NEXT:        %[[ADDF_4:.*]] = arith.addf %[[ADDF_0]], %[[ADDF_2]] : f32
// CHECK-NEXT:        %[[SUBF_8:.*]] = arith.subf %[[ADDF_4]], %[[ADDF_0]] : f32
// CHECK-NEXT:        %[[SUBF_9:.*]] = arith.subf %[[ADDF_2]], %[[SUBF_8]] : f32
// CHECK-NEXT:        %[[ADDF_5:.*]] = arith.addf %[[ADDF_1]], %[[ADDF_3]] : f32
// CHECK-NEXT:        %[[ADDF_6:.*]] = arith.addf %[[ADDF_5]], %[[SUBF_9]] : f32
// CHECK-NEXT:        %[[ADDF_7:.*]] = arith.addf %[[ADDF_4]], %[[ADDF_6]] : f32
// CHECK-NEXT:        %[[SUBF_10:.*]] = arith.subf %[[ADDF_7]], %[[ADDF_4]] : f32
// CHECK-NEXT:        %[[SUBF_11:.*]] = arith.subf %[[ADDF_6]], %[[SUBF_10]] : f32
// CHECK-NEXT:        linalg.yield %[[ADDF_7]], %[[SUBF_11]] : f32, f32
// CHECK-NEXT:      }
// CHECK-NEXT:    %[[ADDF_8:.*]] = arith.addf %[[REDUCE_0]]#0, %[[REDUCE_0]]#1 : tensor<f32>
// CHECK-NEXT:    return %[[ADDF_8]] : tensor<f32>
func.func @pair(%a: tensor<8xf32>) -> tensor<f32> {
  %zero = arith.constant dense<0.0> : tensor<f32>
  %s = linalg.reduce ins(%a : tensor<8xf32>) outs(%zero : tensor<f32>) dimensions = [0]
    (%e: f32, %acc: f32) {
      %t = arith.addf %e, %acc : f32
      linalg.yield %t : f32
    }
  return %s : tensor<f32>
}

// wide-accumulator-3xf32: triples, summed by MultiFloats.jl's three-limb
// add, rounded as hi + (mid + lo).
// CHECK-LABEL: func.func @triple
// CHECK-NEXT:    %[[CONSTANT_0:.*]] = arith.constant dense<0.000000e+00> : tensor<8xf32>
// CHECK-NEXT:    %[[CONSTANT_1:.*]] = arith.constant dense<0.000000e+00> : tensor<f32>
// CHECK-NEXT:    %[[CONSTANT_2:.*]] = arith.constant dense<0.000000e+00> : tensor<f32>
// CHECK-NEXT:    %[[CONSTANT_3:.*]] = arith.constant dense<0.000000e+00> : tensor<f32>
// CHECK-NEXT:    %[[REDUCE_0:.*]]:3 = linalg.reduce ins(%arg0, %[[CONSTANT_0]], %[[CONSTANT_0]] : tensor<8xf32>, tensor<8xf32>, tensor<8xf32>) outs(%[[CONSTANT_1]], %[[CONSTANT_2]], %[[CONSTANT_3]] : tensor<f32>, tensor<f32>, tensor<f32>) dimensions = [0]
// CHECK-NEXT:      (%[[VAL_0:.*]]: f32, %[[VAL_1:.*]]: f32, %[[VAL_2:.*]]: f32, %[[VAL_3:.*]]: f32, %[[VAL_4:.*]]: f32, %[[VAL_5:.*]]: f32) {
// CHECK-NEXT:        %[[ADDF_0:.*]] = arith.addf %[[VAL_0]], %[[VAL_3]] : f32
// CHECK-NEXT:        %[[SUBF_0:.*]] = arith.subf %[[ADDF_0]], %[[VAL_3]] : f32
// CHECK-NEXT:        %[[SUBF_1:.*]] = arith.subf %[[ADDF_0]], %[[SUBF_0]] : f32
// CHECK-NEXT:        %[[SUBF_2:.*]] = arith.subf %[[VAL_0]], %[[SUBF_0]] : f32
// CHECK-NEXT:        %[[SUBF_3:.*]] = arith.subf %[[VAL_3]], %[[SUBF_1]] : f32
// CHECK-NEXT:        %[[ADDF_1:.*]] = arith.addf %[[SUBF_2]], %[[SUBF_3]] : f32
// CHECK-NEXT:        %[[ADDF_2:.*]] = arith.addf %[[VAL_1]], %[[VAL_4]] : f32
// CHECK-NEXT:        %[[SUBF_4:.*]] = arith.subf %[[ADDF_2]], %[[VAL_4]] : f32
// CHECK-NEXT:        %[[SUBF_5:.*]] = arith.subf %[[ADDF_2]], %[[SUBF_4]] : f32
// CHECK-NEXT:        %[[SUBF_6:.*]] = arith.subf %[[VAL_1]], %[[SUBF_4]] : f32
// CHECK-NEXT:        %[[SUBF_7:.*]] = arith.subf %[[VAL_4]], %[[SUBF_5]] : f32
// CHECK-NEXT:        %[[ADDF_3:.*]] = arith.addf %[[SUBF_6]], %[[SUBF_7]] : f32
// CHECK-NEXT:        %[[ADDF_4:.*]] = arith.addf %[[VAL_2]], %[[VAL_5]] : f32
// CHECK-NEXT:        %[[SUBF_8:.*]] = arith.subf %[[ADDF_4]], %[[VAL_5]] : f32
// CHECK-NEXT:        %[[SUBF_9:.*]] = arith.subf %[[ADDF_4]], %[[SUBF_8]] : f32
// CHECK-NEXT:        %[[SUBF_10:.*]] = arith.subf %[[VAL_2]], %[[SUBF_8]] : f32
// CHECK-NEXT:        %[[SUBF_11:.*]] = arith.subf %[[VAL_5]], %[[SUBF_9]] : f32
// CHECK-NEXT:        %[[ADDF_5:.*]] = arith.addf %[[SUBF_10]], %[[SUBF_11]] : f32
// CHECK-NEXT:        %[[ADDF_6:.*]] = arith.addf %[[ADDF_0]], %[[ADDF_2]] : f32
// CHECK-NEXT:        %[[SUBF_12:.*]] = arith.subf %[[ADDF_6]], %[[ADDF_0]] : f32
// CHECK-NEXT:        %[[SUBF_13:.*]] = arith.subf %[[ADDF_2]], %[[SUBF_12]] : f32
// CHECK-NEXT:        %[[ADDF_7:.*]] = arith.addf %[[ADDF_1]], %[[ADDF_5]] : f32
// CHECK-NEXT:        %[[ADDF_8:.*]] = arith.addf %[[ADDF_3]], %[[ADDF_4]] : f32
// CHECK-NEXT:        %[[SUBF_14:.*]] = arith.subf %[[ADDF_8]], %[[ADDF_4]] : f32
// CHECK-NEXT:        %[[SUBF_15:.*]] = arith.subf %[[ADDF_8]], %[[SUBF_14]] : f32
// CHECK-NEXT:        %[[SUBF_16:.*]] = arith.subf %[[ADDF_3]], %[[SUBF_14]] : f32
// CHECK-NEXT:        %[[SUBF_17:.*]] = arith.subf %[[ADDF_4]], %[[SUBF_15]] : f32
// CHECK-NEXT:        %[[ADDF_9:.*]] = arith.addf %[[SUBF_16]], %[[SUBF_17]] : f32
// CHECK-NEXT:        %[[ADDF_10:.*]] = arith.addf %[[ADDF_6]], %[[ADDF_8]] : f32
// CHECK-NEXT:        %[[SUBF_18:.*]] = arith.subf %[[ADDF_10]], %[[ADDF_6]] : f32
// CHECK-NEXT:        %[[SUBF_19:.*]] = arith.subf %[[ADDF_8]], %[[SUBF_18]] : f32
// CHECK-NEXT:        %[[ADDF_11:.*]] = arith.addf %[[ADDF_7]], %[[SUBF_13]] : f32
// CHECK-NEXT:        %[[SUBF_20:.*]] = arith.subf %[[ADDF_11]], %[[SUBF_13]] : f32
// CHECK-NEXT:        %[[SUBF_21:.*]] = arith.subf %[[ADDF_11]], %[[SUBF_20]] : f32
// CHECK-NEXT:        %[[SUBF_22:.*]] = arith.subf %[[ADDF_7]], %[[SUBF_20]] : f32
// CHECK-NEXT:        %[[SUBF_23:.*]] = arith.subf %[[SUBF_13]], %[[SUBF_21]] : f32
// CHECK-NEXT:        %[[ADDF_12:.*]] = arith.addf %[[SUBF_22]], %[[SUBF_23]] : f32
// CHECK-NEXT:        %[[ADDF_13:.*]] = arith.addf %[[ADDF_12]], %[[ADDF_9]] : f32
// CHECK-NEXT:        %[[ADDF_14:.*]] = arith.addf %[[ADDF_13]], %[[SUBF_19]] : f32
// CHECK-NEXT:        %[[SUBF_24:.*]] = arith.subf %[[ADDF_14]], %[[SUBF_19]] : f32
// CHECK-NEXT:        %[[SUBF_25:.*]] = arith.subf %[[ADDF_14]], %[[SUBF_24]] : f32
// CHECK-NEXT:        %[[SUBF_26:.*]] = arith.subf %[[ADDF_13]], %[[SUBF_24]] : f32
// CHECK-NEXT:        %[[SUBF_27:.*]] = arith.subf %[[SUBF_19]], %[[SUBF_25]] : f32
// CHECK-NEXT:        %[[ADDF_15:.*]] = arith.addf %[[SUBF_26]], %[[SUBF_27]] : f32
// CHECK-NEXT:        %[[ADDF_16:.*]] = arith.addf %[[ADDF_11]], %[[ADDF_14]] : f32
// CHECK-NEXT:        %[[SUBF_28:.*]] = arith.subf %[[ADDF_16]], %[[ADDF_14]] : f32
// CHECK-NEXT:        %[[SUBF_29:.*]] = arith.subf %[[ADDF_16]], %[[SUBF_28]] : f32
// CHECK-NEXT:        %[[SUBF_30:.*]] = arith.subf %[[ADDF_11]], %[[SUBF_28]] : f32
// CHECK-NEXT:        %[[SUBF_31:.*]] = arith.subf %[[ADDF_14]], %[[SUBF_29]] : f32
// CHECK-NEXT:        %[[ADDF_17:.*]] = arith.addf %[[SUBF_30]], %[[SUBF_31]] : f32
// CHECK-NEXT:        %[[ADDF_18:.*]] = arith.addf %[[ADDF_10]], %[[ADDF_16]] : f32
// CHECK-NEXT:        %[[SUBF_32:.*]] = arith.subf %[[ADDF_18]], %[[ADDF_10]] : f32
// CHECK-NEXT:        %[[SUBF_33:.*]] = arith.subf %[[ADDF_16]], %[[SUBF_32]] : f32
// CHECK-NEXT:        %[[ADDF_19:.*]] = arith.addf %[[ADDF_17]], %[[ADDF_15]] : f32
// CHECK-NEXT:        %[[ADDF_20:.*]] = arith.addf %[[SUBF_33]], %[[ADDF_19]] : f32
// CHECK-NEXT:        %[[SUBF_34:.*]] = arith.subf %[[ADDF_20]], %[[SUBF_33]] : f32
// CHECK-NEXT:        %[[SUBF_35:.*]] = arith.subf %[[ADDF_19]], %[[SUBF_34]] : f32
// CHECK-NEXT:        %[[ADDF_21:.*]] = arith.addf %[[ADDF_18]], %[[ADDF_20]] : f32
// CHECK-NEXT:        %[[SUBF_36:.*]] = arith.subf %[[ADDF_21]], %[[ADDF_18]] : f32
// CHECK-NEXT:        %[[SUBF_37:.*]] = arith.subf %[[ADDF_20]], %[[SUBF_36]] : f32
// CHECK-NEXT:        %[[ADDF_22:.*]] = arith.addf %[[SUBF_37]], %[[SUBF_35]] : f32
// CHECK-NEXT:        %[[SUBF_38:.*]] = arith.subf %[[ADDF_22]], %[[SUBF_37]] : f32
// CHECK-NEXT:        %[[SUBF_39:.*]] = arith.subf %[[SUBF_35]], %[[SUBF_38]] : f32
// CHECK-NEXT:        linalg.yield %[[ADDF_21]], %[[ADDF_22]], %[[SUBF_39]] : f32, f32, f32
// CHECK-NEXT:      }
// CHECK-NEXT:    %[[ADDF_23:.*]] = arith.addf %[[REDUCE_0]]#1, %[[REDUCE_0]]#2 : tensor<f32>
// CHECK-NEXT:    %[[ADDF_24:.*]] = arith.addf %[[REDUCE_0]]#0, %[[ADDF_23]] : tensor<f32>
// CHECK-NEXT:    return %[[ADDF_24]] : tensor<f32>
func.func @triple(%a: tensor<8xf32>) -> tensor<f32> {
  %zero = arith.constant dense<0.0> : tensor<f32>
  %s = linalg.reduce ins(%a : tensor<8xf32>) outs(%zero : tensor<f32>) dimensions = [0]
    (%e: f32, %acc: f32) {
      %t = arith.addf %e, %acc : f32
      linalg.yield %t : f32
    }
  return %s : tensor<f32>
}

// wide-through-2xf64 at a sum of a product: the product exact, as p and
// fma(a, b, -p), summed in pairs; the subtraction that consumes it is a pair
// add of c, lifted, and the negated pair, rounded after it.
// CHECK-LABEL: func.func @exact_dot
// CHECK-NEXT:    %[[MULF_0:.*]] = arith.mulf %arg0, %arg1 : tensor<8xf64>
// CHECK-NEXT:    %[[NEGF_0:.*]] = arith.negf %[[MULF_0]] : tensor<8xf64>
// CHECK-NEXT:    %[[FMA_0:.*]] = math.fma %arg0, %arg1, %[[NEGF_0]] : tensor<8xf64>
// CHECK-NEXT:    %[[CONSTANT_0:.*]] = arith.constant dense<0.000000e+00> : tensor<f64>
// CHECK-NEXT:    %[[CONSTANT_1:.*]] = arith.constant dense<0.000000e+00> : tensor<f64>
// CHECK-NEXT:    %[[REDUCE_0:.*]]:2 = linalg.reduce ins(%[[MULF_0]], %[[FMA_0]] : tensor<8xf64>, tensor<8xf64>) outs(%[[CONSTANT_0]], %[[CONSTANT_1]] : tensor<f64>, tensor<f64>) dimensions = [0]
// CHECK-NEXT:      (%[[VAL_0:.*]]: f64, %[[VAL_1:.*]]: f64, %[[VAL_2:.*]]: f64, %[[VAL_3:.*]]: f64) {
// CHECK-NEXT:        %[[ADDF_0:.*]] = arith.addf %[[VAL_0]], %[[VAL_2]] : f64
// CHECK-NEXT:        %[[SUBF_0:.*]] = arith.subf %[[ADDF_0]], %[[VAL_2]] : f64
// CHECK-NEXT:        %[[SUBF_1:.*]] = arith.subf %[[ADDF_0]], %[[SUBF_0]] : f64
// CHECK-NEXT:        %[[SUBF_2:.*]] = arith.subf %[[VAL_0]], %[[SUBF_0]] : f64
// CHECK-NEXT:        %[[SUBF_3:.*]] = arith.subf %[[VAL_2]], %[[SUBF_1]] : f64
// CHECK-NEXT:        %[[ADDF_1:.*]] = arith.addf %[[SUBF_2]], %[[SUBF_3]] : f64
// CHECK-NEXT:        %[[ADDF_2:.*]] = arith.addf %[[VAL_1]], %[[VAL_3]] : f64
// CHECK-NEXT:        %[[SUBF_4:.*]] = arith.subf %[[ADDF_2]], %[[VAL_3]] : f64
// CHECK-NEXT:        %[[SUBF_5:.*]] = arith.subf %[[ADDF_2]], %[[SUBF_4]] : f64
// CHECK-NEXT:        %[[SUBF_6:.*]] = arith.subf %[[VAL_1]], %[[SUBF_4]] : f64
// CHECK-NEXT:        %[[SUBF_7:.*]] = arith.subf %[[VAL_3]], %[[SUBF_5]] : f64
// CHECK-NEXT:        %[[ADDF_3:.*]] = arith.addf %[[SUBF_6]], %[[SUBF_7]] : f64
// CHECK-NEXT:        %[[ADDF_4:.*]] = arith.addf %[[ADDF_0]], %[[ADDF_2]] : f64
// CHECK-NEXT:        %[[SUBF_8:.*]] = arith.subf %[[ADDF_4]], %[[ADDF_0]] : f64
// CHECK-NEXT:        %[[SUBF_9:.*]] = arith.subf %[[ADDF_2]], %[[SUBF_8]] : f64
// CHECK-NEXT:        %[[ADDF_5:.*]] = arith.addf %[[ADDF_1]], %[[ADDF_3]] : f64
// CHECK-NEXT:        %[[ADDF_6:.*]] = arith.addf %[[ADDF_5]], %[[SUBF_9]] : f64
// CHECK-NEXT:        %[[ADDF_7:.*]] = arith.addf %[[ADDF_4]], %[[ADDF_6]] : f64
// CHECK-NEXT:        %[[SUBF_10:.*]] = arith.subf %[[ADDF_7]], %[[ADDF_4]] : f64
// CHECK-NEXT:        %[[SUBF_11:.*]] = arith.subf %[[ADDF_6]], %[[SUBF_10]] : f64
// CHECK-NEXT:        linalg.yield %[[ADDF_7]], %[[SUBF_11]] : f64, f64
// CHECK-NEXT:      }
// CHECK-NEXT:    %[[CONSTANT_2:.*]] = arith.constant dense<0.000000e+00> : tensor<f64>
// CHECK-NEXT:    %[[NEGF_1:.*]] = arith.negf %[[REDUCE_0]]#0 : tensor<f64>
// CHECK-NEXT:    %[[NEGF_2:.*]] = arith.negf %[[REDUCE_0]]#1 : tensor<f64>
// CHECK-NEXT:    %[[ADDF_8:.*]] = arith.addf %arg2, %[[NEGF_1]] : tensor<f64>
// CHECK-NEXT:    %[[SUBF_12:.*]] = arith.subf %[[ADDF_8]], %[[NEGF_1]] : tensor<f64>
// CHECK-NEXT:    %[[SUBF_13:.*]] = arith.subf %[[ADDF_8]], %[[SUBF_12]] : tensor<f64>
// CHECK-NEXT:    %[[SUBF_14:.*]] = arith.subf %arg2, %[[SUBF_12]] : tensor<f64>
// CHECK-NEXT:    %[[SUBF_15:.*]] = arith.subf %[[NEGF_1]], %[[SUBF_13]] : tensor<f64>
// CHECK-NEXT:    %[[ADDF_9:.*]] = arith.addf %[[SUBF_14]], %[[SUBF_15]] : tensor<f64>
// CHECK-NEXT:    %[[ADDF_10:.*]] = arith.addf %[[CONSTANT_2]], %[[NEGF_2]] : tensor<f64>
// CHECK-NEXT:    %[[SUBF_16:.*]] = arith.subf %[[ADDF_10]], %[[NEGF_2]] : tensor<f64>
// CHECK-NEXT:    %[[SUBF_17:.*]] = arith.subf %[[ADDF_10]], %[[SUBF_16]] : tensor<f64>
// CHECK-NEXT:    %[[SUBF_18:.*]] = arith.subf %[[CONSTANT_2]], %[[SUBF_16]] : tensor<f64>
// CHECK-NEXT:    %[[SUBF_19:.*]] = arith.subf %[[NEGF_2]], %[[SUBF_17]] : tensor<f64>
// CHECK-NEXT:    %[[ADDF_11:.*]] = arith.addf %[[SUBF_18]], %[[SUBF_19]] : tensor<f64>
// CHECK-NEXT:    %[[ADDF_12:.*]] = arith.addf %[[ADDF_8]], %[[ADDF_10]] : tensor<f64>
// CHECK-NEXT:    %[[SUBF_20:.*]] = arith.subf %[[ADDF_12]], %[[ADDF_8]] : tensor<f64>
// CHECK-NEXT:    %[[SUBF_21:.*]] = arith.subf %[[ADDF_10]], %[[SUBF_20]] : tensor<f64>
// CHECK-NEXT:    %[[ADDF_13:.*]] = arith.addf %[[ADDF_9]], %[[ADDF_11]] : tensor<f64>
// CHECK-NEXT:    %[[ADDF_14:.*]] = arith.addf %[[ADDF_13]], %[[SUBF_21]] : tensor<f64>
// CHECK-NEXT:    %[[ADDF_15:.*]] = arith.addf %[[ADDF_12]], %[[ADDF_14]] : tensor<f64>
// CHECK-NEXT:    %[[SUBF_22:.*]] = arith.subf %[[ADDF_15]], %[[ADDF_12]] : tensor<f64>
// CHECK-NEXT:    %[[SUBF_23:.*]] = arith.subf %[[ADDF_14]], %[[SUBF_22]] : tensor<f64>
// CHECK-NEXT:    %[[ADDF_16:.*]] = arith.addf %[[ADDF_15]], %[[SUBF_23]] : tensor<f64>
// CHECK-NEXT:    return %[[ADDF_16]] : tensor<f64>
func.func @exact_dot(%a: tensor<8xf64>, %b: tensor<8xf64>, %c: tensor<f64>) -> tensor<f64> {
  %zero = arith.constant dense<0.0> : tensor<f64>
  %p = arith.mulf %a, %b : tensor<8xf64>
  %s = linalg.reduce ins(%p : tensor<8xf64>) outs(%zero : tensor<f64>) dimensions = [0]
    (%e: f64, %acc: f64) {
      %t = arith.addf %e, %acc : f64
      linalg.yield %t : f64
    }
  %d = arith.subf %c, %s : tensor<f64>
  return %d : tensor<f64>
}

// A rule unit's choice must name its rule.
// WRONG: poseidon-rewrite: choices {{.*}}rules-wrong.json: difference/r0: cannot build merge-sums: the candidates here are wide-accumulator, wide-through, wide-accumulator-2xf32, wide-through-2xf32, wide-accumulator-3xf32, wide-through-3xf32, wide-accumulator-2xf64, wide-through-2xf64
