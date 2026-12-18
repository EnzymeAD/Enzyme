// REQUIRES: poseidon-mlir
// RUN: rm -rf %t && %poseidon_mlir_opt \
// RUN:   --poseidon-rewrite="choice=measured candidates=%t" %s -o /dev/null
// RUN: FileCheck %s --check-prefix=DIFFERENCE < %t/difference.json
// RUN: FileCheck %s --check-prefix=WIDENED < %t/widened.json
// RUN: FileCheck %s --check-prefix=ROWNORMS < %t/row_norms.json
// RUN: not ls %t/unmatched.json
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
// one sum of the difference (merge-sums), also in f64 (merge-sums-wide). A
// function without a match gets no file.
// DIFFERENCE: {"difference/r0":{"candidates":[{"cost":null,"error":null,"expr":"wide-accumulator"},{"cost":null,"error":null,"expr":"wide-through"}],"start":null},"difference/r1":{"candidates":[{"cost":null,"error":null,"expr":"wide-accumulator"},{"cost":null,"error":null,"expr":"wide-through"}],"start":null},"difference/r2":{"candidates":[{"cost":null,"error":null,"expr":"merge-sums"},{"cost":null,"error":null,"expr":"merge-sums-wide"}],"start":null}}
// A sum that no add or subtract consumes has no wide-through.
// WIDENED: {"widened/r0":{"candidates":[{"cost":null,"error":null,"expr":"wide-accumulator"}],"start":null}}
// ROWNORMS: {"row_norms/r0":{"candidates":[{"cost":null,"error":null,"expr":"scaled-norm"}],"start":null}}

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

// A sum of sums too, here over one of two dimensions; f64 has no wider type.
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

// A rule unit's choice must name its rule.
// WRONG: poseidon-rewrite: choices {{.*}}rules-wrong.json: difference/r0: cannot build merge-sums: the candidates here are wide-accumulator, wide-through
