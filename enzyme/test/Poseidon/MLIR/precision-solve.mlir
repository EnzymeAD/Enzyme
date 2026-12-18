// REQUIRES: poseidon-mlir
// RUN: rm -rf %t && %poseidon_mlir_opt \
// RUN:   --poseidon-rewrite="choice=solve precision-units=true profile=%S/Inputs/precision-profile.json cost-model=%S/Inputs/precision-cost.csv tolerance=1e-6 error-sum=linear pairs=true frontier=%t" \
// RUN:   %s | FileCheck %s --check-prefix=FIRST
// RUN: FileCheck %s --check-prefix=FRONTIER < %t/carried.json
// RUN: %poseidon_mlir_opt \
// RUN:   --poseidon-rewrite="choice=solve precision-units=true profile=%S/Inputs/precision-profile.json cost-model=%S/Inputs/precision-cost.csv tolerance=2e-6 solver=pruned" \
// RUN:   %s | FileCheck %s --check-prefix=BOTH
// RUN: %poseidon_mlir_opt \
// RUN:   --poseidon-rewrite="choice=solve precision-units=true profile=%S/Inputs/precision-profile.json cost-model=%S/Inputs/precision-cost.csv tolerance=1e-7" \
// RUN:   %s | FileCheck %s --check-prefix=NONE
// RUN: rm -rf %t && %poseidon_mlir_opt \
// RUN:   --poseidon-rewrite="choice=solve precision-units=true profile=%S/Inputs/precision-profile.json cost-model=%S/Inputs/precision-cost.csv tolerance=1e-6 precision-error=coarse pairs=true frontier=%t" \
// RUN:   %s -o /dev/null
// RUN: FileCheck %s --check-prefix=COARSE < %t/carried.json
// RUN: rm -rf %t && %poseidon_mlir_opt \
// RUN:   --poseidon-rewrite="choice=solve precision-units=true profile=%S/Inputs/precision-profile.json cost-model=%S/Inputs/precision-cost.csv tolerance=1e-6 error-sum=linear unit-costs=%S/Inputs/precision-unit-costs.json frontier=%t" \
// RUN:   %s | FileCheck %s --check-prefix=GIVEN
// RUN: FileCheck %s --check-prefix=GIVEN-FRONTIER < %t/carried.json
// RUN: rm -rf %t && %poseidon_mlir_opt \
// RUN:   --poseidon-rewrite="choice=solve precision-units=true profile=%S/Inputs/precision-profile.json cost-model=%S/Inputs/precision-cost.csv tolerance=1e-6 frontier=%t" \
// RUN:   %s | FileCheck %s --check-prefix=BOTH
// RUN: FileCheck %s --check-prefix=RSS < %t/carried.json
// RUN: rm -rf %t && %poseidon_mlir_opt \
// RUN:   --poseidon-rewrite="choice=solve precision-units=true profile=%S/Inputs/precision-profile-projected.json cost-model=%S/Inputs/precision-cost.csv tolerance=1e-6 precision-error=projected pairs=true frontier=%t" \
// RUN:   %s -o /dev/null
// RUN: FileCheck %s --check-prefix=PROJECTED < %t/carried.json
// RUN: not %poseidon_mlir_opt \
// RUN:   --poseidon-rewrite="choice=solve precision-units=true profile=%S/Inputs/precision-profile.json cost-model=%S/Inputs/precision-cost.csv tolerance=1e-6 precision-error=projected" \
// RUN:   %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=UNPROJECTED

// The profile gives c0 an error of 2^-20 and c1 of 2^-23. In f32 an op costs
// 1 instead of 8 per element and a conversion 1: c0 alone saves 2 * 8 * 7 and
// converts x and its result back, and the slice it carries for c1 (20
// elements); c1 alone saves 4 * 7 and converts its operand and result (8);
// both convert x and the two results (20). With pairs, in pairs of f32, c0's error is
// 2^-40 and its cost 30 ops per element (10 for the product, 20 for the sum),
// 11 to split x and 10 to sum the result per element, less 2 * 8 in f64: 280.
// FRONTIER: {"cost_model":"{{.*}}precision-cost.csv","frontier":[
// FRONTIER-SAME: {"choices":{"carried/c0":"f32","carried/c1":"f32"},"cost":-120,"error":1.0728836059570312e-06,"solver_cost":-120},
// FRONTIER-SAME: {"choices":{"carried/c0":"f32"},"cost":-92,"error":9.5367431640625e-07,"solver_cost":-92},
// FRONTIER-SAME: {"choices":{"carried/c1":"f32"},"cost":-20,"error":1.1920928955078125e-07,"solver_cost":-20},
// FRONTIER-SAME: {"choices":{},"cost":0,"error":0,"solver_cost":0}],
// FRONTIER-SAME: "function":"carried","unit_cost":160,"units":{
// FRONTIER-SAME: "carried/c0":{"cost":-112,"cost_f32x2":280,"error":9.5367431640625e-07,"error_f32x2":9.0949470177292824e-13,"kinds":{"fadd":1,"fmul":1},"loc":"loc(\"{{.*}}precision-solve.mlir\":{{[0-9]+}}:8)","nonfinite_adjoint":0,"ops":2,"outputs":[{"loc":"loc(\"{{.*}}precision-solve.mlir\":{{[0-9]+}}:8)","ops":2}],"result":true},
// FRONTIER-SAME: "carried/c1":{"cost":-28,"cost_f32x2":null,"error":1.1920928955078125e-07,"error_f32x2":null,"kinds":{"sqrt":1},"loc":"loc(\"{{.*}}precision-solve.mlir\":{{[0-9]+}}:8)","nonfinite_adjoint":0,"ops":1,"outputs":[{"loc":"loc(\"{{.*}}precision-solve.mlir\":{{[0-9]+}}:8)","ops":1}],"result":true}}}

// By default the errors combine as the root of the sum of their squares,
// 2^-20 sqrt(1 + 2^-6) for both, within 1e-6.
// RSS: "frontier":[{"choices":{"carried/c0":"f32","carried/c1":"f32"},"cost":-120,"error":9.610960183499514e-07,

// Projected: the square root of MeanSqSignedErr, 2^-30 and in pairs 2^-50
// for c0, 2^-25 for c1.
// PROJECTED: "units":{"carried/c0":{"cost":-112,"cost_f32x2":280,"error":9.3132257461547852e-10,"error_f32x2":8.8817841970012523e-16,
// PROJECTED-SAME: "carried/c1":{"cost":-28,"cost_f32x2":null,"error":2.9802322387695312e-08,"error_f32x2":null,
// UNPROJECTED: poseidon-rewrite: profile has no MeanSqSignedErr of carried/c0

// Coarse: 2^-24, in pairs 2^-48, times the greatest value and adjoint, 2 and
// 1/2, times the square root of the elements of the outputs.
// COARSE: "units":{"carried/c0":{"cost":-112,"cost_f32x2":280,"error":1.6858739404357614e-07,"error_f32x2":1.0048591735576161e-14,
// COARSE-SAME: "carried/c1":{"cost":-28,"cost_f32x2":null,"error":1.1920928955078125e-07,"error_f32x2":null,

// With unit-costs, c1's f32 candidate costs -200 instead of the table's -28,
// and it alone is cheaper than c0 alone.
// GIVEN-FRONTIER: "frontier":[{"choices":{"carried/c0":"f32","carried/c1":"f32"},"cost":-292,
// GIVEN-FRONTIER-SAME: {"choices":{"carried/c1":"f32"},"cost":-192,"error":1.1920928955078125e-07,
// GIVEN-FRONTIER-SAME: "carried/c1":{"cost":-200,
// GIVEN-LABEL: func.func @carried
// GIVEN:         arith.mulf %{{.*}}, %{{.*}} : tensor<8xf64>
// GIVEN:         math.sqrt %{{.*}} : tensor<4xf32>

// FIRST-LABEL: func.func @carried
// FIRST:         arith.mulf %{{.*}}, %{{.*}} : tensor<8xf32>
// FIRST:         tensor.extract_slice %{{.*}}[0] [4] [1] : tensor<8xf32> to tensor<4xf32>
// FIRST:         math.sqrt %{{.*}} : tensor<4xf64>

// BOTH-LABEL: func.func @carried
// BOTH:         arith.mulf %{{.*}}, %{{.*}} : tensor<8xf32>
// BOTH:         math.sqrt %{{.*}} : tensor<4xf32>

// NONE-LABEL: func.func @carried
// NONE-NOT:     f32
// NONE:         return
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
