// REQUIRES: poseidon-mlir
// RUN: rm -rf %t && %poseidon_mlir_opt \
// RUN:   --poseidon-rewrite="choice=measured precision-units=true candidates=%t" \
// RUN:   %s | FileCheck %s --check-prefix=SAME
// RUN: FileCheck %s --check-prefix=CANDIDATES < %t/carried.json
// RUN: %poseidon_mlir_opt \
// RUN:   --poseidon-rewrite="choice=measured precision-units=true choices=%S/Inputs/precision-all.json" \
// RUN:   %s | FileCheck %s --check-prefix=ALL
// RUN: %poseidon_mlir_opt \
// RUN:   --poseidon-rewrite="choice=measured precision-units=true choices=%S/Inputs/precision-first.json" \
// RUN:   %s | FileCheck %s --check-prefix=FIRST

// Each chain of f64 ops, single ops included, is a precision unit with the
// candidate f32, and f32x2 where pairs of f32 can compute its ops, listed in
// candidates with its ops by operator, their number, whether it feeds a
// result and the location of its first op; without choices nothing changes.
// SAME-LABEL: func.func @carried
// SAME-NEXT:    arith.constant dense<1.000000e-01> : tensor<8xf64>
// SAME-NEXT:    arith.mulf %arg0, %{{.*}} : tensor<8xf64>
// CANDIDATES: {"carried/c0":{"candidates":[{"cost":null,"error":null,"expr":"f32"},{"cost":null,"error":null,"expr":"f32x2"}],"kinds":{"*/2":1,"+/2":1},"loc":"loc(\"{{.*}}precision.mlir\":{{[0-9]+}}:8)","ops":2,"result":true,"start":null},"carried/c1":{"candidates":[{"cost":null,"error":null,"expr":"f32"}],"kinds":{"sqrt/1":1},"loc":"loc(\"{{.*}}precision.mlir\":{{[0-9]+}}:8)","ops":1,"result":true,"start":null}}

// Both units in f32: the argument is converted once, the chain's constant is
// rounded, the select and the slice carry f32 (0 is exact in f32), and each
// result is converted back.
// ALL-LABEL: func.func @carried
// ALL-NEXT:    %[[X:.*]] = arith.truncf %arg0 : tensor<8xf64> to tensor<8xf32>
// ALL-NEXT:    %[[C:.*]] = arith.constant dense<1.000000e-01> : tensor<8xf32>
// ALL-NEXT:    %[[MUL:.*]] = arith.mulf %[[X]], %[[C]] : tensor<8xf32>
// ALL-NEXT:    %[[ADD:.*]] = arith.addf %[[MUL]], %[[X]] : tensor<8xf32>
// ALL-NEXT:    %[[ADD64:.*]] = arith.extf %[[ADD]] : tensor<8xf32> to tensor<8xf64>
// ALL-NEXT:    %[[Z:.*]] = arith.constant dense<0.000000e+00> : tensor<8xf32>
// ALL-NEXT:    %[[SEL:.*]] = arith.select %arg1, %[[ADD]], %[[Z]] : tensor<8xi1>, tensor<8xf32>
// ALL-NEXT:    %[[SLICE:.*]] = tensor.extract_slice %[[SEL]][0] [4] [1] : tensor<8xf32> to tensor<4xf32>
// ALL-NEXT:    %[[SQRT:.*]] = math.sqrt %[[SLICE]] : tensor<4xf32>
// ALL-NEXT:    %[[SQRT64:.*]] = arith.extf %[[SQRT]] : tensor<4xf32> to tensor<4xf64>
// ALL-NEXT:    return %[[SQRT64]], %[[ADD64]] : tensor<4xf64>, tensor<8xf64>

// The first unit only: the slice carries f32, and the second unit reads it
// converted after the slice.
// FIRST-LABEL: func.func @carried
// FIRST:         %[[SEL:.*]] = arith.select %arg1, %{{.*}}, %{{.*}} : tensor<8xi1>, tensor<8xf32>
// FIRST-NEXT:    %[[SLICE:.*]] = tensor.extract_slice %[[SEL]][0] [4] [1] : tensor<8xf32> to tensor<4xf32>
// FIRST-NEXT:    %[[SLICE64:.*]] = arith.extf %[[SLICE]] : tensor<4xf32> to tensor<4xf64>
// FIRST-NEXT:    %[[SQRT:.*]] = math.sqrt %[[SLICE64]] : tensor<4xf64>
// FIRST-NEXT:    return %[[SQRT]], %{{.*}} : tensor<4xf64>, tensor<8xf64>
func.func @carried(%x: tensor<8xf64>, %m: tensor<8xi1>) -> (tensor<4xf64>, tensor<8xf64>) {
  %c = arith.constant dense<0.1> : tensor<8xf64>
  %0 = arith.mulf %x, %c : tensor<8xf64>
  %1 = arith.addf %0, %x : tensor<8xf64>
  %z = arith.constant dense<0.0> : tensor<8xf64>
  %2 = arith.select %m, %1, %z : tensor<8xi1>, tensor<8xf64>
  %3 = tensor.extract_slice %2[0] [4] [1] : tensor<8xf64> to tensor<4xf64>
  %4 = math.sqrt %3 : tensor<4xf64>
  return %4, %1 : tensor<4xf64>, tensor<8xf64>
}

// A select of a constant that f32 does not hold exactly keeps f64, so its
// f32 operand is converted; a comparison of two f32 values compares in f32,
// and of an f32 and an f64 value in f64, reading the conversion the select
// already reads.
// ALL-LABEL: func.func @inexact
// ALL-NEXT:    %[[Y:.*]] = arith.truncf %arg1 : tensor<8xf64> to tensor<8xf32>
// ALL-NEXT:    %[[X:.*]] = arith.truncf %arg0 : tensor<8xf64> to tensor<8xf32>
// ALL-NEXT:    %[[C:.*]] = arith.constant dense<1.000000e-01> : tensor<8xf64>
// ALL-NEXT:    %[[EXP:.*]] = math.exp %[[X]] : tensor<8xf32>
// ALL-NEXT:    %[[EXP64:.*]] = arith.extf %[[EXP]] : tensor<8xf32> to tensor<8xf64>
// ALL-NEXT:    %[[SEL:.*]] = arith.select %arg2, %[[EXP64]], %[[C]] : tensor<8xi1>, tensor<8xf64>
// ALL-NEXT:    %[[SEL32:.*]] = arith.truncf %[[SEL]] : tensor<8xf64> to tensor<8xf32>
// ALL-NEXT:    %[[LOG:.*]] = math.log %[[SEL32]] : tensor<8xf32>
// ALL-NEXT:    %[[LOG64:.*]] = arith.extf %[[LOG]] : tensor<8xf32> to tensor<8xf64>
// ALL-NEXT:    %[[LOGY:.*]] = math.log %[[Y]] : tensor<8xf32>
// ALL-NEXT:    %[[LT:.*]] = arith.cmpf olt, %[[EXP]], %[[LOGY]] : tensor<8xf32>
// ALL-NEXT:    return %[[LOG64]], %[[LT]] : tensor<8xf64>, tensor<8xi1>

// FIRST-LABEL: func.func @inexact
// FIRST:         %[[EXP:.*]] = math.exp %{{.*}} : tensor<8xf32>
// FIRST-NEXT:    %[[EXP64:.*]] = arith.extf %[[EXP]] : tensor<8xf32> to tensor<8xf64>
// FIRST:         %[[LOGY:.*]] = math.log %arg1 : tensor<8xf64>
// FIRST-NEXT:    arith.cmpf olt, %[[EXP64]], %[[LOGY]] : tensor<8xf64>
func.func @inexact(%x: tensor<8xf64>, %y: tensor<8xf64>, %m: tensor<8xi1>) -> (tensor<8xf64>, tensor<8xi1>) {
  %c = arith.constant dense<0.1> : tensor<8xf64>
  %0 = math.exp %x : tensor<8xf64>
  %1 = arith.select %m, %0, %c : tensor<8xi1>, tensor<8xf64>
  %2 = math.log %1 : tensor<8xf64>
  %3 = math.log %y : tensor<8xf64>
  %4 = arith.cmpf olt, %0, %3 : tensor<8xf64>
  return %2, %4 : tensor<8xf64>, tensor<8xi1>
}
