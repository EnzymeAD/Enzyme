// REQUIRES: poseidon-mlir
// RUN: %poseidon_mlir_opt \
// RUN:   --poseidon-rewrite="choice=measured precision-units=true choices=%S/Inputs/precision-pairs.json" \
// RUN:   %s | FileCheck %s

// A unit in pairs of f32: each input split into its rounding to f32 and the
// rounding of the rest, the ops on pairs, and each output the sum of its pair
// in f64 where the op was.

// CHECK-LABEL: func.func @pairs
// CHECK:         %[[XHI:.*]] = arith.truncf %arg0 : tensor<4xf64> to tensor<4xf32>
// CHECK:         %[[XHI64:.*]] = arith.extf %[[XHI]] : tensor<4xf32> to tensor<4xf64>
// CHECK:         %[[XREST:.*]] = arith.subf %arg0, %[[XHI64]] : tensor<4xf64>
// CHECK:         %[[XLO:.*]] = arith.truncf %[[XREST]] : tensor<4xf64> to tensor<4xf32>
// CHECK:         %[[YHI:.*]] = arith.truncf %arg1 : tensor<4xf64> to tensor<4xf32>
// CHECK:         %[[P:.*]] = arith.mulf %[[XHI]], %[[YHI]] : tensor<4xf32>
// CHECK:         %[[NP:.*]] = arith.negf %[[P]] : tensor<4xf32>
// CHECK:         %[[E:.*]] = math.fma %[[XHI]], %[[YHI]], %[[NP]] : tensor<4xf32>
// CHECK:         %[[Q:.*]] = arith.divf %[[HI:.*]], %[[YHI]] : tensor<4xf32>
// CHECK:         %[[Q1:.*]] = arith.divf %{{.*}}, %[[YHI]] : tensor<4xf32>
// CHECK:         %[[QHI:.*]] = arith.addf %[[Q]], %[[Q1]] : tensor<4xf32>
// CHECK:         %[[OUTLO:.*]] = arith.extf %{{.*}} : tensor<4xf32> to tensor<4xf64>
// CHECK:         %[[OUTHI:.*]] = arith.extf %{{.*}} : tensor<4xf32> to tensor<4xf64>
// CHECK:         %[[OUT:.*]] = arith.addf %[[OUTHI]], %[[OUTLO]] : tensor<4xf64>
// CHECK-NEXT:    return %[[OUT]] : tensor<4xf64>
func.func @pairs(%x: tensor<4xf64>, %y: tensor<4xf64>) -> tensor<4xf64> {
  %0 = arith.mulf %x, %y : tensor<4xf64>
  %1 = arith.divf %0, %y : tensor<4xf64>
  %2 = arith.subf %1, %x : tensor<4xf64>
  return %2 : tensor<4xf64>
}
