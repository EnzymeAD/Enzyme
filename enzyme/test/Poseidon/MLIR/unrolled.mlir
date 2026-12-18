// REQUIRES: poseidon-mlir
// RUN: rm -rf %t && %poseidon_mlir_opt \
// RUN:   --poseidon-rewrite="choice=measured candidates=%t" %s -o /dev/null
// RUN: FileCheck %s --check-prefix=EIGHT < %t/eight.json
// RUN: not ls %t/seven.json
// RUN: rm -rf %t && %poseidon_mlir_opt \
// RUN:   --poseidon-rewrite="choice=measured candidates=%t unrolled-sum-min-terms=4" %s -o /dev/null
// RUN: FileCheck %s --check-prefix=SEVEN < %t/seven.json
// RUN: FileCheck %s --check-prefix=WEIGHTED < %t/weighted.json
// RUN: %poseidon_mlir_opt \
// RUN:   --poseidon-rewrite="choice=measured unrolled-sum-min-terms=4 choices=%S/Inputs/unrolled-choices.json" \
// RUN:   %s 2>%t/remarks | FileCheck %s
// RUN: FileCheck %s --check-prefix=REMARK < %t/remarks

// A tree of add and subtract ops with unrolled-sum-min-terms terms or more,
// 8 by default, is a sum unit over its terms, of which Herbie estimates
// nothing: accumulated in f64 and rounded at once (wide-accumulator) or,
// where an add or subtract also consumes it, after them (wide-through).
// EIGHT: {"eight/r0":{"candidates":[{"cost":null,"error":null,"expr":"wide-accumulator"}],"start":null}}
// SEVEN: {"seven/r0":{"candidates":[{"cost":null,"error":null,"expr":"wide-accumulator"}],"start":null}}
// WEIGHTED: {"weighted/r0":{"candidates":[{"cost":null,"error":null,"expr":"wide-accumulator"},{"cost":null,"error":null,"expr":"wide-through"}],"start":null}}

// The tree is computed again in f64, with its own adds and subtracts, and
// rounded once.
// CHECK-LABEL: func.func @eight
// CHECK-NEXT:    %[[A:.*]] = arith.extf %arg0 : tensor<4xf32> to tensor<4xf64>
// CHECK-NEXT:    %[[B:.*]] = arith.extf %arg1 : tensor<4xf32> to tensor<4xf64>
// CHECK-NEXT:    %[[S0:.*]] = arith.addf %[[A]], %[[B]] : tensor<4xf64>
// CHECK-NEXT:    %[[C:.*]] = arith.extf %arg2 : tensor<4xf32> to tensor<4xf64>
// CHECK-NEXT:    %[[S1:.*]] = arith.subf %[[S0]], %[[C]] : tensor<4xf64>
// CHECK-NEXT:    %[[D:.*]] = arith.extf %arg3 : tensor<4xf32> to tensor<4xf64>
// CHECK-NEXT:    %[[S2:.*]] = arith.addf %[[S1]], %[[D]] : tensor<4xf64>
// CHECK-NEXT:    %[[E:.*]] = arith.extf %arg4 : tensor<4xf32> to tensor<4xf64>
// CHECK-NEXT:    %[[F:.*]] = arith.extf %arg5 : tensor<4xf32> to tensor<4xf64>
// CHECK-NEXT:    %[[S3:.*]] = arith.subf %[[E]], %[[F]] : tensor<4xf64>
// CHECK-NEXT:    %[[S4:.*]] = arith.addf %[[S2]], %[[S3]] : tensor<4xf64>
// CHECK-NEXT:    %[[G:.*]] = arith.extf %arg6 : tensor<4xf32> to tensor<4xf64>
// CHECK-NEXT:    %[[S5:.*]] = arith.subf %[[S4]], %[[G]] : tensor<4xf64>
// CHECK-NEXT:    %[[H:.*]] = arith.extf %arg7 : tensor<4xf32> to tensor<4xf64>
// CHECK-NEXT:    %[[S6:.*]] = arith.addf %[[S5]], %[[H]] : tensor<4xf64>
// CHECK-NEXT:    %[[N:.*]] = arith.truncf %[[S6]] : tensor<4xf64> to tensor<4xf32>
// CHECK-NEXT:    return %[[N]]
func.func @eight(%a: tensor<4xf32>, %b: tensor<4xf32>, %c: tensor<4xf32>, %d: tensor<4xf32>,
                 %e: tensor<4xf32>, %f: tensor<4xf32>, %g: tensor<4xf32>, %h: tensor<4xf32>) -> tensor<4xf32> {
  %0 = arith.addf %a, %b : tensor<4xf32>
  %1 = arith.subf %0, %c : tensor<4xf32>
  %2 = arith.addf %1, %d : tensor<4xf32>
  %3 = arith.subf %e, %f : tensor<4xf32>
  %4 = arith.addf %2, %3 : tensor<4xf32>
  %5 = arith.subf %4, %g : tensor<4xf32>
  %6 = arith.addf %5, %h : tensor<4xf32>
  return %6 : tensor<4xf32>
}

// Seven terms, two of them the same value, converted once; an add whose
// result is also used elsewhere is a term, not part of the tree.
// CHECK-LABEL: func.func @seven
// CHECK-NEXT:    %[[AB:.*]] = arith.addf %arg0, %arg1 : tensor<4xf32>
// CHECK-NEXT:    %[[WAB:.*]] = arith.extf %[[AB]] : tensor<4xf32> to tensor<4xf64>
// CHECK-NEXT:    %[[C:.*]] = arith.extf %arg2 : tensor<4xf32> to tensor<4xf64>
// CHECK-NEXT:    %[[S0:.*]] = arith.addf %[[WAB]], %[[C]] : tensor<4xf64>
// CHECK-NEXT:    %[[S1:.*]] = arith.addf %[[S0]], %[[C]] : tensor<4xf64>
// CHECK-NEXT:    %[[D:.*]] = arith.extf %arg3 : tensor<4xf32> to tensor<4xf64>
// CHECK-NEXT:    %[[A:.*]] = arith.extf %arg0 : tensor<4xf32> to tensor<4xf64>
// CHECK-NEXT:    %[[S2:.*]] = arith.addf %[[D]], %[[A]] : tensor<4xf64>
// CHECK-NEXT:    %[[S3:.*]] = arith.addf %[[S1]], %[[S2]] : tensor<4xf64>
// CHECK-NEXT:    %[[B:.*]] = arith.extf %arg1 : tensor<4xf32> to tensor<4xf64>
// CHECK-NEXT:    %[[S4:.*]] = arith.subf %[[S3]], %[[B]] : tensor<4xf64>
// CHECK-NEXT:    %[[S5:.*]] = arith.addf %[[S4]], %[[D]] : tensor<4xf64>
// CHECK-NEXT:    %[[N:.*]] = arith.truncf %[[S5]] : tensor<4xf64> to tensor<4xf32>
// CHECK-NEXT:    %[[M:.*]] = arith.mulf %[[AB]], %arg3 : tensor<4xf32>
// CHECK-NEXT:    return %[[N]], %[[M]]
func.func @seven(%a: tensor<4xf32>, %b: tensor<4xf32>, %c: tensor<4xf32>, %d: tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>) {
  %shared = arith.addf %a, %b : tensor<4xf32>
  %0 = arith.addf %shared, %c : tensor<4xf32>
  %1 = arith.addf %0, %c : tensor<4xf32>
  %2 = arith.addf %d, %a : tensor<4xf32>
  %3 = arith.addf %1, %2 : tensor<4xf32>
  %4 = arith.subf %3, %b : tensor<4xf32>
  %5 = arith.addf %4, %d : tensor<4xf32>
  %m = arith.mulf %shared, %d : tensor<4xf32>
  return %5, %m : tensor<4xf32>, tensor<4xf32>
}

// A term that is a product used only there is multiplied in f64; the add
// that also consumes the sum is computed in f64 too (wide-through), and the
// multiply reads the sum rounded.
// CHECK-LABEL: func.func @weighted
// CHECK-NEXT:    %[[W0:.*]] = arith.extf %arg0 : tensor<4xf32> to tensor<4xf64>
// CHECK-NEXT:    %[[X0:.*]] = arith.extf %arg1 : tensor<4xf32> to tensor<4xf64>
// CHECK-NEXT:    %[[P0:.*]] = arith.mulf %[[W0]], %[[X0]] : tensor<4xf64>
// CHECK-NEXT:    %[[X1:.*]] = arith.extf %arg2 : tensor<4xf32> to tensor<4xf64>
// CHECK-NEXT:    %[[P1:.*]] = arith.mulf %[[W0]], %[[X1]] : tensor<4xf64>
// CHECK-NEXT:    %[[S0:.*]] = arith.addf %[[P0]], %[[P1]] : tensor<4xf64>
// CHECK-NEXT:    %[[W1:.*]] = arith.extf %arg3 : tensor<4xf32> to tensor<4xf64>
// CHECK-NEXT:    %[[P2:.*]] = arith.mulf %[[W1]], %[[X0]] : tensor<4xf64>
// CHECK-NEXT:    %[[P3:.*]] = arith.mulf %[[W1]], %[[X1]] : tensor<4xf64>
// CHECK-NEXT:    %[[S1:.*]] = arith.addf %[[P2]], %[[P3]] : tensor<4xf64>
// CHECK-NEXT:    %[[S:.*]] = arith.subf %[[S0]], %[[S1]] : tensor<4xf64>
// CHECK-NEXT:    %[[SN:.*]] = arith.truncf %[[S]] : tensor<4xf64> to tensor<4xf32>
// CHECK-NEXT:    %[[C:.*]] = arith.extf %arg4 : tensor<4xf32> to tensor<4xf64>
// CHECK-NEXT:    %[[T:.*]] = arith.addf %[[S]], %[[C]] : tensor<4xf64>
// CHECK-NEXT:    %[[TN:.*]] = arith.truncf %[[T]] : tensor<4xf64> to tensor<4xf32>
// CHECK-NEXT:    %[[U:.*]] = arith.mulf %[[SN]], %arg4 : tensor<4xf32>
// CHECK-NEXT:    return %[[TN]], %[[U]]
func.func @weighted(%w0: tensor<4xf32>, %x0: tensor<4xf32>, %x1: tensor<4xf32>, %w1: tensor<4xf32>, %c: tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>) {
  %p0 = arith.mulf %w0, %x0 : tensor<4xf32>
  %p1 = arith.mulf %w0, %x1 : tensor<4xf32>
  %p2 = arith.mulf %w1, %x0 : tensor<4xf32>
  %p3 = arith.mulf %w1, %x1 : tensor<4xf32>
  %s0 = arith.addf %p0, %p1 : tensor<4xf32>
  %s1 = arith.addf %p2, %p3 : tensor<4xf32>
  %s = arith.subf %s0, %s1 : tensor<4xf32>
  %t = arith.addf %s, %c : tensor<4xf32>
  %u = arith.mulf %s, %c : tensor<4xf32>
  return %t, %u : tensor<4xf32>, tensor<4xf32>
}

// The same ops are a core too. Both chosen, the core's rewrite takes the
// sum's uses, and what the rule built is erased, with a remark.
// CHECK-LABEL: func.func @core_root
// CHECK-NEXT:    %[[L:.*]] = arith.addf %arg0, %arg1 : tensor<4xf32>
// CHECK-NEXT:    %[[R:.*]] = arith.addf %arg2, %arg3 : tensor<4xf32>
// CHECK-NEXT:    %[[S:.*]] = arith.addf %[[L]], %[[R]] : tensor<4xf32>
// CHECK-NEXT:    return %[[S]]
// REMARK: remark: poseidon-rewrite: core_root/r0: wide-accumulator not applied: another chosen rewrite replaces it
func.func @core_root(%a: tensor<4xf32>, %b: tensor<4xf32>, %c: tensor<4xf32>, %d: tensor<4xf32>) -> tensor<4xf32> {
  %0 = arith.addf %a, %b : tensor<4xf32>
  %1 = arith.addf %0, %c : tensor<4xf32>
  %2 = arith.addf %1, %d : tensor<4xf32>
  return %2 : tensor<4xf32>
}

// Here the core's output is the product of the sum with itself: its rewrite
// leaves the sum unused, and the rule is not applied either.
// CHECK-LABEL: func.func @core_below
// CHECK-NEXT:    %[[L:.*]] = arith.addf %arg0, %arg1 : tensor<4xf32>
// CHECK-NEXT:    %[[R:.*]] = arith.addf %arg2, %arg3 : tensor<4xf32>
// CHECK-NEXT:    %[[S:.*]] = arith.addf %[[L]], %[[R]] : tensor<4xf32>
// CHECK-NEXT:    %[[L2:.*]] = arith.addf %arg0, %arg1 : tensor<4xf32>
// CHECK-NEXT:    %[[R2:.*]] = arith.addf %arg2, %arg3 : tensor<4xf32>
// CHECK-NEXT:    %[[S2:.*]] = arith.addf %[[L2]], %[[R2]] : tensor<4xf32>
// CHECK-NEXT:    %[[P:.*]] = arith.mulf %[[S]], %[[S2]] : tensor<4xf32>
// CHECK-NEXT:    return %[[P]]
// REMARK: remark: poseidon-rewrite: core_below/r0: wide-accumulator not applied: another chosen rewrite replaces it
// REMARK-NOT: not applied
func.func @core_below(%a: tensor<4xf32>, %b: tensor<4xf32>, %c: tensor<4xf32>, %d: tensor<4xf32>) -> tensor<4xf32> {
  %0 = arith.addf %a, %b : tensor<4xf32>
  %1 = arith.addf %0, %c : tensor<4xf32>
  %2 = arith.addf %1, %d : tensor<4xf32>
  %3 = arith.mulf %2, %2 : tensor<4xf32>
  return %3 : tensor<4xf32>
}
