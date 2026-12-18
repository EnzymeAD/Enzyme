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
// where an add or subtract also consumes it, after them (wide-through), and
// both in limbs.
// EIGHT: {"eight/r0":{"candidates":[{"cost":null,"error":null,"expr":"wide-accumulator"},{"cost":null,"error":null,"expr":"wide-accumulator-2xf32"},{"cost":null,"error":null,"expr":"wide-accumulator-3xf32"},{"cost":null,"error":null,"expr":"wide-accumulator-2xf64"}],"start":null}}
// SEVEN: {"seven/r0":{"candidates":[{"cost":null,"error":null,"expr":"wide-accumulator"},{"cost":null,"error":null,"expr":"wide-accumulator-2xf32"},{"cost":null,"error":null,"expr":"wide-accumulator-3xf32"},{"cost":null,"error":null,"expr":"wide-accumulator-2xf64"}],"start":null}}
// WEIGHTED: {"weighted/r0":{"candidates":[{"cost":null,"error":null,"expr":"wide-accumulator"},{"cost":null,"error":null,"expr":"wide-through"},{"cost":null,"error":null,"expr":"wide-accumulator-2xf32"},{"cost":null,"error":null,"expr":"wide-through-2xf32"},{"cost":null,"error":null,"expr":"wide-accumulator-3xf32"},{"cost":null,"error":null,"expr":"wide-through-3xf32"},{"cost":null,"error":null,"expr":"wide-accumulator-2xf64"},{"cost":null,"error":null,"expr":"wide-through-2xf64"}],"start":null}}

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

// wide-accumulator-2xf64 on f64: the product exact, as p and fma(w, x, -p),
// each other term a pair (t, 0), added in pairs in the order written, and
// rounded once.
// CHECK-LABEL: func.func @pairs
// CHECK-NEXT:    %[[MULF_0:.*]] = arith.mulf %arg0, %arg1 : tensor<4xf64>
// CHECK-NEXT:    %[[NEGF_0:.*]] = arith.negf %[[MULF_0]] : tensor<4xf64>
// CHECK-NEXT:    %[[FMA_0:.*]] = math.fma %arg0, %arg1, %[[NEGF_0]] : tensor<4xf64>
// CHECK-NEXT:    %[[CONSTANT_0:.*]] = arith.constant dense<0.000000e+00> : tensor<4xf64>
// CHECK-NEXT:    %[[ADDF_0:.*]] = arith.addf %[[MULF_0]], %arg2 : tensor<4xf64>
// CHECK-NEXT:    %[[SUBF_0:.*]] = arith.subf %[[ADDF_0]], %arg2 : tensor<4xf64>
// CHECK-NEXT:    %[[SUBF_1:.*]] = arith.subf %[[ADDF_0]], %[[SUBF_0]] : tensor<4xf64>
// CHECK-NEXT:    %[[SUBF_2:.*]] = arith.subf %[[MULF_0]], %[[SUBF_0]] : tensor<4xf64>
// CHECK-NEXT:    %[[SUBF_3:.*]] = arith.subf %arg2, %[[SUBF_1]] : tensor<4xf64>
// CHECK-NEXT:    %[[ADDF_1:.*]] = arith.addf %[[SUBF_2]], %[[SUBF_3]] : tensor<4xf64>
// CHECK-NEXT:    %[[ADDF_2:.*]] = arith.addf %[[FMA_0]], %[[CONSTANT_0]] : tensor<4xf64>
// CHECK-NEXT:    %[[SUBF_4:.*]] = arith.subf %[[ADDF_2]], %[[CONSTANT_0]] : tensor<4xf64>
// CHECK-NEXT:    %[[SUBF_5:.*]] = arith.subf %[[ADDF_2]], %[[SUBF_4]] : tensor<4xf64>
// CHECK-NEXT:    %[[SUBF_6:.*]] = arith.subf %[[FMA_0]], %[[SUBF_4]] : tensor<4xf64>
// CHECK-NEXT:    %[[SUBF_7:.*]] = arith.subf %[[CONSTANT_0]], %[[SUBF_5]] : tensor<4xf64>
// CHECK-NEXT:    %[[ADDF_3:.*]] = arith.addf %[[SUBF_6]], %[[SUBF_7]] : tensor<4xf64>
// CHECK-NEXT:    %[[ADDF_4:.*]] = arith.addf %[[ADDF_0]], %[[ADDF_2]] : tensor<4xf64>
// CHECK-NEXT:    %[[SUBF_8:.*]] = arith.subf %[[ADDF_4]], %[[ADDF_0]] : tensor<4xf64>
// CHECK-NEXT:    %[[SUBF_9:.*]] = arith.subf %[[ADDF_2]], %[[SUBF_8]] : tensor<4xf64>
// CHECK-NEXT:    %[[ADDF_5:.*]] = arith.addf %[[ADDF_1]], %[[ADDF_3]] : tensor<4xf64>
// CHECK-NEXT:    %[[ADDF_6:.*]] = arith.addf %[[ADDF_5]], %[[SUBF_9]] : tensor<4xf64>
// CHECK-NEXT:    %[[ADDF_7:.*]] = arith.addf %[[ADDF_4]], %[[ADDF_6]] : tensor<4xf64>
// CHECK-NEXT:    %[[SUBF_10:.*]] = arith.subf %[[ADDF_7]], %[[ADDF_4]] : tensor<4xf64>
// CHECK-NEXT:    %[[SUBF_11:.*]] = arith.subf %[[ADDF_6]], %[[SUBF_10]] : tensor<4xf64>
// CHECK-NEXT:    %[[NEGF_1:.*]] = arith.negf %arg3 : tensor<4xf64>
// CHECK-NEXT:    %[[NEGF_2:.*]] = arith.negf %[[CONSTANT_0]] : tensor<4xf64>
// CHECK-NEXT:    %[[ADDF_8:.*]] = arith.addf %[[ADDF_7]], %[[NEGF_1]] : tensor<4xf64>
// CHECK-NEXT:    %[[SUBF_12:.*]] = arith.subf %[[ADDF_8]], %[[NEGF_1]] : tensor<4xf64>
// CHECK-NEXT:    %[[SUBF_13:.*]] = arith.subf %[[ADDF_8]], %[[SUBF_12]] : tensor<4xf64>
// CHECK-NEXT:    %[[SUBF_14:.*]] = arith.subf %[[ADDF_7]], %[[SUBF_12]] : tensor<4xf64>
// CHECK-NEXT:    %[[SUBF_15:.*]] = arith.subf %[[NEGF_1]], %[[SUBF_13]] : tensor<4xf64>
// CHECK-NEXT:    %[[ADDF_9:.*]] = arith.addf %[[SUBF_14]], %[[SUBF_15]] : tensor<4xf64>
// CHECK-NEXT:    %[[ADDF_10:.*]] = arith.addf %[[SUBF_11]], %[[NEGF_2]] : tensor<4xf64>
// CHECK-NEXT:    %[[SUBF_16:.*]] = arith.subf %[[ADDF_10]], %[[NEGF_2]] : tensor<4xf64>
// CHECK-NEXT:    %[[SUBF_17:.*]] = arith.subf %[[ADDF_10]], %[[SUBF_16]] : tensor<4xf64>
// CHECK-NEXT:    %[[SUBF_18:.*]] = arith.subf %[[SUBF_11]], %[[SUBF_16]] : tensor<4xf64>
// CHECK-NEXT:    %[[SUBF_19:.*]] = arith.subf %[[NEGF_2]], %[[SUBF_17]] : tensor<4xf64>
// CHECK-NEXT:    %[[ADDF_11:.*]] = arith.addf %[[SUBF_18]], %[[SUBF_19]] : tensor<4xf64>
// CHECK-NEXT:    %[[ADDF_12:.*]] = arith.addf %[[ADDF_8]], %[[ADDF_10]] : tensor<4xf64>
// CHECK-NEXT:    %[[SUBF_20:.*]] = arith.subf %[[ADDF_12]], %[[ADDF_8]] : tensor<4xf64>
// CHECK-NEXT:    %[[SUBF_21:.*]] = arith.subf %[[ADDF_10]], %[[SUBF_20]] : tensor<4xf64>
// CHECK-NEXT:    %[[ADDF_13:.*]] = arith.addf %[[ADDF_9]], %[[ADDF_11]] : tensor<4xf64>
// CHECK-NEXT:    %[[ADDF_14:.*]] = arith.addf %[[ADDF_13]], %[[SUBF_21]] : tensor<4xf64>
// CHECK-NEXT:    %[[ADDF_15:.*]] = arith.addf %[[ADDF_12]], %[[ADDF_14]] : tensor<4xf64>
// CHECK-NEXT:    %[[SUBF_22:.*]] = arith.subf %[[ADDF_15]], %[[ADDF_12]] : tensor<4xf64>
// CHECK-NEXT:    %[[SUBF_23:.*]] = arith.subf %[[ADDF_14]], %[[SUBF_22]] : tensor<4xf64>
// CHECK-NEXT:    %[[ADDF_16:.*]] = arith.addf %[[ADDF_15]], %arg0 : tensor<4xf64>
// CHECK-NEXT:    %[[SUBF_24:.*]] = arith.subf %[[ADDF_16]], %arg0 : tensor<4xf64>
// CHECK-NEXT:    %[[SUBF_25:.*]] = arith.subf %[[ADDF_16]], %[[SUBF_24]] : tensor<4xf64>
// CHECK-NEXT:    %[[SUBF_26:.*]] = arith.subf %[[ADDF_15]], %[[SUBF_24]] : tensor<4xf64>
// CHECK-NEXT:    %[[SUBF_27:.*]] = arith.subf %arg0, %[[SUBF_25]] : tensor<4xf64>
// CHECK-NEXT:    %[[ADDF_17:.*]] = arith.addf %[[SUBF_26]], %[[SUBF_27]] : tensor<4xf64>
// CHECK-NEXT:    %[[ADDF_18:.*]] = arith.addf %[[SUBF_23]], %[[CONSTANT_0]] : tensor<4xf64>
// CHECK-NEXT:    %[[SUBF_28:.*]] = arith.subf %[[ADDF_18]], %[[CONSTANT_0]] : tensor<4xf64>
// CHECK-NEXT:    %[[SUBF_29:.*]] = arith.subf %[[ADDF_18]], %[[SUBF_28]] : tensor<4xf64>
// CHECK-NEXT:    %[[SUBF_30:.*]] = arith.subf %[[SUBF_23]], %[[SUBF_28]] : tensor<4xf64>
// CHECK-NEXT:    %[[SUBF_31:.*]] = arith.subf %[[CONSTANT_0]], %[[SUBF_29]] : tensor<4xf64>
// CHECK-NEXT:    %[[ADDF_19:.*]] = arith.addf %[[SUBF_30]], %[[SUBF_31]] : tensor<4xf64>
// CHECK-NEXT:    %[[ADDF_20:.*]] = arith.addf %[[ADDF_16]], %[[ADDF_18]] : tensor<4xf64>
// CHECK-NEXT:    %[[SUBF_32:.*]] = arith.subf %[[ADDF_20]], %[[ADDF_16]] : tensor<4xf64>
// CHECK-NEXT:    %[[SUBF_33:.*]] = arith.subf %[[ADDF_18]], %[[SUBF_32]] : tensor<4xf64>
// CHECK-NEXT:    %[[ADDF_21:.*]] = arith.addf %[[ADDF_17]], %[[ADDF_19]] : tensor<4xf64>
// CHECK-NEXT:    %[[ADDF_22:.*]] = arith.addf %[[ADDF_21]], %[[SUBF_33]] : tensor<4xf64>
// CHECK-NEXT:    %[[ADDF_23:.*]] = arith.addf %[[ADDF_20]], %[[ADDF_22]] : tensor<4xf64>
// CHECK-NEXT:    %[[SUBF_34:.*]] = arith.subf %[[ADDF_23]], %[[ADDF_20]] : tensor<4xf64>
// CHECK-NEXT:    %[[SUBF_35:.*]] = arith.subf %[[ADDF_22]], %[[SUBF_34]] : tensor<4xf64>
// CHECK-NEXT:    %[[ADDF_24:.*]] = arith.addf %[[ADDF_23]], %[[SUBF_35]] : tensor<4xf64>
// CHECK-NEXT:    return %[[ADDF_24]] : tensor<4xf64>
func.func @pairs(%w: tensor<4xf64>, %x: tensor<4xf64>, %y: tensor<4xf64>, %z: tensor<4xf64>) -> tensor<4xf64> {
  %p = arith.mulf %w, %x : tensor<4xf64>
  %0 = arith.addf %p, %y : tensor<4xf64>
  %1 = arith.subf %0, %z : tensor<4xf64>
  %2 = arith.addf %1, %w : tensor<4xf64>
  return %2 : tensor<4xf64>
}
