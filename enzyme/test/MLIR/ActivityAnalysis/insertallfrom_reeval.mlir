// RUN: %eopt --print-activity-analysis="dataflow=false annotate=true" --split-input-file %s 2>&1 | FileCheck %s

// 1. Propagating `Hypothesis.ReEvaluateValueIfInactiveOp` in `insertAllFrom`:
// MEMSEARCH for active `%A` checks `llvm.store %B, %x` and evaluates `%B`,
// whose USESEARCH stops on `llvm.store %B, %x` and records `%B` in the
// hypothesis's `ReEvaluateValueIfInactiveOp`. Once `llvm.store %B, %x` is
// proven constant in the outer analyzer, `%B` must be re-evaluated to constant
// so that the subsequent dead store `llvm.store %y, %B` is inactive.
//
// CHECK-LABEL: func.func @reeval_val_from_op(
// CHECK: %[[A:.*]] = llvm.alloca %{{.*}} x f64 {enzyme.ici = true, enzyme.res_icv0 = false}
// CHECK: %[[B:.*]] = llvm.alloca %{{.*}} x f64 {enzyme.ici = true, enzyme.res_icv0 = false}
// CHECK: llvm.store %[[B]], %arg0 {enzyme.ici = true} : !llvm.ptr, !llvm.ptr
// CHECK: llvm.store %arg1, %[[B]] {enzyme.ici = true} : f64, !llvm.ptr
// CHECK: llvm.store %arg1, %[[A]] {enzyme.ici = false} : f64, !llvm.ptr
func.func @reeval_val_from_op(%x: !llvm.ptr {enzyme.const}, %y: f64) -> f64 {
  %c1 = llvm.mlir.constant(1 : i64) : i64
  %A = llvm.alloca %c1 x f64 : (i64) -> !llvm.ptr
  %B = llvm.alloca %c1 x f64 : (i64) -> !llvm.ptr
  llvm.store %B, %x : !llvm.ptr, !llvm.ptr
  llvm.store %y, %B : f64, !llvm.ptr
  llvm.store %y, %A : f64, !llvm.ptr
  %r = llvm.load %A : !llvm.ptr -> f64
  return %r : f64
}

// -----

// 2. Propagating `Hypothesis.ReEvaluateOpIfInactiveValue` in `insertAllFrom`:
// MEMSEARCH for active `%A` visits `%vc = llvm.load %C` and checks
// `llvm.store %vc, %C`, recording it in the hypothesis's
// `ReEvaluateOpIfInactiveValue[%C]`. Once `%C` is proven constant in the outer
// analyzer, `llvm.store %vc, %C` must be re-evaluated to inactive.
//
// CHECK-LABEL: func.func @reeval_op_from_val(
// CHECK: %[[C:.*]] = llvm.alloca %{{.*}} x !llvm.ptr {enzyme.ici = true, enzyme.res_icv0 = true}
// CHECK: llvm.store %arg0, %[[C]] {enzyme.ici = true} : !llvm.ptr, !llvm.ptr
// CHECK: %[[VC:.*]] = llvm.load %[[C]] {{.*}} : !llvm.ptr -> !llvm.ptr
// CHECK: llvm.store %[[VC]], %[[C]] {enzyme.ici = true} : !llvm.ptr, !llvm.ptr
func.func @reeval_op_from_val(%x: !llvm.ptr {enzyme.const}, %y: f64) -> f64 {
  %c1 = llvm.mlir.constant(1 : i64) : i64
  %A = llvm.alloca %c1 x f64 : (i64) -> !llvm.ptr
  llvm.store %y, %A : f64, !llvm.ptr
  %C = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
  llvm.store %x, %C : !llvm.ptr, !llvm.ptr
  %vc = llvm.load %C : !llvm.ptr -> !llvm.ptr
  llvm.store %vc, %C : !llvm.ptr, !llvm.ptr
  %r = llvm.load %A : !llvm.ptr -> f64
  return %r : f64
}

// -----

// 3. Propagating `Hypothesis.ReEvaluateValueIfInactiveValue` in `insertAllFrom`:
// MEMSEARCH for active `%A` visits `%b0 = memref.load %B[]` and records `%b0`
// in the hypothesis's `ReEvaluateValueIfInactiveValue[%B]`. Once `%B` is proven
// constant in the outer analyzer, `%b0` must be re-evaluated to constant.
//
// CHECK-LABEL: func.func @reeval_val_from_val(
// CHECK: %[[B:.*]] = memref.alloca() {enzyme.ici = true, enzyme.res_icv0 = true} : memref<f64>
// CHECK: memref.store %{{.*}}, %[[B]][] {enzyme.ici = true} : memref<f64>
// CHECK: memref.load %[[B]][] {enzyme.ici = true, enzyme.res_icv0 = true} : memref<f64>
func.func @reeval_val_from_val(%y: f64) -> f64 {
  %f1 = arith.constant 1.0 : f64
  %A = memref.alloca() : memref<f64>
  memref.store %y, %A[] : memref<f64>
  %B = memref.alloca() : memref<f64>
  memref.store %f1, %B[] : memref<f64>
  %b0 = memref.load %B[] : memref<f64>
  %r = memref.load %A[] : memref<f64>
  %sum = arith.addf %b0, %r : f64
  return %sum : f64
}
