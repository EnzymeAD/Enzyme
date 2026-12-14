// RUN: %eopt --pass-pipeline="builtin.module(print-activity-analysis{dataflow=false annotate=true})" %s --split-input-file 2>&1 | FileCheck %s

// isValueInactiveFromUsers records the values it finds to have an active use.
// These functions check that a search does not rely on that record once it no
// longer applies.

// The search from %a goes past the cast to integer before that cast is known
// to be inactive, and finds the returned result of the loop. Afterwards
// nothing reaches the return through %a anymore, so the search from %z, which
// gets back to %a around the loop, has to find that %z has no active use.

func.func @constant_later(%x: f64) -> f64 {
  %c0 = arith.constant 0 : index
  %c4 = arith.constant 4 : index
  %c1 = arith.constant 1 : index
  %r:2 = scf.for %iv = %c0 to %c4 step %c1 iter_args(%acc = %x, %out = %x) -> (f64, f64) {
    %a = arith.mulf %acc, %acc : f64
    %i = arith.fptosi %a : f64 to i64
    %o = arith.sitofp %i : i64 to f64
    %z = arith.addf %acc, %acc : f64
    scf.yield %z, %o : f64, f64
  }
  return %r#1 : f64
}

// CHECK:  func.func @constant_later(%[[X:.+]]: f64) -> f64 attributes {enzyme.arg_icv0 = false, enzyme.ici = false} {
// CHECK:    scf.for %{{.+}} = %{{.+}} to %{{.+}} step %{{.+}} iter_args(%[[ACC:.+]] = %[[X]], %{{.+}} = %[[X]]) -> (f64, f64) {
// CHECK-NEXT:      %[[A:.+]] = arith.mulf %[[ACC]], %[[ACC]] {enzyme.ici = false, enzyme.res_icv0 = false} : f64
// CHECK-NEXT:      %[[I:.+]] = arith.fptosi %[[A]] {enzyme.ici = true, enzyme.res_icv0 = true} : f64 to i64
// CHECK-NEXT:      %[[O:.+]] = arith.sitofp %[[I]] {enzyme.ici = true, enzyme.res_icv0 = true} : i64 to f64
// CHECK-NEXT:      %[[Z:.+]] = arith.addf %[[ACC]], %[[ACC]] {enzyme.ici = true, enzyme.res_icv0 = true} : f64
// CHECK-NEXT:      scf.yield {enzyme.ici = true} %[[Z]], %[[O]] : f64, f64
// CHECK-NEXT:    } {enzyme.arg_icv0 = true, enzyme.arg_icv1 = true, enzyme.arg_icv2 = true, enzyme.ici = false, enzyme.res_icv0 = true, enzyme.res_icv1 = false}

// -----

// While deciding the activity of %p, a hypothesis shows that the store through
// it is inactive, because what it stores went through an integer. Before that,
// the search from %e had found this store to be an active use of %e, %i and
// %f. The search the hypothesis then makes from %l gets back to %e around the
// loop and has to take this into account although the store is not known to be
// inactive outside of the hypothesis yet.

func.func @constant_in_hypothesis(%x: f64, %pp: memref<memref<f64>>, %m: memref<f64>) -> f64 {
  %c0 = arith.constant 0 : index
  %c4 = arith.constant 4 : index
  %c1 = arith.constant 1 : index
  %r = scf.for %iv = %c0 to %c4 step %c1 iter_args(%acc = %x) -> (f64) {
    %e = arith.mulf %acc, %acc : f64
    %p = memref.load %pp[] : memref<memref<f64>>
    %i = arith.fptosi %e : f64 to i64
    %f = arith.sitofp %i : i64 to f64
    memref.store %f, %p[] : memref<f64>
    %l = memref.load %m[] : memref<f64>
    scf.yield %l : f64
  }
  %z = arith.constant 0.0 : f64
  return %z : f64
}

// CHECK:  func.func @constant_in_hypothesis(%[[X:.+]]: f64, %[[PP:.+]]: memref<memref<f64>>, %[[M:.+]]: memref<f64>) -> f64 attributes {enzyme.arg_icv0 = false, enzyme.arg_icv1 = false, enzyme.arg_icv2 = false, enzyme.ici = false} {
// CHECK:    scf.for %{{.+}} = %{{.+}} to %{{.+}} step %{{.+}} iter_args(%[[ACC:.+]] = %[[X]]) -> (f64) {
// CHECK-NEXT:      %[[E:.+]] = arith.mulf %[[ACC]], %[[ACC]] {enzyme.ici = false, enzyme.res_icv0 = false} : f64
// CHECK-NEXT:      %[[P:.+]] = memref.load %[[PP]][] {enzyme.ici = true, enzyme.res_icv0 = false} : memref<memref<f64>>
// CHECK-NEXT:      %[[I:.+]] = arith.fptosi %[[E]] {enzyme.ici = true, enzyme.res_icv0 = true} : f64 to i64
// CHECK-NEXT:      %[[F:.+]] = arith.sitofp %[[I]] {enzyme.ici = true, enzyme.res_icv0 = true} : i64 to f64
// CHECK-NEXT:      memref.store %[[F]], %[[P]][] {enzyme.ici = true} : memref<f64>
// CHECK-NEXT:      %[[L:.+]] = memref.load %[[M]][] {enzyme.ici = true, enzyme.res_icv0 = true} : memref<f64>
// CHECK-NEXT:      scf.yield {enzyme.ici = true} %[[L]] : f64
// CHECK-NEXT:    } {enzyme.arg_icv0 = true, enzyme.arg_icv1 = true, enzyme.ici = false, enzyme.res_icv0 = true}

// -----

// Whether the store is an active use of %r depends on whether the stored value
// is known to be inactive, which it is not yet during the search from %q but
// is during the search from %r.

func.func @store_of_inactive(%x: f64, %p: !llvm.ptr) -> f64 {
  %one = llvm.mlir.constant(1 : i64) : i64
  %q = llvm.getelementptr %p[%one] : (!llvm.ptr, i64) -> !llvm.ptr, f64
  %i = arith.fptosi %x : f64 to i64
  %r = llvm.getelementptr %q[%i] : (!llvm.ptr, i64) -> !llvm.ptr, f64
  llvm.store %i, %r : i64, !llvm.ptr
  return %x : f64
}

// CHECK:  func.func @store_of_inactive(%[[X:.+]]: f64, %[[P:.+]]: !llvm.ptr) -> f64 attributes {enzyme.arg_icv0 = false, enzyme.arg_icv1 = false, enzyme.ici = false} {
// CHECK-NEXT:    %[[ONE:.+]] = llvm.mlir.constant(1 : i64) {enzyme.ici = true, enzyme.res_icv0 = true} : i64
// CHECK-NEXT:    %[[Q:.+]] = llvm.getelementptr %[[P]][%[[ONE]]] {enzyme.ici = false, enzyme.res_icv0 = false} : (!llvm.ptr, i64) -> !llvm.ptr, f64
// CHECK-NEXT:    %[[I:.+]] = arith.fptosi %[[X]] {enzyme.ici = true, enzyme.res_icv0 = true} : f64 to i64
// CHECK-NEXT:    %[[R:.+]] = llvm.getelementptr %[[Q]][%[[I]]] {enzyme.ici = true, enzyme.res_icv0 = false} : (!llvm.ptr, i64) -> !llvm.ptr, f64
// CHECK-NEXT:    llvm.store %[[I]], %[[R]] {enzyme.ici = true} : i64, !llvm.ptr
