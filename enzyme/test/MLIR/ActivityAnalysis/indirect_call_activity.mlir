// RUN: %eopt --pass-pipeline="builtin.module(print-activity-analysis{dataflow=false annotate=true})" %s --split-input-file 2>&1 | FileCheck %s

// Indirect calls through a non-alloca loaded pointer are potentially active
// uses even when their arguments are constant integers or empty, and must not
// terminate the search for other uses of the callee.

func.func @call_first(%p: !llvm.ptr) -> f64 {
  %c = llvm.mlir.constant(1 : i64) : i64
  %callee = llvm.load %p : !llvm.ptr -> !llvm.ptr
  %r = llvm.call %callee(%c) : !llvm.ptr, (i64) -> f64
  %v = llvm.load %callee : !llvm.ptr -> f64
  return %v : f64
}

// CHECK: func.func @call_first(%[[P:.+]]: !llvm.ptr) -> f64 attributes {enzyme.arg_icv0 = false, enzyme.ici = false} {
// CHECK-NEXT:    %[[C:.+]] = llvm.mlir.constant(1 : i64) {enzyme.ici = true, enzyme.res_icv0 = true} : i64
// CHECK-NEXT:    %[[CALLEE:.+]] = llvm.load %[[P]] {enzyme.ici = false, enzyme.res_icv0 = false} : !llvm.ptr -> !llvm.ptr
// CHECK-NEXT:    %{{.+}} = llvm.call %[[CALLEE]](%[[C]]) {enzyme.ici = false, enzyme.res_icv0 = true} : !llvm.ptr, (i64) -> f64
// CHECK-NEXT:    %[[V:.+]] = llvm.load %[[CALLEE]] {enzyme.ici = false, enzyme.res_icv0 = false} : !llvm.ptr -> f64

// -----

func.func @load_first(%p: !llvm.ptr) -> f64 {
  %c = llvm.mlir.constant(1 : i64) : i64
  %callee = llvm.load %p : !llvm.ptr -> !llvm.ptr
  %v = llvm.load %callee : !llvm.ptr -> f64
  %r = llvm.call %callee(%c) : !llvm.ptr, (i64) -> f64
  return %v : f64
}

// CHECK: func.func @load_first(%[[P:.+]]: !llvm.ptr) -> f64 attributes {enzyme.arg_icv0 = false, enzyme.ici = false} {
// CHECK-NEXT:    %[[C:.+]] = llvm.mlir.constant(1 : i64) {enzyme.ici = true, enzyme.res_icv0 = true} : i64
// CHECK-NEXT:    %[[CALLEE:.+]] = llvm.load %[[P]] {enzyme.ici = false, enzyme.res_icv0 = false} : !llvm.ptr -> !llvm.ptr
// CHECK-NEXT:    %[[V:.+]] = llvm.load %[[CALLEE]] {enzyme.ici = false, enzyme.res_icv0 = false} : !llvm.ptr -> f64
// CHECK-NEXT:    %{{.+}} = llvm.call %[[CALLEE]](%[[C]]) {enzyme.ici = false, enzyme.res_icv0 = true} : !llvm.ptr, (i64) -> f64

// -----

func.func @indirect_ret_active(%p: !llvm.ptr) -> f64 {
  %c = llvm.mlir.constant(1 : i64) : i64
  %callee = llvm.load %p : !llvm.ptr -> !llvm.ptr
  %r = llvm.call %callee(%c) : !llvm.ptr, (i64) -> f64
  return %r : f64
}

// CHECK: func.func @indirect_ret_active(%[[P:.+]]: !llvm.ptr) -> f64 attributes {enzyme.arg_icv0 = false, enzyme.ici = false} {
// CHECK-NEXT:    %[[C:.+]] = llvm.mlir.constant(1 : i64) {enzyme.ici = true, enzyme.res_icv0 = true} : i64
// CHECK-NEXT:    %[[CALLEE:.+]] = llvm.load %[[P]] {enzyme.ici = false, enzyme.res_icv0 = false} : !llvm.ptr -> !llvm.ptr
// CHECK-NEXT:    %[[R:.+]] = llvm.call %[[CALLEE]](%[[C]]) {enzyme.ici = false, enzyme.res_icv0 = false} : !llvm.ptr, (i64) -> f64

// -----

func.func @indirect_void_0args(%p: !llvm.ptr, %x: f64) -> f64 {
  %callee = llvm.load %p : !llvm.ptr -> !llvm.ptr
  llvm.call %callee() : !llvm.ptr, () -> ()
  return %x : f64
}

// CHECK: func.func @indirect_void_0args(%[[P:.+]]: !llvm.ptr, %[[X:.+]]: f64) -> f64 attributes {enzyme.arg_icv0 = false, enzyme.arg_icv1 = false, enzyme.ici = false} {
// CHECK-NEXT:    %[[CALLEE:.+]] = llvm.load %[[P]] {enzyme.ici = false, enzyme.res_icv0 = false} : !llvm.ptr -> !llvm.ptr
// CHECK-NEXT:    llvm.call %[[CALLEE]]() {enzyme.ici = false} : !llvm.ptr, () -> ()

// -----

// Matching Enzyme-LLVM: when the loaded callee comes from a local alloca with
// no active stores and all call arguments are constant integers, the call is
// only an active use if its result has an active use.

func.func @alloca_indirect_call_unused(%x: f64) -> f64 {
  %one = llvm.mlir.constant(1 : i64) : i64
  %slot = llvm.alloca %one x !llvm.ptr : (i64) -> !llvm.ptr
  %callee = llvm.load %slot : !llvm.ptr -> !llvm.ptr
  %r = llvm.call %callee(%one) : !llvm.ptr, (i64) -> f64
  return %x : f64
}

// CHECK: func.func @alloca_indirect_call_unused(%[[X:.+]]: f64) -> f64 attributes {enzyme.arg_icv0 = false, enzyme.ici = true} {
// CHECK-NEXT:    %[[ONE:.+]] = llvm.mlir.constant(1 : i64) {enzyme.ici = true, enzyme.res_icv0 = true} : i64
// CHECK-NEXT:    %[[SLOT:.+]] = llvm.alloca %[[ONE]] x !llvm.ptr {enzyme.ici = true, enzyme.res_icv0 = true} : (i64) -> !llvm.ptr
// CHECK-NEXT:    %[[CALLEE:.+]] = llvm.load %[[SLOT]] {enzyme.ici = true, enzyme.res_icv0 = true} : !llvm.ptr -> !llvm.ptr
// CHECK-NEXT:    %{{.+}} = llvm.call %[[CALLEE]](%[[ONE]]) {enzyme.ici = true, enzyme.res_icv0 = true} : !llvm.ptr, (i64) -> f64

// -----

func.func @alloca_indirect_call_returned(%x: f64) -> f64 {
  %one = llvm.mlir.constant(1 : i64) : i64
  %slot = llvm.alloca %one x !llvm.ptr : (i64) -> !llvm.ptr
  %callee = llvm.load %slot : !llvm.ptr -> !llvm.ptr
  %r = llvm.call %callee(%one) : !llvm.ptr, (i64) -> f64
  return %r : f64
}

// CHECK: func.func @alloca_indirect_call_returned(%[[X:.+]]: f64) -> f64 attributes {enzyme.arg_icv0 = false, enzyme.ici = false} {
// CHECK-NEXT:    %[[ONE:.+]] = llvm.mlir.constant(1 : i64) {enzyme.ici = true, enzyme.res_icv0 = true} : i64
// CHECK-NEXT:    %[[SLOT:.+]] = llvm.alloca %[[ONE]] x !llvm.ptr {enzyme.ici = true, enzyme.res_icv0 = false} : (i64) -> !llvm.ptr
// CHECK-NEXT:    %[[CALLEE:.+]] = llvm.load %[[SLOT]] {enzyme.ici = false, enzyme.res_icv0 = false} : !llvm.ptr -> !llvm.ptr
// CHECK-NEXT:    %[[R:.+]] = llvm.call %[[CALLEE]](%[[ONE]]) {enzyme.ici = false, enzyme.res_icv0 = false} : !llvm.ptr, (i64) -> f64

// -----

func.func @alloca_indirect_call_active_store(%f: !llvm.ptr, %x: f64) -> f64 {
  %one = llvm.mlir.constant(1 : i64) : i64
  %slot = llvm.alloca %one x !llvm.ptr : (i64) -> !llvm.ptr
  llvm.store %f, %slot : !llvm.ptr, !llvm.ptr
  %callee = llvm.load %slot : !llvm.ptr -> !llvm.ptr
  %r = llvm.call %callee(%one) : !llvm.ptr, (i64) -> f64
  return %x : f64
}

// CHECK: func.func @alloca_indirect_call_active_store(%[[F:.+]]: !llvm.ptr, %[[X:.+]]: f64) -> f64 attributes {enzyme.arg_icv0 = false, enzyme.arg_icv1 = false, enzyme.ici = false} {
// CHECK-NEXT:    %[[ONE:.+]] = llvm.mlir.constant(1 : i64) {enzyme.ici = true, enzyme.res_icv0 = true} : i64
// CHECK-NEXT:    %[[SLOT:.+]] = llvm.alloca %[[ONE]] x !llvm.ptr {enzyme.ici = true, enzyme.res_icv0 = false} : (i64) -> !llvm.ptr
// CHECK-NEXT:    llvm.store %[[F]], %[[SLOT]] {enzyme.ici = false} : !llvm.ptr, !llvm.ptr
// CHECK-NEXT:    %[[CALLEE:.+]] = llvm.load %[[SLOT]] {enzyme.ici = false, enzyme.res_icv0 = false} : !llvm.ptr -> !llvm.ptr
