// RUN: %eopt %s --split-input-file --outline-enzyme-regions | FileCheck %s
// RUN: %eopt %s --split-input-file --pass-pipeline='builtin.module(outline-enzyme-regions,enzyme{postpasses="canonicalize,remove-unnecessary-enzyme-ops,canonicalize"},inline,canonicalize,symbol-dce)' | FileCheck %s --check-prefix=AD
// RUN: %eopt %s --split-input-file --pass-pipeline='builtin.module(outline-enzyme-regions,inline-enzyme-regions,symbol-dce,outline-enzyme-regions,enzyme{postpasses="canonicalize,remove-unnecessary-enzyme-ops,canonicalize"},inline,canonicalize,symbol-dce)' | FileCheck %s --check-prefix=AD

// Read-only buffers can alias each other or a constant primal.
// CHECK-LABEL: func.func @read_only(
// CHECK-NOT: memref.alloc
// CHECK: enzyme.fwddiff @read_only_to_fwddiff0(%arg0, %arg1, %arg2, %arg3, %arg4)
// CHECK-SAME: activity = [#enzyme.activity<enzyme_dup>, #enzyme.activity<enzyme_const>, #enzyme.activity<enzyme_const>, #enzyme.activity<enzyme_const>]
// AD-LABEL: func.func @read_only(
// AD-NOT: memref.alloc
// AD: arith.mulf %arg1,
func.func @read_only(%x: f64, %dx: f64, %a: memref<f64>, %b: memref<f64>, %c: memref<f64>) -> f64 {
  %d = enzyme.fwddiff_region(%x, %dx, %a) {
  ^bb0(%p: f64, %q: memref<f64>):
    %u = memref.load %q[] : memref<f64>
    %v = memref.load %b[] : memref<f64>
    %w = memref.load %c[] : memref<f64>
    %s = arith.addf %u, %v : f64
    %t = arith.addf %s, %w : f64
    %r = arith.mulf %p, %t : f64
    enzyme.yield %r : f64
  } <{activity = [#enzyme.activity<enzyme_dup>, #enzyme.activity<enzyme_const>], ret_activity = [#enzyme.activity<enzyme_dupnoneed>]}> : (f64, f64, memref<f64>) -> f64
  return %d : f64
}

// -----

// The shadow has the runtime extent of the capture. The write is through
// a view inside the differentiated region.
// CHECK-LABEL: func.func @write(
// CHECK: %[[N:.*]] = memref.dim %arg2,
// CHECK-NEXT: %[[DV:.*]] = memref.alloc(%[[N]]) : memref<?xf64>
// CHECK-NEXT: enzyme.fill_zero %[[DV]]
// CHECK-NEXT: enzyme.fwddiff @write_to_fwddiff0(%arg0, %arg1, %arg2, %[[DV]])
// CHECK-SAME: activity = [#enzyme.activity<enzyme_dup>, #enzyme.activity<enzyme_dup>]
// CHECK-NEXT: memref.dealloc %[[DV]]
// AD-LABEL: func.func @write(
// AD: %[[DV:.*]] = memref.alloc(
// AD: %[[VIEW:.*]] = memref.subview %[[DV]]
// AD: memref.store %arg1, %[[VIEW]]
// AD: %[[DR:.*]] = memref.load %[[DV]]
// AD-NEXT: memref.dealloc %[[DV]]
// AD-NEXT: return %[[DR]]
func.func @write(%x: f64, %dx: f64, %v: memref<?xf64>) -> f64 {
  %d = enzyme.fwddiff_region(%x, %dx) {
  ^bb0(%p: f64):
    %zero = arith.constant 0 : index
    %view = memref.subview %v[0] [1] [1] : memref<?xf64> to memref<1xf64>
    memref.store %p, %view[%zero] : memref<1xf64>
    %r = memref.load %v[%zero] : memref<?xf64>
    enzyme.yield %r : f64
  } <{activity = [#enzyme.activity<enzyme_dup>], ret_activity = [#enzyme.activity<enzyme_dupnoneed>]}> : (f64, f64) -> f64
  return %d : f64
}

// -----

// Two captured names for one view need one shadow. The reverse seed follows
// the new primal-shadow pair.
// CHECK-LABEL: func.func @shared_capture(
// CHECK: %[[DV:.*]] = memref.alloc() : memref<1xf64>
// CHECK-NEXT: enzyme.fill_zero %[[DV]]
// CHECK-NEXT: enzyme.autodiff @shared_capture_to_diff0(%arg0, %arg2, %[[DV]], %arg1)
// CHECK-SAME: activity = [#enzyme.activity<enzyme_active>, #enzyme.activity<enzyme_dup>]
// CHECK-NEXT: memref.dealloc %[[DV]]
// CHECK-LABEL: func.func private @shared_capture_to_diff0(%arg0: f64, %arg1: memref<1xf64>)
// CHECK: %[[ALIAS:.*]] = memref.cast %arg1
// CHECK: memref.store %arg0, %arg1
// CHECK: memref.load %[[ALIAS]]
// AD-LABEL: func.func @shared_capture(
// AD: %[[DV:.*]] = memref.alloc()
// AD: %[[OLD:.*]] = memref.load %[[DV]]
// AD: %[[SUM:.*]] = arith.addf %[[OLD]], %arg1
// AD: memref.store %[[SUM]], %[[DV]]
// AD: %[[DX:.*]] = memref.load %[[DV]]
// AD: memref.dealloc %[[DV]]
// AD-NEXT: return %[[DX]]
func.func @shared_capture(%x: f64, %seed: f64, %v: memref<1xf64>) -> f64 {
  %alias = memref.cast %v : memref<1xf64> to memref<?xf64>
  %d = enzyme.autodiff_region(%x, %seed) {
  ^bb0(%p: f64):
    %zero = arith.constant 0 : index
    memref.store %p, %v[%zero] : memref<1xf64>
    %r = memref.load %alias[%zero] : memref<?xf64>
    enzyme.yield %r : f64
  } <{activity = [#enzyme.activity<enzyme_active>], ret_activity = [#enzyme.activity<enzyme_activenoneed>]}> : (f64, f64) -> f64
  return %d : f64
}

// -----

// Reuse the incoming shadow so writes through the capture are visible on
// the subsequent load through the block argument.
// CHECK-LABEL: func.func @reuse(
// CHECK-NOT: memref.alloc
// CHECK: enzyme.fwddiff @reuse_to_fwddiff0(%arg0, %arg1) <activity = [#enzyme.activity<enzyme_dup>]
// CHECK-NOT: memref.dealloc
// CHECK-LABEL: func.func private @reuse_to_fwddiff0(%arg0: memref<f64>)
// CHECK: memref.store %{{.*}}, %arg0[]
// CHECK-NEXT: %{{.*}} = memref.load %arg0[]
// AD-LABEL: func.func @reuse(
// AD: %[[DSQ:.*]] = arith.addf
// AD: memref.store %[[DSQ]], %arg1[]
// AD: %[[DR:.*]] = memref.load %arg1[]
// AD-NEXT: return %[[DR]]
func.func @reuse(%v: memref<f64>, %dv: memref<f64>) -> f64 {
  %d = enzyme.fwddiff_region(%v, %dv) {
  ^bb0(%p: memref<f64>):
    %x = memref.load %p[] : memref<f64>
    %sq = arith.mulf %x, %x : f64
    memref.store %sq, %v[] : memref<f64>
    %r = memref.load %p[] : memref<f64>
    enzyme.yield %r : f64
  } <{activity = [#enzyme.activity<enzyme_dup>], ret_activity = [#enzyme.activity<enzyme_dupnoneed>]}> : (memref<f64>, memref<f64>) -> f64
  return %d : f64
}

// -----

// A read through a capture of a duplicated input sees the input tangent.
// A separate allocation written in the same region gets its own shadow.
// CHECK-LABEL: func.func @independent(
// CHECK: %[[V:.*]] = memref.alloc()
// CHECK-NEXT: %[[DV:.*]] = memref.alloc()
// CHECK-NEXT: enzyme.fill_zero %[[DV]]
// CHECK-NEXT: enzyme.fwddiff @independent_to_fwddiff0(%arg0, %arg1, %[[V]], %[[DV]])
// CHECK-NEXT: memref.dealloc %[[DV]]
// CHECK-NEXT: memref.dealloc %[[V]]
// AD-LABEL: func.func @independent(
// AD: %[[DX:.*]] = memref.load %arg1[]
// AD: memref.store %[[DX]],
func.func @independent(%x: memref<f64>, %dx: memref<f64>) -> f64 {
  %v = memref.alloc() : memref<f64>
  %d = enzyme.fwddiff_region(%x, %dx) {
  ^bb0(%p: memref<f64>):
    %a = memref.load %x[] : memref<f64>
    memref.store %a, %v[] : memref<f64>
    %r = memref.load %v[] : memref<f64>
    enzyme.yield %r : f64
  } <{activity = [#enzyme.activity<enzyme_dup>], ret_activity = [#enzyme.activity<enzyme_dupnoneed>]}> : (memref<f64>, memref<f64>) -> f64
  memref.dealloc %v : memref<f64>
  return %d : f64
}
