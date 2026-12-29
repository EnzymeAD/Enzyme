// RUN: %eopt --split-input-file --hoist-enzyme-regions %s | FileCheck %s

// A write to one fresh heap allocation cannot block hoisting a read from
// another. This exercises the MallocLike query in oputils::mayAlias.
// CHECK-LABEL: func.func @independent_heap_allocations(
// CHECK: %[[A:.*]] = memref.alloc()
// CHECK: %[[B:.*]] = memref.alloc()
// CHECK: memref.store %{{.*}}, %[[B]][]
// CHECK: %[[LOAD:.*]] = memref.load %[[B]][]
// CHECK: enzyme.autodiff_region
// CHECK: memref.store %{{.*}}, %[[A]][]
// CHECK-NOT: memref.load
// CHECK: arith.addf %{{.*}}, %[[LOAD]]
// CHECK: enzyme.yield
func.func @independent_heap_allocations(%x: f64, %dx: f64) -> f64 {
  %a = memref.alloc() : memref<f64>
  %b = memref.alloc() : memref<f64>
  %one = arith.constant 1.0 : f64
  memref.store %one, %b[] : memref<f64>
  %result = enzyme.autodiff_region(%x, %dx) {
  ^bb0(%active: f64):
    memref.store %active, %a[] : memref<f64>
    %value = memref.load %b[] : memref<f64>
    %sum = arith.addf %active, %value : f64
    enzyme.yield %sum : f64
  } <{activity = [#enzyme.activity<enzyme_active>], ret_activity = [#enzyme.activity<enzyme_activenoneed>]}> : (f64, f64) -> f64
  memref.dealloc %a : memref<f64>
  memref.dealloc %b : memref<f64>
  return %result : f64
}

// -----

// A read of the buffer just written must stay inside the region.
// CHECK-LABEL: func.func @same_heap_allocation(
// CHECK: %[[BUFFER:.*]] = memref.alloc()
// CHECK-NOT: memref.load
// CHECK: enzyme.autodiff_region
// CHECK: memref.store %{{.*}}, %[[BUFFER]][]
// CHECK-NEXT: %[[LOAD:.*]] = memref.load %[[BUFFER]][]
// CHECK-NEXT: enzyme.yield %[[LOAD]]
func.func @same_heap_allocation(%x: f64, %dx: f64) -> f64 {
  %buffer = memref.alloc() : memref<f64>
  %result = enzyme.autodiff_region(%x, %dx) {
  ^bb0(%active: f64):
    memref.store %active, %buffer[] : memref<f64>
    %value = memref.load %buffer[] : memref<f64>
    enzyme.yield %value : f64
  } <{activity = [#enzyme.activity<enzyme_active>], ret_activity = [#enzyme.activity<enzyme_activenoneed>]}> : (f64, f64) -> f64
  memref.dealloc %buffer : memref<f64>
  return %result : f64
}

// -----

// An affine load does not capture its base allocation. Even an unknown call
// result cannot alias this fresh, non-captured buffer. This also exercises the
// LoadLike query in isCaptured after removing the explicit AffineLoadOp check.
// CHECK-LABEL: func.func @affine_load_does_not_capture(
// CHECK: %[[BUFFER:.*]] = memref.alloc()
// CHECK: %[[OTHER:.*]] = {{.*}}call @get_buffer
// CHECK: affine.store %{{.*}}, %[[BUFFER]][0]
// CHECK: %[[LOAD:.*]] = affine.load %[[BUFFER]][0]
// CHECK: enzyme.autodiff_region
// CHECK: memref.store %{{.*}}, %[[OTHER]][%{{.*}}]
// CHECK-NOT: affine.load
// CHECK: arith.addf %{{.*}}, %[[LOAD]]
// CHECK: enzyme.yield
func.func private @get_buffer() -> memref<1xf64>
func.func @affine_load_does_not_capture(%x: f64, %dx: f64) -> f64 {
  %buffer = memref.alloc() : memref<1xf64>
  %other = func.call @get_buffer() : () -> memref<1xf64>
  %one = arith.constant 1.0 : f64
  %zero = arith.constant 0 : index
  affine.store %one, %buffer[0] : memref<1xf64>
  %result = enzyme.autodiff_region(%x, %dx) {
  ^bb0(%active: f64):
    memref.store %active, %other[%zero] : memref<1xf64>
    %value = affine.load %buffer[0] : memref<1xf64>
    %sum = arith.addf %active, %value : f64
    enzyme.yield %sum : f64
  } <{activity = [#enzyme.activity<enzyme_active>], ret_activity = [#enzyme.activity<enzyme_activenoneed>]}> : (f64, f64) -> f64
  memref.dealloc %buffer : memref<1xf64>
  return %result : f64
}

// -----

// A non-entry block argument can alias a fresh allocation passed through a
// predecessor branch and must not be treated as a function argument.
// CHECK-LABEL: func.func @non_entry_block_arg_aliasing_alloc(
// CHECK-SAME: %{{.*}}: f64, %{{.*}}: f64, %{{.*}}: i1, %[[OTHER:.*]]: memref<f64>)
// CHECK: %[[ALLOC:.*]] = memref.alloc()
// CHECK: cf.cond_br %{{.*}}, ^[[BB1:.*]](%[[ALLOC]] : memref<f64>), ^[[BB1]](%[[OTHER]] : memref<f64>)
// CHECK: ^[[BB1]](%[[B0:.*]]: memref<f64>):
// CHECK-NOT: memref.load
// CHECK: enzyme.autodiff_region
// CHECK: memref.store %{{.*}}, %[[ALLOC]][]
// CHECK-NEXT: %[[LOAD:.*]] = memref.load %[[B0]][]
// CHECK-NEXT: enzyme.yield %[[LOAD]]
func.func @non_entry_block_arg_aliasing_alloc(%x: f64, %dx: f64, %cond: i1, %other: memref<f64>) -> f64 {
  %alloc = memref.alloc() : memref<f64>
  cf.cond_br %cond, ^bb1(%alloc : memref<f64>), ^bb1(%other : memref<f64>)
^bb1(%b0: memref<f64>):
  %result = enzyme.autodiff_region(%x, %dx) {
  ^bb0(%active: f64):
    memref.store %active, %alloc[] : memref<f64>
    %value = memref.load %b0[] : memref<f64>
    enzyme.yield %value : f64
  } <{activity = [#enzyme.activity<enzyme_active>], ret_activity = [#enzyme.activity<enzyme_activenoneed>]}> : (f64, f64) -> f64
  memref.dealloc %alloc : memref<f64>
  return %result : f64
}

// -----

// A non-entry block argument with argNumber >= func.getNumArguments() must not
// crash getArgAttr inside oputils::mayAlias.
// CHECK-LABEL: func.func @non_entry_block_arg_oob_index(
// CHECK: %[[A:.*]] = memref.alloc()
// CHECK: %[[B:.*]] = memref.alloc()
// CHECK: %[[C:.*]] = memref.alloc()
// CHECK: cf.cond_br %{{.*}}, ^[[BB1:.*]](%[[A]], %[[B]], %[[C]] : memref<f64>, memref<f64>, memref<f64>), ^[[BB1]](%[[B]], %[[C]], %[[A]] : memref<f64>, memref<f64>, memref<f64>)
// CHECK: ^[[BB1]](%{{.*}}: memref<f64>, %{{.*}}: memref<f64>, %[[B2:.*]]: memref<f64>):
// CHECK-NOT: memref.load
// CHECK: enzyme.autodiff_region
// CHECK: memref.store %{{.*}}, %[[A]][]
// CHECK-NEXT: %[[LOAD:.*]] = memref.load %[[B2]][]
// CHECK-NEXT: enzyme.yield %[[LOAD]]
func.func @non_entry_block_arg_oob_index(%x: f64, %cond: i1) -> (f64, memref<f64>, memref<f64>) {
  %a = memref.alloc() : memref<f64>
  %b = memref.alloc() : memref<f64>
  %c = memref.alloc() : memref<f64>
  cf.cond_br %cond,
    ^bb1(%a, %b, %c : memref<f64>, memref<f64>, memref<f64>),
    ^bb1(%b, %c, %a : memref<f64>, memref<f64>, memref<f64>)
^bb1(%b0: memref<f64>, %b1: memref<f64>, %b2: memref<f64>):
  %result = enzyme.autodiff_region(%x, %x) {
  ^bb0(%active: f64):
    memref.store %active, %a[] : memref<f64>
    %value = memref.load %b2[] : memref<f64>
    enzyme.yield %value : f64
  } <{activity = [#enzyme.activity<enzyme_active>], ret_activity = [#enzyme.activity<enzyme_activenoneed>]}> : (f64, f64) -> f64
  return %result, %b0, %b1 : f64, memref<f64>, memref<f64>
}

// -----

// Trailing entry-block arguments of gpu.func (workgroup attributions) have
// argNumber >= func.getNumArguments() and must not crash getArgAttr.
// CHECK-LABEL: gpu.func @gpu_func_workgroup_attribution(
// CHECK-SAME: %{{.*}}: f64, %{{.*}}: f64, %[[OUT:.*]]: memref<f64>) workgroup(%[[SMEM:.*]] : memref<f64, 3>) kernel
// CHECK-NOT: memref.load
// CHECK: enzyme.autodiff_region
// CHECK: memref.store %{{.*}}, %[[SMEM]][]
// CHECK-NEXT: %[[LOAD:.*]] = memref.load %[[OUT]][]
// CHECK: arith.addf %{{.*}}, %[[LOAD]]
// CHECK: enzyme.yield
gpu.module @mod {
  gpu.func @gpu_func_workgroup_attribution(%x: f64, %dx: f64, %out: memref<f64>)
      workgroup(%smem: memref<f64, 3>) kernel {
    %result = enzyme.autodiff_region(%x, %dx) {
    ^bb0(%active: f64):
      memref.store %active, %smem[] : memref<f64, 3>
      %value = memref.load %out[] : memref<f64>
      %sum = arith.addf %active, %value : f64
      enzyme.yield %sum : f64
    } <{activity = [#enzyme.activity<enzyme_active>], ret_activity = [#enzyme.activity<enzyme_activenoneed>]}> : (f64, f64) -> f64
    memref.store %result, %out[] : memref<f64>
    gpu.return
  }
}
