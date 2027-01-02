// RUN: %eopt %s --split-input-file --outline-enzyme-regions | FileCheck %s --check-prefix=OUTLINE
// RUN: %eopt %s --split-input-file --pass-pipeline='builtin.module(outline-enzyme-regions,enzyme{postpasses="canonicalize,remove-unnecessary-enzyme-ops,canonicalize"},inline,canonicalize,symbol-dce)' | FileCheck %s
// RUN: %eopt %s --split-input-file --pass-pipeline='builtin.module(outline-enzyme-regions,inline-enzyme-regions,symbol-dce,outline-enzyme-regions,enzyme{postpasses="canonicalize,remove-unnecessary-enzyme-ops,canonicalize"},inline,canonicalize,symbol-dce)' | FileCheck %s

// Immutable captures are constant at the region's differentiation boundary, even when
// they have the same incoming SSA value as an explicit active argument.
// Check the generated derivatives in both AD modes, directly and after an
// inline/outline round trip. Inlining exposes the derivative formulas
// without requiring a separate execution toolchain.

// CHECK-LABEL: func.func @capture_reverse
// CHECK-SAME: (%[[X:.*]]: f64, %[[SEED:.*]]: f64)
// CHECK-NEXT: %[[THREE:.*]] = arith.constant 3.000000e+00 : f64
// CHECK-NEXT: %[[DX:.*]] = arith.mulf %[[SEED]], %[[X]]
// CHECK-NEXT: %[[RESULT:.*]] = arith.mulf %[[DX]], %[[THREE]]
// CHECK-NEXT: return %[[RESULT]] : f64
func.func @capture_reverse(%x: f64, %seed: f64) -> f64 {
  %gradient = enzyme.autodiff_region(%x, %seed) {
  ^bb0(%y: f64):
    %three = arith.constant 3.0 : f64
    %a = arith.mulf %three, %y : f64
    %b = arith.mulf %a, %x : f64
    enzyme.yield %b : f64
  } <{activity = [#enzyme.activity<enzyme_active>], ret_activity = [#enzyme.activity<enzyme_activenoneed>]}> : (f64, f64) -> f64
  return %gradient : f64
}

// CHECK-LABEL: func.func @capture_forward
// CHECK-SAME: (%[[X:.*]]: f64, %[[SEED:.*]]: f64)
// CHECK-NEXT: %[[THREE:.*]] = arith.constant 3.000000e+00 : f64
// CHECK-NEXT: %[[D3:.*]] = arith.mulf %[[SEED]], %[[THREE]]
// CHECK-NEXT: %[[RESULT:.*]] = arith.mulf %[[D3]], %[[X]]
// CHECK-NEXT: return %[[RESULT]] : f64
func.func @capture_forward(%x: f64, %seed: f64) -> f64 {
  %tangent = enzyme.fwddiff_region(%x, %seed) {
  ^bb0(%y: f64):
    %three = arith.constant 3.0 : f64
    %a = arith.mulf %three, %y : f64
    %b = arith.mulf %a, %x : f64
    enzyme.yield %b : f64
  } <{activity = [#enzyme.activity<enzyme_dup>], ret_activity = [#enzyme.activity<enzyme_dupnoneed>]}> : (f64, f64) -> f64
  return %tangent : f64
}

// The same value occurs in two active slots, an explicit constant slot and a
// capture. The two active slots must keep their independent differentiation
// roles, and neither constant occurrence contributes a derivative.
// CHECK-LABEL: func.func @repeated_reverse
// CHECK-SAME: (%[[X:.*]]: f64, %[[SEED:.*]]: f64)
// CHECK-NEXT: %[[DZ:.*]] = arith.mulf %[[SEED]], %[[X]]
// CHECK-NEXT: %[[DY:.*]] = arith.mulf %[[SEED]], %[[X]]
// CHECK-NEXT: return %[[DY]], %[[DZ]] : f64, f64
func.func @repeated_reverse(%x: f64, %seed: f64) -> (f64, f64) {
  %gradients:2 = enzyme.autodiff_region(%x, %x, %x, %seed) {
  ^bb0(%y: f64, %c: f64, %z: f64):
    %a = arith.mulf %y, %c : f64
    %b = arith.mulf %z, %x : f64
    %sum = arith.addf %a, %b : f64
    enzyme.yield %sum : f64
  } <{activity = [#enzyme.activity<enzyme_active>, #enzyme.activity<enzyme_const>, #enzyme.activity<enzyme_active>], ret_activity = [#enzyme.activity<enzyme_activenoneed>]}> : (f64, f64, f64, f64) -> (f64, f64)
  return %gradients#0, %gradients#1 : f64, f64
}

// CHECK-LABEL: func.func @repeated_forward
// CHECK-SAME: (%[[X:.*]]: f64, %[[DY:.*]]: f64, %[[DZ:.*]]: f64)
// CHECK-NEXT: %[[A:.*]] = arith.mulf %[[DY]], %[[X]]
// CHECK-NEXT: %[[B:.*]] = arith.mulf %[[DZ]], %[[X]]
// CHECK-NEXT: %[[RESULT:.*]] = arith.addf %[[A]], %[[B]]
// CHECK-NEXT: return %[[RESULT]] : f64
func.func @repeated_forward(%x: f64, %dy: f64, %dz: f64) -> f64 {
  %tangent = enzyme.fwddiff_region(%x, %dy, %x, %x, %dz) {
  ^bb0(%y: f64, %c: f64, %z: f64):
    %a = arith.mulf %y, %c : f64
    %b = arith.mulf %z, %x : f64
    %sum = arith.addf %a, %b : f64
    enzyme.yield %sum : f64
  } <{activity = [#enzyme.activity<enzyme_dup>, #enzyme.activity<enzyme_const>, #enzyme.activity<enzyme_dup>], ret_activity = [#enzyme.activity<enzyme_dupnoneed>]}> : (f64, f64, f64, f64, f64) -> f64
  return %tangent : f64
}

// Scalar SCF equivalent of Enzyme-JAX #3204: start at .2, repeatedly compute
// d/dy(3*y*x) at y=x while x<1. Correct steps are .2 -> .6 -> 1.8; conflating
// the capture with the active argument produces .2 -> 1.2 instead.
// CHECK-LABEL: func.func @loop_reverse()
// CHECK-NEXT: %[[THREE:.*]] = arith.constant 3.000000e+00 : f64
// CHECK-NEXT: %[[INITIAL:.*]] = arith.constant 2.000000e-01 : f64
// CHECK-NEXT: %[[ONE:.*]] = arith.constant 1.000000e+00 : f64
// CHECK-NEXT: %[[RESULT:.*]] = scf.while (%[[X:.*]] = %[[INITIAL]])
// CHECK-NEXT: %[[CONTINUE:.*]] = arith.cmpf olt, %[[X]], %[[ONE]] : f64
// CHECK-NEXT: scf.condition(%[[CONTINUE]]) %[[X]] : f64
// CHECK-NEXT: } do {
// CHECK-NEXT: ^bb0(%[[X:.*]]: f64):
// CHECK-NEXT: %[[NEXT:.*]] = arith.mulf %[[X]], %[[THREE]]
// CHECK-NEXT: scf.yield %[[NEXT]] : f64
// CHECK: return %[[RESULT]] : f64
func.func @loop_reverse() -> f64 {
  %initial = arith.constant 0.2 : f64
  %one = arith.constant 1.0 : f64
  %result = scf.while (%x = %initial) : (f64) -> f64 {
    %continue = arith.cmpf olt, %x, %one : f64
    scf.condition(%continue) %x : f64
  } do {
  ^bb0(%x: f64):
    %gradient = enzyme.autodiff_region(%x, %one) {
    ^bb0(%y: f64):
      %three = arith.constant 3.0 : f64
      %a = arith.mulf %three, %y : f64
      %b = arith.mulf %a, %x : f64
      enzyme.yield %b : f64
    } <{activity = [#enzyme.activity<enzyme_active>], ret_activity = [#enzyme.activity<enzyme_activenoneed>]}> : (f64, f64) -> f64
    scf.yield %gradient : f64
  }
  return %result : f64
}

// CHECK-LABEL: func.func @loop_forward()
// CHECK-NEXT: %[[THREE:.*]] = arith.constant 3.000000e+00 : f64
// CHECK-NEXT: %[[INITIAL:.*]] = arith.constant 2.000000e-01 : f64
// CHECK-NEXT: %[[ONE:.*]] = arith.constant 1.000000e+00 : f64
// CHECK-NEXT: %[[RESULT:.*]] = scf.while (%[[X:.*]] = %[[INITIAL]])
// CHECK-NEXT: %[[CONTINUE:.*]] = arith.cmpf olt, %[[X]], %[[ONE]] : f64
// CHECK-NEXT: scf.condition(%[[CONTINUE]]) %[[X]] : f64
// CHECK-NEXT: } do {
// CHECK-NEXT: ^bb0(%[[X:.*]]: f64):
// CHECK-NEXT: %[[NEXT:.*]] = arith.mulf %[[X]], %[[THREE]]
// CHECK-NEXT: scf.yield %[[NEXT]] : f64
// CHECK: return %[[RESULT]] : f64
func.func @loop_forward() -> f64 {
  %initial = arith.constant 0.2 : f64
  %one = arith.constant 1.0 : f64
  %result = scf.while (%x = %initial) : (f64) -> f64 {
    %continue = arith.cmpf olt, %x, %one : f64
    scf.condition(%continue) %x : f64
  } do {
  ^bb0(%x: f64):
    %tangent = enzyme.fwddiff_region(%x, %one) {
    ^bb0(%y: f64):
      %three = arith.constant 3.0 : f64
      %a = arith.mulf %three, %y : f64
      %b = arith.mulf %a, %x : f64
      enzyme.yield %b : f64
    } <{activity = [#enzyme.activity<enzyme_dup>], ret_activity = [#enzyme.activity<enzyme_dupnoneed>]}> : (f64, f64) -> f64
    scf.yield %tangent : f64
  }
  return %result : f64
}

// Computations on captured or explicitly inactive values stay inactive for
// this derivative, even though the caller's x is also the incoming value of
// active y.
// CHECK-LABEL: func.func @inactive_coefficient_reverse
// CHECK-SAME: (%[[X:.*]]: f64, %[[SEED:.*]]: f64)
// CHECK-NEXT: %[[THREE:.*]] = arith.constant 3.000000e+00 : f64
// CHECK-NEXT: %[[SQUARE:.*]] = arith.mulf %[[X]], %[[X]]
// CHECK-NEXT: %[[COEFFICIENT:.*]] = arith.addf %[[SQUARE]], %[[THREE]]
// CHECK-NEXT: %[[RESULT:.*]] = arith.mulf %[[SEED]], %[[COEFFICIENT]]
// CHECK-NEXT: return %[[RESULT]] : f64
func.func @inactive_coefficient_reverse(%x: f64, %seed: f64) -> f64 {
  %gradient = enzyme.autodiff_region(%x, %x, %seed) {
  ^bb0(%y: f64, %c: f64):
    %three = arith.constant 3.0 : f64
    %square = arith.mulf %c, %x : f64
    %coefficient = arith.addf %square, %three : f64
    %product = arith.mulf %y, %coefficient : f64
    enzyme.yield %product : f64
  } <{activity = [#enzyme.activity<enzyme_active>, #enzyme.activity<enzyme_const>], ret_activity = [#enzyme.activity<enzyme_activenoneed>]}> : (f64, f64, f64) -> f64
  return %gradient : f64
}

// CHECK-LABEL: func.func @inactive_coefficient_forward
// CHECK-SAME: (%[[X:.*]]: f64, %[[SEED:.*]]: f64)
// CHECK-NEXT: %[[THREE:.*]] = arith.constant 3.000000e+00 : f64
// CHECK-NEXT: %[[SQUARE:.*]] = arith.mulf %[[X]], %[[X]]
// CHECK-NEXT: %[[COEFFICIENT:.*]] = arith.addf %[[SQUARE]], %[[THREE]]
// CHECK-NEXT: %[[RESULT:.*]] = arith.mulf %[[SEED]], %[[COEFFICIENT]]
// CHECK-NEXT: return %[[RESULT]] : f64
func.func @inactive_coefficient_forward(%x: f64, %seed: f64) -> f64 {
  %tangent = enzyme.fwddiff_region(%x, %seed, %x) {
  ^bb0(%y: f64, %c: f64):
    %three = arith.constant 3.0 : f64
    %square = arith.mulf %c, %x : f64
    %coefficient = arith.addf %square, %three : f64
    %product = arith.mulf %y, %coefficient : f64
    enzyme.yield %product : f64
  } <{activity = [#enzyme.activity<enzyme_dup>, #enzyme.activity<enzyme_const>], ret_activity = [#enzyme.activity<enzyme_dupnoneed>]}> : (f64, f64, f64) -> f64
  return %tangent : f64
}

// Derivative postpasses remove temporary reverse caches before differentiating
// the generated derivative again. Constant at an inner boundary does not mean
// constant at an enclosing boundary. The inner derivative is 3*x and its outer
// derivative is 3, since the inner capture is active in the outer region.
// CHECK-LABEL: func.func @nested_forward
// CHECK-SAME: (%[[X:.*]]: f64, %[[SEED:.*]]: f64)
// CHECK-NEXT: %[[THREE:.*]] = arith.constant 3.000000e+00 : f64
// CHECK-NEXT: %[[RESULT:.*]] = arith.mulf %[[SEED]], %[[THREE]]
// CHECK-NEXT: return %[[RESULT]] : f64
func.func @nested_forward(%x: f64, %seed: f64) -> f64 {
  %one = arith.constant 1.0 : f64
  %outer = enzyme.fwddiff_region(%x, %seed) {
  ^bb0(%outer_x: f64):
    %inner = enzyme.fwddiff_region(%outer_x, %one) {
    ^bb0(%inner_y: f64):
      %three = arith.constant 3.0 : f64
      %a = arith.mulf %three, %inner_y : f64
      %b = arith.mulf %a, %outer_x : f64
      enzyme.yield %b : f64
    } <{activity = [#enzyme.activity<enzyme_dup>], ret_activity = [#enzyme.activity<enzyme_dupnoneed>]}> : (f64, f64) -> f64
    enzyme.yield %inner : f64
  } <{activity = [#enzyme.activity<enzyme_dup>], ret_activity = [#enzyme.activity<enzyme_dupnoneed>]}> : (f64, f64) -> f64
  return %outer : f64
}

// CHECK-LABEL: func.func @nested_reverse
// CHECK-SAME: (%[[X:.*]]: f64, %[[SEED:.*]]: f64)
// CHECK-NEXT: %[[THREE:.*]] = arith.constant 3.000000e+00 : f64
// CHECK-NEXT: %[[RESULT:.*]] = arith.mulf %[[SEED]], %[[THREE]]
// CHECK-NEXT: return %[[RESULT]] : f64
func.func @nested_reverse(%x: f64, %seed: f64) -> f64 {
  %one = arith.constant 1.0 : f64
  %outer = enzyme.autodiff_region(%x, %seed) {
  ^bb0(%outer_x: f64):
    %inner = enzyme.autodiff_region(%outer_x, %one) {
    ^bb0(%inner_y: f64):
      %three = arith.constant 3.0 : f64
      %a = arith.mulf %three, %inner_y : f64
      %b = arith.mulf %a, %outer_x : f64
      enzyme.yield %b : f64
    } <{activity = [#enzyme.activity<enzyme_active>], ret_activity = [#enzyme.activity<enzyme_activenoneed>]}> : (f64, f64) -> f64
    enzyme.yield %inner : f64
  } <{activity = [#enzyme.activity<enzyme_active>], ret_activity = [#enzyme.activity<enzyme_activenoneed>]}> : (f64, f64) -> f64
  return %outer : f64
}

// CHECK-LABEL: func.func @nested_forward_over_reverse
// CHECK-SAME: (%[[X:.*]]: f64, %[[SEED:.*]]: f64)
// CHECK-NEXT: %[[THREE:.*]] = arith.constant 3.000000e+00 : f64
// CHECK-NEXT: %[[RESULT:.*]] = arith.mulf %[[SEED]], %[[THREE]]
// CHECK-NEXT: return %[[RESULT]] : f64
func.func @nested_forward_over_reverse(%x: f64, %seed: f64) -> f64 {
  %one = arith.constant 1.0 : f64
  %outer = enzyme.fwddiff_region(%x, %seed) {
  ^bb0(%outer_x: f64):
    %inner = enzyme.autodiff_region(%outer_x, %one) {
    ^bb0(%inner_y: f64):
      %three = arith.constant 3.0 : f64
      %a = arith.mulf %three, %inner_y : f64
      %b = arith.mulf %a, %outer_x : f64
      enzyme.yield %b : f64
    } <{activity = [#enzyme.activity<enzyme_active>], ret_activity = [#enzyme.activity<enzyme_activenoneed>]}> : (f64, f64) -> f64
    enzyme.yield %inner : f64
  } <{activity = [#enzyme.activity<enzyme_dup>], ret_activity = [#enzyme.activity<enzyme_dupnoneed>]}> : (f64, f64) -> f64
  return %outer : f64
}

// CHECK-LABEL: func.func @nested_reverse_over_forward
// CHECK-SAME: (%[[X:.*]]: f64, %[[SEED:.*]]: f64)
// CHECK-NEXT: %[[THREE:.*]] = arith.constant 3.000000e+00 : f64
// CHECK-NEXT: %[[RESULT:.*]] = arith.mulf %[[SEED]], %[[THREE]]
// CHECK-NEXT: return %[[RESULT]] : f64
func.func @nested_reverse_over_forward(%x: f64, %seed: f64) -> f64 {
  %one = arith.constant 1.0 : f64
  %outer = enzyme.autodiff_region(%x, %seed) {
  ^bb0(%outer_x: f64):
    %inner = enzyme.fwddiff_region(%outer_x, %one) {
    ^bb0(%inner_y: f64):
      %three = arith.constant 3.0 : f64
      %a = arith.mulf %three, %inner_y : f64
      %b = arith.mulf %a, %outer_x : f64
      enzyme.yield %b : f64
    } <{activity = [#enzyme.activity<enzyme_dup>], ret_activity = [#enzyme.activity<enzyme_dupnoneed>]}> : (f64, f64) -> f64
    enzyme.yield %inner : f64
  } <{activity = [#enzyme.activity<enzyme_active>], ret_activity = [#enzyme.activity<enzyme_activenoneed>]}> : (f64, f64) -> f64
  return %outer : f64
}

// -----

// Read-only buffers can alias each other or a constant primal.
// OUTLINE-LABEL: func.func @read_only(
// OUTLINE-SAME: %[[X:.*]]: f64, %[[DX:.*]]: f64, %[[A:.*]]: memref<f64>, %[[B:.*]]: memref<f64>, %[[C:.*]]: memref<f64>)
// OUTLINE-NOT: memref.alloc
// OUTLINE: enzyme.fwddiff @read_only_to_fwddiff0(%[[X]], %[[DX]], %[[A]], %[[B]], %[[C]])
// OUTLINE-SAME: activity = [#enzyme.activity<enzyme_dup>, #enzyme.activity<enzyme_const>, #enzyme.activity<enzyme_const>, #enzyme.activity<enzyme_const>]
// CHECK-LABEL: func.func @read_only(
// CHECK-SAME: %{{.*}}: f64, %[[DX:.*]]: f64,
// CHECK-NOT: memref.alloc
// CHECK: arith.mulf %[[DX]],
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
// OUTLINE-LABEL: func.func @write(
// OUTLINE-SAME: %[[X:.*]]: f64, %[[DX:.*]]: f64, %[[V:.*]]: memref<?xf64>)
// OUTLINE: %[[N:.*]] = memref.dim %[[V]],
// OUTLINE-NEXT: %[[DV:.*]] = memref.alloc(%[[N]]) : memref<?xf64>
// OUTLINE-NEXT: enzyme.fill_zero %[[DV]]
// OUTLINE-NEXT: enzyme.fwddiff @write_to_fwddiff0(%[[X]], %[[DX]], %[[V]], %[[DV]])
// OUTLINE-SAME: activity = [#enzyme.activity<enzyme_dup>, #enzyme.activity<enzyme_dup>]
// OUTLINE-NEXT: memref.dealloc %[[DV]]
// CHECK-LABEL: func.func @write(
// CHECK-SAME: %{{.*}}: f64, %[[DX:.*]]: f64,
// CHECK: %[[DV:.*]] = memref.alloc(
// CHECK: %[[VIEW:.*]] = memref.subview %[[DV]]
// CHECK: memref.store %[[DX]], %[[VIEW]]
// CHECK: %[[DR:.*]] = memref.load %[[DV]]
// CHECK-NEXT: memref.dealloc %[[DV]]
// CHECK-NEXT: return %[[DR]]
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
// OUTLINE-LABEL: func.func @shared_capture(
// OUTLINE-SAME: %[[X:.*]]: f64, %[[SEED:.*]]: f64, %[[V:.*]]: memref<1xf64>)
// OUTLINE: %[[DV:.*]] = memref.alloc() : memref<1xf64>
// OUTLINE-NEXT: enzyme.fill_zero %[[DV]]
// OUTLINE-NEXT: enzyme.autodiff @shared_capture_to_diff0(%[[X]], %[[V]], %[[DV]], %[[SEED]])
// OUTLINE-SAME: activity = [#enzyme.activity<enzyme_active>, #enzyme.activity<enzyme_dup>]
// OUTLINE-NEXT: memref.dealloc %[[DV]]
// OUTLINE-LABEL: func.func private @shared_capture_to_diff0(
// OUTLINE-SAME: %[[P:.*]]: f64, %[[BUF:.*]]: memref<1xf64>)
// OUTLINE: %[[ALIAS:.*]] = memref.cast %[[BUF]]
// OUTLINE: memref.store %[[P]], %[[BUF]]
// OUTLINE: memref.load %[[ALIAS]]
// CHECK-LABEL: func.func @shared_capture(
// CHECK-SAME: %{{.*}}: f64, %[[SEED:.*]]: f64,
// CHECK: %[[DV:.*]] = memref.alloc()
// CHECK: %[[OLD:.*]] = memref.load %[[DV]]
// CHECK: %[[SUM:.*]] = arith.addf %[[OLD]], %[[SEED]]
// CHECK: memref.store %[[SUM]], %[[DV]]
// CHECK: %[[DX:.*]] = memref.load %[[DV]]
// CHECK: memref.dealloc %[[DV]]
// CHECK-NEXT: return %[[DX]]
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
// OUTLINE-LABEL: func.func @reuse(
// OUTLINE-SAME: %[[V:.*]]: memref<f64>, %[[DV:.*]]: memref<f64>)
// OUTLINE-NOT: memref.alloc
// OUTLINE: enzyme.fwddiff @reuse_to_fwddiff0(%[[V]], %[[DV]]) <activity = [#enzyme.activity<enzyme_dup>]
// OUTLINE-NOT: memref.dealloc
// OUTLINE-LABEL: func.func private @reuse_to_fwddiff0(
// OUTLINE-SAME: %[[P:.*]]: memref<f64>)
// OUTLINE: memref.store %{{.*}}, %[[P]][]
// OUTLINE-NEXT: %{{.*}} = memref.load %[[P]][]
// CHECK-LABEL: func.func @reuse(
// CHECK-SAME: %{{.*}}: memref<f64>, %[[DV:.*]]: memref<f64>)
// CHECK: %[[DSQ:.*]] = arith.addf
// CHECK: memref.store %[[DSQ]], %[[DV]][]
// CHECK: %[[DR:.*]] = memref.load %[[DV]][]
// CHECK-NEXT: return %[[DR]]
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
// OUTLINE-LABEL: func.func @independent(
// OUTLINE-SAME: %[[X:.*]]: memref<f64>, %[[DX:.*]]: memref<f64>)
// OUTLINE: %[[V:.*]] = memref.alloc()
// OUTLINE-NEXT: %[[DV:.*]] = memref.alloc()
// OUTLINE-NEXT: enzyme.fill_zero %[[DV]]
// OUTLINE-NEXT: enzyme.fwddiff @independent_to_fwddiff0(%[[X]], %[[DX]], %[[V]], %[[DV]])
// OUTLINE-NEXT: memref.dealloc %[[DV]]
// OUTLINE-NEXT: memref.dealloc %[[V]]
// CHECK-LABEL: func.func @independent(
// CHECK-SAME: %{{.*}}: memref<f64>, %[[DX:.*]]: memref<f64>)
// CHECK: %[[TANGENT:.*]] = memref.load %[[DX]][]
// CHECK: memref.store %[[TANGENT]],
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
