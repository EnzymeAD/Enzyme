// RUN: %eopt %s --split-input-file --outline-enzyme-regions --verify-diagnostics

// The derivative of a read depends on whether the capture aliases the primal.
func.func @active_read(%x: memref<f64>, %dx: memref<f64>, %v: memref<f64>) -> f64 {
  // expected-error@+1 {{ambiguous alias between AD region buffers}}
  %d = enzyme.fwddiff_region(%x, %dx) {
  ^bb0(%p: memref<f64>):
    %r = memref.load %v[] : memref<f64>
    enzyme.yield %r : f64
  } <{activity = [#enzyme.activity<enzyme_dup>], ret_activity = [#enzyme.activity<enzyme_dupnoneed>]}> : (memref<f64>, memref<f64>) -> f64
  return %d : f64
}

// -----

func.func @two_captures(%x: f64, %dx: f64, %v: memref<f64>, %w: memref<f64>) -> f64 {
  // expected-error@+1 {{ambiguous alias between AD region buffers}}
  %d = enzyme.autodiff_region(%x, %dx) {
  ^bb0(%p: f64):
    memref.store %p, %v[] : memref<f64>
    %r = memref.load %w[] : memref<f64>
    enzyme.yield %r : f64
  } <{activity = [#enzyme.activity<enzyme_active>], ret_activity = [#enzyme.activity<enzyme_activenoneed>]}> : (f64, f64) -> f64
  return %d : f64
}

// -----

// The write through the block argument also affects the capture.
func.func @constant_primal(%v: memref<f64>, %x: f64, %dx: f64) -> f64 {
  // expected-error@+1 {{cannot write to a capture aliasing a constant primal}}
  %d = enzyme.fwddiff_region(%v, %x, %dx) {
  ^bb0(%buf: memref<f64>, %p: f64):
    memref.store %p, %buf[] : memref<f64>
    %r = memref.load %v[] : memref<f64>
    enzyme.yield %r : f64
  } <{activity = [#enzyme.activity<enzyme_const>, #enzyme.activity<enzyme_dup>], ret_activity = [#enzyme.activity<enzyme_dupnoneed>]}> : (memref<f64>, f64, f64) -> f64
  return %d : f64
}

// -----

func.func @conflict(%x: memref<f64>, %dx: memref<f64>, %dy: memref<f64>) -> f64 {
  // expected-error@+1 {{conflicting shadows for aliased primal buffers}}
  %d = enzyme.fwddiff_region(%x, %dx, %x, %dy) {
  ^bb0(%p: memref<f64>, %q: memref<f64>):
    %r = memref.load %x[] : memref<f64>
    enzyme.yield %r : f64
  } <{activity = [#enzyme.activity<enzyme_dup>, #enzyme.activity<enzyme_dup>], ret_activity = [#enzyme.activity<enzyme_dupnoneed>]}> : (memref<f64>, memref<f64>, memref<f64>, memref<f64>) -> f64
  return %d : f64
}

// -----

func.func @escape(%v: memref<f64>, %x: f64, %dx: f64) -> memref<f64> {
  // expected-error@+1 {{temporary shadow of captured buffer would escape}}
  %d = enzyme.fwddiff_region(%x, %dx) {
  ^bb0(%p: f64):
    memref.store %p, %v[] : memref<f64>
    enzyme.yield %v : memref<f64>
  } <{activity = [#enzyme.activity<enzyme_dup>], ret_activity = [#enzyme.activity<enzyme_dupnoneed>]}> : (f64, f64) -> memref<f64>
  return %d : memref<f64>
}

// -----

func.func private @unknown(memref<f64>)
func.func @call(%v: memref<f64>) {
  enzyme.fwddiff_region() {
    // expected-error@+1 {{cannot determine effects on AD region buffer}}
    func.call @unknown(%v) : (memref<f64>) -> ()
    enzyme.yield
  } <{activity = [], ret_activity = []}> : () -> ()
  return
}

// -----

func.func @free(%v: memref<f64>) {
  enzyme.fwddiff_region() {
    // expected-error@+1 {{expected only reads and writes to AD region buffer}}
    memref.dealloc %v : memref<f64>
    enzyme.yield
  } <{activity = [], ret_activity = []}> : () -> ()
  return
}

// -----

// Equal types and the same base allocation do not imply equal views.
func.func @shifted(%v: memref<3xf64>, %x: f64, %dx: f64, %i: index, %j: index) -> f64 {
  %a = memref.subview %v[%i] [2] [1] : memref<3xf64> to memref<2xf64, strided<[1], offset: ?>>
  %b = memref.subview %v[%j] [2] [1] : memref<3xf64> to memref<2xf64, strided<[1], offset: ?>>
  // expected-error@+1 {{ambiguous alias between AD region buffers}}
  %d = enzyme.fwddiff_region(%x, %dx) {
  ^bb0(%p: f64):
    %zero = arith.constant 0 : index
    memref.store %p, %a[%zero] : memref<2xf64, strided<[1], offset: ?>>
    %r = memref.load %b[%zero] : memref<2xf64, strided<[1], offset: ?>>
    enzyme.yield %r : f64
  } <{activity = [#enzyme.activity<enzyme_dup>], ret_activity = [#enzyme.activity<enzyme_dupnoneed>]}> : (f64, f64) -> f64
  return %d : f64
}

// -----

// An opaque pointer provides no extent for allocating a temporary shadow.
func.func @unknown_size(%v: !llvm.ptr, %x: f64, %dx: f64) {
  // expected-error@+1 {{temporary shadow requires a ranked identity-layout memref and width one}}
  enzyme.fwddiff_region(%x, %dx) {
  ^bb0(%p: f64):
    llvm.store %p, %v : f64, !llvm.ptr
    enzyme.yield
  } <{activity = [#enzyme.activity<enzyme_dup>], ret_activity = []}> : (f64, f64) -> ()
  return
}
