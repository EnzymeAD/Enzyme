// RUN: %eopt --enzyme --canonicalize --remove-unnecessary-enzyme-ops --enzyme-simplify-math %s | FileCheck %s

// In reverse mode the shadow of a heap allocation outlives the allocation: the
// reverse sweep accumulates into it after the forward sweep has freed the
// memory it shadows. The primal is freed where the function freed it, and the
// shadow is left for the reverse sweep.
//
// A free of differentiated memory had no reverse rule and stopped at "could
// not compute the adjoint for this operation".

module {
  llvm.func @f(%x: f64) -> f64 {
    %n = llvm.mlir.constant(8 : i64) : i64
    %p = llvm_ext.alloc %n : (i64) -> !llvm.ptr
    llvm.store %x, %p : f64, !llvm.ptr
    %v = llvm.load %p : !llvm.ptr -> f64
    %r = arith.mulf %v, %v : f64
    llvm_ext.free %p : !llvm.ptr
    llvm.return %r : f64
  }

  func.func @df(%x: f64, %dr: f64) -> f64 {
    %dx = enzyme.autodiff @f(%x, %dr) <{
      activity = [#enzyme.activity<enzyme_active>],
      ret_activity = [#enzyme.activity<enzyme_activenoneed>]
    }> : (f64, f64) -> f64
    return %dx : f64
  }
}

// CHECK-LABEL: llvm.func @diffef(
// CHECK:         %[[dp:.+]] = llvm_ext.alloc %{{.+}} : (i64) -> !llvm.ptr
// CHECK:         %[[p:.+]] = llvm_ext.alloc %{{.+}} : (i64) -> !llvm.ptr
// CHECK:         llvm_ext.free %[[p]] : !llvm.ptr
// The reverse sweep still reads the shadow after the primal is gone.
// CHECK:         llvm.load %[[dp]] : !llvm.ptr -> f64
// CHECK-NOT:     llvm_ext.free %[[dp]]
// CHECK:         llvm.return
