// RUN: %eopt --enzyme --canonicalize --remove-unnecessary-enzyme-ops --enzyme-simplify-math %s | FileCheck %s

// The shadow of a heap allocation is another heap allocation, and the reverse
// sweep accumulates into it: the adjoint of the load below adds to the shadow
// slot before the adjoint of the store reads it back. malloc hands out
// whatever was there before, so the shadow has to be cleared where it is
// made, as the shadow of an llvm.alloca or a memref.alloc already is.

module {
  llvm.func @f(%x: f64) -> f64 {
    %n = llvm.mlir.constant(8 : i64) : i64
    %p = llvm_ext.alloc %n : (i64) -> !llvm.ptr
    llvm.store %x, %p : f64, !llvm.ptr
    %v = llvm.load %p : !llvm.ptr -> f64
    %r = arith.mulf %v, %v : f64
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
// CHECK-DAG:     %[[n:.+]] = llvm.mlir.constant(8 : i64) : i64
// CHECK-DAG:     %[[zero:.+]] = llvm.mlir.constant(0 : i8) : i8
// CHECK:         %[[dp:.+]] = llvm_ext.alloc %[[n]] : (i64) -> !llvm.ptr
// CHECK-NEXT:    "llvm.intr.memset"(%[[dp]], %[[zero]], %[[n]])
// CHECK:         %[[p:.+]] = llvm_ext.alloc %[[n]] : (i64) -> !llvm.ptr
// The adjoint of the load accumulates into the cleared shadow.
// CHECK:         %[[old:.+]] = llvm.load %[[dp]] : !llvm.ptr -> f64
// CHECK:         llvm.store %{{.+}}, %[[dp]] : f64, !llvm.ptr
