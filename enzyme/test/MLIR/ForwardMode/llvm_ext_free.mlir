// RUN: %eopt --enzyme --canonicalize --remove-unnecessary-enzyme-ops %s | FileCheck %s

// The shadow of a heap allocation lives exactly as long as the allocation, so
// freeing the allocation frees its shadow.
//
// llvm_ext.free is declared InactiveOp, which attaches an ActivityOpInterface
// and nothing else, so forward mode had no rule for a free of differentiated
// memory and stopped at "could not compute the adjoint for this operation".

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

  func.func @df(%x: f64, %dx: f64) -> f64 {
    %dr = enzyme.fwddiff @f(%x, %dx) <{
      activity = [#enzyme.activity<enzyme_dup>],
      ret_activity = [#enzyme.activity<enzyme_dupnoneed>]
    }> : (f64, f64) -> f64
    return %dr : f64
  }
}

// CHECK-LABEL: llvm.func @fwddiffef(
// CHECK:         %[[dp:.+]] = llvm_ext.alloc %{{.+}} : (i64) -> !llvm.ptr
// CHECK:         %[[p:.+]] = llvm_ext.alloc %{{.+}} : (i64) -> !llvm.ptr
// CHECK-DAG:     llvm_ext.free %[[dp]] : !llvm.ptr
// CHECK-DAG:     llvm_ext.free %[[p]] : !llvm.ptr
// CHECK:         llvm.return
