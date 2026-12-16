// RUN: %eopt --print-activity-analysis="dataflow=false annotate=true" %s 2>&1 | FileCheck %s

// A stack slot that only ever holds a pointer taken from the constant argument,
// so the slot and everything loaded from it are constant.
//
// The first search of the slot's users stops at `llvm.store %c, %v`, which is
// not yet known constant, and registers the slot for re-evaluation once it is.
// That store is then found constant in a hypothesis for the slot, which still
// finds the slot active. Importing what that hypothesis found must re-evaluate
// the slot, and the query that triggers re-evaluation must itself return
// constant.

// CHECK-LABEL: func.func @const_slot_reeval(
// CHECK: llvm.alloca {{.*}}enzyme.ici = true, enzyme.res_icv0 = true
// CHECK: llvm.load %{{.*}} {enzyme.ici = true, enzyme.res_icv0 = true} : !llvm.ptr -> !llvm.ptr
// CHECK-NEXT: llvm.store %{{.*}}, %{{.*}} {enzyme.ici = true} : !llvm.ptr, !llvm.ptr
func.func @const_slot_reeval(%x: !llvm.ptr {enzyme.const}) {
  %c1 = llvm.mlir.constant(1 : i64) : i64
  %xdata = llvm.getelementptr %x[1] : (!llvm.ptr) -> !llvm.ptr, f64
  %slot = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
  llvm.store %xdata, %slot : !llvm.ptr, !llvm.ptr
  %v = llvm.load %slot : !llvm.ptr -> !llvm.ptr
  llvm.store %v, %slot : !llvm.ptr, !llvm.ptr
  %c = llvm.load %x : !llvm.ptr -> f64
  llvm.store %c, %v : f64, !llvm.ptr
  return
}
