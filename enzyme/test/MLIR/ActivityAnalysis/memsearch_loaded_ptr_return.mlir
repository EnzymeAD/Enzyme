// RUN: %eopt --print-activity-analysis="dataflow=false annotate=true" --split-input-file %s 2>&1 | FileCheck %s
// RUN: %eopt --print-activity-analysis="dataflow=false annotate=true duplicated-ret=true" --split-input-file %s 2>&1 | FileCheck %s --check-prefix=DUPRET

// Storing a constant handle into a stack slot whose loaded handle is returned
// actively must keep the slot and load active so the writer maintains a shadow.
// CHECK-LABEL: func.func @memref_const_store_ret_dup(
// CHECK: memref.alloca() {enzyme.ici = true, enzyme.res_icv0 = false} : memref<memref<f64>>
// CHECK: memref.load {{.*}}enzyme.ici = false, enzyme.res_icv0 = false
// DUPRET-LABEL: func.func @memref_const_store_ret_dup(
// DUPRET: memref.alloca() {enzyme.ici = true, enzyme.res_icv0 = false} : memref<memref<f64>>
// DUPRET: memref.load {{.*}}enzyme.ici = false, enzyme.res_icv0 = false
func.func @memref_const_store_ret_dup(%x: memref<f64> {enzyme.const}) -> memref<f64> {
  %slot = memref.alloca() : memref<memref<f64>>
  memref.store %x, %slot[] : memref<memref<f64>>
  %p = memref.load %slot[] : memref<memref<f64>>
  return %p : memref<f64>
}

// -----

// A loaded pointer packed into an LLVM struct returned actively (duplicated-ret)
// keeps the slot and load active, while a constant struct return (default)
// leaves them constant.
// CHECK-LABEL: func.func @llvm_const_store_ret_struct(
// CHECK: llvm.alloca {{.*}}enzyme.ici = true, enzyme.res_icv0 = true
// CHECK: llvm.load {{.*}}enzyme.ici = true, enzyme.res_icv0 = true
// DUPRET-LABEL: func.func @llvm_const_store_ret_struct(
// DUPRET: llvm.alloca {{.*}}enzyme.ici = true, enzyme.res_icv0 = false
// DUPRET: llvm.load {{.*}}enzyme.ici = false, enzyme.res_icv0 = false
// DUPRET: llvm.insertvalue {{.*}}enzyme.ici = false, enzyme.res_icv0 = false
func.func @llvm_const_store_ret_struct(%x: !llvm.ptr {enzyme.const}) -> !llvm.struct<(ptr, f32)> {
  %c1 = llvm.mlir.constant(1 : i64) : i64
  %slot = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
  llvm.store %x, %slot : !llvm.ptr, !llvm.ptr
  %p = llvm.load %slot : !llvm.ptr -> !llvm.ptr
  %u = llvm.mlir.poison : !llvm.struct<(ptr, f32)>
  %s0 = llvm.insertvalue %p, %u[0] : !llvm.struct<(ptr, f32)>
  %f0 = arith.constant 0.0 : f32
  %s1 = llvm.insertvalue %f0, %s0[1] : !llvm.struct<(ptr, f32)>
  return %s1 : !llvm.struct<(ptr, f32)>
}

// -----

// A loaded handle reaching an active return through a region terminator
// (scf.if / scf.yield) must still keep the slot active.
// CHECK-LABEL: func.func @memref_const_store_ret_via_scf_if(
// CHECK: memref.alloca() {enzyme.ici = true, enzyme.res_icv0 = false} : memref<memref<f64>>
// CHECK: memref.load {{.*}}enzyme.ici = false, enzyme.res_icv0 = false
// DUPRET-LABEL: func.func @memref_const_store_ret_via_scf_if(
// DUPRET: memref.alloca() {enzyme.ici = true, enzyme.res_icv0 = false} : memref<memref<f64>>
// DUPRET: memref.load {{.*}}enzyme.ici = false, enzyme.res_icv0 = false
func.func @memref_const_store_ret_via_scf_if(%cond: i1, %x: memref<f64> {enzyme.const}) -> memref<f64> {
  %slot = memref.alloca() : memref<memref<f64>>
  memref.store %x, %slot[] : memref<memref<f64>>
  %res = scf.if %cond -> (memref<f64>) {
    %p = memref.load %slot[] : memref<memref<f64>>
    scf.yield %p : memref<f64>
  } else {
    scf.yield %x : memref<f64>
  }
  return %res : memref<f64>
}

// -----

// When an earlier load reads a scalar before a later load reads a pointer
// returned actively, MEMSEARCH must still inspect the second load.
// CHECK-LABEL: func.func @two_loads_scalar_then_ptr(
// CHECK: llvm.alloca {{.*}}enzyme.ici = true, enzyme.res_icv0 = false
// CHECK: llvm.load {{.*}}enzyme.ici = false, enzyme.res_icv0 = false{{.*}}!llvm.ptr -> !llvm.ptr
// DUPRET-LABEL: func.func @two_loads_scalar_then_ptr(
// DUPRET: llvm.alloca {{.*}}enzyme.ici = true, enzyme.res_icv0 = false
// DUPRET: llvm.load {{.*}}enzyme.ici = false, enzyme.res_icv0 = false{{.*}}!llvm.ptr -> !llvm.ptr
func.func @two_loads_scalar_then_ptr() -> (f32, !llvm.ptr) {
  %c1 = llvm.mlir.constant(1 : i64) : i64
  %c0_i8 = llvm.mlir.constant(0 : i8) : i8
  %c16 = llvm.mlir.constant(16 : i64) : i64
  %slot = llvm.alloca %c1 x !llvm.struct<(f32, ptr)> : (i64) -> !llvm.ptr
  "llvm.intr.memset"(%slot, %c0_i8, %c16) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
  %v = llvm.load %slot : !llvm.ptr -> f32
  %gep = llvm.getelementptr %slot[0, 1] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(f32, ptr)>
  %p = llvm.load %gep : !llvm.ptr -> !llvm.ptr
  return %v, %p : f32, !llvm.ptr
}

// -----

// An unwritten slot (no potentialStore) remains constant even when its loaded
// handle is returned actively.
// CHECK-LABEL: func.func @unwritten_alloca_ret_dup(
// CHECK: memref.alloca() {enzyme.ici = true, enzyme.res_icv0 = true} : memref<memref<f64>>
// CHECK: memref.load {{.*}}enzyme.ici = true, enzyme.res_icv0 = true
// DUPRET-LABEL: func.func @unwritten_alloca_ret_dup(
// DUPRET: memref.alloca() {enzyme.ici = true, enzyme.res_icv0 = true} : memref<memref<f64>>
// DUPRET: memref.load {{.*}}enzyme.ici = true, enzyme.res_icv0 = true
func.func @unwritten_alloca_ret_dup() -> memref<f64> {
  %slot = memref.alloca() : memref<memref<f64>>
  %p = memref.load %slot[] : memref<memref<f64>>
  return %p : memref<f64>
}

// -----

// A constant scalar stored into a slot and returned actively must stay
// constant (MTypeResults::anyPointer returns false for floats).
// CHECK-LABEL: func.func @const_scalar_slot_ret_active(
// CHECK: memref.alloca() {enzyme.ici = true, enzyme.res_icv0 = true} : memref<f64>
// CHECK: memref.load {{.*}}enzyme.ici = true, enzyme.res_icv0 = true
// DUPRET-LABEL: func.func @const_scalar_slot_ret_active(
// DUPRET: memref.alloca() {enzyme.ici = true, enzyme.res_icv0 = true} : memref<f64>
// DUPRET: memref.load {{.*}}enzyme.ici = true, enzyme.res_icv0 = true
func.func @const_scalar_slot_ret_active() -> f64 {
  %slot = memref.alloca() : memref<f64>
  %one = arith.constant 1.0 : f64
  memref.store %one, %slot[] : memref<f64>
  %v = memref.load %slot[] : memref<f64>
  return %v : f64
}

// -----

// A constant scalar loaded and inserted into a pointer-bearing struct returned
// actively must keep the scalar slot constant (anyPointer is false on f32).
// CHECK-LABEL: func.func @const_scalar_into_struct(
// CHECK: llvm.alloca {{.*}}enzyme.ici = true, enzyme.res_icv0 = true
// CHECK: llvm.load {{.*}}enzyme.ici = true, enzyme.res_icv0 = true
// DUPRET-LABEL: func.func @const_scalar_into_struct(
// DUPRET: llvm.alloca {{.*}}enzyme.ici = true, enzyme.res_icv0 = true
// DUPRET: llvm.load {{.*}}enzyme.ici = true, enzyme.res_icv0 = true
func.func @const_scalar_into_struct(%x: !llvm.ptr {enzyme.const}) -> !llvm.struct<(ptr, f32)> {
  %c1 = llvm.mlir.constant(1 : i64) : i64
  %slot = llvm.alloca %c1 x f32 : (i64) -> !llvm.ptr
  %f1 = arith.constant 1.0 : f32
  llvm.store %f1, %slot : f32, !llvm.ptr
  %v = llvm.load %slot : !llvm.ptr -> f32
  %u = llvm.mlir.poison : !llvm.struct<(ptr, f32)>
  %s0 = llvm.insertvalue %x, %u[0] : !llvm.struct<(ptr, f32)>
  %s1 = llvm.insertvalue %v, %s0[1] : !llvm.struct<(ptr, f32)>
  return %s1 : !llvm.struct<(ptr, f32)>
}
