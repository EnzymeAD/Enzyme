// RUN: %eopt %s --enzyme-wrap="infn=reduce_sum outfn= argTys=enzyme_dup retTys=enzyme_active mode=ReverseModeCombined" --canonicalize --enzyme-simplify-math --remove-unnecessary-enzyme-ops --canonicalize | FileCheck %s

// Binomial checkpointing of a loop that reads a bare !llvm.ptr through a
// getelementptr derived from the induction variable, and mutates that same
// memory as it goes. What this pins beyond
// scf_for_binomial_checkpointing_ptr_mutable (which reads the pointer directly,
// and hints its extent with an llvm.mlir.constant rather than an arith one):
//
//  - the replayed segment re-derives the GEP against the per-checkpoint clone,
//    not against the caller's pointer, so a segment replayed after the buffer
//    has been overwritten still reads what the primal read there;
//  - the adjoint of the load lands in the shadow at the same derived offset.
//
// As in that test, the clone slots hold pointer *handles* -- one clone
// allocated per slot up front -- since a pointer's extent is not in its type.

module {
  func.func @reduce_sum(%buf: !llvm.ptr) -> f64 {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c10 = arith.constant 10 : index
    %init = arith.constant 0.0 : f64

    %sz = arith.constant 10 : i64
    llvm_ext.ptr_size_hint %buf, %sz : !llvm.ptr, i64

    %sum = scf.for %i = %c0 to %c10 step %c1 iter_args(%acc = %init) -> (f64) {
      %idx = arith.index_cast %i : index to i64
      %derived = llvm.getelementptr inbounds %buf[%idx] : (!llvm.ptr, i64) -> !llvm.ptr, f64
      %val = llvm.load %derived : !llvm.ptr -> f64

      %new_acc = arith.addf %acc, %val : f64
      llvm.store %new_acc, %buf : f64, !llvm.ptr
      scf.yield %new_acc : f64
    } {enzyme.enable_checkpointing = true,
       enzyme.binomial_checkpointing,
       enzyme.checkpoint_period=4,
       enzyme.disable_mincut=true}

    return %sum : f64
  }
}

// CHECK:  func.func @reduce_sum(%arg0: !llvm.ptr, %arg1: !llvm.ptr, %arg2: f64) {
// CHECK-NEXT:    %c9 = arith.constant 9 : index
// CHECK-NEXT:    %c40_i64 = arith.constant 40 : i64
// CHECK-NEXT:    %c4 = arith.constant 4 : index
// CHECK-NEXT:    %c10_i64 = arith.constant 10 : i64
// CHECK-NEXT:    %c10 = arith.constant 10 : index
// CHECK-NEXT:    %c1 = arith.constant 1 : index
// CHECK-NEXT:    %c0 = arith.constant 0 : index
// CHECK-NEXT:    %cst = arith.constant 0.000000e+00 : f64
// CHECK-NEXT:    llvm_ext.ptr_size_hint %arg0, %c10_i64 : !llvm.ptr, i64
// CHECK-NEXT:    %alloc = memref.alloc() : memref<4xf64>
// CHECK-NEXT:    %alloc_0 = memref.alloc() : memref<4xindex>
// CHECK-NEXT:    %0 = llvm_ext.alloc %c40_i64 : (i64) -> !llvm.ptr
// CHECK-NEXT:    %1:2 = scf.for %arg3 = %c0 to %c4 step %c1 iter_args(%arg4 = %c0, %arg5 = %cst) -> (index, f64) {
// CHECK-NEXT:      memref.store %arg5, %alloc[%arg3] : memref<4xf64>
// CHECK-NEXT:      memref.store %arg4, %alloc_0[%arg3] : memref<4xindex>
// CHECK-NEXT:      %4 = arith.subi %c10, %arg4 : index
// CHECK-NEXT:      %5 = arith.subi %c4, %arg3 : index
// CHECK-NEXT:      %6 = arith.minui %5, %4 : index
// CHECK-NEXT:      %7 = enzyme.binomial_progress %4, %6 : index
// CHECK-NEXT:      %8 = arith.index_cast %arg3 : index to i64
// CHECK-NEXT:      %9 = arith.muli %8, %c10_i64 : i64
// CHECK-NEXT:      %10 = llvm.getelementptr %0[%9] : (!llvm.ptr, i64) -> !llvm.ptr, i8
// CHECK-NEXT:      llvm_ext.memcpy %10, %arg0, %c10_i64 : !llvm.ptr, !llvm.ptr, i64
// CHECK-NEXT:      %11 = scf.for %arg6 = %c0 to %7 step %c1 iter_args(%arg7 = %arg5) -> (f64) {
// CHECK-NEXT:        %13 = arith.addi %arg4, %arg6 : index
// CHECK-NEXT:        %14 = arith.index_cast %13 : index to i64
// CHECK-NEXT:        %15 = llvm.getelementptr %arg0[%14] : (!llvm.ptr, i64) -> !llvm.ptr, f64
// CHECK-NEXT:        %16 = llvm.load %15 : !llvm.ptr -> f64
// CHECK-NEXT:        %17 = arith.addf %arg7, %16 : f64
// CHECK-NEXT:        llvm.store %17, %arg0 : f64, !llvm.ptr
// CHECK-NEXT:        scf.yield %17 : f64
// CHECK-NEXT:      } {enzyme.disable_mincut = true}
// CHECK-NEXT:      %12 = arith.addi %arg4, %7 : index
// CHECK-NEXT:      scf.yield %12, %11 : index, f64
// CHECK-NEXT:    } {enzyme.disable_mincut = true}
// CHECK-NEXT:    %2 = llvm_ext.alloc %c10_i64 : (i64) -> !llvm.ptr
// CHECK-NEXT:    llvm_ext.memcpy %2, %arg0, %c10_i64 : !llvm.ptr, !llvm.ptr, i64
// CHECK-NEXT:    %3:2 = scf.for %arg3 = %c0 to %c10 step %c1 iter_args(%arg4 = %c4, %arg5 = %arg2) -> (index, f64) {
// CHECK-NEXT:      %4 = arith.subi %arg4, %c1 : index
// CHECK-NEXT:      %5 = arith.subi %c10, %arg3 : index
// CHECK-NEXT:      %6 = memref.load %alloc[%4] : memref<4xf64>
// CHECK-NEXT:      %7 = memref.load %alloc_0[%4] : memref<4xindex>
// CHECK-NEXT:      %8 = arith.index_cast %4 : index to i64
// CHECK-NEXT:      %9 = arith.muli %8, %c10_i64 : i64
// CHECK-NEXT:      %10 = llvm.getelementptr %0[%9] : (!llvm.ptr, i64) -> !llvm.ptr, i8
// CHECK-NEXT:      llvm_ext.memcpy %2, %10, %c10_i64 : !llvm.ptr, !llvm.ptr, i64
// CHECK-NEXT:      %11:3 = scf.while (%arg6 = %7, %arg7 = %4, %arg8 = %6) : (index, index, f64) -> (index, index, f64) {
// CHECK-NEXT:        %22 = arith.addi %arg6, %c1 : index
// CHECK-NEXT:        %23 = arith.cmpi slt, %22, %5 : index
// CHECK-NEXT:        scf.condition(%23) %arg6, %arg7, %arg8 : index, index, f64
// CHECK-NEXT:      } do {
// CHECK-NEXT:      ^bb0(%arg6: index, %arg7: index, %arg8: f64):
// CHECK-NEXT:        %22 = arith.subi %5, %arg6 : index
// CHECK-NEXT:        %23 = arith.subi %c4, %arg7 : index
// CHECK-NEXT:        %24 = arith.minui %23, %22 : index
// CHECK-NEXT:        %25 = enzyme.binomial_progress %22, %24 : index
// CHECK-NEXT:        memref.store %arg8, %alloc[%arg7] : memref<4xf64>
// CHECK-NEXT:        memref.store %arg6, %alloc_0[%arg7] : memref<4xindex>
// CHECK-NEXT:        %26 = arith.index_cast %arg7 : index to i64
// CHECK-NEXT:        %27 = arith.muli %26, %c10_i64 : i64
// CHECK-NEXT:        %28 = llvm.getelementptr %0[%27] : (!llvm.ptr, i64) -> !llvm.ptr, i8
// CHECK-NEXT:        llvm_ext.memcpy %28, %2, %c10_i64 : !llvm.ptr, !llvm.ptr, i64
// CHECK-NEXT:        %29 = arith.addi %arg6, %25 : index
// CHECK-NEXT:        %30 = arith.cmpi eq, %29, %5 : index
// CHECK-NEXT:        %31 = arith.subi %29, %c1 : index
// CHECK-NEXT:        %32 = arith.select %30, %31, %29 : index
// CHECK-NEXT:        %33 = scf.for %arg9 = %arg6 to %32 step %c1 iter_args(%arg10 = %arg8) -> (f64) {
// CHECK-NEXT:          %35 = arith.index_cast %arg9 : index to i64
// CHECK-NEXT:          %36 = llvm.getelementptr inbounds %2[%35] : (!llvm.ptr, i64) -> !llvm.ptr, f64
// CHECK-NEXT:          %37 = llvm.load %36 : !llvm.ptr -> f64
// CHECK-NEXT:          %38 = arith.addf %arg10, %37 : f64
// CHECK-NEXT:          llvm.store %38, %2 : f64, !llvm.ptr
// CHECK-NEXT:          scf.yield %38 : f64
// CHECK-NEXT:        } {enzyme.disable_mincut = true}
// CHECK-NEXT:        %34 = arith.addi %arg7, %c1 : index
// CHECK-NEXT:        scf.yield %29, %34, %33 : index, index, f64
// CHECK-NEXT:      }
// CHECK-NEXT:      %12 = arith.subi %c9, %arg3 : index
// CHECK-NEXT:      %13 = arith.index_cast %12 : index to i64
// CHECK-NEXT:      %14 = llvm.getelementptr inbounds %arg1[%13] : (!llvm.ptr, i64) -> !llvm.ptr, f64
// CHECK-NEXT:      %15 = llvm.getelementptr inbounds %2[%13] : (!llvm.ptr, i64) -> !llvm.ptr, f64
// CHECK-NEXT:      %16 = llvm.load %15 : !llvm.ptr -> f64
// CHECK-NEXT:      %17 = arith.addf %11#2, %16 : f64
// CHECK-NEXT:      llvm.store %17, %2 : f64, !llvm.ptr
// CHECK-NEXT:      %18 = llvm.load %arg1 : !llvm.ptr -> f64
// CHECK-NEXT:      %19 = arith.addf %arg5, %18 fastmath<fast> : f64
// CHECK-NEXT:      llvm.store %cst, %arg1 : f64, !llvm.ptr
// CHECK-NEXT:      %20 = llvm.load %14 : !llvm.ptr -> f64
// CHECK-NEXT:      %21 = arith.addf %20, %19 fastmath<fast> : f64
// CHECK-NEXT:      llvm.store %21, %14 : f64, !llvm.ptr
// CHECK-NEXT:      scf.yield %11#1, %19 : index, f64
// CHECK-NEXT:    } {enzyme.disable_mincut = true}
// CHECK-NEXT:    memref.dealloc %alloc : memref<4xf64>
// CHECK-NEXT:    memref.dealloc %alloc_0 : memref<4xindex>
// CHECK-NEXT:    llvm_ext.free %2 : !llvm.ptr
// CHECK-NEXT:    llvm_ext.free %0 : !llvm.ptr
// CHECK-NEXT:    return
// CHECK-NEXT:  }
