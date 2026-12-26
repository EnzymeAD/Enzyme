// RUN: %eopt %s --enzyme-wrap="infn=square outfn= argTys=enzyme_dup retTys= mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize | FileCheck %s

// The ops before the loop use the same memref and constant as its body. Their
// reverse has to use the original ones, not those of the replay.

func.func @square(%m: memref<?xf32, 1>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c6 = arith.constant 6 : index
  %v = memref.load %m[%c0] : memref<?xf32, 1>
  %w = arith.mulf %v, %v : f32
  memref.store %w, %m[%c0] : memref<?xf32, 1>
  scf.for %i = %c0 to %c6 step %c1 {
    %a = memref.load %m[%c0] : memref<?xf32, 1>
    %b = arith.mulf %a, %a : f32
    memref.store %b, %m[%c0] : memref<?xf32, 1>
  } {enzyme.enable_checkpointing = true, enzyme.binomial_checkpointing, enzyme.checkpoint_period = 2 : i64}
  return
}

// CHECK-LABEL: func.func @square(
// CHECK-SAME:    %[[M:.+]]: memref<?xf32, 1>, %[[DM:.+]]: memref<?xf32, 1>)
// CHECK-DAG:     %[[C0:.+]] = arith.constant 0 : index
// CHECK:         %[[V:.+]] = memref.load %[[M]][%[[C0]]]
// CHECK:         %[[DIM:.+]] = memref.dim %[[M]], %[[C0]]
// CHECK:         %[[CKPT:.+]] = memref.alloc(%[[DIM]]) : memref<2x?xf32, 1>
// CHECK:         scf.for
// CHECK:           memref.copy %[[M]], %{{.+}}
// CHECK:         %[[WORK:.+]] = memref.alloc(%[[DIM]]) : memref<?xf32, 1>
// CHECK-NOT:     memref.copy %[[M]]
// CHECK:         scf.for
// CHECK:           %[[SLOT:.+]] = memref.subview %[[CKPT]]
// CHECK:           memref.copy %[[SLOT]], %[[WORK]]
// CHECK:         memref.dealloc %[[WORK]]
// CHECK:         memref.dealloc %[[CKPT]]
// CHECK:         %[[D:.+]] = memref.load %[[DM]][%[[C0]]]
// CHECK:         arith.mulf %[[D]], %[[V]]
// CHECK:         memref.store %{{.+}}, %[[DM]][%[[C0]]]
// CHECK-NEXT:    return
