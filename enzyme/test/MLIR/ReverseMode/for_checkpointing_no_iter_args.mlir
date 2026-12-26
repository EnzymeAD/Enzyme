// RUN: %eopt %s --split-input-file --enzyme-wrap="infn=square outfn= argTys=enzyme_dup retTys= mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize | FileCheck %s

// The loops carry no value, all their state is in %m.

func.func @square(%m: memref<4xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c6 = arith.constant 6 : index
  scf.for %i = %c0 to %c6 step %c1 {
    %a = memref.load %m[%c0] : memref<4xf32>
    %b = arith.mulf %a, %a : f32
    memref.store %b, %m[%c0] : memref<4xf32>
  } {enzyme.enable_checkpointing = true, enzyme.checkpoint_period = 2 : i64}
  return
}

// CHECK-LABEL: func.func @square(
// CHECK-SAME:    %[[M:.+]]: memref<4xf32>, %[[DM:.+]]: memref<4xf32>)
// CHECK-DAG:     %[[C0:.+]] = arith.constant 0 : index
// CHECK-DAG:     %[[C1:.+]] = arith.constant 1 : index
// CHECK-DAG:     %[[C2:.+]] = arith.constant 2 : index
// CHECK-DAG:     %[[C3:.+]] = arith.constant 3 : index
// CHECK:         %[[CKPT:.+]] = memref.alloc() : memref<2x4xf32>
// CHECK:         scf.for %[[I:.+]] = %[[C0]] to %[[C2]] step %[[C1]] {
// CHECK:           %[[SLOT:.+]] = memref.subview %[[CKPT]][%[[I]], 0]
// CHECK:           memref.copy %[[M]], %[[SLOT]]
// CHECK:           scf.for %{{.+}} = %[[C0]] to %[[C3]] step %[[C1]] {
// CHECK:             memref.store %{{.+}}, %[[M]]
// CHECK:         scf.for %[[J:.+]] = %[[C0]] to %[[C2]] step %[[C1]] {
// CHECK:           %[[REV:.+]] = arith.subi %[[C1]], %[[J]] : index
// CHECK:           %[[RSLOT:.+]] = memref.subview %[[CKPT]][%[[REV]], 0]
// CHECK:           %[[TAPE:.+]] = memref.alloc() : memref<3xf32>
// CHECK:           scf.for %[[K:.+]] = %[[C0]] to %[[C3]] step %[[C1]] {
// CHECK:             %[[A:.+]] = memref.load %[[RSLOT]]
// CHECK:             memref.store %[[A]], %[[TAPE]][%[[K]]]
// CHECK:             memref.store %{{.+}}, %[[RSLOT]]
// CHECK:           scf.for %{{.+}} = %[[C0]] to %[[C3]] step %[[C1]] {
// CHECK:             memref.load %[[TAPE]]
// CHECK:             memref.store %{{.+}}, %[[DM]]

// -----

func.func @square(%m: memref<4xf32>) {
  affine.for %i = 0 to 6 {
    %a = affine.load %m[0] : memref<4xf32>
    %b = arith.mulf %a, %a : f32
    affine.store %b, %m[0] : memref<4xf32>
  } {enzyme.enable_checkpointing = true, enzyme.checkpoint_period = 2 : i64}
  return
}

// CHECK-LABEL: func.func @square(
// CHECK-SAME:    %[[M:.+]]: memref<4xf32>, %[[DM:.+]]: memref<4xf32>)
// CHECK:         %[[CKPT:.+]] = memref.alloc() : memref<2x4xf32>
// CHECK:         affine.for %[[I:.+]] = 0 to 2 {
// CHECK:           %[[SLOT:.+]] = memref.subview %[[CKPT]][%[[I]], 0]
// CHECK:           memref.copy %[[M]], %[[SLOT]]
// CHECK:           affine.for %{{.+}} = 0 to 3 {
// CHECK:             memref.store %{{.+}}, %[[M]]
// CHECK:         affine.for %{{.+}} = 0 to 2 {
// CHECK:           %[[RSLOT:.+]] = memref.subview %[[CKPT]]
// CHECK:           %[[TAPE:.+]] = memref.alloc() : memref<3xf32>
// CHECK:           affine.for %[[K:.+]] = 0 to 3 {
// CHECK:             %[[A:.+]] = memref.load %[[RSLOT]]
// CHECK:             memref.store %[[A]], %[[TAPE]][%[[K]]]
// CHECK:             memref.store %{{.+}}, %[[RSLOT]]
// CHECK:           affine.for %{{.+}} = 0 to 3 {
// CHECK:             memref.load %[[TAPE]]
// CHECK:             affine.store %{{.+}}, %[[DM]]
