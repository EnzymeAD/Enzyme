// RUN: %eopt %s --enzyme-wrap="infn=affine outfn= argTys=enzyme_active,enzyme_dup,enzyme_dup retTys= mode=ReverseModeCombined" --enzyme-wrap="infn=scf outfn= argTys=enzyme_active,enzyme_dup,enzyme_dup retTys= mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize --enzyme-simplify-math | FileCheck %s

module {

  func.func @scf(%a: f32,
               %x: memref<?xf32>,
               %y: memref<?xf32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    scf.parallel (%arg9) = (%c0) to (%c4) step (%c1) {
      %0 = memref.load %x[%arg9] : memref<?xf32>
      %1 = arith.mulf %0, %a : f32
      memref.store %1, %y[%arg9] : memref<?xf32>
    }
    return
  }

  func.func @affine(%a: f32,
                    %x: memref<?xf32>,
                    %y: memref<?xf32>) {
    affine.parallel (%arg9) = (0) to (4) {
      %0 = affine.load %x[%arg9] : memref<?xf32>
      %1 = arith.mulf %0, %a : f32
      affine.store %1, %y[%arg9] : memref<?xf32>
    }
    return
  }
}

// CHECK:  func.func @affine(%[[ARG0:.+]]: f32, %[[ARG1:.+]]: memref<?xf32>, %[[ARG2:.+]]: memref<?xf32>, %[[ARG3:.+]]: memref<?xf32>, %[[ARG4:.+]]: memref<?xf32>) -> f32 {
// CHECK-NEXT:    %cst = arith.constant 0.000000e+00 : f32
// CHECK-NEXT:    %alloc = memref.alloc() : memref<4xf32>
// CHECK-NEXT:    affine.parallel (%[[ARG5:.+]]) = (0) to (4) {
// CHECK-NEXT:      %[[V1:.+]] = affine.load %[[ARG1]][%[[ARG5]]] : memref<?xf32>
// CHECK-NEXT:      memref.store %[[V1]], %alloc[%[[ARG5]]] : memref<4xf32>
// CHECK-NEXT:      %[[V2:.+]] = arith.mulf %[[V1]], %[[ARG0]] : f32
// CHECK-NEXT:      affine.store %[[V2]], %[[ARG3]][%[[ARG5]]] : memref<?xf32>
// CHECK-NEXT:    }
// CHECK-NEXT:    %[[V0:.+]] = affine.parallel (%[[ARG5:.+]]) = (0) to (4) reduce ("addf") -> (f32) {
// CHECK-NEXT:      %[[V1:.+]] = memref.load %alloc[%[[ARG5]]] : memref<4xf32>
// CHECK-NEXT:      %[[V2:.+]] = memref.load %[[ARG4]][%[[ARG5]]] : memref<?xf32>
// CHECK-NEXT:      memref.store %cst, %[[ARG4]][%[[ARG5]]] : memref<?xf32>
// CHECK-NEXT:      %[[V3:.+]] = arith.mulf %[[V2]], %[[ARG0]] fastmath<fast> : f32
// CHECK-NEXT:      %[[V4:.+]] = arith.mulf %[[V2]], %[[V1]] fastmath<fast> : f32
// CHECK-NEXT:      %[[V5:.+]] = enzyme.atomic_rmw addf %[[V3]], %[[ARG2]][%[[ARG5]]] monotonic ignore_denormal_mode fastmath<fast> : (f32, memref<?xf32>) -> f32
// CHECK-NEXT:      affine.yield %[[V4]] : f32
// CHECK-NEXT:    }
// CHECK-NEXT:    memref.dealloc %alloc : memref<4xf32>
// CHECK-NEXT:    return %[[V0]] : f32
// CHECK-NEXT:  }

// CHECK:  func.func @scf(%[[ARG0:.+]]: f32, %[[ARG1:.+]]: memref<?xf32>, %[[ARG2:.+]]: memref<?xf32>, %[[ARG3:.+]]: memref<?xf32>, %[[ARG4:.+]]: memref<?xf32>) -> f32 {
// CHECK-NEXT:    %c4 = arith.constant 4 : index
// CHECK-NEXT:    %c1 = arith.constant 1 : index
// CHECK-NEXT:    %c0 = arith.constant 0 : index
// CHECK-NEXT:    %cst = arith.constant 0.000000e+00 : f32
// CHECK-NEXT:    %alloc = memref.alloc() : memref<4xf32>
// CHECK-NEXT:    scf.parallel (%[[ARG5:.+]]) = (%c0) to (%c4) step (%c1) {
// CHECK-NEXT:      %[[V1:.+]] = memref.load %[[ARG1]][%[[ARG5]]] : memref<?xf32>
// CHECK-NEXT:      memref.store %[[V1]], %alloc[%[[ARG5]]] : memref<4xf32>
// CHECK-NEXT:      %[[V2:.+]] = arith.mulf %[[V1]], %[[ARG0]] : f32
// CHECK-NEXT:      memref.store %[[V2]], %[[ARG3]][%[[ARG5]]] : memref<?xf32>
// CHECK-NEXT:      scf.reduce
// CHECK-NEXT:    }
// CHECK-NEXT:    %[[V0:.+]] = scf.parallel (%[[ARG5:.+]]) = (%c0) to (%c4) step (%c1) init (%cst) -> f32 {
// CHECK-NEXT:      %[[V1:.+]] = memref.load %alloc[%[[ARG5]]] : memref<4xf32>
// CHECK-NEXT:      %[[V2:.+]] = memref.load %[[ARG4]][%[[ARG5]]] : memref<?xf32>
// CHECK-NEXT:      memref.store %cst, %[[ARG4]][%[[ARG5]]] : memref<?xf32>
// CHECK-NEXT:      %[[V3:.+]] = arith.mulf %[[V2]], %[[ARG0]] fastmath<fast> : f32
// CHECK-NEXT:      %[[V4:.+]] = arith.mulf %[[V2]], %[[V1]] fastmath<fast> : f32
// CHECK-NEXT:      %[[V5:.+]] = enzyme.atomic_rmw addf %[[V3]], %[[ARG2]][%[[ARG5]]] monotonic ignore_denormal_mode fastmath<fast> : (f32, memref<?xf32>) -> f32
// CHECK-NEXT:      scf.reduce(%[[V4]] : f32) {
// CHECK-NEXT:      ^bb0(%[[ARG6:.+]]: f32, %[[ARG7:.+]]: f32):
// CHECK-NEXT:        %[[V6:.+]] = arith.addf %[[ARG6]], %[[ARG7]] fastmath<fast> : f32
// CHECK-NEXT:        scf.reduce.return %[[V6]] : f32
// CHECK-NEXT:      }
// CHECK-NEXT:    }
// CHECK-NEXT:    memref.dealloc %alloc : memref<4xf32>
// CHECK-NEXT:    return %[[V0]] : f32
// CHECK-NEXT:  }

