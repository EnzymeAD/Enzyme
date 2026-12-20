// RUN: %eopt %s --enzyme-wrap="infn=rotate outfn= argTys=enzyme_dup,enzyme_dup,enzyme_const retTys=enzyme_active mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize | FileCheck %s
// RUN: %eopt %s --enzyme-wrap="infn=last outfn= argTys=enzyme_dup,enzyme_dup,enzyme_const retTys=enzyme_active mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize | FileCheck %s --check-prefix=LAST

// Swap the buffers on each backedge. Only the second handle escapes the
// loop, but both shadows must follow their primals through the swap.
// The inactive tuple has no AutoDiffTypeInterface and needs no shadow.
func.func @rotate(%a: memref<4xf32>, %b: memref<4xf32>,
                  %tag: tuple<i32>) -> f32 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %init = arith.constant 1.0 : f32
  %r:4 = scf.for %i = %c0 to %c4 step %c1
      iter_args(%x = %a, %y = %b, %prod = %init, %t = %tag)
      -> (memref<4xf32>, memref<4xf32>, f32, tuple<i32>) {
    %v = memref.load %x[%i] : memref<4xf32>
    %next = arith.mulf %prod, %v : f32
    scf.yield %y, %x, %next, %t : memref<4xf32>, memref<4xf32>, f32, tuple<i32>
  }
  %tail = memref.load %r#1[%c0] : memref<4xf32>
  %total = arith.addf %r#2, %tail : f32
  return %total : f32
}

// CHECK-LABEL: func.func @rotate(
// CHECK-SAME: %[[A:[^:]+]]: memref<4xf32>, %[[DA:[^:]+]]: memref<4xf32>,
// CHECK-SAME: %[[B:[^:]+]]: memref<4xf32>, %[[DB:[^:]+]]: memref<4xf32>,
// CHECK-SAME: %{{[^:]+}}: tuple<i32>, %[[SEED:[^:]+]]: f32)
// CHECK: %[[R:[^:]+]]:5 = scf.for %[[I:[^ ]+]] = {{.*}} iter_args(
// CHECK-SAME: %[[X:[^ ]+]] = %[[A]], %[[DX:[^ ]+]] = %[[DA]],
// CHECK-SAME: %[[Y:[^ ]+]] = %[[B]], %[[DY:[^ ]+]] = %[[DB]],
// CHECK: memref.store %[[DX]], %[[TAPE:.*]]{{\[}}%[[I]]] : memref<4xmemref<4xf32>>
// CHECK: scf.yield %[[Y]], %[[DY]], %[[X]], %[[DX]],
// The load after the loop contributes to the second result's shadow.
// CHECK: memref.store {{.*}}, %[[R]]#3[
// Only the scalar product has an additive loop-carried adjoint.
// CHECK: scf.for {{.*}} iter_args({{.*}} = %[[SEED]]) -> (f32)
// CHECK: %[[SHADOW:[^ ]+]] = memref.load %[[TAPE]][
// CHECK: memref.store {{.*}}, %[[SHADOW]][

// Even if the body ignores its iter_arg, the result's shadow must be the
// initial shadow on a zero-trip loop and the yielded shadow otherwise.
func.func @last(%a: memref<4xf32>, %b: memref<4xf32>, %n: index) -> f32 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %r = scf.for %i = %c0 to %n step %c1 iter_args(%unused = %a)
      -> (memref<4xf32>) {
    scf.yield %b : memref<4xf32>
  }
  %value = memref.load %r[%c0] : memref<4xf32>
  return %value : f32
}

// LAST-LABEL: func.func @last(
// LAST-SAME: %{{[^:]+}}: memref<4xf32>, %[[DA:[^:]+]]: memref<4xf32>,
// LAST-SAME: %{{[^:]+}}: memref<4xf32>, %[[DB:[^:]+]]: memref<4xf32>,
// LAST: %[[R:[^ ]+]] = scf.for {{.*}} iter_args({{.*}} = %[[DA]]) -> (memref<4xf32>)
// LAST: scf.yield %[[DB]] : memref<4xf32>
// LAST: memref.store {{.*}}, %[[R]][
