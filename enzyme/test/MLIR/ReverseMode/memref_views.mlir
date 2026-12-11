// RUN: %eopt %s --enzyme-wrap="infn=views outfn= argTys=enzyme_dup retTys=enzyme_active mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize | FileCheck %s

func.func @views(%x: memref<2x3xf32>) -> f32 {
  %c0 = arith.constant 0 : index
  %c = memref.cast %x : memref<2x3xf32> to memref<?x3xf32>
  %t = memref.transpose %c (i, j) -> (j, i) : memref<?x3xf32> to memref<3x?xf32, strided<[1, 3]>>
  %e = memref.collapse_shape %x [[0, 1]] : memref<2x3xf32> into memref<6xf32>
  %a = memref.load %t[%c0, %c0] : memref<3x?xf32, strided<[1, 3]>>
  %b = memref.load %e[%c0] : memref<6xf32>
  %r = arith.mulf %a, %b : f32
  return %r : f32
}

// CHECK-LABEL: func.func @views(
// CHECK-SAME:      %[[X:.+]]: memref<2x3xf32>, %[[DX:.+]]: memref<2x3xf32>, %[[DR:.+]]: f32)
// CHECK-DAG:   %[[DC:.+]] = memref.cast %[[DX]] : memref<2x3xf32> to memref<?x3xf32>
// CHECK-DAG:   %[[DT:.+]] = memref.transpose %[[DC]] (d0, d1) -> (d1, d0)
// CHECK-DAG:   %[[DE:.+]] = memref.collapse_shape %[[DX]] {{\[\[}}0, 1]]
// CHECK:       memref.store %{{.+}}, %[[DE]][%{{.+}}] : memref<6xf32>
// CHECK:       memref.store %{{.+}}, %[[DT]][%{{.+}}, %{{.+}}] : memref<3x?xf32, strided<[1, 3]>>
