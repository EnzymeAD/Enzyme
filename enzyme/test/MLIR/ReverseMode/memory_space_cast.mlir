// RUN: %eopt %s --enzyme-wrap="infn=load_cast outfn= argTys=enzyme_dup retTys=enzyme_active mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize | FileCheck %s

func.func @load_cast(%x: memref<f32, 1>) -> f32 {
  %c = memref.memory_space_cast %x : memref<f32, 1> to memref<f32>
  %v = memref.load %c[] : memref<f32>
  %r = arith.mulf %v, %v : f32
  return %r : f32
}

// CHECK: func.func @load_cast(%[[X:.+]]: memref<f32, 1>, %[[DX:.+]]: memref<f32, 1>, %[[DR:.+]]: f32)
// CHECK-DAG:   %[[C:.+]] = memref.memory_space_cast %[[X]] : memref<f32, 1> to memref<f32>
// CHECK-DAG:   %[[DC:.+]] = memref.memory_space_cast %[[DX]] : memref<f32, 1> to memref<f32>
// CHECK:       %[[V:.+]] = memref.load %[[C]][] : memref<f32>
// CHECK:       %[[OLD:.+]] = memref.load %[[DC]][] : memref<f32>
// CHECK:       %[[NEW:.+]] = arith.addf %[[OLD]], %{{.+}} : f32
// CHECK:       memref.store %[[NEW]], %[[DC]][] : memref<f32>
