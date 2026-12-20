// RUN: %eopt --enzyme %s | FileCheck %s

// In vector mode an operation that stores a value is cloned once per
// direction. The zero shadow of the inactive %c is an operand of each clone, so
// it must have the type of %c, not of its batched shadow.

module {
  func.func @f(%x : f64, %c : f64) -> f64 {
    %u = llvm.mlir.poison : !llvm.struct<(f64, f64)>
    %a = llvm.insertvalue %x, %u[0] : !llvm.struct<(f64, f64)>
    %b = llvm.insertvalue %c, %a[1] : !llvm.struct<(f64, f64)>
    %r = llvm.extractvalue %b[0] : !llvm.struct<(f64, f64)>
    return %r : f64
  }
  func.func @df(%x : f64, %dx : tensor<2xf64>, %c : f64) -> tensor<2xf64> {
    %r = enzyme.fwddiff @f(%x, %dx, %c) <{ activity=[#enzyme.activity<enzyme_dup>, #enzyme.activity<enzyme_const>], ret_activity=[#enzyme.activity<enzyme_dupnoneed>], width=2 }> : (f64, tensor<2xf64>, f64) -> tensor<2xf64>
    return %r : tensor<2xf64>
  }
}

// CHECK:  func.func private @fwddiffe2f(%[[x:.+]]: f64, %[[dx:.+]]: tensor<2xf64>, %[[c:.+]]: f64) -> tensor<2xf64> {
// CHECK:    %[[dx0:.+]] = enzyme.extract %[[dx]][0] : (tensor<2xf64>) -> f64
// CHECK:    %[[a0:.+]] = llvm.insertvalue %[[dx0]], %{{.+}}[0] : !llvm.struct<(f64, f64)>
// CHECK:    %[[dx1:.+]] = enzyme.extract %[[dx]][1] : (tensor<2xf64>) -> f64
// CHECK:    %[[a1:.+]] = llvm.insertvalue %[[dx1]], %{{.+}}[0] : !llvm.struct<(f64, f64)>
// CHECK:    %[[da:.+]] = enzyme.concat(%[[a0]], %[[a1]]) : (!llvm.struct<(f64, f64)>, !llvm.struct<(f64, f64)>) -> tensor<2x!llvm.struct<(f64, f64)>>
// CHECK:    %[[zero:.+]] = arith.constant 0.000000e+00 : f64
// CHECK:    %[[da0:.+]] = enzyme.extract %[[da]][0] : (tensor<2x!llvm.struct<(f64, f64)>>) -> !llvm.struct<(f64, f64)>
// CHECK:    %[[b0:.+]] = llvm.insertvalue %[[zero]], %[[da0]][1] : !llvm.struct<(f64, f64)>
// CHECK:    %[[da1:.+]] = enzyme.extract %[[da]][1] : (tensor<2x!llvm.struct<(f64, f64)>>) -> !llvm.struct<(f64, f64)>
// CHECK:    %[[b1:.+]] = llvm.insertvalue %[[zero]], %[[da1]][1] : !llvm.struct<(f64, f64)>
// CHECK:    %[[db:.+]] = enzyme.concat(%[[b0]], %[[b1]]) : (!llvm.struct<(f64, f64)>, !llvm.struct<(f64, f64)>) -> tensor<2x!llvm.struct<(f64, f64)>>
// CHECK:    %[[db0:.+]] = enzyme.extract %[[db]][0] : (tensor<2x!llvm.struct<(f64, f64)>>) -> !llvm.struct<(f64, f64)>
// CHECK:    %[[r0:.+]] = llvm.extractvalue %[[db0]][0] : !llvm.struct<(f64, f64)>
// CHECK:    %[[db1:.+]] = enzyme.extract %[[db]][1] : (tensor<2x!llvm.struct<(f64, f64)>>) -> !llvm.struct<(f64, f64)>
// CHECK:    %[[r1:.+]] = llvm.extractvalue %[[db1]][0] : !llvm.struct<(f64, f64)>
// CHECK:    %[[r:.+]] = enzyme.concat(%[[r0]], %[[r1]]) : (f64, f64) -> tensor<2xf64>
// CHECK:    return %[[r]] : tensor<2xf64>
