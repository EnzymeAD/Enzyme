// RUN: %eopt --enzyme --canonicalize %s | FileCheck %s

module {
  func.func @matmul(%A: tensor<2x3xf64>, %B: tensor<3x4xf64>) -> tensor<2x4xf64> {
    %zero = arith.constant 0.0 : f64
    %empty = tensor.empty() : tensor<2x4xf64>
    %C = linalg.fill ins(%zero : f64) outs(%empty : tensor<2x4xf64>) -> tensor<2x4xf64>
    %R = linalg.matmul ins(%A, %B : tensor<2x3xf64>, tensor<3x4xf64>) outs(%C : tensor<2x4xf64>) -> tensor<2x4xf64>
    return %R : tensor<2x4xf64>
  }

  func.func @dmatmul(%A: tensor<2x3xf64>, %dA: tensor<2x3xf64>, %B: tensor<3x4xf64>, %dB: tensor<3x4xf64>) -> tensor<2x4xf64> {
    %r = enzyme.fwddiff @matmul(%A, %dA, %B, %dB) <{ activity=[#enzyme.activity<enzyme_dup>, #enzyme.activity<enzyme_dup>], ret_activity=[#enzyme.activity<enzyme_dupnoneed>] }> : (tensor<2x3xf64>, tensor<2x3xf64>, tensor<3x4xf64>, tensor<3x4xf64>) -> tensor<2x4xf64>
    return %r : tensor<2x4xf64>
  }

  func.func @dmatmul_const_b(%A: tensor<2x3xf64>, %dA: tensor<2x3xf64>, %B: tensor<3x4xf64>) -> tensor<2x4xf64> {
    %r = enzyme.fwddiff @matmul(%A, %dA, %B) <{ activity=[#enzyme.activity<enzyme_dup>, #enzyme.activity<enzyme_const>], ret_activity=[#enzyme.activity<enzyme_dupnoneed>] }> : (tensor<2x3xf64>, tensor<2x3xf64>, tensor<3x4xf64>) -> tensor<2x4xf64>
    return %r : tensor<2x4xf64>
  }

  func.func @matmul_acc(%A: tensor<2x3xf64>, %B: tensor<3x4xf64>, %C: tensor<2x4xf64>) -> tensor<2x4xf64> {
    %R = linalg.matmul ins(%A, %B : tensor<2x3xf64>, tensor<3x4xf64>) outs(%C : tensor<2x4xf64>) -> tensor<2x4xf64>
    return %R : tensor<2x4xf64>
  }

  func.func @dmatmul_acc(%A: tensor<2x3xf64>, %dA: tensor<2x3xf64>, %B: tensor<3x4xf64>, %C: tensor<2x4xf64>, %dC: tensor<2x4xf64>) -> tensor<2x4xf64> {
    %r = enzyme.fwddiff @matmul_acc(%A, %dA, %B, %C, %dC) <{ activity=[#enzyme.activity<enzyme_dup>, #enzyme.activity<enzyme_const>, #enzyme.activity<enzyme_dup>], ret_activity=[#enzyme.activity<enzyme_dupnoneed>] }> : (tensor<2x3xf64>, tensor<2x3xf64>, tensor<3x4xf64>, tensor<2x4xf64>, tensor<2x4xf64>) -> tensor<2x4xf64>
    return %r : tensor<2x4xf64>
  }
}

// The tangent of R = C + A B is dC + dA B + A dB: one matmul per active
// operand, chained through outs, starting from dC or zero.

// CHECK-LABEL: func.func private @fwddiffematmul(
// CHECK-SAME:      %[[A:.+]]: tensor<2x3xf64>, %[[DA:.+]]: tensor<2x3xf64>, %[[B:.+]]: tensor<3x4xf64>, %[[DB:.+]]: tensor<3x4xf64>)
// CHECK:         %[[ZERO:.+]] = arith.constant dense<0.000000e+00> : tensor<2x4xf64>
// CHECK:         %[[T0:.+]] = linalg.matmul ins(%[[DA]], %[[B]] : tensor<2x3xf64>, tensor<3x4xf64>) outs(%[[ZERO]] : tensor<2x4xf64>) -> tensor<2x4xf64>
// CHECK:         %[[T1:.+]] = linalg.matmul ins(%[[A]], %[[DB]] : tensor<2x3xf64>, tensor<3x4xf64>) outs(%[[T0]] : tensor<2x4xf64>) -> tensor<2x4xf64>
// CHECK:         return %[[T1]]

// CHECK-LABEL: func.func private @fwddiffematmul_0(
// CHECK-SAME:      %[[A:.+]]: tensor<2x3xf64>, %[[DA:.+]]: tensor<2x3xf64>, %[[B:.+]]: tensor<3x4xf64>)
// CHECK:         %[[ZERO:.+]] = arith.constant dense<0.000000e+00> : tensor<2x4xf64>
// CHECK:         %[[T0:.+]] = linalg.matmul ins(%[[DA]], %[[B]] : tensor<2x3xf64>, tensor<3x4xf64>) outs(%[[ZERO]] : tensor<2x4xf64>) -> tensor<2x4xf64>
// CHECK-NEXT:    return %[[T0]]

// CHECK-LABEL: func.func private @fwddiffematmul_acc(
// CHECK-SAME:      %[[A:.+]]: tensor<2x3xf64>, %[[DA:.+]]: tensor<2x3xf64>, %[[B:.+]]: tensor<3x4xf64>, %[[C:.+]]: tensor<2x4xf64>, %[[DC:.+]]: tensor<2x4xf64>)
// CHECK-NEXT:    %[[T0:.+]] = linalg.matmul ins(%[[DA]], %[[B]] : tensor<2x3xf64>, tensor<3x4xf64>) outs(%[[DC]] : tensor<2x4xf64>) -> tensor<2x4xf64>
// CHECK-NEXT:    return %[[T0]]
