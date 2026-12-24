// RUN: %eopt --enzyme --canonicalize --remove-unnecessary-enzyme-ops --canonicalize %s | FileCheck %s

#mA = affine_map<(d0, d1, d2) -> (d0, d2)>
#mAt = affine_map<(d0, d1, d2) -> (d2, d0)>
#mB = affine_map<(d0, d1, d2) -> (d2, d1)>
#mBt = affine_map<(d0, d1, d2) -> (d1, d2)>
#mC = affine_map<(d0, d1, d2) -> (d0, d1)>

module {
  func.func @matmul(%A: tensor<2x3xf64>, %B: tensor<3x4xf64>) -> tensor<2x4xf64> {
    %zero = arith.constant 0.0 : f64
    %empty = tensor.empty() : tensor<2x4xf64>
    %C = linalg.fill ins(%zero : f64) outs(%empty : tensor<2x4xf64>) -> tensor<2x4xf64>
    %R = linalg.matmul ins(%A, %B : tensor<2x3xf64>, tensor<3x4xf64>) outs(%C : tensor<2x4xf64>) -> tensor<2x4xf64>
    return %R : tensor<2x4xf64>
  }

  func.func @dmatmul(%A: tensor<2x3xf64>, %B: tensor<3x4xf64>, %dR: tensor<2x4xf64>) -> (tensor<2x3xf64>, tensor<3x4xf64>) {
    %r:2 = enzyme.autodiff @matmul(%A, %B, %dR) <{ activity=[#enzyme.activity<enzyme_active>, #enzyme.activity<enzyme_active>], ret_activity=[#enzyme.activity<enzyme_activenoneed>] }> : (tensor<2x3xf64>, tensor<3x4xf64>, tensor<2x4xf64>) -> (tensor<2x3xf64>, tensor<3x4xf64>)
    return %r#0, %r#1 : tensor<2x3xf64>, tensor<3x4xf64>
  }

  // A is stored as 3x2 (K x M), so its adjoint is B dR^T.
  func.func @matmul_ta(%At: tensor<3x2xf64>, %B: tensor<3x4xf64>, %C: tensor<2x4xf64>) -> tensor<2x4xf64> {
    %R = linalg.matmul indexing_maps = [#mAt, #mB, #mC] ins(%At, %B : tensor<3x2xf64>, tensor<3x4xf64>) outs(%C : tensor<2x4xf64>) -> tensor<2x4xf64>
    return %R : tensor<2x4xf64>
  }

  func.func @dmatmul_ta(%At: tensor<3x2xf64>, %B: tensor<3x4xf64>, %C: tensor<2x4xf64>, %dR: tensor<2x4xf64>) -> (tensor<3x2xf64>, tensor<2x4xf64>) {
    %r:2 = enzyme.autodiff @matmul_ta(%At, %B, %C, %dR) <{ activity=[#enzyme.activity<enzyme_active>, #enzyme.activity<enzyme_const>, #enzyme.activity<enzyme_active>], ret_activity=[#enzyme.activity<enzyme_activenoneed>] }> : (tensor<3x2xf64>, tensor<3x4xf64>, tensor<2x4xf64>, tensor<2x4xf64>) -> (tensor<3x2xf64>, tensor<2x4xf64>)
    return %r#0, %r#1 : tensor<3x2xf64>, tensor<2x4xf64>
  }

  // B is stored as 4x3 (N x K), so its adjoint is dR^T A.
  func.func @matmul_tb(%A: tensor<2x3xf64>, %Bt: tensor<4x3xf64>) -> tensor<2x4xf64> {
    %zero = arith.constant 0.0 : f64
    %empty = tensor.empty() : tensor<2x4xf64>
    %C = linalg.fill ins(%zero : f64) outs(%empty : tensor<2x4xf64>) -> tensor<2x4xf64>
    %R = linalg.matmul indexing_maps = [#mA, #mBt, #mC] ins(%A, %Bt : tensor<2x3xf64>, tensor<4x3xf64>) outs(%C : tensor<2x4xf64>) -> tensor<2x4xf64>
    return %R : tensor<2x4xf64>
  }

  func.func @dmatmul_tb(%A: tensor<2x3xf64>, %Bt: tensor<4x3xf64>, %dR: tensor<2x4xf64>) -> tensor<4x3xf64> {
    %r = enzyme.autodiff @matmul_tb(%A, %Bt, %dR) <{ activity=[#enzyme.activity<enzyme_const>, #enzyme.activity<enzyme_active>], ret_activity=[#enzyme.activity<enzyme_activenoneed>] }> : (tensor<2x3xf64>, tensor<4x3xf64>, tensor<2x4xf64>) -> tensor<4x3xf64>
    return %r : tensor<4x3xf64>
  }

  // The same tensor as both operands: its two adjoint terms accumulate into
  // one gradient, dA = dR A^T + A^T dR.
  func.func @square(%A: tensor<3x3xf64>, %C: tensor<3x3xf64>) -> tensor<3x3xf64> {
    %R = linalg.matmul ins(%A, %A : tensor<3x3xf64>, tensor<3x3xf64>) outs(%C : tensor<3x3xf64>) -> tensor<3x3xf64>
    return %R : tensor<3x3xf64>
  }

  func.func @dsquare(%A: tensor<3x3xf64>, %C: tensor<3x3xf64>, %dR: tensor<3x3xf64>) -> tensor<3x3xf64> {
    %r = enzyme.autodiff @square(%A, %C, %dR) <{ activity=[#enzyme.activity<enzyme_active>, #enzyme.activity<enzyme_const>], ret_activity=[#enzyme.activity<enzyme_activenoneed>] }> : (tensor<3x3xf64>, tensor<3x3xf64>, tensor<3x3xf64>) -> tensor<3x3xf64>
    return %r : tensor<3x3xf64>
  }
}

// The adjoints of R = C + A B are dA = dR B^T, dB = A^T dR and dC = dR, each
// written as one matmul in the layout of the operand it differentiates.

// CHECK-DAG: #[[$AT:.+]] = affine_map<(d0, d1, d2) -> (d2, d0)>
// CHECK-DAG: #[[$B:.+]] = affine_map<(d0, d1, d2) -> (d2, d1)>
// CHECK-DAG: #[[$C:.+]] = affine_map<(d0, d1, d2) -> (d0, d1)>
// CHECK-DAG: #[[$A:.+]] = affine_map<(d0, d1, d2) -> (d0, d2)>
// CHECK-DAG: #[[$BT:.+]] = affine_map<(d0, d1, d2) -> (d1, d2)>

// CHECK-LABEL: func.func private @diffematmul(
// CHECK-SAME:      %[[A:.+]]: tensor<2x3xf64>, %[[B:.+]]: tensor<3x4xf64>, %[[DR:.+]]: tensor<2x4xf64>)
// CHECK-DAG:     %[[ZA:.+]] = arith.constant dense<0.000000e+00> : tensor<2x3xf64>
// CHECK-DAG:     %[[ZB:.+]] = arith.constant dense<0.000000e+00> : tensor<3x4xf64>
// CHECK:         %[[DA:.+]] = linalg.matmul indexing_maps = [#[[$A]], #[[$BT]], #[[$C]]] ins(%[[DR]], %[[B]] : tensor<2x4xf64>, tensor<3x4xf64>) outs(%[[ZA]] : tensor<2x3xf64>) -> tensor<2x3xf64>
// CHECK:         %[[DB:.+]] = linalg.matmul indexing_maps = [#[[$AT]], #[[$B]], #[[$C]]] ins(%[[A]], %[[DR]] : tensor<2x3xf64>, tensor<2x4xf64>) outs(%[[ZB]] : tensor<3x4xf64>) -> tensor<3x4xf64>
// CHECK:         return %[[DA]], %[[DB]]

// CHECK-LABEL: func.func private @diffematmul_ta(
// CHECK-SAME:      %[[AT:.+]]: tensor<3x2xf64>, %[[B:.+]]: tensor<3x4xf64>, %[[C:.+]]: tensor<2x4xf64>, %[[DR:.+]]: tensor<2x4xf64>)
// CHECK:         %[[Z:.+]] = arith.constant dense<0.000000e+00> : tensor<3x2xf64>
// CHECK:         %[[DA:.+]] = linalg.matmul indexing_maps = [#[[$A]], #[[$BT]], #[[$C]]] ins(%[[B]], %[[DR]] : tensor<3x4xf64>, tensor<2x4xf64>) outs(%[[Z]] : tensor<3x2xf64>) -> tensor<3x2xf64>
// CHECK:         return %[[DA]], %[[DR]]

// CHECK-LABEL: func.func private @diffematmul_tb(
// CHECK-SAME:      %[[A:.+]]: tensor<2x3xf64>, %[[BT:.+]]: tensor<4x3xf64>, %[[DR:.+]]: tensor<2x4xf64>)
// CHECK:         %[[Z:.+]] = arith.constant dense<0.000000e+00> : tensor<4x3xf64>
// CHECK:         %[[DB:.+]] = linalg.matmul indexing_maps = [#[[$AT]], #[[$B]], #[[$C]]] ins(%[[DR]], %[[A]] : tensor<2x4xf64>, tensor<2x3xf64>) outs(%[[Z]] : tensor<4x3xf64>) -> tensor<4x3xf64>
// CHECK:         return %[[DB]]

// CHECK-LABEL: func.func private @diffesquare(
// CHECK-SAME:      %[[A:.+]]: tensor<3x3xf64>, %[[C:.+]]: tensor<3x3xf64>, %[[DR:.+]]: tensor<3x3xf64>)
// CHECK:         %[[Z:.+]] = arith.constant dense<0.000000e+00> : tensor<3x3xf64>
// CHECK:         %[[T0:.+]] = linalg.matmul indexing_maps = [#[[$A]], #[[$BT]], #[[$C]]] ins(%[[DR]], %[[A]] : tensor<3x3xf64>, tensor<3x3xf64>) outs(%[[Z]] : tensor<3x3xf64>) -> tensor<3x3xf64>
// CHECK:         %[[T1:.+]] = linalg.matmul indexing_maps = [#[[$AT]], #[[$B]], #[[$C]]] ins(%[[A]], %[[DR]] : tensor<3x3xf64>, tensor<3x3xf64>) outs(%[[T0]] : tensor<3x3xf64>) -> tensor<3x3xf64>
// CHECK:         return %[[T1]]
