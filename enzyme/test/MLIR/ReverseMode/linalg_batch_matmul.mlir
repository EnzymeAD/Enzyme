// RUN: %eopt --enzyme --canonicalize --remove-unnecessary-enzyme-ops --canonicalize %s | FileCheck %s

#q = affine_map<(d0, d1, d2, d3) -> (d0, d1, d3)>
#kt = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3)>
#s = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>
module {
  // Attention scores S = Q K^T per batch, with K stored as (batch, keys, dim).
  func.func @scores(%Q: tensor<2x3x4xf64>, %K: tensor<2x5x4xf64>) -> tensor<2x3x5xf64> {
    %zero = arith.constant 0.0 : f64
    %empty = tensor.empty() : tensor<2x3x5xf64>
    %C = linalg.fill ins(%zero : f64) outs(%empty : tensor<2x3x5xf64>) -> tensor<2x3x5xf64>
    %S = linalg.batch_matmul indexing_maps = [#q, #kt, #s] ins(%Q, %K : tensor<2x3x4xf64>, tensor<2x5x4xf64>) outs(%C : tensor<2x3x5xf64>) -> tensor<2x3x5xf64>
    return %S : tensor<2x3x5xf64>
  }

  func.func @gscores(%Q: tensor<2x3x4xf64>, %K: tensor<2x5x4xf64>, %dS: tensor<2x3x5xf64>) -> (tensor<2x3x4xf64>, tensor<2x5x4xf64>) {
    %r:2 = enzyme.autodiff @scores(%Q, %K, %dS) <{ activity=[#enzyme.activity<enzyme_active>, #enzyme.activity<enzyme_active>], ret_activity=[#enzyme.activity<enzyme_activenoneed>] }> : (tensor<2x3x4xf64>, tensor<2x5x4xf64>, tensor<2x3x5xf64>) -> (tensor<2x3x4xf64>, tensor<2x5x4xf64>)
    return %r#0, %r#1 : tensor<2x3x4xf64>, tensor<2x5x4xf64>
  }
}

// The adjoints of S = Q K^T are dQ = dS K and dK = dS^T Q, each one batch
// matmul in the layout of the operand it differentiates; dQ needs only the
// default maps.

// CHECK-DAG: #[[$LT:.+]] = affine_map<(d0, d1, d2, d3) -> (d0, d3, d1)>
// CHECK-DAG: #[[$R:.+]] = affine_map<(d0, d1, d2, d3) -> (d0, d3, d2)>
// CHECK-DAG: #[[$O:.+]] = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>

// CHECK-LABEL: func.func private @diffescores(
// CHECK-SAME:      %[[Q:.+]]: tensor<2x3x4xf64>, %[[K:.+]]: tensor<2x5x4xf64>, %[[DS:.+]]: tensor<2x3x5xf64>)
// CHECK-DAG:     %[[ZQ:.+]] = arith.constant dense<0.000000e+00> : tensor<2x3x4xf64>
// CHECK-DAG:     %[[ZK:.+]] = arith.constant dense<0.000000e+00> : tensor<2x5x4xf64>
// CHECK:         %[[DQ:.+]] = linalg.batch_matmul ins(%[[DS]], %[[K]] : tensor<2x3x5xf64>, tensor<2x5x4xf64>) outs(%[[ZQ]] : tensor<2x3x4xf64>) -> tensor<2x3x4xf64>
// CHECK:         %[[DK:.+]] = linalg.batch_matmul indexing_maps = [#[[$LT]], #[[$R]], #[[$O]]] ins(%[[DS]], %[[Q]] : tensor<2x3x5xf64>, tensor<2x3x4xf64>) outs(%[[ZK]] : tensor<2x5x4xf64>) -> tensor<2x5x4xf64>
// CHECK:         return %[[DQ]], %[[DK]]
