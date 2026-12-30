// RUN: %eopt --enzyme --canonicalize %s | FileCheck %s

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

  func.func @dscores(%Q: tensor<2x3x4xf64>, %dQ: tensor<2x3x4xf64>, %K: tensor<2x5x4xf64>, %dK: tensor<2x5x4xf64>) -> tensor<2x3x5xf64> {
    %r = enzyme.fwddiff @scores(%Q, %dQ, %K, %dK) <{ activity=[#enzyme.activity<enzyme_dup>, #enzyme.activity<enzyme_dup>], ret_activity=[#enzyme.activity<enzyme_dupnoneed>] }> : (tensor<2x3x4xf64>, tensor<2x3x4xf64>, tensor<2x5x4xf64>, tensor<2x5x4xf64>) -> tensor<2x3x5xf64>
    return %r : tensor<2x3x5xf64>
  }
}

// The tangent of S = Q K^T is dQ K^T + Q dK^T: both terms are batch matmuls
// with the original indexing maps, chained through outs.

// CHECK-DAG: #[[$Q:.+]] = affine_map<(d0, d1, d2, d3) -> (d0, d1, d3)>
// CHECK-DAG: #[[$KT:.+]] = affine_map<(d0, d1, d2, d3) -> (d0, d2, d3)>
// CHECK-DAG: #[[$S:.+]] = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>

// CHECK-LABEL: func.func private @fwddiffescores(
// CHECK-SAME:      %[[Q:.+]]: tensor<2x3x4xf64>, %[[DQ:.+]]: tensor<2x3x4xf64>, %[[K:.+]]: tensor<2x5x4xf64>, %[[DK:.+]]: tensor<2x5x4xf64>)
// CHECK:         %[[ZERO:.+]] = arith.constant dense<0.000000e+00> : tensor<2x3x5xf64>
// CHECK:         %[[T0:.+]] = linalg.batch_matmul indexing_maps = [#[[$Q]], #[[$KT]], #[[$S]]] ins(%[[DQ]], %[[K]] : tensor<2x3x4xf64>, tensor<2x5x4xf64>) outs(%[[ZERO]] : tensor<2x3x5xf64>) -> tensor<2x3x5xf64>
// CHECK:         %[[T1:.+]] = linalg.batch_matmul indexing_maps = [#[[$Q]], #[[$KT]], #[[$S]]] ins(%[[Q]], %[[DK]] : tensor<2x3x4xf64>, tensor<2x5x4xf64>) outs(%[[T0]] : tensor<2x3x5xf64>) -> tensor<2x3x5xf64>
// CHECK:         return %[[T1]]
