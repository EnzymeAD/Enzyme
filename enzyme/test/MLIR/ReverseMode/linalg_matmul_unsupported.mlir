// RUN: %eopt --enzyme --verify-diagnostics -split-input-file %s

// The linalg.matmul rules cover tensor semantics only for now; an active
// matmul on buffers is rejected rather than differentiated through the
// generic path.

func.func @mm(%A: memref<2x3xf64>, %B: memref<3x4xf64>, %C: memref<2x4xf64>) {
  // expected-error @below {{differentiating linalg.matmul with buffer semantics is not yet supported}}
  linalg.matmul ins(%A, %B : memref<2x3xf64>, memref<3x4xf64>) outs(%C : memref<2x4xf64>)
  return
}

func.func @dmm(%A: memref<2x3xf64>, %dA: memref<2x3xf64>, %B: memref<3x4xf64>, %dB: memref<3x4xf64>, %C: memref<2x4xf64>, %dC: memref<2x4xf64>) {
  enzyme.autodiff @mm(%A, %dA, %B, %dB, %C, %dC) <{ activity=[#enzyme.activity<enzyme_dup>, #enzyme.activity<enzyme_dup>, #enzyme.activity<enzyme_dup>], ret_activity=[] }> : (memref<2x3xf64>, memref<2x3xf64>, memref<3x4xf64>, memref<3x4xf64>, memref<2x4xf64>, memref<2x4xf64>) -> ()
  return
}

// -----

// Mixed precision is rejected too: the matmul body casts its inputs to the
// result type, so an adjoint written into a narrower operand type would round
// the incoming gradient first.

func.func @mm_mixed(%A: tensor<2x3xbf16>, %B: tensor<3x4xbf16>, %C: tensor<2x4xf32>) -> tensor<2x4xf32> {
  // expected-error @below {{differentiating linalg.matmul with mixed element types is not yet supported}}
  %R = linalg.matmul ins(%A, %B : tensor<2x3xbf16>, tensor<3x4xbf16>) outs(%C : tensor<2x4xf32>) -> tensor<2x4xf32>
  return %R : tensor<2x4xf32>
}

func.func @dmm_mixed(%A: tensor<2x3xbf16>, %B: tensor<3x4xbf16>, %C: tensor<2x4xf32>, %dR: tensor<2x4xf32>) -> (tensor<2x3xbf16>, tensor<3x4xbf16>) {
  %r:2 = enzyme.autodiff @mm_mixed(%A, %B, %C, %dR) <{ activity=[#enzyme.activity<enzyme_active>, #enzyme.activity<enzyme_active>, #enzyme.activity<enzyme_const>], ret_activity=[#enzyme.activity<enzyme_activenoneed>] }> : (tensor<2x3xbf16>, tensor<3x4xbf16>, tensor<2x4xf32>, tensor<2x4xf32>) -> (tensor<2x3xbf16>, tensor<3x4xbf16>)
  return %r#0, %r#1 : tensor<2x3xbf16>, tensor<3x4xbf16>
}

// -----

// A vector lhs is broadcast over the rows, so its adjoint would sum dR over
// them first.

func.func @mm_vector(%a: tensor<4xf64>, %B: tensor<4x5xf64>, %C: tensor<3x5xf64>) -> tensor<3x5xf64> {
  // expected-error @below {{differentiating linalg.matmul with a broadcast vector operand is not yet supported}}
  %R = linalg.matmul indexing_maps = [affine_map<(d0, d1, d2) -> (d2)>, affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>] ins(%a, %B : tensor<4xf64>, tensor<4x5xf64>) outs(%C : tensor<3x5xf64>) -> tensor<3x5xf64>
  return %R : tensor<3x5xf64>
}

func.func @dmm_vector(%a: tensor<4xf64>, %B: tensor<4x5xf64>, %C: tensor<3x5xf64>, %dR: tensor<3x5xf64>) -> tensor<4xf64> {
  %r = enzyme.autodiff @mm_vector(%a, %B, %C, %dR) <{ activity=[#enzyme.activity<enzyme_active>, #enzyme.activity<enzyme_const>, #enzyme.activity<enzyme_const>], ret_activity=[#enzyme.activity<enzyme_activenoneed>] }> : (tensor<4xf64>, tensor<4x5xf64>, tensor<3x5xf64>, tensor<3x5xf64>) -> tensor<4xf64>
  return %r : tensor<4xf64>
}

// -----

// A batch_matmul whose weight is shared across the batch has a weight
// adjoint that sums over the batch.

func.func @bmm_shared(%A: tensor<2x3x4xf64>, %W: tensor<4x5xf64>, %C: tensor<2x3x5xf64>) -> tensor<2x3x5xf64> {
  // expected-error @below {{differentiating linalg.batch_matmul with an operand shared across the batch is not yet supported}}
  %R = linalg.batch_matmul indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d3)>, affine_map<(d0, d1, d2, d3) -> (d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>] ins(%A, %W : tensor<2x3x4xf64>, tensor<4x5xf64>) outs(%C : tensor<2x3x5xf64>) -> tensor<2x3x5xf64>
  return %R : tensor<2x3x5xf64>
}

func.func @dbmm_shared(%A: tensor<2x3x4xf64>, %W: tensor<4x5xf64>, %C: tensor<2x3x5xf64>, %dR: tensor<2x3x5xf64>) -> tensor<4x5xf64> {
  %r = enzyme.autodiff @bmm_shared(%A, %W, %C, %dR) <{ activity=[#enzyme.activity<enzyme_const>, #enzyme.activity<enzyme_active>, #enzyme.activity<enzyme_const>], ret_activity=[#enzyme.activity<enzyme_activenoneed>] }> : (tensor<2x3x4xf64>, tensor<4x5xf64>, tensor<2x3x5xf64>, tensor<2x3x5xf64>) -> tensor<4x5xf64>
  return %r : tensor<4x5xf64>
}
