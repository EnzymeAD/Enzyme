// RUN: %eopt %s --split-input-file --enzyme-batch | FileCheck %s --check-prefix=BATCH
// RUN: %eopt %s --split-input-file --enzyme-batch --canonicalize | FileCheck %s --check-prefix=CANON
// RUN: %eopt %s --split-input-file --enzyme-batch --enzyme | FileCheck %s --check-prefix=DIFF

// Vector-mode forward diff (width = 2) with 1D batch_shape.
module {
  func.func private @square(%arg0: tensor<2xf64>) -> tensor<2xf64> {
    %0 = arith.mulf %arg0, %arg0 : tensor<2xf64>
    return %0 : tensor<2xf64>
  }

  func.func private @inner(%x: tensor<2xf64>, %dx: tensor<2x2xf64>) -> tensor<2x2xf64> {
    %0 = enzyme.fwddiff @square(%x, %dx) <{
      width = 2 : i64,
      activity = [#enzyme.activity<enzyme_dup>],
      ret_activity = [#enzyme.activity<enzyme_dupnoneed>]
    }> : (tensor<2xf64>, tensor<2x2xf64>) -> tensor<2x2xf64>
    return %0 : tensor<2x2xf64>
  }

  func.func @main(%arg0: tensor<4x2xf64>, %arg1: tensor<4x2x2xf64>) -> tensor<4x2x2xf64> {
    %0 = enzyme.batch @inner(%arg0, %arg1) <{
      batch_shape = array<i64: 4>
    }> : (tensor<4x2xf64>, tensor<4x2x2xf64>) -> tensor<4x2x2xf64>
    return %0 : tensor<4x2x2xf64>
  }
}

// BATCH-LABEL: func.func private @batched_inner(%arg0: tensor<4x2xf64>, %arg1: tensor<4x2x2xf64>) -> tensor<4x2x2xf64>
// BATCH-NEXT:    %[[DX_T:.*]] = enzyme.transpose %arg1 <permutation = [1, 0, 2]> : tensor<4x2x2xf64> -> tensor<2x4x2xf64>
// BATCH-NEXT:    %[[RES_T:.*]] = enzyme.fwddiff @batched_square(%arg0, %[[DX_T]]) <activity = [#enzyme.activity<enzyme_dup>], ret_activity = [#enzyme.activity<enzyme_dupnoneed>], width = 2> : (tensor<4x2xf64>, tensor<2x4x2xf64>) -> tensor<2x4x2xf64>
// BATCH-NEXT:    %[[RES:.*]] = enzyme.transpose %[[RES_T]] <permutation = [1, 0, 2]> : tensor<2x4x2xf64> -> tensor<4x2x2xf64>
// BATCH-NEXT:    return %[[RES]] : tensor<4x2x2xf64>

// DIFF-LABEL: func.func private @batched_inner(%arg0: tensor<4x2xf64>, %arg1: tensor<4x2x2xf64>) -> tensor<4x2x2xf64>
// DIFF-NEXT:    %[[DX_T:.*]] = enzyme.transpose %arg1 <permutation = [1, 0, 2]> : tensor<4x2x2xf64> -> tensor<2x4x2xf64>
// DIFF-NEXT:    %[[CALL:.*]] = call @fwddiffe2batched_square(%arg0, %[[DX_T]]) : (tensor<4x2xf64>, tensor<2x4x2xf64>) -> tensor<2x4x2xf64>
// DIFF-NEXT:    %[[RES:.*]] = enzyme.transpose %[[CALL]] <permutation = [1, 0, 2]> : tensor<2x4x2xf64> -> tensor<4x2x2xf64>
// DIFF-NEXT:    return %[[RES]] : tensor<4x2x2xf64>

// -----

// Vector-mode reverse diff (width = 2) with 2D batch_shape.
module {
  func.func private @square(%arg0: tensor<5xf64>) -> tensor<5xf64> {
    %0 = arith.mulf %arg0, %arg0 : tensor<5xf64>
    return %0 : tensor<5xf64>
  }

  func.func private @inner(%x: tensor<5xf64>, %dy: tensor<2x5xf64>) -> tensor<2x5xf64> {
    %0 = enzyme.autodiff @square(%x, %dy) <{
      width = 2 : i64,
      activity = [#enzyme.activity<enzyme_active>],
      ret_activity = [#enzyme.activity<enzyme_activenoneed>]
    }> : (tensor<5xf64>, tensor<2x5xf64>) -> tensor<2x5xf64>
    return %0 : tensor<2x5xf64>
  }

  func.func @main(%arg0: tensor<4x3x5xf64>, %arg1: tensor<4x3x2x5xf64>) -> tensor<4x3x2x5xf64> {
    %0 = enzyme.batch @inner(%arg0, %arg1) <{
      batch_shape = array<i64: 4, 3>
    }> : (tensor<4x3x5xf64>, tensor<4x3x2x5xf64>) -> tensor<4x3x2x5xf64>
    return %0 : tensor<4x3x2x5xf64>
  }
}

// BATCH-LABEL: func.func private @batched_inner(%arg0: tensor<4x3x5xf64>, %arg1: tensor<4x3x2x5xf64>) -> tensor<4x3x2x5xf64>
// BATCH-NEXT:    %[[DY_T:.*]] = enzyme.transpose %arg1 <permutation = [2, 0, 1, 3]> : tensor<4x3x2x5xf64> -> tensor<2x4x3x5xf64>
// BATCH-NEXT:    %[[RES_T:.*]] = enzyme.autodiff @batched_square(%arg0, %[[DY_T]]) <activity = [#enzyme.activity<enzyme_active>], ret_activity = [#enzyme.activity<enzyme_activenoneed>], width = 2> : (tensor<4x3x5xf64>, tensor<2x4x3x5xf64>) -> tensor<2x4x3x5xf64>
// BATCH-NEXT:    %[[RES:.*]] = enzyme.transpose %[[RES_T]] <permutation = [1, 2, 0, 3]> : tensor<2x4x3x5xf64> -> tensor<4x3x2x5xf64>
// BATCH-NEXT:    return %[[RES]] : tensor<4x3x2x5xf64>

// DIFF-LABEL: func.func private @batched_inner(%arg0: tensor<4x3x5xf64>, %arg1: tensor<4x3x2x5xf64>) -> tensor<4x3x2x5xf64>
// DIFF-NEXT:    %[[DY_T:.*]] = enzyme.transpose %arg1 <permutation = [2, 0, 1, 3]> : tensor<4x3x2x5xf64> -> tensor<2x4x3x5xf64>
// DIFF-NEXT:    %[[CALL:.*]] = call @diffe2batched_square(%arg0, %[[DY_T]]) : (tensor<4x3x5xf64>, tensor<2x4x3x5xf64>) -> tensor<2x4x3x5xf64>
// DIFF-NEXT:    %[[RES:.*]] = enzyme.transpose %[[CALL]] <permutation = [1, 2, 0, 3]> : tensor<2x4x3x5xf64> -> tensor<4x3x2x5xf64>
// DIFF-NEXT:    return %[[RES]] : tensor<4x3x2x5xf64>

// -----

// Scalar primal with vector-mode forward diff (width = 2) and both primal + shadow returns.
module {
  func.func private @square_scalar(%arg0: f64) -> f64 {
    %0 = arith.mulf %arg0, %arg0 : f64
    return %0 : f64
  }

  func.func private @inner(%x: f64, %dx: tensor<2xf64>) -> (f64, tensor<2xf64>) {
    %0:2 = enzyme.fwddiff @square_scalar(%x, %dx) <{
      width = 2 : i64,
      activity = [#enzyme.activity<enzyme_dup>],
      ret_activity = [#enzyme.activity<enzyme_dup>]
    }> : (f64, tensor<2xf64>) -> (f64, tensor<2xf64>)
    return %0#0, %0#1 : f64, tensor<2xf64>
  }

  func.func @main(%arg0: tensor<4xf64>, %arg1: tensor<4x2xf64>) -> (tensor<4xf64>, tensor<4x2xf64>) {
    %0:2 = enzyme.batch @inner(%arg0, %arg1) <{
      batch_shape = array<i64: 4>
    }> : (tensor<4xf64>, tensor<4x2xf64>) -> (tensor<4xf64>, tensor<4x2xf64>)
    return %0#0, %0#1 : tensor<4xf64>, tensor<4x2xf64>
  }
}

// BATCH-LABEL: func.func private @batched_inner(%arg0: tensor<4xf64>, %arg1: tensor<4x2xf64>) -> (tensor<4xf64>, tensor<4x2xf64>)
// BATCH-NEXT:    %[[DX_T:.*]] = enzyme.transpose %arg1 <permutation = [1, 0]> : tensor<4x2xf64> -> tensor<2x4xf64>
// BATCH-NEXT:    %[[RES:.*]]:2 = enzyme.fwddiff @batched_square_scalar(%arg0, %[[DX_T]]) <activity = [#enzyme.activity<enzyme_dup>], ret_activity = [#enzyme.activity<enzyme_dup>], width = 2> : (tensor<4xf64>, tensor<2x4xf64>) -> (tensor<4xf64>, tensor<2x4xf64>)
// BATCH-NEXT:    %[[DRES:.*]] = enzyme.transpose %[[RES]]#1 <permutation = [1, 0]> : tensor<2x4xf64> -> tensor<4x2xf64>
// BATCH-NEXT:    return %[[RES]]#0, %[[DRES]] : tensor<4xf64>, tensor<4x2xf64>

// DIFF-LABEL: func.func private @batched_inner(%arg0: tensor<4xf64>, %arg1: tensor<4x2xf64>) -> (tensor<4xf64>, tensor<4x2xf64>)
// DIFF-NEXT:    %[[DX_T:.*]] = enzyme.transpose %arg1 <permutation = [1, 0]> : tensor<4x2xf64> -> tensor<2x4xf64>
// DIFF-NEXT:    %[[CALL:.*]]:2 = call @fwddiffe2batched_square_scalar(%arg0, %[[DX_T]]) : (tensor<4xf64>, tensor<2x4xf64>) -> (tensor<4xf64>, tensor<2x4xf64>)
// DIFF-NEXT:    %[[DRES:.*]] = enzyme.transpose %[[CALL]]#1 <permutation = [1, 0]> : tensor<2x4xf64> -> tensor<4x2xf64>
// DIFF-NEXT:    return %[[CALL]]#0, %[[DRES]] : tensor<4xf64>, tensor<4x2xf64>

// -----

// Vector-mode forward diff region (width = 2) with 1D batch_shape.
module {
  func.func private @inner_region(%x: tensor<2xf64>, %dx: tensor<2x2xf64>) -> tensor<2x2xf64> {
    %0 = enzyme.fwddiff_region(%x, %dx) {
    ^bb0(%arg0: tensor<2xf64>):
      %1 = arith.mulf %arg0, %arg0 : tensor<2xf64>
      enzyme.yield %1 : tensor<2xf64>
    } <{
      width = 2 : i64,
      activity = [#enzyme.activity<enzyme_dup>],
      ret_activity = [#enzyme.activity<enzyme_dupnoneed>]
    }> : (tensor<2xf64>, tensor<2x2xf64>) -> tensor<2x2xf64>
    return %0 : tensor<2x2xf64>
  }

  func.func @main(%arg0: tensor<4x2xf64>, %arg1: tensor<4x2x2xf64>) -> tensor<4x2x2xf64> {
    %0 = enzyme.batch @inner_region(%arg0, %arg1) <{
      batch_shape = array<i64: 4>
    }> : (tensor<4x2xf64>, tensor<4x2x2xf64>) -> tensor<4x2x2xf64>
    return %0 : tensor<4x2x2xf64>
  }
}

// BATCH-LABEL: func.func private @batched_inner_region(%arg0: tensor<4x2xf64>, %arg1: tensor<4x2x2xf64>) -> tensor<4x2x2xf64>
// BATCH-NEXT:    %[[REG_DX_T:.*]] = enzyme.transpose %arg1 <permutation = [1, 0, 2]> : tensor<4x2x2xf64> -> tensor<2x4x2xf64>
// BATCH-NEXT:    %[[REG_RES_T:.*]] = enzyme.fwddiff_region(%arg0, %[[REG_DX_T]]) {
// BATCH:         } <activity = [#enzyme.activity<enzyme_dup>], ret_activity = [#enzyme.activity<enzyme_dupnoneed>], width = 2> : (tensor<4x2xf64>, tensor<2x4x2xf64>) -> tensor<2x4x2xf64>
// BATCH-NEXT:    %[[REG_RES:.*]] = enzyme.transpose %[[REG_RES_T]] <permutation = [1, 0, 2]> : tensor<2x4x2xf64> -> tensor<4x2x2xf64>
// BATCH-NEXT:    return %[[REG_RES]] : tensor<4x2x2xf64>

// -----

// Nested enzyme.batch of enzyme.batch of vector-mode forward diff (width = 2).
module {
  func.func private @square(%arg0: tensor<2xf64>) -> tensor<2xf64> {
    %0 = arith.mulf %arg0, %arg0 : tensor<2xf64>
    return %0 : tensor<2xf64>
  }

  func.func private @inner(%x: tensor<2xf64>, %dx: tensor<2x2xf64>) -> tensor<2x2xf64> {
    %0 = enzyme.fwddiff @square(%x, %dx) <{
      width = 2 : i64,
      activity = [#enzyme.activity<enzyme_dup>],
      ret_activity = [#enzyme.activity<enzyme_dupnoneed>]
    }> : (tensor<2xf64>, tensor<2x2xf64>) -> tensor<2x2xf64>
    return %0 : tensor<2x2xf64>
  }

  func.func private @mid(%x: tensor<3x2xf64>, %dx: tensor<3x2x2xf64>) -> tensor<3x2x2xf64> {
    %0 = enzyme.batch @inner(%x, %dx) <{
      batch_shape = array<i64: 3>
    }> : (tensor<3x2xf64>, tensor<3x2x2xf64>) -> tensor<3x2x2xf64>
    return %0 : tensor<3x2x2xf64>
  }

  func.func @main(%arg0: tensor<4x3x2xf64>, %arg1: tensor<4x3x2x2xf64>) -> tensor<4x3x2x2xf64> {
    %0 = enzyme.batch @mid(%arg0, %arg1) <{
      batch_shape = array<i64: 4>
    }> : (tensor<4x3x2xf64>, tensor<4x3x2x2xf64>) -> tensor<4x3x2x2xf64>
    return %0 : tensor<4x3x2x2xf64>
  }
}

// BATCH-LABEL: func.func private @batched_batched_inner(%arg0: tensor<4x3x2xf64>, %arg1: tensor<4x3x2x2xf64>) -> tensor<4x3x2x2xf64>
// BATCH-NEXT:    %[[T0:.*]] = enzyme.transpose %arg1 <permutation = [0, 2, 1, 3]> : tensor<4x3x2x2xf64> -> tensor<4x2x3x2xf64>
// BATCH-NEXT:    %[[T1:.*]] = enzyme.transpose %[[T0]] <permutation = [1, 0, 2, 3]> : tensor<4x2x3x2xf64> -> tensor<2x4x3x2xf64>
// BATCH-NEXT:    %[[D:.*]] = enzyme.fwddiff @batched_batched_square(%arg0, %[[T1]]) <activity = [#enzyme.activity<enzyme_dup>], ret_activity = [#enzyme.activity<enzyme_dupnoneed>], width = 2> : (tensor<4x3x2xf64>, tensor<2x4x3x2xf64>) -> tensor<2x4x3x2xf64>
// BATCH-NEXT:    %[[T2:.*]] = enzyme.transpose %[[D]] <permutation = [1, 0, 2, 3]> : tensor<2x4x3x2xf64> -> tensor<4x2x3x2xf64>
// BATCH-NEXT:    %[[T3:.*]] = enzyme.transpose %[[T2]] <permutation = [0, 2, 1, 3]> : tensor<4x2x3x2xf64> -> tensor<4x3x2x2xf64>
// BATCH-NEXT:    return %[[T3]] : tensor<4x3x2x2xf64>

// CANON-LABEL: func.func private @batched_batched_inner(%arg0: tensor<4x3x2xf64>, %arg1: tensor<4x3x2x2xf64>) -> tensor<4x3x2x2xf64>
// CANON-NEXT:    %[[CT0:.*]] = enzyme.transpose %arg1 <permutation = [2, 0, 1, 3]> : tensor<4x3x2x2xf64> -> tensor<2x4x3x2xf64>
// CANON-NEXT:    %[[CD:.*]] = enzyme.fwddiff @batched_batched_square(%arg0, %[[CT0]]) <activity = [#enzyme.activity<enzyme_dup>], ret_activity = [#enzyme.activity<enzyme_dupnoneed>], width = 2> : (tensor<4x3x2xf64>, tensor<2x4x3x2xf64>) -> tensor<2x4x3x2xf64>
// CANON-NEXT:    %[[CT1:.*]] = enzyme.transpose %[[CD]] <permutation = [1, 2, 0, 3]> : tensor<2x4x3x2xf64> -> tensor<4x3x2x2xf64>
// CANON-NEXT:    return %[[CT1]] : tensor<4x3x2x2xf64>

// -----

// Transpose folding: identity transpose and inverse transpose pair.
module {
  func.func @fold_identity(%x: tensor<4x2x3xf64>) -> tensor<4x2x3xf64> {
    %0 = enzyme.transpose %x <permutation = [0, 1, 2]> : tensor<4x2x3xf64> -> tensor<4x2x3xf64>
    return %0 : tensor<4x2x3xf64>
  }

  func.func @fold_inverse(%x: tensor<4x2x3xf64>) -> tensor<4x2x3xf64> {
    %0 = enzyme.transpose %x <permutation = [1, 2, 0]> : tensor<4x2x3xf64> -> tensor<2x3x4xf64>
    %1 = enzyme.transpose %0 <permutation = [2, 0, 1]> : tensor<2x3x4xf64> -> tensor<4x2x3xf64>
    return %1 : tensor<4x2x3xf64>
  }
}

// CANON-LABEL: func.func @fold_identity(%arg0: tensor<4x2x3xf64>) -> tensor<4x2x3xf64>
// CANON-NEXT:    return %arg0 : tensor<4x2x3xf64>

// CANON-LABEL: func.func @fold_inverse(%arg0: tensor<4x2x3xf64>) -> tensor<4x2x3xf64>
// CANON-NEXT:    return %arg0 : tensor<4x2x3xf64>

// -----

// Forward-mode and reverse-mode differentiation of enzyme.transpose (width = 1 and width = 2).
module {
  func.func private @trans(%x: tensor<4x2x3xf64>) -> tensor<2x3x4xf64> {
    %0 = enzyme.transpose %x <permutation = [1, 2, 0]> : tensor<4x2x3xf64> -> tensor<2x3x4xf64>
    return %0 : tensor<2x3x4xf64>
  }

  func.func @fwd_trans(%x: tensor<4x2x3xf64>, %dx: tensor<4x2x3xf64>) -> tensor<2x3x4xf64> {
    %0 = enzyme.fwddiff @trans(%x, %dx) <{
      activity = [#enzyme.activity<enzyme_dup>],
      ret_activity = [#enzyme.activity<enzyme_dupnoneed>]
    }> : (tensor<4x2x3xf64>, tensor<4x2x3xf64>) -> tensor<2x3x4xf64>
    return %0 : tensor<2x3x4xf64>
  }

  func.func @fwd_trans_vec(%x: tensor<4x2x3xf64>, %dx: tensor<5x4x2x3xf64>) -> tensor<5x2x3x4xf64> {
    %0 = enzyme.fwddiff @trans(%x, %dx) <{
      width = 5 : i64,
      activity = [#enzyme.activity<enzyme_dup>],
      ret_activity = [#enzyme.activity<enzyme_dupnoneed>]
    }> : (tensor<4x2x3xf64>, tensor<5x4x2x3xf64>) -> tensor<5x2x3x4xf64>
    return %0 : tensor<5x2x3x4xf64>
  }

  func.func @rev_trans(%x: tensor<4x2x3xf64>, %dy: tensor<2x3x4xf64>) -> tensor<4x2x3xf64> {
    %0 = enzyme.autodiff @trans(%x, %dy) <{
      activity = [#enzyme.activity<enzyme_active>],
      ret_activity = [#enzyme.activity<enzyme_activenoneed>]
    }> : (tensor<4x2x3xf64>, tensor<2x3x4xf64>) -> tensor<4x2x3xf64>
    return %0 : tensor<4x2x3xf64>
  }

  func.func @rev_trans_vec(%x: tensor<4x2x3xf64>, %dy: tensor<5x2x3x4xf64>) -> tensor<5x4x2x3xf64> {
    %0 = enzyme.autodiff @trans(%x, %dy) <{
      width = 5 : i64,
      activity = [#enzyme.activity<enzyme_active>],
      ret_activity = [#enzyme.activity<enzyme_activenoneed>]
    }> : (tensor<4x2x3xf64>, tensor<5x2x3x4xf64>) -> tensor<5x4x2x3xf64>
    return %0 : tensor<5x4x2x3xf64>
  }
}

// DIFF-LABEL: func.func private @fwddiffetrans(%arg0: tensor<4x2x3xf64>, %arg1: tensor<4x2x3xf64>) -> tensor<2x3x4xf64>
// DIFF-NEXT:    %[[F1:.*]] = enzyme.transpose %arg1 <permutation = [1, 2, 0]> : tensor<4x2x3xf64> -> tensor<2x3x4xf64>
// DIFF:         return %[[F1]] : tensor<2x3x4xf64>

// DIFF-LABEL: func.func private @fwddiffe5trans(%arg0: tensor<4x2x3xf64>, %arg1: tensor<5x4x2x3xf64>) -> tensor<5x2x3x4xf64>
// DIFF-NEXT:    %[[F5:.*]] = enzyme.transpose %arg1 <permutation = [0, 2, 3, 1]> : tensor<5x4x2x3xf64> -> tensor<5x2x3x4xf64>
// DIFF:         return %[[F5]] : tensor<5x2x3x4xf64>

// DIFF-LABEL: func.func private @diffetrans(%arg0: tensor<4x2x3xf64>, %arg1: tensor<2x3x4xf64>) -> tensor<4x2x3xf64>
// DIFF:         %[[R1:.*]] = enzyme.transpose %{{.*}} <permutation = [2, 0, 1]> : tensor<2x3x4xf64> -> tensor<4x2x3xf64>
// DIFF:         return

// DIFF-LABEL: func.func private @diffe5trans(%arg0: tensor<4x2x3xf64>, %arg1: tensor<5x2x3x4xf64>) -> tensor<5x4x2x3xf64>
// DIFF:         %[[R5:.*]] = enzyme.transpose %{{.*}} <permutation = [0, 3, 1, 2]> : tensor<5x2x3x4xf64> -> tensor<5x4x2x3xf64>
// DIFF:         return
