// RUN: %eopt --enzyme --canonicalize --remove-unnecessary-enzyme-ops %s | FileCheck %s

// enzyme.transpose is a MemoryIdentityOp that implements BatchOpInterface, so
// vector forward mode emits a single batched transpose instead of extracting
// and cloning once per direction.
func.func private @t(%x: tensor<2x3x5xf64>) -> tensor<3x5x2xf64> {
  %r = enzyme.transpose %x <permutation = [1, 2, 0]> : tensor<2x3x5xf64> -> tensor<3x5x2xf64>
  return %r : tensor<3x5x2xf64>
}

func.func @fwd1(%x: tensor<2x3x5xf64>, %dx: tensor<2x3x5xf64>) -> tensor<3x5x2xf64> {
  %r = enzyme.fwddiff @t(%x, %dx) <{
    activity = [#enzyme.activity<enzyme_dup>],
    ret_activity = [#enzyme.activity<enzyme_dupnoneed>]
  }> : (tensor<2x3x5xf64>, tensor<2x3x5xf64>) -> tensor<3x5x2xf64>
  return %r : tensor<3x5x2xf64>
}

func.func @fwd4(%x: tensor<2x3x5xf64>, %dx: tensor<4x2x3x5xf64>) -> tensor<4x3x5x2xf64> {
  %r = enzyme.fwddiff @t(%x, %dx) <{
    activity = [#enzyme.activity<enzyme_dup>],
    ret_activity = [#enzyme.activity<enzyme_dupnoneed>],
    width = 4 : i64
  }> : (tensor<2x3x5xf64>, tensor<4x2x3x5xf64>) -> tensor<4x3x5x2xf64>
  return %r : tensor<4x3x5x2xf64>
}

func.func @rev4(%x: tensor<2x3x5xf64>, %dr: tensor<4x3x5x2xf64>) -> tensor<4x2x3x5xf64> {
  %r = enzyme.autodiff @t(%x, %dr) <{
    activity = [#enzyme.activity<enzyme_active>],
    ret_activity = [#enzyme.activity<enzyme_activenoneed>],
    width = 4 : i64
  }> : (tensor<2x3x5xf64>, tensor<4x3x5x2xf64>) -> tensor<4x2x3x5xf64>
  return %r : tensor<4x2x3x5xf64>
}

// CHECK-LABEL: func.func private @fwddiffet(%arg0: tensor<2x3x5xf64>, %arg1: tensor<2x3x5xf64>) -> tensor<3x5x2xf64>
// CHECK-NEXT:    %[[R:.+]] = enzyme.transpose %arg1 <permutation = [1, 2, 0]> : tensor<2x3x5xf64> -> tensor<3x5x2xf64>
// CHECK-NEXT:    return %[[R]] : tensor<3x5x2xf64>

// CHECK-LABEL: func.func private @fwddiffe4t(%arg0: tensor<2x3x5xf64>, %arg1: tensor<4x2x3x5xf64>) -> tensor<4x3x5x2xf64>
// CHECK-NEXT:    %[[R:.+]] = enzyme.transpose %arg1 <permutation = [0, 2, 3, 1]> : tensor<4x2x3x5xf64> -> tensor<4x3x5x2xf64>
// CHECK-NEXT:    return %[[R]] : tensor<4x3x5x2xf64>

// CHECK-LABEL: func.func private @diffe4t(%arg0: tensor<2x3x5xf64>, %arg1: tensor<4x3x5x2xf64>) -> tensor<4x2x3x5xf64>
// CHECK-NEXT:    %[[R:.+]] = enzyme.transpose %arg1 <permutation = [0, 3, 1, 2]> : tensor<4x3x5x2xf64> -> tensor<4x2x3x5xf64>
// CHECK-NEXT:    return %[[R]] : tensor<4x2x3x5xf64>
