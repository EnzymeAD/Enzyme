// RUN: %eopt --enzyme --canonicalize --remove-unnecessary-enzyme-ops %s | FileCheck %s

func.func private @t(%x: tensor<2x3x5xf64>) -> tensor<3x5x2xf64> {
  %r = enzyme.transpose %x <permutation = [1, 2, 0]> : tensor<2x3x5xf64> -> tensor<3x5x2xf64>
  return %r : tensor<3x5x2xf64>
}

func.func @rev4(%x: tensor<2x3x5xf64>, %dr: tensor<4x3x5x2xf64>) -> tensor<4x2x3x5xf64> {
  %r = enzyme.autodiff @t(%x, %dr) <{
    activity = [#enzyme.activity<enzyme_active>],
    ret_activity = [#enzyme.activity<enzyme_activenoneed>],
    width = 4 : i64
  }> : (tensor<2x3x5xf64>, tensor<4x3x5x2xf64>) -> tensor<4x2x3x5xf64>
  return %r : tensor<4x2x3x5xf64>
}

// CHECK-LABEL: func.func private @diffe4t(
// CHECK-SAME:      %[[X:.+]]: tensor<2x3x5xf64>, %[[DR:.+]]: tensor<4x3x5x2xf64>) -> tensor<4x2x3x5xf64>
// CHECK-NEXT:    %[[R:.+]] = enzyme.transpose %[[DR]] <permutation = [0, 3, 1, 2]> : tensor<4x3x5x2xf64> -> tensor<4x2x3x5xf64>
// CHECK-NEXT:    return %[[R]] : tensor<4x2x3x5xf64>
