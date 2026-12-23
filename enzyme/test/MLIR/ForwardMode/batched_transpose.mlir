// RUN: %eopt --enzyme --canonicalize --remove-unnecessary-enzyme-ops %s | FileCheck %s
// RUN: %eopt --enzyme --canonicalize --remove-unnecessary-enzyme-ops --enzyme-mlir-batch-memory-identity=0 %s | FileCheck %s --check-prefix=UNBATCHED

// enzyme.transpose is a memory identity operation that implements
// BatchOpInterface, so in vector forward mode its shadow is one transpose
// batched over the directions rather than one transpose per direction.

func.func private @t(%x: tensor<2x3x5xf64>) -> tensor<3x5x2xf64> {
  %r = enzyme.transpose %x <permutation = [1, 2, 0]> : tensor<2x3x5xf64> -> tensor<3x5x2xf64>
  return %r : tensor<3x5x2xf64>
}

func.func @fwd(%x: tensor<2x3x5xf64>, %dx: tensor<2x3x5xf64>) -> tensor<3x5x2xf64> {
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

// The batched transpose would get the result type its builder computes, which
// is more precise than the one declared here and so is not the type of the
// shadow. The shadow is built per direction instead.
func.func private @relaxed(%x: tensor<2x3xf64>) -> tensor<?x2xf64> {
  %r = enzyme.transpose %x <permutation = [1, 0]> : tensor<2x3xf64> -> tensor<?x2xf64>
  return %r : tensor<?x2xf64>
}

func.func @fwd2_relaxed(%x: tensor<2x3xf64>, %dx: tensor<2x2x3xf64>) -> tensor<2x?x2xf64> {
  %r = enzyme.fwddiff @relaxed(%x, %dx) <{
    activity = [#enzyme.activity<enzyme_dup>],
    ret_activity = [#enzyme.activity<enzyme_dupnoneed>],
    width = 2 : i64
  }> : (tensor<2x3xf64>, tensor<2x2x3xf64>) -> tensor<2x?x2xf64>
  return %r : tensor<2x?x2xf64>
}

// CHECK-LABEL: func.func private @fwddiffet(
// CHECK-SAME:      %[[X:.+]]: tensor<2x3x5xf64>, %[[DX:.+]]: tensor<2x3x5xf64>) -> tensor<3x5x2xf64>
// CHECK-NEXT:    %[[R:.+]] = enzyme.transpose %[[DX]] <permutation = [1, 2, 0]> : tensor<2x3x5xf64> -> tensor<3x5x2xf64>
// CHECK-NEXT:    return %[[R]] : tensor<3x5x2xf64>

// CHECK-LABEL: func.func private @fwddiffe4t(
// CHECK-SAME:      %[[X:.+]]: tensor<2x3x5xf64>, %[[DX:.+]]: tensor<4x2x3x5xf64>) -> tensor<4x3x5x2xf64>
// CHECK-NEXT:    %[[R:.+]] = enzyme.transpose %[[DX]] <permutation = [0, 2, 3, 1]> : tensor<4x2x3x5xf64> -> tensor<4x3x5x2xf64>
// CHECK-NEXT:    return %[[R]] : tensor<4x3x5x2xf64>

// CHECK-LABEL: func.func private @fwddiffe2relaxed(
// CHECK-SAME:      %[[X:.+]]: tensor<2x3xf64>, %[[DX:.+]]: tensor<2x2x3xf64>) -> tensor<2x?x2xf64>
// CHECK-NEXT:    %[[DX0:.+]] = enzyme.extract %[[DX]][0] : (tensor<2x2x3xf64>) -> tensor<2x3xf64>
// CHECK-NEXT:    %[[R0:.+]] = enzyme.transpose %[[DX0]] <permutation = [1, 0]> : tensor<2x3xf64> -> tensor<?x2xf64>
// CHECK-NEXT:    %[[DX1:.+]] = enzyme.extract %[[DX]][1] : (tensor<2x2x3xf64>) -> tensor<2x3xf64>
// CHECK-NEXT:    %[[R1:.+]] = enzyme.transpose %[[DX1]] <permutation = [1, 0]> : tensor<2x3xf64> -> tensor<?x2xf64>
// CHECK-NEXT:    %[[R:.+]] = enzyme.concat(%[[R0]], %[[R1]]) : (tensor<?x2xf64>, tensor<?x2xf64>) -> tensor<2x?x2xf64>
// CHECK-NEXT:    return %[[R]] : tensor<2x?x2xf64>

// UNBATCHED-LABEL: func.func private @fwddiffe4t(
// UNBATCHED-SAME:      %[[X:.+]]: tensor<2x3x5xf64>, %[[DX:.+]]: tensor<4x2x3x5xf64>) -> tensor<4x3x5x2xf64>
// UNBATCHED-NEXT:    %[[DX0:.+]] = enzyme.extract %[[DX]][0] : (tensor<4x2x3x5xf64>) -> tensor<2x3x5xf64>
// UNBATCHED-NEXT:    %[[R0:.+]] = enzyme.transpose %[[DX0]] <permutation = [1, 2, 0]> : tensor<2x3x5xf64> -> tensor<3x5x2xf64>
// UNBATCHED:         %[[R:.+]] = enzyme.concat(%[[R0]], %{{.+}}, %{{.+}}, %{{.+}}) : (tensor<3x5x2xf64>, tensor<3x5x2xf64>, tensor<3x5x2xf64>, tensor<3x5x2xf64>) -> tensor<4x3x5x2xf64>
// UNBATCHED-NEXT:    return %[[R]] : tensor<4x3x5x2xf64>
