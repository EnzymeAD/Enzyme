// RUN: %eopt --convert-enzyme-to-linalg --split-input-file %s | FileCheck %s

func.func @scalar(%x: f64) -> tensor<2x3xf64> {
  %r = "enzyme.broadcast"(%x) <{shape = array<i64: 2, 3>}> : (f64) -> tensor<2x3xf64>
  return %r : tensor<2x3xf64>
}

// CHECK-LABEL: func.func @scalar(
// CHECK-SAME:      %[[X:.+]]: f64)
// CHECK:         %[[INIT:.+]] = tensor.empty() : tensor<2x3xf64>
// CHECK-NEXT:    %[[R:.+]] = linalg.fill ins(%[[X]] : f64) outs(%[[INIT]] : tensor<2x3xf64>) -> tensor<2x3xf64>
// CHECK-NEXT:    return %[[R]]

// -----

func.func @tensor(%x: tensor<3xf64>) -> tensor<2x3xf64> {
  %r = "enzyme.broadcast"(%x) <{shape = array<i64: 2>}> : (tensor<3xf64>) -> tensor<2x3xf64>
  return %r : tensor<2x3xf64>
}

// CHECK-LABEL: func.func @tensor(
// CHECK-SAME:      %[[X:.+]]: tensor<3xf64>)
// CHECK:         %[[INIT:.+]] = tensor.empty() : tensor<2x3xf64>
// CHECK-NEXT:    %[[R:.+]] = linalg.broadcast ins(%[[X]] : tensor<3xf64>) outs(%[[INIT]] : tensor<2x3xf64>) dimensions = [0]
// CHECK-NEXT:    return %[[R]]

// -----

func.func @dynamic(%x: tensor<?x4xf32>) -> tensor<2x3x?x4xf32> {
  %r = "enzyme.broadcast"(%x) <{shape = array<i64: 2, 3>}> : (tensor<?x4xf32>) -> tensor<2x3x?x4xf32>
  return %r : tensor<2x3x?x4xf32>
}

// CHECK-LABEL: func.func @dynamic(
// CHECK-SAME:      %[[X:.+]]: tensor<?x4xf32>)
// CHECK:         %[[D0:.+]] = tensor.dim %[[X]], %{{.+}} : tensor<?x4xf32>
// CHECK:         %[[INIT:.+]] = tensor.empty(%[[D0]]) : tensor<2x3x?x4xf32>
// CHECK-NEXT:    %[[R:.+]] = linalg.broadcast ins(%[[X]] : tensor<?x4xf32>) outs(%[[INIT]] : tensor<2x3x?x4xf32>) dimensions = [0, 1]
// CHECK-NEXT:    return %[[R]]

// -----

// The result type leaves a broadcast dimension dynamic; its size is still
// known from `shape`.
func.func @dynamic_result(%x: tensor<3xf64>) -> tensor<?x3xf64> {
  %r = "enzyme.broadcast"(%x) <{shape = array<i64: 2>}> : (tensor<3xf64>) -> tensor<?x3xf64>
  return %r : tensor<?x3xf64>
}

// CHECK-LABEL: func.func @dynamic_result(
// CHECK-SAME:      %[[X:.+]]: tensor<3xf64>)
// CHECK:         %[[C2:.+]] = arith.constant 2 : index
// CHECK:         %[[INIT:.+]] = tensor.empty(%[[C2]]) : tensor<?x3xf64>
// CHECK-NEXT:    %[[R:.+]] = linalg.broadcast ins(%[[X]] : tensor<3xf64>) outs(%[[INIT]] : tensor<?x3xf64>) dimensions = [0]
// CHECK-NEXT:    return %[[R]]
