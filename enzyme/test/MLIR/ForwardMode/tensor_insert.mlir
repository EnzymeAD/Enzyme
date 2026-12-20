// RUN: %eopt --enzyme %s | FileCheck %s

module {
  func.func @insert(%x : f64, %t : tensor<4xf64>, %i : index) -> tensor<4xf64> {
    %r = tensor.insert %x into %t[%i] : tensor<4xf64>
    return %r : tensor<4xf64>
  }

  func.func @dinsert(%x : f64, %dx : f64, %t : tensor<4xf64>, %dt : tensor<4xf64>, %i : index) -> tensor<4xf64> {
    %r = enzyme.fwddiff @insert(%x, %dx, %t, %dt, %i) <{ activity=[#enzyme.activity<enzyme_dup>, #enzyme.activity<enzyme_dup>, #enzyme.activity<enzyme_const>], ret_activity=[#enzyme.activity<enzyme_dupnoneed>] }> : (f64, f64, tensor<4xf64>, tensor<4xf64>, index) -> tensor<4xf64>
    return %r : tensor<4xf64>
  }

  // In vector mode the insert is cloned once per direction. The zero shadow of
  // the inactive destination holds one value per direction, like any other
  // shadow, and each clone takes its own.
  func.func @dinsert_const_dest(%x : f64, %dx : tensor<2xf64>, %t : tensor<4xf64>, %i : index) -> tensor<2x4xf64> {
    %r = enzyme.fwddiff @insert(%x, %dx, %t, %i) <{ activity=[#enzyme.activity<enzyme_dup>, #enzyme.activity<enzyme_const>, #enzyme.activity<enzyme_const>], ret_activity=[#enzyme.activity<enzyme_dupnoneed>], width=2 }> : (f64, tensor<2xf64>, tensor<4xf64>, index) -> tensor<2x4xf64>
    return %r : tensor<2x4xf64>
  }
}

// CHECK:  func.func private @fwddiffeinsert(%[[x:.+]]: f64, %[[dx:.+]]: f64, %[[t:.+]]: tensor<4xf64>, %[[dt:.+]]: tensor<4xf64>, %[[i:.+]]: index) -> tensor<4xf64> {
// CHECK-NEXT:    %[[dr:.+]] = tensor.insert %[[dx]] into %[[dt]][%[[i]]] : tensor<4xf64>
// CHECK-NEXT:    %{{.+}} = tensor.insert %[[x]] into %[[t]][%[[i]]] : tensor<4xf64>
// CHECK-NEXT:    return %[[dr]] : tensor<4xf64>
// CHECK-NEXT:  }

// CHECK:  func.func private @fwddiffe2insert(%[[x:.+]]: f64, %[[dx:.+]]: tensor<2xf64>, %[[t:.+]]: tensor<4xf64>, %[[i:.+]]: index) -> tensor<2x4xf64> {
// CHECK-NEXT:    %[[zero:.+]] = arith.constant dense<0.000000e+00> : tensor<2x4xf64>
// CHECK-NEXT:    %[[dx0:.+]] = enzyme.extract %[[dx]][0] : (tensor<2xf64>) -> f64
// CHECK-NEXT:    %[[z0:.+]] = enzyme.extract %[[zero]][0] : (tensor<2x4xf64>) -> tensor<4xf64>
// CHECK-NEXT:    %[[r0:.+]] = tensor.insert %[[dx0]] into %[[z0]][%[[i]]] : tensor<4xf64>
// CHECK-NEXT:    %[[dx1:.+]] = enzyme.extract %[[dx]][1] : (tensor<2xf64>) -> f64
// CHECK-NEXT:    %[[z1:.+]] = enzyme.extract %[[zero]][1] : (tensor<2x4xf64>) -> tensor<4xf64>
// CHECK-NEXT:    %[[r1:.+]] = tensor.insert %[[dx1]] into %[[z1]][%[[i]]] : tensor<4xf64>
// CHECK-NEXT:    %[[dr:.+]] = enzyme.concat(%[[r0]], %[[r1]]) : (tensor<4xf64>, tensor<4xf64>) -> tensor<2x4xf64>
// CHECK-NEXT:    %{{.+}} = tensor.insert %[[x]] into %[[t]][%[[i]]] : tensor<4xf64>
// CHECK-NEXT:    return %[[dr]] : tensor<2x4xf64>
// CHECK-NEXT:  }
