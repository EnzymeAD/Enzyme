// RUN: %eopt --pass-pipeline="builtin.module(print-activity-analysis{dataflow=false annotate=true})" %s | FileCheck %s

// A received value carries data from another process, so it is active even
// though its only operand, the tag, is inactive. Deriving its activity from the
// operands would make it, and everything computed from it, inactive.

// CHECK-LABEL: func.func @recv
func.func @recv(%tag: i32) -> f64 {
  // CHECK: %[[X:.+]] = test.recv %{{.+}} {enzyme.ici = false, enzyme.res_icv0 = false} : (i32) -> f64
  %x = test.recv %tag : (i32) -> f64
  // CHECK: arith.mulf %[[X]], %[[X]] {enzyme.ici = false, enzyme.res_icv0 = false} : f64
  %y = arith.mulf %x, %x : f64
  return %y : f64
}

// The received value stays active without active users: the sending process
// expects its adjoint back whether or not this process uses the value.

// CHECK-LABEL: func.func @recv_unused
func.func @recv_unused(%tag: i32) {
  // CHECK: test.recv %{{.+}} {enzyme.ici = false, enzyme.res_icv0 = false} : (i32) -> f64
  %x = test.recv %tag : (i32) -> f64
  return
}

// A send of an inactive value is active: the receiving process may send a
// derivative back, which only the derivative of the send receives. Deriving its
// activity from the operands would skip it.

// CHECK-LABEL: func.func @send_inactive
func.func @send_inactive(%tag: i32) {
  %x = arith.constant 1.0 : f64
  // CHECK: test.send %{{.+}}, %{{.+}} {enzyme.ici = false} : f64, i32
  test.send %x, %tag : f64, i32
  return
}
