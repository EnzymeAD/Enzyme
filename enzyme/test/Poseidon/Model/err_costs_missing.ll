; RUN: not %opt < %s %OPnewLoadEnzyme -passes="poseidon" -poseidon-kernels="." -poseidon-cost-model=%S/Inputs/costs.csv -poseidon-print -disable-output 2>&1 | FileCheck %s

define ptx_kernel void @divide(double %x, ptr %p) {
  %y = fdiv double 1.000000e+00, %x
  store double %y, ptr %p
  ret void
}

; CHECK: error: {{.*}}in function divide{{.*}}costs.csv': no cost for fdiv,double
