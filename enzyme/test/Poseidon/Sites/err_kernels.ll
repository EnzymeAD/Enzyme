; RUN: not %opt < %s %OPnewLoadEnzyme -passes="poseidon" -poseidon-kernels="axpy(" -disable-output 2>&1 | FileCheck %s

define ptx_kernel void @axpy(double %a, ptr %x) {
  ret void
}

; CHECK: error: {{.*}}invalid regular expression 'axpy(' in -poseidon-kernels: parentheses not balanced
