; RUN: %opt < %s %OPnewLoadEnzyme -passes="poseidon" -poseidon-kernels="axpy|dot" -disable-output 2>&1 | FileCheck %s --implicit-check-not=warning

@.str = private unnamed_addr constant [18 x i8] c"poseidon_optimize\00", section "llvm.metadata"
@llvm.global.annotations = appending global [1 x { ptr, ptr, ptr, i32, ptr }] [
  { ptr, ptr, ptr, i32, ptr } { ptr @_Z11axpy_markeddPd, ptr @.str, ptr null, i32 1, ptr null }
], section "llvm.metadata"

; CHECK: warning: {{.*}}in function _Z11axpy_markeddPd{{.*}}this function is marked poseidon_optimize
define ptx_kernel void @_Z11axpy_markeddPd(double %a, ptr %x) {
  ret void
}

; CHECK: warning: {{.*}}in function _Z4axpydPd{{.*}}this kernel is selected by -poseidon-kernels, but Poseidon does not optimize anything yet; it is left as written
define ptx_kernel void @_Z4axpydPd(double %a, ptr %x) {
  ret void
}

; CHECK: warning: {{.*}}in function _Z3dotPd{{.*}}this kernel is selected by -poseidon-kernels
define amdgpu_kernel void @_Z3dotPd(ptr %x) {
  ret void
}

define ptx_kernel void @_Z4copyPd(ptr %x) {
  ret void
}

define void @_Z9axpy_hostdPd(double %a, ptr %x) {
  ret void
}
