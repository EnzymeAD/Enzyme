; RUN: if [ %llvmver -ge 15 ]; then not %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -S 2>&1 | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,verify" -enzyme-preopt=false -enzyme-runtime-error -S | FileCheck %s --check-prefix=RUNTIME; fi

; Differentiating a direct call whose call-site signature mismatches the callee
; signature in an incompatible way (e.g. addrspace(0) ptr passed where
; addrspace(10) ptr is expected, as in Julia ccall through @cfunction with a
; boxed Any argument) must emit a structured NoDerivative error instead of
; emitting an invalid bitcast or calling exit(1).

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128-ni:10:11:12:13"

declare void @__enzyme_autodiff(...)
declare ptr @__enzyme_augmentfwd(...)
declare void @__enzyme_reverse(...)

define internal void @callee_as10(ptr addrspace(10) %a) {
entry:
  %v = load double, ptr addrspace(10) %a, align 8
  %m = fmul double %v, 3.000000e+00
  store double %m, ptr addrspace(10) %a, align 8
  ret void
}

define internal ptr addrspace(10) @callee_ret_as10(ptr addrspace(10) %a) {
entry:
  ret ptr addrspace(10) %a
}

define void @caller_arg_mismatch(ptr %p) {
entry:
  call void @callee_as10(ptr %p)
  ret void
}

define double @caller_ret_mismatch(ptr addrspace(10) %p) {
entry:
  %r = call ptr @callee_ret_as10(ptr addrspace(10) %p)
  %v = load double, ptr %r, align 8
  ret double %v
}

define void @caller_argcount_mismatch(ptr addrspace(10) %p) {
entry:
  call void @callee_as10(ptr addrspace(10) %p, i64 1)
  ret void
}

define void @test_rev(ptr %p, ptr %dp1, ptr %dp2, ptr addrspace(10) %q, ptr addrspace(10) %dq) {
entry:
  call void (...) @__enzyme_autodiff(ptr @caller_arg_mismatch, metadata !"enzyme_dup", ptr %p, ptr %dp1)
  call void (...) @__enzyme_autodiff(ptr @caller_arg_mismatch, metadata !"enzyme_width", i64 2, metadata !"enzyme_dup", ptr %p, ptr %dp1, ptr %dp2)
  %t = call ptr (...) @__enzyme_augmentfwd(ptr @caller_arg_mismatch, metadata !"enzyme_dup", ptr %p, ptr %dp1)
  call void (...) @__enzyme_reverse(ptr @caller_arg_mismatch, metadata !"enzyme_dup", ptr %p, ptr %dp1, ptr %t)
  call void (...) @__enzyme_autodiff(ptr @caller_ret_mismatch, metadata !"enzyme_dup", ptr addrspace(10) %q, ptr addrspace(10) %dq)
  call void (...) @__enzyme_autodiff(ptr @caller_argcount_mismatch, metadata !"enzyme_dup", ptr addrspace(10) %q, ptr addrspace(10) %dq)
  ret void
}

; CHECK: Enzyme: Cannot differentiate call to 'callee_as10' with mismatched signature: argument 0 has type ptr, but callee expects ptr addrspace(10)
; CHECK-NEXT: call: {{.*}}call void @callee_as10(ptr %p)
; CHECK-NEXT: call type: void (ptr)
; CHECK-NEXT: callee type: void (ptr addrspace(10))

; RUNTIME-DAG: Cannot differentiate call to 'callee_as10' with mismatched signature: argument 0 has type ptr, but callee expects ptr addrspace(10)
; RUNTIME-DAG: Cannot differentiate call to 'callee_ret_as10' with mismatched signature: call expects return type ptr, but callee returns ptr addrspace(10)
; RUNTIME-DAG: Cannot differentiate call to 'callee_as10' with mismatched signature: call passes 2 argument(s), but callee expects 1

; RUNTIME: define internal void @diffecaller_arg_mismatch(
; RUNTIME: call i32 @puts(
; RUNTIME: call void @exit(i32 1)
; RUNTIME: define internal void @diffe2caller_arg_mismatch(
; RUNTIME: call i32 @puts(
; RUNTIME: call void @exit(i32 1)
; RUNTIME: define internal ptr @augmented_caller_arg_mismatch(
; RUNTIME: call i32 @puts(
; RUNTIME: call void @exit(i32 1)
; RUNTIME: define internal void @diffecaller_arg_mismatch.{{[0-9]+}}(
; RUNTIME: call i32 @puts(
; RUNTIME: call void @exit(i32 1)
; RUNTIME: define internal void @diffecaller_ret_mismatch(
; RUNTIME: call i32 @puts(
; RUNTIME: call void @exit(i32 1)
; RUNTIME: define internal void @diffecaller_argcount_mismatch(
; RUNTIME: call i32 @puts(
; RUNTIME: call void @exit(i32 1)
