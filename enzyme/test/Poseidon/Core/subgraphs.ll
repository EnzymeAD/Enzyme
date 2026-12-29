; RUN: %opt < %s %OPnewLoadEnzyme -passes="poseidon" -poseidon-kernels="kernel" -poseidon-print -disable-output 2>&1 | FileCheck %s --implicit-check-not='{{^}}subgraph'

@.str = private unnamed_addr constant [18 x i8] c"poseidon_optimize\00", section "llvm.metadata"
@llvm.global.annotations = appending global [1 x { ptr, ptr, ptr, i32, ptr }] [
  { ptr, ptr, ptr, i32, ptr } { ptr @marked, ptr @.str, ptr null, i32 1, ptr null }
], section "llvm.metadata"

; %square and %half both use %sum, so all three are connected. %z only has the
; input %x in common with them. Integer and vector operations and calls of other
; functions do not belong to a subgraph.
; CHECK-LABEL: Poseidon: subgraphs of marked
; CHECK-NEXT:  subgraph
; CHECK-NEXT:    inputs: double %x, double %y
; CHECK-NEXT:    operations:
; CHECK-NEXT:      %sum = fadd double %x, %y
; CHECK-NEXT:      %square = fmul double %sum, %sum
; CHECK-NEXT:      %half = fdiv double %sum, 2.000000e+00
; CHECK-NEXT:    outputs: double %square, double %half
; CHECK-NEXT:  subgraph
; CHECK-NEXT:    inputs: double %x, double %w
; CHECK-NEXT:    operations:
; CHECK-NEXT:      %z = fneg double %x
; CHECK-NEXT:      %p = fsub double %z, %w
; CHECK-NEXT:    outputs: double %p
define double @marked(double %x, double %y, i64 %n, <2 x double> %v) {
  %sum = fadd double %x, %y
  %z = fneg double %x
  %square = fmul double %sum, %sum
  %w = call double @unknown(double %square, i64 %n)
  %half = fdiv double %sum, 2.000000e+00
  %p = fsub double %z, %w
  %m = add i64 %n, 1
  %u = fadd <2 x double> %v, %v
  %r = call double @unknown(double %half, i64 %m)
  call void @use(<2 x double> %u, double %r)
  ret double %p
}

; What an operation computed in the previous iteration of a loop is an input.
; CHECK-LABEL: Poseidon: subgraphs of kernel
; CHECK-NEXT:  subgraph
; CHECK-NEXT:    inputs: float %x, float %s
; CHECK-NEXT:    operations:
; CHECK-NEXT:      %y = fmul float %x, %x
; CHECK-NEXT:      %s.next = fadd float %s, %y
; CHECK-NEXT:    outputs: float %s.next
define ptx_kernel void @kernel(ptr %a, i64 %n) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %s = phi float [ 0.000000e+00, %entry ], [ %s.next, %loop ]
  %p = getelementptr float, ptr %a, i64 %i
  %x = load float, ptr %p
  %y = fmul float %x, %x
  %s.next = fadd float %s, %y
  %i.next = add i64 %i, 1
  %more = icmp ult i64 %i.next, %n
  br i1 %more, label %loop, label %exit

exit:
  store float %s.next, ptr %a
  ret void
}

; Math functions are called as intrinsics or from the math library of the host,
; CUDA or HIP.
; CHECK-LABEL: Poseidon: subgraphs of called
; CHECK-NEXT:  subgraph
; CHECK-NEXT:    inputs: float %x, i32 %n
; CHECK-NEXT:    operations:
; CHECK-NEXT:      %a = call float @llvm.fmuladd.f32(float %x, float %x, float 1.000000e+00)
; CHECK-NEXT:      %b = call float @llvm.sqrt.f32(float %a)
; CHECK-NEXT:      %c = call float @sinf(float %b)
; CHECK-NEXT:      %d = call float @__nv_cosf(float %c)
; CHECK-NEXT:      %e = call float @__ocml_exp_f32(float %d)
; CHECK-NEXT:      %f = call float @llvm.powi.f32.i32(float %e, i32 %n)
; CHECK-NEXT:    outputs: float %f
define double @called(float %x, i32 %n) {
  %a = call float @llvm.fmuladd.f32(float %x, float %x, float 1.000000e+00)
  %b = call float @llvm.sqrt.f32(float %a)
  %c = call float @sinf(float %b)
  %d = call float @__nv_cosf(float %c)
  %e = call float @__ocml_exp_f32(float %d)
  %f = call float @llvm.powi.f32.i32(float %e, i32 %n)
  %g = fpext float %f to double
  ret double %g
}

define double @caller(float %x, i32 %n) {
  %y = call double (ptr, ...) @__poseidon_optimize(ptr @called, float %x, i32 %n)
  ret double %y
}

declare double @unknown(double, i64)
declare void @use(<2 x double>, double)
declare float @sinf(float)
declare float @__nv_cosf(float)
declare float @__ocml_exp_f32(float)
declare double @__poseidon_optimize(ptr, ...)
