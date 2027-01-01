; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -enzyme-detect-readthrow=0 -S | FileCheck %s

declare void @cblas_dsymv(i32, i32, i32, double, ptr, i32, ptr, i32, double, ptr, i32)
declare void @cblas_daxpy(i32, double, ptr, i32, ptr, i32)
declare i32 @cublasDaxpy_v2(ptr, i32, ptr, ptr, i32, ptr, i32)

declare void @__enzyme_autodiff(...)
declare double @__enzyme_autodiff_d(...)

; 1. CBLAS Seq rule (symv A): must check rt.inactive.A even though byRefFloat is false.
define void @f_symv(i32 %lay, i32 %uplo, i32 %n, double %alpha, ptr noalias %A, i32 %lda, ptr noalias %x, i32 %incx, double %beta, ptr noalias %y, i32 %incy) {
entry:
  call void @cblas_dsymv(i32 %lay, i32 %uplo, i32 %n, double %alpha, ptr %A, i32 %lda, ptr %x, i32 %incx, double %beta, ptr %y, i32 %incy)
  ret void
}

define void @active_symv(i32 %lay, i32 %uplo, i32 %n, double %alpha, ptr %A, ptr %dA, i32 %lda, ptr %x, ptr %dx, i32 %incx, double %beta, ptr %y, ptr %dy, i32 %incy) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_symv, metadata !"enzyme_runtime_activity", i32 %lay, i32 %uplo, i32 %n, metadata !"enzyme_const", double %alpha, metadata !"enzyme_dup", ptr %A, ptr %dA, i32 %lda, metadata !"enzyme_dup", ptr %x, ptr %dx, i32 %incx, metadata !"enzyme_const", double %beta, metadata !"enzyme_dup", ptr %y, ptr %dy, i32 %incy)
  ret void
}

; 2. CBLAS by-value fp scalar (axpy alpha): must guard on output runtime inactivity.
define void @f_axpy(i32 %n, double %alpha, ptr noalias %x, i32 %incx, ptr noalias %y, i32 %incy) {
entry:
  call void @cblas_daxpy(i32 %n, double %alpha, ptr %x, i32 %incx, ptr %y, i32 %incy)
  ret void
}

define double @active_axpy_alpha(i32 %n, double %alpha, ptr %x, i32 %incx, ptr %y, ptr %dy, i32 %incy) {
entry:
  %r = call double (...) @__enzyme_autodiff_d(ptr @f_axpy, metadata !"enzyme_runtime_activity", i32 %n, metadata !"enzyme_out", double %alpha, metadata !"enzyme_const", ptr %x, i32 %incx, metadata !"enzyme_dup", ptr %y, ptr %dy, i32 %incy)
  ret double %r
}

; 3. cuBLAS C API in a loop (byRef == false, byRefFloat == true): rt_inactive_alpha must be looked up.
define void @f_cublas_loop(ptr %h, i32 %n, ptr %alphas, ptr noalias %x, ptr noalias %y) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %next, %loop ]
  %al = getelementptr double, ptr %alphas, i64 %i
  %r = call i32 @cublasDaxpy_v2(ptr %h, i32 %n, ptr %al, ptr %x, i32 1, ptr %y, i32 1)
  %next = add nuw nsw i64 %i, 1
  %cond = icmp eq i64 %next, 4
  br i1 %cond, label %exit, label %loop

exit:
  ret void
}

define void @active_cublas_loop(ptr %h, i32 %n, ptr %alphas, ptr %dalphas, ptr %x, ptr %y, ptr %dy) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_cublas_loop, metadata !"enzyme_runtime_activity", metadata !"enzyme_const", ptr %h, i32 %n, metadata !"enzyme_dup", ptr %alphas, ptr %dalphas, metadata !"enzyme_const", ptr %x, metadata !"enzyme_dup", ptr %y, ptr %dy)
  ret void
}

; 4. Batched width-2 reverse mode with runtime activity: per-lane predicates.
define void @active_batched_axpy(i32 %n, double %alpha, ptr %x, ptr %dx0, ptr %dx1, i32 %incx, ptr %y, ptr %dy0, ptr %dy1, i32 %incy) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_axpy, metadata !"enzyme_width", i64 2, metadata !"enzyme_runtime_activity", i32 %n, metadata !"enzyme_const", double %alpha, metadata !"enzyme_dup", ptr %x, ptr %dx0, ptr %dx1, i32 %incx, metadata !"enzyme_dup", ptr %y, ptr %dy0, ptr %dy1, i32 %incy)
  ret void
}

; 5. Batched width-2 reverse mode in a loop with runtime activity.
define void @f_axpy_loop(i32 %n, double %alpha, ptr %xs, ptr %ys) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %next, %loop ]
  %xp = getelementptr ptr, ptr %xs, i64 %i
  %yp = getelementptr ptr, ptr %ys, i64 %i
  %x = load ptr, ptr %xp
  %y = load ptr, ptr %yp
  call void @cblas_daxpy(i32 %n, double %alpha, ptr %x, i32 1, ptr %y, i32 1)
  %next = add nuw nsw i64 %i, 1
  %cond = icmp eq i64 %next, 3
  br i1 %cond, label %exit, label %loop

exit:
  ret void
}

define void @active_batched_axpy_loop(i32 %n, double %alpha, ptr %xs, ptr %dxs0, ptr %dxs1, ptr %ys, ptr %dys0, ptr %dys1) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_axpy_loop, metadata !"enzyme_width", i64 2, metadata !"enzyme_runtime_activity", i32 %n, metadata !"enzyme_const", double %alpha, metadata !"enzyme_dup", ptr %xs, ptr %dxs0, ptr %dxs1, metadata !"enzyme_dup", ptr %ys, ptr %dys0, ptr %dys1)
  ret void
}

; CHECK-LABEL: define internal void @diffef_symv(
; CHECK: %rt.tmp.inactive.A = icmp eq ptr %"A'", %A
; CHECK: %rt.tmp.inactive.x = icmp eq ptr %"x'", %x
; CHECK: %rt.tmp.inactive.y = icmp eq ptr %"y'", %y
; CHECK: %rt.inactive.A = or i1 %rt.tmp.inactive.A, %rt.tmp.inactive.y
; CHECK: invertentry:
; CHECK: br i1 %rt.inactive.A, label %invertentry.A.done, label %invertentry.A.active
; CHECK: invertentry.A.active:
; CHECK-NEXT: %[[INC0:.+]] = add i32 %lda, 1
; CHECK-NEXT: call void @cblas_dscal(i32 %n, double 2.000000e+00, ptr %"A'", i32 %[[INC0]])
; CHECK-NEXT: call void @cblas_dsyr2(i32 %lay, i32 %uplo, i32 %n, double %alpha, ptr %x, i32 %incx, ptr %"y'", i32 %incy, ptr %"A'", i32 %lda)
; CHECK-NEXT: %[[INC1:.+]] = add i32 %lda, 1
; CHECK-NEXT: call void @cblas_dscal(i32 %n, double 5.000000e-01, ptr %"A'", i32 %[[INC1]])
; CHECK-NEXT: br label %invertentry.A.done
; CHECK: invertentry.A.done:
; CHECK: ret void

; CHECK-LABEL: define internal { double } @diffef_axpy(
; CHECK: %rt.tmp.inactive.y = icmp eq ptr %"y'", %y
; CHECK: invertentry:
; CHECK: br i1 %rt.tmp.inactive.y, label %invertentry.alpha.done, label %invertentry.alpha.active
; CHECK: invertentry.alpha.active:
; CHECK: call fast double @cblas_ddot(
; CHECK: store double
; CHECK: br label %invertentry.alpha.done
; CHECK: invertentry.alpha.done:
; CHECK: ret { double }

; CHECK-LABEL: define internal void @diffef_cublas_loop(
; CHECK: %rt.inactive.alpha = or i1 %rt.tmp.inactive.alpha, %rt.tmp.inactive.y
; CHECK: invertentry:
; CHECK: ret void
; CHECK: invertloop:
; CHECK: %rt.inactive.alpha_unwrap = or i1 %rt.tmp.inactive.alpha_unwrap, %rt.tmp.inactive.y_unwrap
; CHECK: br i1 %rt.inactive.alpha_unwrap, label %invertloop.alpha.done, label %invertloop.alpha.active
; CHECK: invertloop.alpha.active:
; CHECK: call void @cublasDdot_v2(

; CHECK-LABEL: define internal void @diffe2f_axpy(
; CHECK: %rt.tmp.inactive.x.0 = icmp eq ptr %{{.+}}, %x
; CHECK: %rt.tmp.inactive.x.1 = icmp eq ptr %{{.+}}, %x
; CHECK: %rt.tmp.inactive.y.0 = icmp eq ptr %{{.+}}, %y
; CHECK: %rt.tmp.inactive.y.1 = icmp eq ptr %{{.+}}, %y
; CHECK: %rt.inactive.x.0 = or i1 %rt.tmp.inactive.x.0, %rt.tmp.inactive.y.0
; CHECK: %rt.inactive.x.1 = or i1 %rt.tmp.inactive.x.1, %rt.tmp.inactive.y.1
; CHECK: invertentry:
; CHECK: br i1 %rt.inactive.x.0, label %invertentry.x.done, label %invertentry.x.active
; CHECK: invertentry.x.active:
; CHECK: call void @cblas_daxpy(
; CHECK: invertentry.x.done:
; CHECK: br i1 %rt.inactive.x.1, label %invertentry.x.done.x.done, label %invertentry.x.done.x.active
; CHECK: invertentry.x.done.x.active:
; CHECK: call void @cblas_daxpy(
; CHECK: ret void

; CHECK-LABEL: define internal void @diffe2f_axpy_loop(
; CHECK: invertentry:
; CHECK: ret void
; CHECK: invertloop:
; CHECK: %rt.inactive.x.1_unwrap = or i1 %rt.tmp.inactive.x.1_unwrap, %rt.tmp.inactive.y.1_unwrap
; CHECK: %rt.inactive.x.0_unwrap = or i1 %rt.tmp.inactive.x.0_unwrap, %rt.tmp.inactive.y.0_unwrap
; CHECK: br i1 %rt.inactive.x.0_unwrap, label %invertloop.x.done, label %invertloop.x.active
; CHECK: invertloop.x.done:
; CHECK: br i1 %rt.inactive.x.1_unwrap, label %invertloop.x.done.x.done, label %invertloop.x.done.x.active
; CHECK: invertloop.x.done.x.active:
; CHECK: call void @cblas_daxpy(
