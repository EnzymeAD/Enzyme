; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -enzyme-detect-readthrow=0 -S | FileCheck %s

; 1) gemv with m == 0 or n == 0 is a complete BLAS no-op: reverse dbeta and dy
;    scaling must pass length 0 when m <= 0 || n <= 0.
; 2) ger with m == 0 or n == 0 is a no-op: reverse dalpha must pass length 0 to
;    ddot when m <= 0 || n <= 0.

declare void @cblas_dgemv(i32, i32, i32, i32, double, ptr, i32, ptr, i32, double, ptr, i32)
declare void @cblas_dger(i32, i32, i32, double, ptr, i32, ptr, i32, ptr, i32)
declare double @__enzyme_autodiff(...)

define void @f_gemv(i32 %m, i32 %n, double %alpha, ptr %A, i32 %lda, ptr %x, double %beta, ptr %y) {
entry:
  call void @cblas_dgemv(i32 102, i32 111, i32 %m, i32 %n, double %alpha, ptr %A, i32 %lda, ptr %x, i32 1, double %beta, ptr %y, i32 1)
  ret void
}

define double @rev_gemv(i32 %m, i32 %n, double %alpha, ptr %A, i32 %lda, ptr %x, double %beta, ptr %y, ptr %dy) {
entry:
  %r = call double (...) @__enzyme_autodiff(ptr @f_gemv, metadata !"enzyme_const", i32 %m, metadata !"enzyme_const", i32 %n, metadata !"enzyme_const", double %alpha, metadata !"enzyme_const", ptr %A, metadata !"enzyme_const", i32 %lda, metadata !"enzyme_const", ptr %x, metadata !"enzyme_out", double %beta, metadata !"enzyme_dup", ptr %y, ptr %dy)
  ret double %r
}

define void @f_ger(i32 %m, i32 %n, double %alpha, ptr %x, ptr %y, ptr %A, i32 %lda) {
entry:
  call void @cblas_dger(i32 102, i32 %m, i32 %n, double %alpha, ptr %x, i32 1, ptr %y, i32 1, ptr %A, i32 %lda)
  ret void
}

define double @rev_ger(i32 %m, i32 %n, double %alpha, ptr %x, ptr %y, ptr %A, ptr %dA, i32 %lda) {
entry:
  %r = call double (...) @__enzyme_autodiff(ptr @f_ger, metadata !"enzyme_const", i32 %m, metadata !"enzyme_const", i32 %n, metadata !"enzyme_out", double %alpha, metadata !"enzyme_const", ptr %x, metadata !"enzyme_const", ptr %y, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", i32 %lda)
  ret double %r
}

; CHECK-LABEL: define internal { double } @diffef_gemv(
; CHECK: %[[M0:.+]] = icmp sle i32 %m, 0
; CHECK-NEXT: %[[N0:.+]] = icmp sle i32 %n, 0
; CHECK-NEXT: %[[E0:.+]] = or i1 %[[M0]], %[[N0]]
; CHECK-NEXT: %[[GLEN:.+]] = select i1 %[[E0]], i32 0, i32 %{{.+}}
; CHECK-NEXT: call fast double @cblas_ddot(i32 %[[GLEN]],
; CHECK: %[[M1:.+]] = icmp sle i32 %m, 0
; CHECK-NEXT: %[[N1:.+]] = icmp sle i32 %n, 0
; CHECK-NEXT: %[[E1:.+]] = or i1 %[[M1]], %[[N1]]
; CHECK-NEXT: %[[SLEN:.+]] = select i1 %[[E1]], i32 0, i32 %{{.+}}
; CHECK: icmp sle i32 %[[SLEN]], 0

; CHECK-LABEL: define internal { double } @diffef_ger(
; CHECK: call void @cblas_dgemv(
; CHECK: %[[GM:.+]] = icmp sle i32 %m, 0
; CHECK-NEXT: %[[GN:.+]] = icmp sle i32 %n, 0
; CHECK-NEXT: %[[GE:.+]] = or i1 %[[GM]], %[[GN]]
; CHECK-NEXT: %[[RLEN:.+]] = select i1 %[[GE]], i32 0, i32 %m
; CHECK-NEXT: call fast double @cblas_ddot(i32 %[[RLEN]],
