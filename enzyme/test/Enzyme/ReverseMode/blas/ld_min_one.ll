; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -enzyme -enzyme-preopt=false -S | FileCheck %s; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -S | FileCheck %s

; BLAS and LAPACK require every leading dimension to be at least 1 even when a
; matrix has a zero dimension. Verify that cached matrix leading dimensions and
; temporary matrix leading dimensions (MatLD) are clamped to max(1, ld), while
; known-positive by-value constants are left untouched.

declare void @cblas_dgemm(i32, i32, i32, i32, i32, i32, double, ptr, i32, ptr, i32, double, ptr, i32)
declare void @dgemm_(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, i64, i64)
declare void @__enzyme_autodiff(...)

define void @f_cblas_dyn(i32 %m, i32 %n, i32 %k, double %alpha, ptr noalias %A, i32 %lda, ptr noalias %B, i32 %ldb, ptr noalias %C, i32 %ldc) {
entry:
  call void @cblas_dgemm(i32 102, i32 111, i32 111, i32 %m, i32 %n, i32 %k, double %alpha, ptr %A, i32 %lda, ptr %B, i32 %ldb, double 0.000000e+00, ptr %C, i32 %ldc)
  store double 0.000000e+00, ptr %A
  ret void
}

define void @d_cblas_dyn(i32 %m, i32 %n, i32 %k, double %alpha, ptr %A, i32 %lda, ptr %B, ptr %dB, i32 %ldb, ptr %C, ptr %dC, i32 %ldc) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_cblas_dyn, i32 %m, i32 %n, i32 %k, metadata !"enzyme_out", double %alpha, metadata !"enzyme_const", ptr %A, i32 %lda, metadata !"enzyme_dup", ptr %B, ptr %dB, i32 %ldb, metadata !"enzyme_dup", ptr %C, ptr %dC, i32 %ldc)
  ret void
}

define void @f_fortran_dyn(ptr %ta, ptr %tb, ptr %m, ptr %n, ptr %k, ptr %alpha, ptr noalias %A, ptr %lda, ptr noalias %B, ptr %ldb, ptr %beta, ptr noalias %C, ptr %ldc) {
entry:
  call void @dgemm_(ptr %ta, ptr %tb, ptr %m, ptr %n, ptr %k, ptr %alpha, ptr %A, ptr %lda, ptr %B, ptr %ldb, ptr %beta, ptr %C, ptr %ldc, i64 1, i64 1)
  ret void
}

define void @d_fortran_dyn(ptr %ta, ptr %tb, ptr %m, ptr %n, ptr %k, ptr %alpha, ptr %dalpha, ptr %A, ptr %lda, ptr %B, ptr %ldb, ptr %beta, ptr %C, ptr %dC, ptr %ldc) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_fortran_dyn, metadata !"enzyme_const", ptr %ta, metadata !"enzyme_const", ptr %tb, metadata !"enzyme_const", ptr %m, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %k, metadata !"enzyme_dup", ptr %alpha, ptr %dalpha, metadata !"enzyme_const", ptr %A, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %B, metadata !"enzyme_const", ptr %ldb, metadata !"enzyme_const", ptr %beta, metadata !"enzyme_dup", ptr %C, ptr %dC, metadata !"enzyme_const", ptr %ldc)
  ret void
}

; CHECK-LABEL: define internal { double } @diffef_cblas_dyn(
; CHECK: invertentry:
; Cached A (ld = max(1, m)) and temporary AB (MatLD = max(1, m)) are both clamped.
; CHECK: %[[LT_A:.+]] = icmp slt i32 %m, 1
; CHECK-NEXT: %[[LD_A:.+]] = select i1 %[[LT_A]], i32 1, i32 %m
; CHECK-NEXT: %[[LT_AB:.+]] = icmp slt i32 %m, 1
; CHECK-NEXT: %[[LD_AB:.+]] = select i1 %[[LT_AB]], i32 1, i32 %m
; CHECK-NEXT: call void @cblas_dgemm(i32 102, i32 111, i32 111, i32 %m, i32 %n, i32 %k, double 1.000000e+00, ptr %malloccall, i32 %[[LD_A]], ptr %B, i32 %ldb, double 0.000000e+00, ptr %{{.+}}, i32 %[[LD_AB]])

; CHECK-LABEL: define internal void @diffef_fortran_dyn(
; CHECK: %byref.ld.min1 = alloca i32, align 4
; CHECK: invertentry:
; CHECK: store double 0.000000e+00, ptr %byref.constant.fp.0.0
; CHECK-NEXT: %[[MVAL:.+]] = load i32, ptr %m
; CHECK-NEXT: %[[FLT:.+]] = icmp slt i32 %[[MVAL]], 1
; CHECK-NEXT: %[[FLD:.+]] = select i1 %[[FLT]], i32 1, i32 %[[MVAL]]
; CHECK-NEXT: store i32 %[[FLD]], ptr %byref.ld.min1
; CHECK-NEXT: call void @dgemm_(ptr %ta, ptr %tb, ptr %m, ptr %n, ptr %k, ptr %byref.constant.fp.1.0, ptr %A, ptr %lda, ptr %B, ptr %ldb, ptr %byref.constant.fp.0.0, ptr %{{.+}}, ptr %byref.ld.min1, i64 1, i64 1)
