; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -enzyme -enzyme-preopt=false -S | FileCheck %s; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -S | FileCheck %s

; Verify that active-alpha reverse rules share the matrix-vector / matrix-matrix
; adjoint with the paired argument (x or B) instead of issuing a second BLAS call,
; while keeping the allocation-free fast path when alpha is inactive.

declare void @cblas_dgemv(i32, i32, i32, i32, double, ptr, i32, ptr, i32, double, ptr, i32)
declare void @cblas_dgemm(i32, i32, i32, i32, i32, i32, double, ptr, i32, ptr, i32, double, ptr, i32)
declare void @__enzyme_autodiff(...)
declare double @__enzyme_autodiff_d(...)

define void @f_gemv(i32 %m, i32 %n, double %alpha, ptr noalias %A, i32 %lda, ptr noalias %x, i32 %incx, ptr noalias %y, i32 %incy) {
entry:
  call void @cblas_dgemv(i32 102, i32 111, i32 %m, i32 %n, double %alpha, ptr %A, i32 %lda, ptr %x, i32 %incx, double 0.000000e+00, ptr %y, i32 %incy)
  ret void
}

define double @d_gemv_active_alpha(i32 %m, i32 %n, double %alpha, ptr %A, i32 %lda, ptr %x, ptr %dx, i32 %incx, ptr %y, ptr %dy, i32 %incy) {
entry:
  %r = call double (...) @__enzyme_autodiff_d(ptr @f_gemv, i32 %m, i32 %n, metadata !"enzyme_out", double %alpha, metadata !"enzyme_const", ptr %A, i32 %lda, metadata !"enzyme_dup", ptr %x, ptr %dx, i32 %incx, metadata !"enzyme_dup", ptr %y, ptr %dy, i32 %incy)
  ret double %r
}

define void @d_gemv_const_alpha(i32 %m, i32 %n, double %alpha, ptr %A, i32 %lda, ptr %x, ptr %dx, i32 %incx, ptr %y, ptr %dy, i32 %incy) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_gemv, i32 %m, i32 %n, metadata !"enzyme_const", double %alpha, metadata !"enzyme_const", ptr %A, i32 %lda, metadata !"enzyme_dup", ptr %x, ptr %dx, i32 %incx, metadata !"enzyme_dup", ptr %y, ptr %dy, i32 %incy)
  ret void
}

define void @f_gemm(i32 %m, i32 %n, i32 %k, double %alpha, ptr noalias %A, i32 %lda, ptr noalias %B, i32 %ldb, ptr noalias %C, i32 %ldc) {
entry:
  call void @cblas_dgemm(i32 102, i32 111, i32 111, i32 %m, i32 %n, i32 %k, double %alpha, ptr %A, i32 %lda, ptr %B, i32 %ldb, double 0.000000e+00, ptr %C, i32 %ldc)
  ret void
}

define double @d_gemm_all(i32 %m, i32 %n, i32 %k, double %alpha, ptr %A, ptr %dA, i32 %lda, ptr %B, ptr %dB, i32 %ldb, ptr %C, ptr %dC, i32 %ldc) {
entry:
  %r = call double (...) @__enzyme_autodiff_d(ptr @f_gemm, i32 %m, i32 %n, i32 %k, metadata !"enzyme_out", double %alpha, metadata !"enzyme_dup", ptr %A, ptr %dA, i32 %lda, metadata !"enzyme_dup", ptr %B, ptr %dB, i32 %ldb, metadata !"enzyme_dup", ptr %C, ptr %dC, i32 %ldc)
  ret double %r
}

; CHECK-LABEL: define internal { double } @diffef_gemv(
; CHECK: invertentry:
; CHECK: call void @cblas_dgemv(i32 102, i32 112, i32 %m, i32 %n, double 1.000000e+00, ptr %A, i32 %lda, ptr %"y'", i32 %incy, double 0.000000e+00, ptr %[[T:.+]], i32 1)
; CHECK-NOT: call void @cblas_dgemv(
; CHECK: call void @cblas_daxpy(i32 %{{.+}}, double %alpha, ptr %[[T]], i32 1, ptr %"x'", i32 %incx)
; CHECK: call fast double @cblas_ddot(i32 %{{.+}}, ptr {{(nocapture readonly|readonly captures\(none\))}} %x, i32 %incx, ptr {{(nocapture readonly|readonly captures\(none\))}} %[[T]], i32 1)

; CHECK-LABEL: define internal void @diffef_gemv.{{[0-9]+}}(
; CHECK: invertentry:
; When alpha is constant, x's adjoint runs directly into dx with no temporary.
; CHECK-NOT: @malloc
; CHECK: call void @cblas_dgemv(i32 102, i32 112, i32 %m, i32 %n, double %alpha, ptr %A, i32 %lda, ptr %"y'", i32 %incy, double 1.000000e+00, ptr %"x'", i32 %incx)
; CHECK-NOT: call void @cblas_dgemv(

; CHECK-LABEL: define internal { double } @diffef_gemm(
; CHECK: invertentry:
; Two reverse gemms (shared alpha+B, and dA) instead of three.
; CHECK: call void @cblas_dgemm(i32 102, i32 112, i32 111, i32 %{{.+}}, i32 %{{.+}}, i32 %m, double 1.000000e+00, ptr %{{.+}}, i32 %{{.+}}, ptr %{{.+}}, i32 %{{.+}}, double 0.000000e+00, ptr %[[GT:.+]], i32 %{{.+}})
; CHECK: call void @cblas_daxpy(
; CHECK: call fast double @cblas_ddot(
; CHECK: call void @cblas_dgemm(i32 102, i32 111, i32 112, i32 %{{.+}}, i32 %{{.+}}, i32 %n, double %alpha, ptr %{{.+}}, i32 %{{.+}}, ptr %{{.+}}, i32 %{{.+}}, double 1.000000e+00, ptr %"A'", i32 %lda)
; CHECK-NOT: call void @cblas_dgemm(
