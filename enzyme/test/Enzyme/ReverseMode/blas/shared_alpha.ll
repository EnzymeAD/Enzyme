; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -enzyme -enzyme-preopt=false -S | FileCheck %s; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -S | FileCheck %s

; Verify that active-alpha reverse rules share the matrix-vector / matrix-matrix
; adjoint with the paired argument (x or B) instead of issuing a second BLAS call,
; while keeping the allocation-free fast path when alpha is inactive.

declare void @cblas_dgemv(i32, i32, i32, i32, double, ptr, i32, ptr, i32, double, ptr, i32)
declare void @cblas_dgemm(i32, i32, i32, i32, i32, i32, double, ptr, i32, ptr, i32, double, ptr, i32)
declare void @cblas_dtrmm(i32, i32, i32, i32, i32, i32, i32, double, ptr, i32, ptr, i32)
declare void @cblas_ztrmm(i32, i32, i32, i32, i32, i32, i32, ptr, ptr, i32, ptr, i32)
declare void @cblas_dsyr(i32, i32, i32, double, ptr, i32, ptr, i32)
declare void @cblas_dsyr2(i32, i32, i32, double, ptr, i32, ptr, i32, ptr, i32)
declare void @cblas_dsyrk(i32, i32, i32, i32, i32, double, ptr, i32, double, ptr, i32)
declare void @cblas_dsyr2k(i32, i32, i32, i32, i32, double, ptr, i32, ptr, i32, double, ptr, i32)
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

define void @f_trmm(i32 %side, i32 %uplo, i32 %trans, i32 %diag, i32 %m, i32 %n, double %alpha, ptr noalias %A, i32 %lda, ptr noalias %B, i32 %ldb) {
entry:
  call void @cblas_dtrmm(i32 102, i32 %side, i32 %uplo, i32 %trans, i32 %diag, i32 %m, i32 %n, double %alpha, ptr %A, i32 %lda, ptr %B, i32 %ldb)
  ret void
}

define double @d_trmm_active_alpha(i32 %side, i32 %uplo, i32 %trans, i32 %diag, i32 %m, i32 %n, double %alpha, ptr %A, i32 %lda, ptr %B, ptr %dB, i32 %ldb) {
entry:
  %r = call double (...) @__enzyme_autodiff_d(ptr @f_trmm, i32 %side, i32 %uplo, i32 %trans, i32 %diag, i32 %m, i32 %n, metadata !"enzyme_out", double %alpha, metadata !"enzyme_const", ptr %A, i32 %lda, metadata !"enzyme_dup", ptr %B, ptr %dB, i32 %ldb)
  ret double %r
}

define void @f_ztrmm(i32 %side, i32 %uplo, i32 %diag, i32 %m, i32 %n, ptr noalias %alpha, ptr noalias %A, i32 %lda, ptr noalias %B, i32 %ldb) {
entry:
  call void @cblas_ztrmm(i32 102, i32 %side, i32 %uplo, i32 112, i32 %diag, i32 %m, i32 %n, ptr %alpha, ptr %A, i32 %lda, ptr %B, i32 %ldb)
  ret void
}

define void @d_ztrmm_active_alpha(i32 %side, i32 %uplo, i32 %diag, i32 %m, i32 %n, ptr %alpha, ptr %dalpha, ptr %A, i32 %lda, ptr %B, ptr %dB, i32 %ldb) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_ztrmm, i32 %side, i32 %uplo, i32 %diag, i32 %m, i32 %n, metadata !"enzyme_dup", ptr %alpha, ptr %dalpha, metadata !"enzyme_const", ptr %A, i32 %lda, metadata !"enzyme_dup", ptr %B, ptr %dB, i32 %ldb)
  ret void
}

define void @f_syr(i32 %uplo, i32 %n, double %alpha, ptr noalias %x, i32 %incx, ptr noalias %A, i32 %lda) {
entry:
  call void @cblas_dsyr(i32 102, i32 %uplo, i32 %n, double %alpha, ptr %x, i32 %incx, ptr %A, i32 %lda)
  ret void
}

define double @d_syr_active_alpha(i32 %uplo, i32 %n, double %alpha, ptr %x, ptr %dx, i32 %incx, ptr %A, ptr %dA, i32 %lda) {
entry:
  %r = call double (...) @__enzyme_autodiff_d(ptr @f_syr, i32 %uplo, i32 %n, metadata !"enzyme_out", double %alpha, metadata !"enzyme_dup", ptr %x, ptr %dx, i32 %incx, metadata !"enzyme_dup", ptr %A, ptr %dA, i32 %lda)
  ret double %r
}

define void @f_syr2(i32 %uplo, i32 %n, double %alpha, ptr noalias %x, i32 %incx, ptr noalias %y, i32 %incy, ptr noalias %A, i32 %lda) {
entry:
  call void @cblas_dsyr2(i32 102, i32 %uplo, i32 %n, double %alpha, ptr %x, i32 %incx, ptr %y, i32 %incy, ptr %A, i32 %lda)
  ret void
}

define double @d_syr2_active_alpha(i32 %uplo, i32 %n, double %alpha, ptr %x, ptr %dx, i32 %incx, ptr %y, ptr %dy, i32 %incy, ptr %A, ptr %dA, i32 %lda) {
entry:
  %r = call double (...) @__enzyme_autodiff_d(ptr @f_syr2, i32 %uplo, i32 %n, metadata !"enzyme_out", double %alpha, metadata !"enzyme_dup", ptr %x, ptr %dx, i32 %incx, metadata !"enzyme_dup", ptr %y, ptr %dy, i32 %incy, metadata !"enzyme_dup", ptr %A, ptr %dA, i32 %lda)
  ret double %r
}

define void @f_syrk(i32 %uplo, i32 %trans, i32 %n, i32 %k, double %alpha, ptr noalias %A, i32 %lda, ptr noalias %C, i32 %ldc) {
entry:
  call void @cblas_dsyrk(i32 102, i32 %uplo, i32 %trans, i32 %n, i32 %k, double %alpha, ptr %A, i32 %lda, double 0.000000e+00, ptr %C, i32 %ldc)
  ret void
}

define double @d_syrk_active_alpha(i32 %uplo, i32 %trans, i32 %n, i32 %k, double %alpha, ptr %A, ptr %dA, i32 %lda, ptr %C, ptr %dC, i32 %ldc) {
entry:
  %r = call double (...) @__enzyme_autodiff_d(ptr @f_syrk, i32 %uplo, i32 %trans, i32 %n, i32 %k, metadata !"enzyme_out", double %alpha, metadata !"enzyme_dup", ptr %A, ptr %dA, i32 %lda, metadata !"enzyme_dup", ptr %C, ptr %dC, i32 %ldc)
  ret double %r
}

define void @d_syrk_const_alpha(i32 %uplo, i32 %trans, i32 %n, i32 %k, double %alpha, ptr %A, ptr %dA, i32 %lda, ptr %C, ptr %dC, i32 %ldc) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_syrk, i32 %uplo, i32 %trans, i32 %n, i32 %k, metadata !"enzyme_const", double %alpha, metadata !"enzyme_dup", ptr %A, ptr %dA, i32 %lda, metadata !"enzyme_dup", ptr %C, ptr %dC, i32 %ldc)
  ret void
}

define void @f_syr2k(i32 %uplo, i32 %trans, i32 %n, i32 %k, double %alpha, ptr noalias %A, i32 %lda, ptr noalias %B, i32 %ldb, ptr noalias %C, i32 %ldc) {
entry:
  call void @cblas_dsyr2k(i32 102, i32 %uplo, i32 %trans, i32 %n, i32 %k, double %alpha, ptr %A, i32 %lda, ptr %B, i32 %ldb, double 0.000000e+00, ptr %C, i32 %ldc)
  ret void
}

define double @d_syr2k_active_alpha(i32 %uplo, i32 %trans, i32 %n, i32 %k, double %alpha, ptr %A, ptr %dA, i32 %lda, ptr %B, ptr %dB, i32 %ldb, ptr %C, ptr %dC, i32 %ldc) {
entry:
  %r = call double (...) @__enzyme_autodiff_d(ptr @f_syr2k, i32 %uplo, i32 %trans, i32 %n, i32 %k, metadata !"enzyme_out", double %alpha, metadata !"enzyme_dup", ptr %A, ptr %dA, i32 %lda, metadata !"enzyme_dup", ptr %B, ptr %dB, i32 %ldb, metadata !"enzyme_dup", ptr %C, ptr %dC, i32 %ldc)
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

; CHECK-LABEL: define internal { double } @diffef_trmm(
; CHECK: invertentry:
; trmm updates dB in place with a single trmm call and no temporary AB allocation.
; CHECK-NOT: @malloc
; CHECK: call void @cblas_dtrmm(i32 102, i32 %side, i32 %uplo, i32 %{{.+}}, i32 %diag, i32 %m, i32 %n, double 1.000000e+00, ptr %A, i32 %lda, ptr %"B'", i32 %ldb)
; CHECK-NOT: call void @cblas_dtrmm(
; CHECK: call fast double @cblas_ddot(
; CHECK: call void @cblas_dscal(

; CHECK-LABEL: define internal void @diffef_ztrmm(
; CHECK: invertentry:
; CHECK-NOT: @malloc
; CHECK: call void @cblas_dscal(i32 %conj.eff.in{{[^,]*}}, double -1.000000e+00, ptr %conj.im{{[^,]*}}, i32 2)
; CHECK: call void @cblas_ztrmm(i32 102, i32 %side, i32 %uplo, i32 111, i32 %diag, i32 %m, i32 %n, ptr %byref.constant.fp.1.0, ptr %A, i32 %lda, ptr %"B'", i32 %ldb)
; CHECK-NOT: call void @cblas_ztrmm(
; CHECK: call void @cblas_dscal(i32 %conj.eff.in{{[^,]*}}, double -1.000000e+00, ptr %conj.im{{[^,]*}}, i32 2)
; CHECK: call fast <2 x double> @__enzyme_dotc_cblas_z_
; CHECK: call void @cblas_zscal(i32 %eff.inner{{[^,]*}}, ptr %byref.conj{{[^,]*}}, ptr %{{.+}}, i32 1)

; CHECK-LABEL: define internal { double } @diffef_syr(
; CHECK: invertentry:
; alpha and x share one symv of S * x.
; CHECK: call void @cblas_dsymv(i32 102, i32 %uplo, i32 %n, double 1.000000e+00, ptr %"A'", i32 %lda, ptr %x, i32 %incx, double 0.000000e+00, ptr %[[SX:.+]], i32 1)
; CHECK-NOT: call void @cblas_dsymv(
; CHECK: call void @cblas_daxpy(i32 %n, double %alpha, ptr %[[SX]], i32 1, ptr %"x'", i32 %incx)
; CHECK: call fast double @cblas_ddot(i32 %n, ptr {{(nocapture readonly|readonly captures\(none\))}} %x, i32 %incx, ptr {{(nocapture readonly|readonly captures\(none\))}} %[[SX]], i32 1)
; CHECK: fmul fast double %{{.+}}, 5.000000e-01

; CHECK-LABEL: define internal { double } @diffef_syr2(
; CHECK: invertentry:
; alpha and x share one symv of S * y; y uses a second symv of S * x.
; CHECK: call void @cblas_dsymv(i32 102, i32 %uplo, i32 %n, double 1.000000e+00, ptr %"A'", i32 %lda, ptr %y, i32 %incy, double 0.000000e+00, ptr %[[SY:.+]], i32 1)
; CHECK: call void @cblas_daxpy(i32 %n, double %alpha, ptr %[[SY]], i32 1, ptr %"x'", i32 %incx)
; CHECK: call fast double @cblas_ddot(i32 %n, ptr {{(nocapture readonly|readonly captures\(none\))}} %x, i32 %incx, ptr {{(nocapture readonly|readonly captures\(none\))}} %[[SY]], i32 1)
; CHECK: call void @cblas_dsymv(i32 102, i32 %uplo, i32 %n, double %alpha, ptr %"A'", i32 %lda, ptr %x, i32 %incx, double 1.000000e+00, ptr %"y'", i32 %incy)
; CHECK-NOT: call void @cblas_dsymv(

; CHECK-LABEL: define internal { double } @diffef_syrk(
; CHECK: invertentry:
; alpha and A share one symm into W.
; CHECK: call void @cblas_dsymm(i32 102, i32 %{{.+}}, i32 %uplo, i32 %{{.+}}, i32 %{{.+}}, double 1.000000e+00, ptr %"C'", i32 %ldc, ptr %A, i32 %lda, double 0.000000e+00, ptr %[[SW:.+]], i32 %{{.+}})
; CHECK-NOT: call void @cblas_dsymm(
; CHECK: call void @cblas_daxpy(
; CHECK: call fast double @cblas_ddot(
; CHECK: fmul fast double %{{.+}}, 5.000000e-01

; CHECK-LABEL: define internal void @diffef_syrk.{{[0-9]+}}(
; CHECK: invertentry:
; When alpha is constant, A's adjoint runs directly into dA with no temporary.
; CHECK-NOT: @malloc
; CHECK: call void @cblas_dsymm(i32 102, i32 %{{.+}}, i32 %uplo, i32 %{{.+}}, i32 %{{.+}}, double %alpha, ptr %"C'", i32 %ldc, ptr %A, i32 %lda, double 1.000000e+00, ptr %"A'", i32 %lda)
; CHECK-NOT: call void @cblas_dsymm(
; CHECK: ret void

; CHECK-LABEL: define internal { double } @diffef_syr2k(
; CHECK: invertentry:
; alpha and A share one symm (with B), and B uses a second symm (with A).
; CHECK: call void @cblas_dsymm(i32 102, i32 %{{.+}}, i32 %uplo, i32 %{{.+}}, i32 %{{.+}}, double 1.000000e+00, ptr %"C'", i32 %ldc, ptr %B, i32 %ldb, double 0.000000e+00, ptr %{{.+}}, i32 %{{.+}})
; CHECK: call void @cblas_daxpy(
; CHECK: call fast double @cblas_ddot(
; CHECK: call void @cblas_dsymm(i32 102, i32 %{{.+}}, i32 %uplo, i32 %{{.+}}, i32 %{{.+}}, double %alpha, ptr %"C'", i32 %ldc, ptr %A, i32 %lda, double 1.000000e+00, ptr %"B'", i32 %ldb)
; CHECK-NOT: call void @cblas_dsymm(
; CHECK: ret { double }
