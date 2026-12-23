; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -enzyme-detect-readthrow=0 -S | FileCheck %s

declare void @dgemv_64_(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, i64)
declare void @cblas_dgemv(i32, i32, i32, i32, double, ptr, i32, ptr, i32, double, ptr, i32)
declare void @dsymv_64_(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, i64)
declare void @cblas_dsymv(i32, i32, i32, double, ptr, i32, ptr, i32, double, ptr, i32)
declare void @__enzyme_fwddiff(...)

define void @f_dgemv(ptr %trans, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %lda, ptr %x, ptr %incx, ptr %beta, ptr %y, ptr %incy) {
entry:
  call void @dgemv_64_(ptr %trans, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %lda, ptr %x, ptr %incx, ptr %beta, ptr %y, ptr %incy, i64 1)
  ret void
}

define void @gemv_beta_x(ptr %trans, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %lda, ptr %x, ptr %dx, ptr %incx, ptr %beta, ptr %dbeta, ptr %y, ptr %dy, ptr %incy) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_dgemv, metadata !"enzyme_const", ptr %trans, metadata !"enzyme_const", ptr %m, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %alpha, metadata !"enzyme_const", ptr %A, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %incx, metadata !"enzyme_dup", ptr %beta, ptr %dbeta, metadata !"enzyme_dup", ptr %y, ptr %dy, metadata !"enzyme_const", ptr %incy)
  ret void
}

define void @f_cblas_dgemv(i32 %layout, i32 %trans, i32 %m, i32 %n, double %alpha, ptr %A, i32 %lda, ptr %x, i32 %incx, double %beta, ptr %y, i32 %incy) {
entry:
  call void @cblas_dgemv(i32 %layout, i32 %trans, i32 %m, i32 %n, double %alpha, ptr %A, i32 %lda, ptr %x, i32 %incx, double %beta, ptr %y, i32 %incy)
  ret void
}

define void @cblas_gemv_beta_only(i32 %layout, i32 %trans, i32 %m, i32 %n, double %alpha, ptr %A, i32 %lda, ptr %x, i32 %incx, double %beta, double %dbeta, ptr %y, ptr %dy, i32 %incy) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_cblas_dgemv, metadata !"enzyme_const", i32 %layout, metadata !"enzyme_const", i32 %trans, metadata !"enzyme_const", i32 %m, metadata !"enzyme_const", i32 %n, metadata !"enzyme_const", double %alpha, metadata !"enzyme_const", ptr %A, metadata !"enzyme_const", i32 %lda, metadata !"enzyme_const", ptr %x, metadata !"enzyme_const", i32 %incx, metadata !"enzyme_dup", double %beta, double %dbeta, metadata !"enzyme_dup", ptr %y, ptr %dy, metadata !"enzyme_const", i32 %incy)
  ret void
}

define void @f_dsymv(ptr %uplo, ptr %n, ptr %alpha, ptr %A, ptr %lda, ptr %x, ptr %incx, ptr %beta, ptr %y, ptr %incy) {
entry:
  call void @dsymv_64_(ptr %uplo, ptr %n, ptr %alpha, ptr %A, ptr %lda, ptr %x, ptr %incx, ptr %beta, ptr %y, ptr %incy, i64 1)
  ret void
}

define void @symv_beta_only(ptr %uplo, ptr %n, ptr %alpha, ptr %A, ptr %lda, ptr %x, ptr %incx, ptr %beta, ptr %dbeta, ptr %y, ptr %dy, ptr %incy) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_dsymv, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %alpha, metadata !"enzyme_const", ptr %A, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %x, metadata !"enzyme_const", ptr %incx, metadata !"enzyme_dup", ptr %beta, ptr %dbeta, metadata !"enzyme_dup", ptr %y, ptr %dy, metadata !"enzyme_const", ptr %incy)
  ret void
}

define void @symv_beta_x(ptr %uplo, ptr %n, ptr %alpha, ptr %A, ptr %lda, ptr %x, ptr %dx, ptr %incx, ptr %beta, ptr %dbeta, ptr %y, ptr %dy, ptr %incy) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_dsymv, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %alpha, metadata !"enzyme_const", ptr %A, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %incx, metadata !"enzyme_dup", ptr %beta, ptr %dbeta, metadata !"enzyme_dup", ptr %y, ptr %dy, metadata !"enzyme_const", ptr %incy)
  ret void
}

define void @f_cblas_dsymv(i32 %layout, i32 %uplo, i32 %n, double %alpha, ptr %A, i32 %lda, ptr %x, i32 %incx, double %beta, ptr %y, i32 %incy) {
entry:
  call void @cblas_dsymv(i32 %layout, i32 %uplo, i32 %n, double %alpha, ptr %A, i32 %lda, ptr %x, i32 %incx, double %beta, ptr %y, i32 %incy)
  ret void
}

define void @cblas_symv_beta_only(i32 %layout, i32 %uplo, i32 %n, double %alpha, ptr %A, i32 %lda, ptr %x, i32 %incx, double %beta, double %dbeta, ptr %y, ptr %dy, i32 %incy) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_cblas_dsymv, metadata !"enzyme_const", i32 %layout, metadata !"enzyme_const", i32 %uplo, metadata !"enzyme_const", i32 %n, metadata !"enzyme_const", double %alpha, metadata !"enzyme_const", ptr %A, metadata !"enzyme_const", i32 %lda, metadata !"enzyme_const", ptr %x, metadata !"enzyme_const", i32 %incx, metadata !"enzyme_dup", double %beta, double %dbeta, metadata !"enzyme_dup", ptr %y, ptr %dy, metadata !"enzyme_const", i32 %incy)
  ret void
}

; CHECK-LABEL: define void @gemv_beta_x(
; CHECK: call void @[[GEMV_BX:fwddiffef_dgemv[^ (]*]](
; CHECK-LABEL: define void @cblas_gemv_beta_only(
; CHECK: call void @[[CBLAS_GEMV:fwddiffef_cblas_dgemv[^ (]*]](
; CHECK-LABEL: define void @symv_beta_only(
; CHECK: call void @[[SYMV_B:fwddiffef_dsymv[^ (]*]](
; CHECK-LABEL: define void @symv_beta_x(
; CHECK: call void @[[SYMV_BX:fwddiffef_dsymv[^ (]*]](
; CHECK-LABEL: define void @cblas_symv_beta_only(
; CHECK: call void @[[CBLAS_SYMV:fwddiffef_cblas_dsymv[^ (]*]](

; gemv active beta + x + y: dgemv_64_ (which scales dy by beta) must precede daxpy_64_ (dbeta * y).
; CHECK: define internal void @[[GEMV_BX]](
; CHECK-NOT: dscal_64_
; CHECK: call void @dgemv_64_(ptr %trans, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %lda, ptr %"x'", ptr %incx, ptr %beta, ptr %"y'", ptr %incy, i64 1)
; CHECK: call void @daxpy_64_(ptr %{{[^,]+}}, ptr %"beta'", ptr %y, ptr %incy, ptr %"y'", ptr %incy)
; CHECK-NEXT: call void @dgemv_64_(ptr %trans, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %lda, ptr %x, ptr %incx, ptr %beta, ptr %y, ptr %incy, i64 1)
; CHECK-NEXT: ret void

; CBLAS gemv active beta + y only: scaling dy by beta must precede cblas_daxpy.
; CHECK: define internal void @[[CBLAS_GEMV]](
; CHECK: call void @cblas_dscal(i32 %{{[^,]+}}, double %beta, ptr %"y'", i32 %abs.inc.i)
; CHECK: call void @cblas_daxpy(i32 %{{[^,]+}}, double %"beta'", ptr %y, i32 %incy, ptr %"y'", i32 %incy)
; CHECK-NEXT: call void @cblas_dgemv(i32 %layout, i32 %trans, i32 %m, i32 %n, double %alpha, ptr %A, i32 %lda, ptr %x, i32 %incx, double %beta, ptr %y, i32 %incy)
; CHECK-NEXT: ret void

; symv active beta + y only: scaling dy by beta must precede daxpy_64_.
; CHECK: define internal void @[[SYMV_B]](
; CHECK: call void @dscal_64_(ptr %n, ptr %beta, ptr %"y'", ptr %byref.abs.inc.i)
; CHECK: call void @daxpy_64_(ptr %n, ptr %"beta'", ptr %y, ptr %incy, ptr %"y'", ptr %incy)
; CHECK: call void @dsymv_64_(ptr %uplo, ptr %n, ptr %alpha, ptr %A, ptr %lda, ptr %x, ptr %incx, ptr %beta, ptr %y, ptr %incy, i64 1)
; CHECK-NEXT: ret void

; symv active beta + x + y: dsymv_64_ (which scales dy by beta) must precede daxpy_64_.
; CHECK: define internal void @[[SYMV_BX]](
; CHECK-NOT: dscal_64_
; CHECK: call void @dsymv_64_(ptr %uplo, ptr %n, ptr %alpha, ptr %A, ptr %lda, ptr %"x'", ptr %incx, ptr %beta, ptr %"y'", ptr %incy, i64 1)
; CHECK: call void @daxpy_64_(ptr %n, ptr %"beta'", ptr %y, ptr %incy, ptr %"y'", ptr %incy)
; CHECK: call void @dsymv_64_(ptr %uplo, ptr %n, ptr %alpha, ptr %A, ptr %lda, ptr %x, ptr %incx, ptr %beta, ptr %y, ptr %incy, i64 1)
; CHECK-NEXT: ret void

; CBLAS symv active beta + y only: scaling dy by beta must precede cblas_daxpy.
; CHECK: define internal void @[[CBLAS_SYMV]](
; CHECK: call void @cblas_dscal(i32 %n, double %beta, ptr %"y'", i32 %abs.inc.i)
; CHECK: call void @cblas_daxpy(i32 %n, double %"beta'", ptr %y, i32 %incy, ptr %"y'", i32 %incy)
; CHECK: call void @cblas_dsymv(i32 %layout, i32 %uplo, i32 %n, double %alpha, ptr %A, i32 %lda, ptr %x, i32 %incx, double %beta, ptr %y, i32 %incy)
; CHECK-NEXT: ret void
