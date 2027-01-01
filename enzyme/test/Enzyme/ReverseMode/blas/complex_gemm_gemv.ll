; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -S -enzyme-detect-readthrow=0 | FileCheck %s

; Complex reverse-mode derivatives for gemm, gemv, geru, gerc (Fortran, CBLAS,
; and cuBLAS), plus real ger.

declare void @zgemm_(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, i64, i64)
declare void @cblas_zgemm(i32, i32, i32, i32, i32, i32, ptr, ptr, i32, ptr, i32, ptr, ptr, i32)
declare i32 @cublasZgemm_v2(ptr, i32, i32, i32, i32, i32, ptr, ptr, i32, ptr, i32, ptr, ptr, i32)

declare void @zgemv_(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, i64)
declare void @cblas_zgemv(i32, i32, i32, i32, ptr, ptr, i32, ptr, i32, ptr, ptr, i32)
declare i32 @cublasZgemv_v2(ptr, i32, i32, i32, ptr, ptr, i32, ptr, i32, ptr, ptr, i32)

declare void @cblas_dger(i32, i32, i32, double, ptr, i32, ptr, i32, ptr, i32)
declare void @cblas_zgeru(i32, i32, i32, ptr, ptr, i32, ptr, i32, ptr, i32)
declare void @cblas_zgerc(i32, i32, i32, ptr, ptr, i32, ptr, i32, ptr, i32)
declare i32 @cublasZgeru_v2(ptr, i32, i32, ptr, ptr, i32, ptr, i32, ptr, i32)
declare i32 @cublasZgerc_v2(ptr, i32, i32, ptr, ptr, i32, ptr, i32, ptr, i32)

declare void @__enzyme_autodiff(...)
declare double @__enzyme_autodiff_d(...)

define void @f_zgemm(ptr %ta, ptr %tb, ptr %m, ptr %n, ptr %k, ptr %al, ptr %A, ptr %lda, ptr %B, ptr %ldb, ptr %be, ptr %C, ptr %ldc) {
entry:
  call void @zgemm_(ptr %ta, ptr %tb, ptr %m, ptr %n, ptr %k, ptr %al, ptr %A, ptr %lda, ptr %B, ptr %ldb, ptr %be, ptr %C, ptr %ldc, i64 1, i64 1)
  ret void
}

define void @rev_zgemm(ptr %ta, ptr %tb, ptr %m, ptr %n, ptr %k, ptr %al, ptr %dal, ptr %A, ptr %dA, ptr %lda, ptr %B, ptr %dB, ptr %ldb, ptr %be, ptr %dbe, ptr %C, ptr %dC, ptr %ldc) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_zgemm, metadata !"enzyme_const", ptr %ta, metadata !"enzyme_const", ptr %tb, metadata !"enzyme_const", ptr %m, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %k, metadata !"enzyme_dup", ptr %al, ptr %dal, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", ptr %ldb, metadata !"enzyme_dup", ptr %be, ptr %dbe, metadata !"enzyme_dup", ptr %C, ptr %dC, metadata !"enzyme_const", ptr %ldc)
  ret void
}

define void @f_cublas_zgemm(ptr %h, i32 %ta, i32 %tb, i32 %m, i32 %n, i32 %k, ptr %al, ptr %A, i32 %lda, ptr %B, i32 %ldb, ptr %be, ptr %C, i32 %ldc) {
entry:
  %st = call i32 @cublasZgemm_v2(ptr %h, i32 %ta, i32 %tb, i32 %m, i32 %n, i32 %k, ptr %al, ptr %A, i32 %lda, ptr %B, i32 %ldb, ptr %be, ptr %C, i32 %ldc)
  ret void
}

define void @rev_cublas_zgemm(ptr %h, i32 %ta, i32 %tb, i32 %m, i32 %n, i32 %k, ptr %al, ptr %dal, ptr %A, ptr %dA, i32 %lda, ptr %B, ptr %dB, i32 %ldb, ptr %be, ptr %dbe, ptr %C, ptr %dC, i32 %ldc) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_cublas_zgemm, metadata !"enzyme_const", ptr %h, metadata !"enzyme_const", i32 %ta, metadata !"enzyme_const", i32 %tb, metadata !"enzyme_const", i32 %m, metadata !"enzyme_const", i32 %n, metadata !"enzyme_const", i32 %k, metadata !"enzyme_dup", ptr %al, ptr %dal, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", i32 %lda, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", i32 %ldb, metadata !"enzyme_dup", ptr %be, ptr %dbe, metadata !"enzyme_dup", ptr %C, ptr %dC, metadata !"enzyme_const", i32 %ldc)
  ret void
}

define void @f_cblas_zgemv(i32 %layout, i32 %tr, i32 %m, i32 %n, ptr %al, ptr %A, i32 %lda, ptr %x, i32 %incx, ptr %be, ptr %y, i32 %incy) {
entry:
  call void @cblas_zgemv(i32 %layout, i32 %tr, i32 %m, i32 %n, ptr %al, ptr %A, i32 %lda, ptr %x, i32 %incx, ptr %be, ptr %y, i32 %incy)
  ret void
}

define void @rev_cblas_zgemv(i32 %layout, i32 %tr, i32 %m, i32 %n, ptr %al, ptr %dal, ptr %A, ptr %dA, i32 %lda, ptr %x, ptr %dx, i32 %incx, ptr %be, ptr %dbe, ptr %y, ptr %dy, i32 %incy) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_cblas_zgemv, metadata !"enzyme_const", i32 %layout, metadata !"enzyme_const", i32 %tr, metadata !"enzyme_const", i32 %m, metadata !"enzyme_const", i32 %n, metadata !"enzyme_dup", ptr %al, ptr %dal, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", i32 %lda, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i32 %incx, metadata !"enzyme_dup", ptr %be, ptr %dbe, metadata !"enzyme_dup", ptr %y, ptr %dy, metadata !"enzyme_const", i32 %incy)
  ret void
}

define void @f_cublas_zgemv(ptr %h, i32 %tr, i32 %m, i32 %n, ptr %al, ptr %A, i32 %lda, ptr %x, i32 %incx, ptr %be, ptr %y, i32 %incy) {
entry:
  %st = call i32 @cublasZgemv_v2(ptr %h, i32 %tr, i32 %m, i32 %n, ptr %al, ptr %A, i32 %lda, ptr %x, i32 %incx, ptr %be, ptr %y, i32 %incy)
  ret void
}

define void @rev_cublas_zgemv(ptr %h, i32 %tr, i32 %m, i32 %n, ptr %al, ptr %A, ptr %dA, i32 %lda, ptr %x, ptr %dx, i32 %incx, ptr %be, ptr %y, ptr %dy, i32 %incy) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_cublas_zgemv, metadata !"enzyme_const", ptr %h, metadata !"enzyme_const", i32 %tr, metadata !"enzyme_const", i32 %m, metadata !"enzyme_const", i32 %n, metadata !"enzyme_const", ptr %al, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", i32 %lda, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i32 %incx, metadata !"enzyme_const", ptr %be, metadata !"enzyme_dup", ptr %y, ptr %dy, metadata !"enzyme_const", i32 %incy)
  ret void
}

define void @f_cblas_zgeru(i32 %layout, i32 %m, i32 %n, ptr %al, ptr %x, i32 %incx, ptr %y, i32 %incy, ptr %A, i32 %lda) {
entry:
  call void @cblas_zgeru(i32 %layout, i32 %m, i32 %n, ptr %al, ptr %x, i32 %incx, ptr %y, i32 %incy, ptr %A, i32 %lda)
  ret void
}

define void @rev_cblas_zgeru(i32 %layout, i32 %m, i32 %n, ptr %al, ptr %dal, ptr %x, ptr %dx, i32 %incx, ptr %y, ptr %dy, i32 %incy, ptr %A, ptr %dA, i32 %lda) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_cblas_zgeru, metadata !"enzyme_const", i32 %layout, metadata !"enzyme_const", i32 %m, metadata !"enzyme_const", i32 %n, metadata !"enzyme_dup", ptr %al, ptr %dal, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i32 %incx, metadata !"enzyme_dup", ptr %y, ptr %dy, metadata !"enzyme_const", i32 %incy, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", i32 %lda)
  ret void
}

define void @f_cblas_zgerc(i32 %layout, i32 %m, i32 %n, ptr %al, ptr %x, i32 %incx, ptr %y, i32 %incy, ptr %A, i32 %lda) {
entry:
  call void @cblas_zgerc(i32 %layout, i32 %m, i32 %n, ptr %al, ptr %x, i32 %incx, ptr %y, i32 %incy, ptr %A, i32 %lda)
  ret void
}

define void @rev_cblas_zgerc(i32 %layout, i32 %m, i32 %n, ptr %al, ptr %dal, ptr %x, ptr %dx, i32 %incx, ptr %y, ptr %dy, i32 %incy, ptr %A, ptr %dA, i32 %lda) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_cblas_zgerc, metadata !"enzyme_const", i32 %layout, metadata !"enzyme_const", i32 %m, metadata !"enzyme_const", i32 %n, metadata !"enzyme_dup", ptr %al, ptr %dal, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i32 %incx, metadata !"enzyme_dup", ptr %y, ptr %dy, metadata !"enzyme_const", i32 %incy, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", i32 %lda)
  ret void
}

define void @f_cublas_zgeru(ptr %h, i32 %m, i32 %n, ptr %al, ptr %x, i32 %incx, ptr %y, i32 %incy, ptr %A, i32 %lda) {
entry:
  %st = call i32 @cublasZgeru_v2(ptr %h, i32 %m, i32 %n, ptr %al, ptr %x, i32 %incx, ptr %y, i32 %incy, ptr %A, i32 %lda)
  ret void
}

define void @rev_cublas_zgeru(ptr %h, i32 %m, i32 %n, ptr %al, ptr %x, ptr %dx, i32 %incx, ptr %y, ptr %dy, i32 %incy, ptr %A, ptr %dA, i32 %lda) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_cublas_zgeru, metadata !"enzyme_const", ptr %h, metadata !"enzyme_const", i32 %m, metadata !"enzyme_const", i32 %n, metadata !"enzyme_const", ptr %al, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i32 %incx, metadata !"enzyme_dup", ptr %y, ptr %dy, metadata !"enzyme_const", i32 %incy, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", i32 %lda)
  ret void
}

define void @f_cublas_zgerc(ptr %h, i32 %m, i32 %n, ptr %al, ptr %x, i32 %incx, ptr %y, i32 %incy, ptr %A, i32 %lda) {
entry:
  %st = call i32 @cublasZgerc_v2(ptr %h, i32 %m, i32 %n, ptr %al, ptr %x, i32 %incx, ptr %y, i32 %incy, ptr %A, i32 %lda)
  ret void
}

define void @rev_cublas_zgerc(ptr %h, i32 %m, i32 %n, ptr %al, ptr %x, ptr %dx, i32 %incx, ptr %y, ptr %dy, i32 %incy, ptr %A, ptr %dA, i32 %lda) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_cublas_zgerc, metadata !"enzyme_const", ptr %h, metadata !"enzyme_const", i32 %m, metadata !"enzyme_const", i32 %n, metadata !"enzyme_const", ptr %al, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i32 %incx, metadata !"enzyme_dup", ptr %y, ptr %dy, metadata !"enzyme_const", i32 %incy, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", i32 %lda)
  ret void
}

define void @f_cblas_dger(i32 %layout, i32 %m, i32 %n, double %al, ptr %x, i32 %incx, ptr %y, i32 %incy, ptr %A, i32 %lda) {
entry:
  call void @cblas_dger(i32 %layout, i32 %m, i32 %n, double %al, ptr %x, i32 %incx, ptr %y, i32 %incy, ptr %A, i32 %lda)
  ret void
}

define double @rev_cblas_dger(i32 %layout, i32 %m, i32 %n, double %al, ptr %x, ptr %dx, i32 %incx, ptr %y, ptr %dy, i32 %incy, ptr %A, ptr %dA, i32 %lda) {
entry:
  %r = call double (...) @__enzyme_autodiff_d(ptr @f_cblas_dger, metadata !"enzyme_const", i32 %layout, metadata !"enzyme_const", i32 %m, metadata !"enzyme_const", i32 %n, metadata !"enzyme_out", double %al, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i32 %incx, metadata !"enzyme_dup", ptr %y, ptr %dy, metadata !"enzyme_const", i32 %incy, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", i32 %lda)
  ret double %r
}

define void @f_cblas_zgemm_rm(i32 %m, i32 %n, i32 %k, ptr %al, ptr %A, i32 %lda, ptr %B, i32 %ldb, ptr %be, ptr %C, i32 %ldc) {
entry:
  call void @cblas_zgemm(i32 101, i32 111, i32 111, i32 %m, i32 %n, i32 %k, ptr %al, ptr %A, i32 %lda, ptr %B, i32 %ldb, ptr %be, ptr %C, i32 %ldc)
  ret void
}

define void @rev_cblas_zgemm_rm(i32 %m, i32 %n, i32 %k, ptr %al, ptr %dal, ptr %A, ptr %dA, i32 %lda, ptr %B, ptr %dB, i32 %ldb, ptr %be, ptr %dbe, ptr %C, ptr %dC, i32 %ldc) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_cblas_zgemm_rm, metadata !"enzyme_const", i32 %m, metadata !"enzyme_const", i32 %n, metadata !"enzyme_const", i32 %k, metadata !"enzyme_dup", ptr %al, ptr %dal, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", i32 %lda, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", i32 %ldb, metadata !"enzyme_dup", ptr %be, ptr %dbe, metadata !"enzyme_dup", ptr %C, ptr %dC, metadata !"enzyme_const", i32 %ldc)
  ret void
}

; CHECK-LABEL: define internal void @diffef_zgemm(
; CHECK: call void @zgemm_(ptr %ta, ptr %tb, ptr %m, ptr %n, ptr %k, ptr %al, ptr %A, ptr %lda, ptr %B, ptr %ldb, ptr %be, ptr %C, ptr %ldc, i64 1, i64 1)
; CHECK: call void @zgemm_(ptr %ta, ptr %tb, ptr %m, ptr %n, ptr %k, ptr %byref.constant.fp.1.0, ptr %A, ptr %lda, ptr %B, ptr %ldb, ptr %byref.constant.fp.0.0, ptr %{{.+}}, ptr %byref.ld.min1, i64 1, i64 1)
; CHECK: call fast <2 x double> @__enzyme_dotc_z_
; Each of dA and dB takes one gemm, between conjugations of the shadows that
; only run for the transposes whose adjoint BLAS cannot apply. Nothing is
; allocated.
; CHECK-NOT: @malloc
; CHECK: call void @dscal_(
; CHECK: call void @dscal_(
; CHECK: call void @zgemm_(ptr %{{[^,]+}}, ptr %{{[^,]+}}, ptr %{{[^,]+}}, ptr %{{[^,]+}}, ptr{{( readonly)?}} %n, ptr %{{[^,]+}}, ptr %{{[^,]+}}, ptr %{{[^,]+}}, ptr %{{[^,]+}}, ptr %{{[^,]+}}, ptr %byref.constant.fp.1.0{{[^,]*}}, ptr %"A'", ptr{{( readonly)?}} %lda, i64 1, i64 1)
; CHECK-NOT: call void @zgemm_(
; CHECK: call void @dscal_(
; CHECK: call void @dscal_(
; CHECK: call void @dscal_(
; CHECK: call void @dscal_(
; CHECK: call void @zgemm_(ptr %{{[^,]+}}, ptr %{{[^,]+}}, ptr %{{[^,]+}}, ptr %{{[^,]+}}, ptr{{( readonly)?}} %m, ptr %{{[^,]+}}, ptr %{{[^,]+}}, ptr %{{[^,]+}}, ptr %{{[^,]+}}, ptr %{{[^,]+}}, ptr %byref.constant.fp.1.0{{[^,]*}}, ptr %"B'", ptr{{( readonly)?}} %ldb, i64 1, i64 1)
; CHECK-NOT: call void @zgemm_(
; CHECK: call void @dscal_(
; CHECK: call void @dscal_(
; CHECK: call fast <2 x double> @__enzyme_dotc_z_
; CHECK: call void @zscal_(ptr %byref.eff.inner.{{.+}}, ptr{{( readonly)?}} %byref.conj{{[^,]*}}, ptr %{{.+}}, ptr %byref.one.{{.+}})

; CHECK-LABEL: define internal void @diffef_cublas_zgemm(
; CHECK: call i32 @cublasZgemm_v2(ptr %h, i32 %ta, i32 %tb, i32 %m, i32 %n, i32 %k, ptr %al, ptr %A, i32 %lda, ptr %B, i32 %ldb, ptr %be, ptr %C, i32 %ldc)
; CHECK: call void @cublasZdotc_v2(ptr %h, i32 %{{.+}}, ptr{{( readonly)?}} %{{.+}}, i32 1, ptr{{( readonly)?}} %"C'", i32 1, ptr %dot.res.{{.+}})
; CHECK-NOT: cudaMalloc
; CHECK: call void @cublasDscal_v2(ptr %h,
; CHECK: call void @cublasDscal_v2(ptr %h,
; CHECK: call {{(void|i32)}} @cublasZgemm_v2(ptr %h, i32 %{{[^,]+}}, i32 %{{[^,]+}}, i32 %{{[^,]+}}, i32 %{{[^,]+}}, i32 %n, ptr %{{[^,]+}}, ptr %{{[^,]+}}, i32 %{{[^,]+}}, ptr %{{[^,]+}}, i32 %{{[^,]+}}, ptr %byref.constant.fp.1.0{{[^,]*}}, ptr %"A'", i32 %lda)
; CHECK-NOT: @cublasZgemm_v2(
; CHECK: call void @cublasDscal_v2(ptr %h,
; CHECK: call void @cublasDscal_v2(ptr %h,
; CHECK: call void @cublasDscal_v2(ptr %h,
; CHECK: call void @cublasDscal_v2(ptr %h,
; CHECK: call {{(void|i32)}} @cublasZgemm_v2(ptr %h, i32 %{{[^,]+}}, i32 %{{[^,]+}}, i32 %{{[^,]+}}, i32 %{{[^,]+}}, i32 %m, ptr %{{[^,]+}}, ptr %{{[^,]+}}, i32 %{{[^,]+}}, ptr %{{[^,]+}}, i32 %{{[^,]+}}, ptr %byref.constant.fp.1.0{{[^,]*}}, ptr %"B'", i32 %ldb)
; CHECK-NOT: @cublasZgemm_v2(
; CHECK: call void @cublasDscal_v2(ptr %h,
; CHECK: call void @cublasDscal_v2(ptr %h,
; CHECK: call void @cublasZdotc_v2(ptr %h, i32 %{{.+}}, ptr{{( readonly)?}} %{{.+}}, i32 1, ptr{{( readonly)?}} %"C'", i32 1, ptr %dot.res.{{.+}})
; CHECK: call void @cublasZgeam(ptr %h, i32 0, i32 0, i32 %m, i32 %n, ptr %byref.fp.zero.{{.+}}, ptr %"C'", i32 %ldc, ptr{{( readonly)?}} %byref.conj{{[^,]*}}, ptr %"C'", i32 %ldc, ptr %"C'", i32 %ldc)

; CHECK-LABEL: define internal void @diffef_cblas_zgemv(
; CHECK: call void @cblas_zgemv(i32 %layout, i32 %tr, i32 %m, i32 %n, ptr %al, ptr %A, i32 %lda, ptr %x, i32 %incx, ptr %be, ptr %y, i32 %incy)
; CHECK: call void @cblas_zgerc(i32 %layout, i32 %m, i32 %n, ptr %byref.conj.alpha.n.{{.+}}, ptr{{( readonly)?}} %"y'", i32 %incy, ptr{{( readonly)?}} %x, i32 %incx, ptr %"A'", i32 %lda)
; CHECK: call void @cblas_zgerc(i32 %layout, i32 %m, i32 %n, ptr{{( readonly)?}} %al, ptr{{( readonly)?}} %x, i32 %incx, ptr{{( readonly)?}} %"y'", i32 %incy, ptr %"A'", i32 %lda)
; CHECK: call void @cblas_zgeru(i32 %layout, i32 %m, i32 %n, ptr %byref.conj.alpha.t.{{.+}}, ptr %{{.+}}, i32 1, ptr{{( readonly)?}} %"y'", i32 %incy, ptr %"A'", i32 %lda)
; dx += conj(alpha) op(A)^H dy is a single gemv, between conjugations of dy and
; dx that only run if trans is 'T'. No temporary is allocated.
; CHECK-NOT: @malloc
; CHECK: call void @cblas_dscal(i32 %{{[^,]+}}, double -1.000000e+00, ptr %conj.im{{[^,]*}}, i32 %conj.inc2{{[^,)]*}})
; CHECK: call void @cblas_dscal(i32 %{{[^,]+}}, double -1.000000e+00, ptr %conj.im{{[^,]*}}, i32 %conj.inc2{{[^,)]*}})
; CHECK: call void @cblas_zgemv(i32 %layout, i32 %{{[^,]+}}, i32 %m, i32 %n, ptr %byref.conj{{[^,]*}}, ptr{{( readonly)?}} %A, i32 %lda, ptr{{( readonly)?}} %"y'", i32 %incy, ptr %byref.constant.fp.1.0{{[^,]*}}, ptr %"x'", i32 %incx)
; CHECK-NOT: call void @cblas_zgemv(
; CHECK: call void @cblas_dscal(i32 %{{[^,]+}}, double -1.000000e+00, ptr %conj.im{{[^,]*}}, i32 %conj.inc2{{[^,)]*}})
; CHECK: call void @cblas_dscal(i32 %{{[^,]+}}, double -1.000000e+00, ptr %conj.im{{[^,]*}}, i32 %conj.inc2{{[^,)]*}})
; CHECK: call void @cblas_zscal(

; CHECK-LABEL: define internal void @diffef_cublas_zgemv(
; CHECK: call i32 @cublasZgemv_v2(ptr %h, i32 %tr, i32 %m, i32 %n, ptr %al, ptr %A, i32 %lda, ptr %x, i32 %incx, ptr %be, ptr %y, i32 %incy)
; CHECK: call i32 @cublasZgerc_v2(ptr %h, i32 %m, i32 %n, ptr %byref.conj.alpha.n.{{.+}}, ptr{{( readonly)?}} %"y'", i32 %incy, ptr{{( readonly)?}} %x, i32 %incx, ptr %"A'", i32 %lda)
; CHECK: call i32 @cublasZgerc_v2(ptr %h, i32 %m, i32 %n, ptr{{( readonly)?}} %al, ptr{{( readonly)?}} %x, i32 %incx, ptr{{( readonly)?}} %"y'", i32 %incy, ptr %"A'", i32 %lda)
; CHECK: call i32 @cublasZgeru_v2(ptr %h, i32 %m, i32 %n, ptr %byref.conj.alpha.t.{{.+}}, ptr %conj.x.{{.+}}, i32 1, ptr{{( readonly)?}} %"y'", i32 %incy, ptr %"A'", i32 %lda)
; CHECK-NOT: cudaMalloc
; CHECK: call void @cublasDscal_v2(ptr %h, i32 %{{[^,]+}}, ptr %byref.conj.neg1{{[^,]*}}, ptr %conj.im{{[^,]*}}, i32 %conj.inc2{{[^,)]*}})
; CHECK: call void @cublasDscal_v2(ptr %h, i32 %{{[^,]+}}, ptr %byref.conj.neg1{{[^,]*}}, ptr %conj.im{{[^,]*}}, i32 %conj.inc2{{[^,)]*}})
; CHECK: call {{(void|i32)}} @cublasZgemv_v2(ptr %h, i32 %{{[^,]+}}, i32 %m, i32 %n, ptr %byref.conj{{[^,]*}}, ptr{{( readonly)?}} %A, i32 %lda, ptr{{( readonly)?}} %"y'", i32 %incy, ptr %byref.constant.fp.1.0{{[^,]*}}, ptr %"x'", i32 %incx)
; CHECK-NOT: @cublasZgemv_v2(
; CHECK: call void @cublasDscal_v2(ptr %h, i32 %{{[^,]+}}, ptr %byref.conj.neg1{{[^,]*}}, ptr %conj.im{{[^,]*}}, i32 %conj.inc2{{[^,)]*}})
; CHECK: call void @cublasDscal_v2(ptr %h, i32 %{{[^,]+}}, ptr %byref.conj.neg1{{[^,]*}}, ptr %conj.im{{[^,]*}}, i32 %conj.inc2{{[^,)]*}})
; CHECK: call void @cublasZscal_v2(ptr %h,

; CHECK-LABEL: define internal void @diffef_cblas_zgeru(
; CHECK: call void @cblas_zgeru(i32 %layout, i32 %m, i32 %n, ptr %al, ptr %x, i32 %incx, ptr %y, i32 %incy, ptr %A, i32 %lda)
; CHECK: call void @cblas_zgemv(i32 %layout, i32 113, i32 %m, i32 %n, ptr %byref.constant.fp.1.0, ptr %"A'", i32 %lda, ptr %x, i32 %incx, ptr %byref.constant.fp.0.0, ptr %{{.+}}, i32 1)
; CHECK: call void @cblas_zcopy(i32 %n, ptr %y, i32 %incy, ptr %[[CY:.+]], i32 1)
; CHECK: call void @cblas_dscal(i32 %n, double -1.000000e+00, ptr %conj.im{{[^,]*}}, i32 2)
; CHECK: call void @cblas_zgemv(i32 %layout, i32 111, i32 %m, i32 %n, ptr{{( readonly)?}} %byref.conj, ptr{{( readonly)?}} %"A'", i32 %lda, ptr %[[CY]], i32 1, ptr %byref.constant.fp.1.0{{[^,]*}}, ptr %"x'", i32 %incx)
; dy += conj(alpha) dA^T conj(x) <=> conj(dy) += alpha dA^H x, with no temporary.
; CHECK-NOT: @malloc
; CHECK: call void @cblas_dscal(i32 %n, double -1.000000e+00, ptr %conj.im{{[^,]*}}, i32 %conj.inc2{{[^,)]*}})
; CHECK: call void @cblas_zgemv(i32 %layout, i32 113, i32 %m, i32 %n, ptr{{( readonly)?}} %al, ptr{{( readonly)?}} %"A'", i32 %lda, ptr{{( readonly)?}} %x, i32 %incx, ptr %byref.constant.fp.1.0{{[^,]*}}, ptr %"y'", i32 %incy)
; CHECK: call void @cblas_dscal(i32 %n, double -1.000000e+00, ptr %conj.im{{[^,]*}}, i32 %conj.inc2{{[^,)]*}})

; CHECK-LABEL: define internal void @diffef_cblas_zgerc(
; CHECK: call void @cblas_zgerc(i32 %layout, i32 %m, i32 %n, ptr %al, ptr %x, i32 %incx, ptr %y, i32 %incy, ptr %A, i32 %lda)
; CHECK: call void @cblas_zgemv(i32 %layout, i32 111, i32 %m, i32 %n, ptr %byref.constant.fp.1.0, ptr %"A'", i32 %lda, ptr %y, i32 %incy, ptr %byref.constant.fp.0.0, ptr %{{.+}}, i32 1)
; CHECK: call void @cblas_zgemv(i32 %layout, i32 111, i32 %m, i32 %n, ptr %byref.conj, ptr %"A'", i32 %lda, ptr %y, i32 %incy, ptr %byref.constant.fp.1.0{{.*}}, ptr %"x'", i32 %incx)
; CHECK: call void @cblas_zgemv(i32 %layout, i32 113, i32 %m, i32 %n, ptr %al, ptr %"A'", i32 %lda, ptr %x, i32 %incx, ptr %byref.constant.fp.1.0{{.*}}, ptr %"y'", i32 %incy)

; CHECK-LABEL: define internal void @diffef_cublas_zgeru(
; CHECK: call i32 @cublasZgeru_v2(ptr %h, i32 %m, i32 %n, ptr %al, ptr %x, i32 %incx, ptr %y, i32 %incy, ptr %A, i32 %lda)
; CHECK: call i32 @cudaMalloc(ptr %[[CY_SLOT:.+]], i64 %{{.+}})
; CHECK-NEXT: %[[CY_DEV:.+]] = load ptr, ptr %[[CY_SLOT]]
; CHECK: call void @cublasZcopy_v2(ptr %h, i32 %n, ptr{{( readonly)?}} %y, i32 %incy, ptr %[[CY_DEV]], i32 1)
; CHECK: call void @cublasDscal_v2(ptr %h, i32 %n,
; CHECK: call {{(void|i32)}} @cublasZgemv_v2(ptr %h, i32 0, i32 %m, i32 %n, ptr{{( readonly)?}} %byref.conj, ptr{{( readonly)?}} %"A'", i32 %lda, ptr %[[CY_DEV]], i32 1, ptr %byref.constant.fp.1.0{{[^,]*}}, ptr %"x'", i32 %incx)
; CHECK: call i32 @cudaFree(ptr %[[CY_DEV]])
; CHECK-NOT: cudaMalloc
; CHECK: call void @cublasDscal_v2(ptr %h, i32 %n,
; CHECK: call {{(void|i32)}} @cublasZgemv_v2(ptr %h, i32 2, i32 %m, i32 %n, ptr{{( readonly)?}} %al, ptr{{( readonly)?}} %"A'", i32 %lda, ptr{{( readonly)?}} %x, i32 %incx, ptr %byref.constant.fp.1.0{{[^,]*}}, ptr %"y'", i32 %incy)
; CHECK: call void @cublasDscal_v2(ptr %h, i32 %n,

; CHECK-LABEL: define internal void @diffef_cublas_zgerc(
; CHECK: call i32 @cublasZgerc_v2(ptr %h, i32 %m, i32 %n, ptr %al, ptr %x, i32 %incx, ptr %y, i32 %incy, ptr %A, i32 %lda)
; CHECK: call void @cublasZgemv_v2(ptr %h, i32 0, i32 %m, i32 %n, ptr %byref.conj, ptr %"A'", i32 %lda, ptr %y, i32 %incy, ptr %byref.constant.fp.1.0, ptr %"x'", i32 %incx)
; CHECK: call void @cublasZgemv_v2(ptr %h, i32 2, i32 %m, i32 %n, ptr %al, ptr %"A'", i32 %lda, ptr %x, i32 %incx, ptr %byref.constant.fp.1.0{{.*}}, ptr %"y'", i32 %incy)

; CHECK-LABEL: define internal { double } @diffef_cblas_dger(
; CHECK: call void @cblas_dger(i32 %layout, i32 %m, i32 %n, double %al, ptr %x, i32 %incx, ptr %y, i32 %incy, ptr %A, i32 %lda)
; CHECK: call void @cblas_dgemv(i32 %layout, i32 111, i32 %m, i32 %n, double 1.000000e+00, ptr %"A'", i32 %lda, ptr %y, i32 %incy, double 0.000000e+00, ptr %{{.+}}, i32 1)
; CHECK: call fast double @cblas_ddot(i32 %m, ptr {{(nocapture readonly|readonly captures\(none\))}} %x, i32 %incx, ptr {{(nocapture readonly|readonly captures\(none\))}} %{{.+}}, i32 1)
; CHECK: call void @cblas_dgemv(i32 %layout, i32 111, i32 %m, i32 %n, double %al, ptr %"A'", i32 %lda, ptr %y, i32 %incy, double 1.000000e+00, ptr %"x'", i32 %incx)
; CHECK: call void @cblas_dgemv(i32 %layout, i32 112, i32 %m, i32 %n, double %al, ptr %"A'", i32 %lda, ptr %x, i32 %incx, double 1.000000e+00, ptr %"y'", i32 %incy)

; CHECK-LABEL: define internal void @diffef_cblas_zgemm_rm(
; CHECK: call void @cblas_zgemm(i32 101, i32 111, i32 111, i32 %m, i32 %n, i32 %k, ptr %al, ptr %A, i32 %lda, ptr %B, i32 %ldb, ptr %be, ptr %C, i32 %ldc)
; CHECK: %[[LT:.+]] = icmp slt i32 %n, 1
; CHECK-NEXT: %[[LD:.+]] = select i1 %[[LT]], i32 1, i32 %n
; CHECK-NEXT: call void @cblas_zgemm(i32 101, i32 111, i32 111, i32 %m, i32 %n, i32 %k, ptr %byref.constant.fp.1.0, ptr %A, i32 %lda, ptr %B, i32 %ldb, ptr %byref.constant.fp.0.0, ptr %{{.+}}, i32 %[[LD]])
; CHECK: call fast <2 x double> @__enzyme_dotc_cblas_z_
; CHECK-NOT: @cblas_dscal(
; CHECK: call void @cblas_zgemm(i32 101, i32 111, i32 113, i32 %{{[^,]+}}, i32 %{{[^,]+}}, i32 %n, ptr %{{[^,]+}}, ptr %{{[^,]+}}, i32 %{{[^,]+}}, ptr %{{[^,]+}}, i32 %{{[^,]+}}, ptr %byref.constant.fp.1.0{{[^,]*}}, ptr %"A'", i32 %lda)
; CHECK-NOT: @cblas_dscal(
; CHECK: call void @cblas_zgemm(i32 101, i32 113, i32 111, i32 %{{[^,]+}}, i32 %{{[^,]+}}, i32 %m, ptr %{{[^,]+}}, ptr %{{[^,]+}}, i32 %{{[^,]+}}, ptr %{{[^,]+}}, i32 %{{[^,]+}}, ptr %byref.constant.fp.1.0{{[^,]*}}, ptr %"B'", i32 %ldb)
; CHECK: call fast <2 x double> @__enzyme_dotc_cblas_z_
; CHECK: call void @cblas_zscal(i32 %eff.inner.{{.+}}, ptr{{( readonly)?}} %byref.conj{{[^,]*}}, ptr %{{.+}}, i32 1)
