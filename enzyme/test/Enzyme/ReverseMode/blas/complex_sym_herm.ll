; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -S -enzyme-detect-readthrow=0 | FileCheck %s

; Reverse-mode complex symmetric and Hermitian BLAS derivatives across Fortran,
; CBLAS, and cuBLAS.

declare void @zsymv_(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, i64)
declare i32 @cublasZsymv_v2(ptr, i32, i32, ptr, ptr, i32, ptr, i32, ptr, ptr, i32)
declare void @zspmv_(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, i64)

declare void @zhemv_(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, i64)
declare i32 @cublasZhemv_v2(ptr, i32, i32, ptr, ptr, i32, ptr, i32, ptr, ptr, i32)
declare void @zhpmv_(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, i64)
declare i32 @cublasZhpmv_v2(ptr, i32, i32, ptr, ptr, ptr, i32, ptr, ptr, i32)

declare void @cblas_zher(i32, i32, i32, double, ptr, i32, ptr, i32)
declare void @cblas_zher2(i32, i32, i32, ptr, ptr, i32, ptr, i32, ptr, i32)

declare void @cblas_zsymm(i32, i32, i32, i32, i32, ptr, ptr, i32, ptr, i32, ptr, ptr, i32)
declare void @zhemm_(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, i64, i64)
declare i32 @cublasZhemm_v2(ptr, i32, i32, i32, i32, ptr, ptr, i32, ptr, i32, ptr, ptr, i32)

declare void @cblas_zsyrk(i32, i32, i32, i32, i32, ptr, ptr, i32, ptr, ptr, i32)
declare void @cblas_zsyr2k(i32, i32, i32, i32, i32, ptr, ptr, i32, ptr, i32, ptr, ptr, i32)
declare void @cblas_zherk(i32, i32, i32, i32, i32, double, ptr, i32, double, ptr, i32)
declare void @cblas_zher2k(i32, i32, i32, i32, i32, ptr, ptr, i32, ptr, i32, double, ptr, i32)
declare i32 @cublasZherk_v2(ptr, i32, i32, i32, i32, ptr, ptr, i32, ptr, ptr, i32)

declare void @__enzyme_autodiff(...)

define void @f_zsymv(ptr %uplo, ptr %n, ptr %al, ptr %A, ptr %lda, ptr %x, ptr %incx, ptr %be, ptr %y, ptr %incy) {
entry:
  call void @zsymv_(ptr %uplo, ptr %n, ptr %al, ptr %A, ptr %lda, ptr %x, ptr %incx, ptr %be, ptr %y, ptr %incy, i64 1)
  ret void
}
define void @rev_zsymv(ptr %uplo, ptr %n, ptr %al, ptr %dal, ptr %A, ptr %dA, ptr %lda, ptr %x, ptr %dx, ptr %incx, ptr %be, ptr %dbe, ptr %y, ptr %dy, ptr %incy) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_zsymv, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %n, metadata !"enzyme_dup", ptr %al, ptr %dal, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %incx, metadata !"enzyme_dup", ptr %be, ptr %dbe, metadata !"enzyme_dup", ptr %y, ptr %dy, metadata !"enzyme_const", ptr %incy)
  ret void
}

define void @f_cublas_zsymv(ptr %h, i32 %uplo, i32 %n, ptr %al, ptr %A, i32 %lda, ptr %x, i32 %incx, ptr %be, ptr %y, i32 %incy) {
entry:
  %st = call i32 @cublasZsymv_v2(ptr %h, i32 %uplo, i32 %n, ptr %al, ptr %A, i32 %lda, ptr %x, i32 %incx, ptr %be, ptr %y, i32 %incy)
  ret void
}
define void @rev_cublas_zsymv(ptr %h, i32 %uplo, i32 %n, ptr %al, ptr %A, ptr %dA, i32 %lda, ptr %x, ptr %dx, i32 %incx, ptr %be, ptr %y, ptr %dy, i32 %incy) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_cublas_zsymv, metadata !"enzyme_const", ptr %h, metadata !"enzyme_const", i32 %uplo, metadata !"enzyme_const", i32 %n, metadata !"enzyme_const", ptr %al, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", i32 %lda, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i32 %incx, metadata !"enzyme_const", ptr %be, metadata !"enzyme_dup", ptr %y, ptr %dy, metadata !"enzyme_const", i32 %incy)
  ret void
}

define void @f_zhemv(ptr %uplo, ptr %n, ptr %al, ptr %A, ptr %lda, ptr %x, ptr %incx, ptr %be, ptr %y, ptr %incy) {
entry:
  call void @zhemv_(ptr %uplo, ptr %n, ptr %al, ptr %A, ptr %lda, ptr %x, ptr %incx, ptr %be, ptr %y, ptr %incy, i64 1)
  ret void
}
define void @rev_zhemv(ptr %uplo, ptr %n, ptr %al, ptr %dal, ptr %A, ptr %dA, ptr %lda, ptr %x, ptr %dx, ptr %incx, ptr %be, ptr %dbe, ptr %y, ptr %dy, ptr %incy) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_zhemv, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %n, metadata !"enzyme_dup", ptr %al, ptr %dal, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %incx, metadata !"enzyme_dup", ptr %be, ptr %dbe, metadata !"enzyme_dup", ptr %y, ptr %dy, metadata !"enzyme_const", ptr %incy)
  ret void
}

define void @f_zhpmv(ptr %uplo, ptr %n, ptr %al, ptr %ap, ptr %x, ptr %incx, ptr %be, ptr %y, ptr %incy) {
entry:
  call void @zhpmv_(ptr %uplo, ptr %n, ptr %al, ptr %ap, ptr %x, ptr %incx, ptr %be, ptr %y, ptr %incy, i64 1)
  ret void
}
define void @rev_zhpmv(ptr %uplo, ptr %n, ptr %al, ptr %ap, ptr %dap, ptr %x, ptr %dx, ptr %incx, ptr %be, ptr %y, ptr %dy, ptr %incy) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_zhpmv, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %al, metadata !"enzyme_dup", ptr %ap, ptr %dap, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %incx, metadata !"enzyme_const", ptr %be, metadata !"enzyme_dup", ptr %y, ptr %dy, metadata !"enzyme_const", ptr %incy)
  ret void
}

define void @f_cublas_zhpmv(ptr %h, i32 %uplo, i32 %n, ptr %al, ptr %ap, ptr %x, i32 %incx, ptr %be, ptr %y, i32 %incy) {
entry:
  %st = call i32 @cublasZhpmv_v2(ptr %h, i32 %uplo, i32 %n, ptr %al, ptr %ap, ptr %x, i32 %incx, ptr %be, ptr %y, i32 %incy)
  ret void
}
define void @rev_cublas_zhpmv(ptr %h, i32 %uplo, i32 %n, ptr %al, ptr %ap, ptr %dap, ptr %x, ptr %dx, i32 %incx, ptr %be, ptr %y, ptr %dy, i32 %incy) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_cublas_zhpmv, metadata !"enzyme_const", ptr %h, metadata !"enzyme_const", i32 %uplo, metadata !"enzyme_const", i32 %n, metadata !"enzyme_const", ptr %al, metadata !"enzyme_dup", ptr %ap, ptr %dap, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i32 %incx, metadata !"enzyme_const", ptr %be, metadata !"enzyme_dup", ptr %y, ptr %dy, metadata !"enzyme_const", i32 %incy)
  ret void
}

define void @f_cblas_zher(i32 %layout, i32 %uplo, i32 %n, double %al, ptr %x, i32 %incx, ptr %A, i32 %lda) {
entry:
  call void @cblas_zher(i32 %layout, i32 %uplo, i32 %n, double %al, ptr %x, i32 %incx, ptr %A, i32 %lda)
  ret void
}
define double @rev_cblas_zher(i32 %layout, i32 %uplo, i32 %n, double %al, ptr %x, ptr %dx, i32 %incx, ptr %A, ptr %dA, i32 %lda) {
entry:
  %r = call double (...) @__enzyme_autodiff(ptr @f_cblas_zher, metadata !"enzyme_const", i32 %layout, metadata !"enzyme_const", i32 %uplo, metadata !"enzyme_const", i32 %n, metadata !"enzyme_out", double %al, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i32 %incx, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", i32 %lda)
  ret double %r
}

define void @f_cblas_zher2(i32 %layout, i32 %uplo, i32 %n, ptr %al, ptr %x, i32 %incx, ptr %y, i32 %incy, ptr %A, i32 %lda) {
entry:
  call void @cblas_zher2(i32 %layout, i32 %uplo, i32 %n, ptr %al, ptr %x, i32 %incx, ptr %y, i32 %incy, ptr %A, i32 %lda)
  ret void
}
define void @rev_cblas_zher2(i32 %layout, i32 %uplo, i32 %n, ptr %al, ptr %dal, ptr %x, ptr %dx, i32 %incx, ptr %y, ptr %dy, i32 %incy, ptr %A, ptr %dA, i32 %lda) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_cblas_zher2, metadata !"enzyme_const", i32 %layout, metadata !"enzyme_const", i32 %uplo, metadata !"enzyme_const", i32 %n, metadata !"enzyme_dup", ptr %al, ptr %dal, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i32 %incx, metadata !"enzyme_dup", ptr %y, ptr %dy, metadata !"enzyme_const", i32 %incy, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", i32 %lda)
  ret void
}

define void @f_cblas_zsymm(i32 %layout, i32 %side, i32 %uplo, i32 %m, i32 %n, ptr %al, ptr %A, i32 %lda, ptr %B, i32 %ldb, ptr %be, ptr %C, i32 %ldc) {
entry:
  call void @cblas_zsymm(i32 %layout, i32 %side, i32 %uplo, i32 %m, i32 %n, ptr %al, ptr %A, i32 %lda, ptr %B, i32 %ldb, ptr %be, ptr %C, i32 %ldc)
  ret void
}
define void @rev_cblas_zsymm(i32 %layout, i32 %side, i32 %uplo, i32 %m, i32 %n, ptr %al, ptr %A, ptr %dA, i32 %lda, ptr %B, ptr %dB, i32 %ldb, ptr %be, ptr %C, ptr %dC, i32 %ldc) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_cblas_zsymm, metadata !"enzyme_const", i32 %layout, metadata !"enzyme_const", i32 %side, metadata !"enzyme_const", i32 %uplo, metadata !"enzyme_const", i32 %m, metadata !"enzyme_const", i32 %n, metadata !"enzyme_const", ptr %al, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", i32 %lda, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", i32 %ldb, metadata !"enzyme_const", ptr %be, metadata !"enzyme_dup", ptr %C, ptr %dC, metadata !"enzyme_const", i32 %ldc)
  ret void
}

define void @f_zhemm(ptr %side, ptr %uplo, ptr %m, ptr %n, ptr %al, ptr %A, ptr %lda, ptr %B, ptr %ldb, ptr %be, ptr %C, ptr %ldc) {
entry:
  call void @zhemm_(ptr %side, ptr %uplo, ptr %m, ptr %n, ptr %al, ptr %A, ptr %lda, ptr %B, ptr %ldb, ptr %be, ptr %C, ptr %ldc, i64 1, i64 1)
  ret void
}
define void @rev_zhemm(ptr %side, ptr %uplo, ptr %m, ptr %n, ptr %al, ptr %A, ptr %dA, ptr %lda, ptr %B, ptr %dB, ptr %ldb, ptr %be, ptr %C, ptr %dC, ptr %ldc) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_zhemm, metadata !"enzyme_const", ptr %side, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %m, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %al, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", ptr %ldb, metadata !"enzyme_const", ptr %be, metadata !"enzyme_dup", ptr %C, ptr %dC, metadata !"enzyme_const", ptr %ldc)
  ret void
}

define void @f_cublas_zhemm(ptr %h, i32 %side, i32 %uplo, i32 %m, i32 %n, ptr %al, ptr %A, i32 %lda, ptr %B, i32 %ldb, ptr %be, ptr %C, i32 %ldc) {
entry:
  %st = call i32 @cublasZhemm_v2(ptr %h, i32 %side, i32 %uplo, i32 %m, i32 %n, ptr %al, ptr %A, i32 %lda, ptr %B, i32 %ldb, ptr %be, ptr %C, i32 %ldc)
  ret void
}
define void @rev_cublas_zhemm(ptr %h, i32 %side, i32 %uplo, i32 %m, i32 %n, ptr %al, ptr %A, ptr %dA, i32 %lda, ptr %B, ptr %dB, i32 %ldb, ptr %be, ptr %C, ptr %dC, i32 %ldc) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_cublas_zhemm, metadata !"enzyme_const", ptr %h, metadata !"enzyme_const", i32 %side, metadata !"enzyme_const", i32 %uplo, metadata !"enzyme_const", i32 %m, metadata !"enzyme_const", i32 %n, metadata !"enzyme_const", ptr %al, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", i32 %lda, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", i32 %ldb, metadata !"enzyme_const", ptr %be, metadata !"enzyme_dup", ptr %C, ptr %dC, metadata !"enzyme_const", i32 %ldc)
  ret void
}

define void @f_cblas_zsyrk(i32 %layout, i32 %uplo, i32 %tr, i32 %n, i32 %k, ptr %al, ptr %A, i32 %lda, ptr %be, ptr %C, i32 %ldc) {
entry:
  call void @cblas_zsyrk(i32 %layout, i32 %uplo, i32 %tr, i32 %n, i32 %k, ptr %al, ptr %A, i32 %lda, ptr %be, ptr %C, i32 %ldc)
  ret void
}
define void @rev_cblas_zsyrk(i32 %layout, i32 %uplo, i32 %tr, i32 %n, i32 %k, ptr %al, ptr %dal, ptr %A, ptr %dA, i32 %lda, ptr %be, ptr %C, ptr %dC, i32 %ldc) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_cblas_zsyrk, metadata !"enzyme_const", i32 %layout, metadata !"enzyme_const", i32 %uplo, metadata !"enzyme_const", i32 %tr, metadata !"enzyme_const", i32 %n, metadata !"enzyme_const", i32 %k, metadata !"enzyme_dup", ptr %al, ptr %dal, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", i32 %lda, metadata !"enzyme_const", ptr %be, metadata !"enzyme_dup", ptr %C, ptr %dC, metadata !"enzyme_const", i32 %ldc)
  ret void
}

define void @f_cblas_zsyr2k(i32 %layout, i32 %uplo, i32 %tr, i32 %n, i32 %k, ptr %al, ptr %A, i32 %lda, ptr %B, i32 %ldb, ptr %be, ptr %C, i32 %ldc) {
entry:
  call void @cblas_zsyr2k(i32 %layout, i32 %uplo, i32 %tr, i32 %n, i32 %k, ptr %al, ptr %A, i32 %lda, ptr %B, i32 %ldb, ptr %be, ptr %C, i32 %ldc)
  ret void
}
define void @rev_cblas_zsyr2k(i32 %layout, i32 %uplo, i32 %tr, i32 %n, i32 %k, ptr %al, ptr %dal, ptr %A, ptr %dA, i32 %lda, ptr %B, ptr %dB, i32 %ldb, ptr %be, ptr %C, ptr %dC, i32 %ldc) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_cblas_zsyr2k, metadata !"enzyme_const", i32 %layout, metadata !"enzyme_const", i32 %uplo, metadata !"enzyme_const", i32 %tr, metadata !"enzyme_const", i32 %n, metadata !"enzyme_const", i32 %k, metadata !"enzyme_dup", ptr %al, ptr %dal, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", i32 %lda, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", i32 %ldb, metadata !"enzyme_const", ptr %be, metadata !"enzyme_dup", ptr %C, ptr %dC, metadata !"enzyme_const", i32 %ldc)
  ret void
}

define void @f_cblas_zherk(i32 %layout, i32 %uplo, i32 %tr, i32 %n, i32 %k, double %al, ptr %A, i32 %lda, double %be, ptr %C, i32 %ldc) {
entry:
  call void @cblas_zherk(i32 %layout, i32 %uplo, i32 %tr, i32 %n, i32 %k, double %al, ptr %A, i32 %lda, double %be, ptr %C, i32 %ldc)
  ret void
}
define { double, double } @rev_cblas_zherk(i32 %layout, i32 %uplo, i32 %tr, i32 %n, i32 %k, double %al, ptr %A, ptr %dA, i32 %lda, double %be, ptr %C, ptr %dC, i32 %ldc) {
entry:
  %r = call { double, double } (...) @__enzyme_autodiff(ptr @f_cblas_zherk, metadata !"enzyme_const", i32 %layout, metadata !"enzyme_const", i32 %uplo, metadata !"enzyme_const", i32 %tr, metadata !"enzyme_const", i32 %n, metadata !"enzyme_const", i32 %k, metadata !"enzyme_out", double %al, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", i32 %lda, metadata !"enzyme_out", double %be, metadata !"enzyme_dup", ptr %C, ptr %dC, metadata !"enzyme_const", i32 %ldc)
  ret { double, double } %r
}

define void @f_cublas_zherk(ptr %h, i32 %uplo, i32 %tr, i32 %n, i32 %k, ptr %al, ptr %A, i32 %lda, ptr %be, ptr %C, i32 %ldc) {
entry:
  %st = call i32 @cublasZherk_v2(ptr %h, i32 %uplo, i32 %tr, i32 %n, i32 %k, ptr %al, ptr %A, i32 %lda, ptr %be, ptr %C, i32 %ldc)
  ret void
}
define void @rev_cublas_zherk(ptr %h, i32 %uplo, i32 %tr, i32 %n, i32 %k, ptr %al, ptr %A, ptr %dA, i32 %lda, ptr %be, ptr %C, ptr %dC, i32 %ldc) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_cublas_zherk, metadata !"enzyme_const", ptr %h, metadata !"enzyme_const", i32 %uplo, metadata !"enzyme_const", i32 %tr, metadata !"enzyme_const", i32 %n, metadata !"enzyme_const", i32 %k, metadata !"enzyme_const", ptr %al, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", i32 %lda, metadata !"enzyme_const", ptr %be, metadata !"enzyme_dup", ptr %C, ptr %dC, metadata !"enzyme_const", i32 %ldc)
  ret void
}

define void @f_cblas_zher2k(i32 %layout, i32 %uplo, i32 %tr, i32 %n, i32 %k, ptr %al, ptr %A, i32 %lda, ptr %B, i32 %ldb, double %be, ptr %C, i32 %ldc) {
entry:
  call void @cblas_zher2k(i32 %layout, i32 %uplo, i32 %tr, i32 %n, i32 %k, ptr %al, ptr %A, i32 %lda, ptr %B, i32 %ldb, double %be, ptr %C, i32 %ldc)
  ret void
}
define void @rev_cblas_zher2k(i32 %layout, i32 %uplo, i32 %tr, i32 %n, i32 %k, ptr %al, ptr %dal, ptr %A, ptr %dA, i32 %lda, ptr %B, ptr %dB, i32 %ldb, double %be, ptr %C, ptr %dC, i32 %ldc) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_cblas_zher2k, metadata !"enzyme_const", i32 %layout, metadata !"enzyme_const", i32 %uplo, metadata !"enzyme_const", i32 %tr, metadata !"enzyme_const", i32 %n, metadata !"enzyme_const", i32 %k, metadata !"enzyme_dup", ptr %al, ptr %dal, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", i32 %lda, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", i32 %ldb, metadata !"enzyme_const", double %be, metadata !"enzyme_dup", ptr %C, ptr %dC, metadata !"enzyme_const", i32 %ldc)
  ret void
}

; CHECK-LABEL: define internal void @diffef_zsymv(
; CHECK: call void @zcopy_(
; CHECK: call void @zsymv_(
; alpha and x share T = conj(A conj(dy)) via one symv, then dx += conj(alpha) T
; and dalpha += <x, T>.
; CHECK: call void @dscal_(ptr %byref.conj.n{{[^,]*}}, ptr %byref.conj.neg1{{[^,]*}}, ptr %conj.im{{[^,]*}}, ptr %byref.conj.inc2{{[^,)]*}})
; CHECK: call void @zsymv_(ptr{{( readonly)?}} %uplo, ptr{{( readonly)?}} %n, ptr %byref.constant.fp.1.0{{[^,]*}}, ptr{{( readonly)?}} %A, ptr{{( readonly)?}} %lda, ptr{{( readonly)?}} %"y'", ptr{{( readonly)?}} %incy, ptr %byref.constant.fp.0.0{{[^,]*}}, ptr %{{.+}}, ptr %byref.constant.int.1{{[^,]*}}, i64 1)
; CHECK-NOT: call void @zsymv_(
; CHECK: call void @dscal_(ptr %byref.conj.n{{[^,]*}}, ptr %byref.conj.neg1{{[^,]*}}, ptr %conj.im{{[^,]*}}, ptr %byref.conj.inc2{{[^,)]*}})
; CHECK: call void @dscal_(ptr %byref.conj.n{{[^,]*}}, ptr %byref.conj.neg1{{[^,]*}}, ptr %conj.im{{[^,]*}}, ptr %byref.conj.inc2{{[^,)]*}})
; CHECK: call void @zaxpy_(ptr{{( readonly)?}} %n, ptr %byref.conj{{[^,]*}}, ptr %{{.+}}, ptr %byref.constant.int.1{{[^,]*}}, ptr %"x'", ptr{{( readonly)?}} %incx)
; CHECK: call void @zaxpy_(ptr %byref.s.len{{[^,]*}}, ptr %symv.sc{{[^,]*}},
; CHECK: call void @__enzyme_conj_axpy_z_
; CHECK: call void @zscal_(ptr{{( readonly)?}} %n, ptr{{( readonly)?}} %byref.conj{{[^,]*}}, ptr %"y'"

; CHECK-LABEL: define internal void @diffef_cublas_zsymv(
; CHECK: call i32 @cublasZsymv_v2(
; CHECK: call void @cublasZsyr2_v2(ptr %h, i32 %uplo, i32 %n, ptr %byref.conj.a{{[^,]*}},
; CHECK-NOT: @cudaMalloc
; CHECK: call void @cublasDscal_v2(ptr %h, i32 %n, ptr %byref.conj.neg1{{[^,]*}}, ptr %conj.im{{[^,]*}}, i32 %conj.inc2{{[^,)]*}})
; CHECK: call void @cublasDscal_v2(ptr %h, i32 %n, ptr %byref.conj.neg1{{[^,]*}}, ptr %conj.im{{[^,]*}}, i32 %conj.inc2{{[^,)]*}})
; CHECK: call {{(void|i32)}} @cublasZsymv_v2(ptr %h, i32 %uplo, i32 %n, ptr{{( readonly)?}} %al, ptr{{( readonly)?}} %A, i32 %lda, ptr{{( readonly)?}} %"y'", i32 %incy, ptr %byref.constant.fp.1.0{{[^,]*}}, ptr %"x'", i32 %incx)
; CHECK: call void @cublasDscal_v2(ptr %h, i32 %n, ptr %byref.conj.neg1{{[^,]*}}, ptr %conj.im{{[^,]*}}, i32 %conj.inc2{{[^,)]*}})
; CHECK: call void @cublasDscal_v2(ptr %h, i32 %n, ptr %byref.conj.neg1{{[^,]*}}, ptr %conj.im{{[^,]*}}, i32 %conj.inc2{{[^,)]*}})
; CHECK: call void @cublasZscal_v2(ptr %h, i32 %n, ptr{{( readonly)?}} %byref.conj{{[^,]*}}, ptr %"y'"

; CHECK-LABEL: define internal void @diffef_zhemv(
; CHECK: call void @zhemv_(
; CHECK: call void @zhemv_(ptr{{( readonly)?}} %uplo, ptr{{( readonly)?}} %n, ptr %byref.constant.fp.1.0{{[^,]*}}, ptr{{( readonly)?}} %A, ptr{{( readonly)?}} %lda, ptr{{( readonly)?}} %"y'", ptr{{( readonly)?}} %incy, ptr %byref.constant.fp.0.0{{[^,]*}}, ptr %{{.+}}, ptr %byref.constant.int.1{{[^,]*}}, i64 1)
; CHECK-NOT: call void @zhemv_(
; CHECK: call void @zaxpy_(ptr{{( readonly)?}} %n, ptr %byref.conj{{[^,]*}}, ptr %{{.+}}, ptr %byref.constant.int.1{{[^,]*}}, ptr %"x'", ptr{{( readonly)?}} %incx)
; CHECK: call void @zher2_(ptr{{( readonly)?}} %uplo, ptr{{( readonly)?}} %n, ptr %byref.conj.alpha{{[^,]*}}, ptr{{( readonly)?}} %"y'", ptr{{( readonly)?}} %incy, ptr{{( readonly)?}} %x, ptr{{( readonly)?}} %incx, ptr %"A'", ptr{{( readonly)?}} %lda
; CHECK: call void @zscal_(ptr{{( readonly)?}} %n, ptr{{( readonly)?}} %byref.conj{{[^,]*}}, ptr %"y'"

; CHECK-LABEL: define internal void @diffef_zhpmv(
; CHECK: call void @zhpmv_(
; CHECK: call void @zhpr2_(ptr{{( readonly)?}} %uplo, ptr{{( readonly)?}} %n, ptr %byref.conj.alpha{{[^,]*}}, ptr{{( readonly)?}} %"y'", ptr{{( readonly)?}} %incy, ptr{{( readonly)?}} %x, ptr{{( readonly)?}} %incx, ptr %"ap'"
; CHECK: call void @zhpmv_(ptr %uplo, ptr %n, ptr %byref.conj{{[^,]*}}, ptr %ap, ptr %"y'", ptr %incy,
; CHECK: call void @zscal_(ptr{{( readonly)?}} %n, ptr{{( readonly)?}} %byref.conj{{[^,]*}}, ptr %"y'"

; CHECK-LABEL: define internal void @diffef_cublas_zhpmv(
; CHECK: call i32 @cublasZhpmv_v2(
; CHECK: call void @cublasZcopy_v2(ptr %h, i32 1,
; CHECK: call void @cublasZhpr2_v2(ptr %h, i32 %uplo, i32 %n, ptr %byref.conj.alpha{{[^,]*}}, ptr{{( readonly)?}} %"y'", i32 %incy, ptr{{( readonly)?}} %x, i32 %incx, ptr %"ap'")
; CHECK: call void @cublasDaxpy_v2(ptr %h, i32 1,
; CHECK: call void @cublasDscal_v2(ptr %h, i32 1,
; CHECK: call void @cublasDcopy_v2(ptr %h, i32 1,
; CHECK: call void @cublasZhpmv_v2(ptr %h, i32 %uplo, i32 %n, ptr %byref.conj{{[^,]*}}, ptr %ap, ptr %"y'", i32 %incy,
; CHECK: call void @cublasZscal_v2(ptr %h, i32 %n, ptr{{( readonly)?}} %byref.conj{{[^,]*}}, ptr %"y'"

; CHECK-LABEL: define internal { double } @diffef_cblas_zher(
; CHECK: call void @cblas_zher(
; dX + dX^H is the stored triangle of dX with its diagonal doubled, so both the
; alpha and x adjoints are hemv between two scalings of that diagonal.
; CHECK: call void @cblas_zdscal(i32 %n, double 2.000000e+00, ptr %"A'", i32 %{{[^,)]+}})
; CHECK: call void @cblas_zhemv(i32 %layout, i32 %uplo, i32 %n, ptr %byref.constant.fp.0.5{{[^,]*}}, ptr %"A'", i32 %lda, ptr{{( readonly)?}} %x, i32 %incx, ptr %byref.constant.fp.0.0{{[^,]*}}, ptr %[[HX:.+]], i32 1)
; CHECK: call void @cblas_zdscal(i32 %n, double 5.000000e-01, ptr %"A'", i32 %{{[^,)]+}})
; CHECK: call fast double @cblas_ddot(
; CHECK: call void @cblas_zdscal(i32 %n, double 2.000000e+00, ptr %"A'", i32 %{{[^,)]+}})
; CHECK: call void @cblas_zhemv(i32 %layout, i32 %uplo, i32 %n, ptr{{( readonly)?}} %byref.to.complex{{[^,]*}}, ptr %"A'", i32 %lda, ptr{{( readonly)?}} %x, i32 %incx, ptr %byref.constant.fp.1.0{{[^,]*}}, ptr %"x'", i32 %incx)
; CHECK: call void @cblas_zdscal(i32 %n, double 5.000000e-01, ptr %"A'", i32 %{{[^,)]+}})

; CHECK-LABEL: define internal void @diffef_cblas_zher2(
; CHECK: call void @cblas_zher2(
; CHECK: call void @cblas_zdscal(i32 %n, double 2.000000e+00, ptr %"A'", i32 %{{[^,)]+}})
; CHECK: call void @cblas_zhemv(i32 %layout, i32 %uplo, i32 %n, ptr %byref.constant.fp.1.0{{[^,]*}}, ptr %"A'", i32 %lda, ptr{{( readonly)?}} %x, i32 %incx, ptr %byref.constant.fp.0.0{{[^,]*}}, ptr %[[HX2:.+]], i32 1)
; CHECK: call void @cblas_zdscal(i32 %n, double 5.000000e-01, ptr %"A'", i32 %{{[^,)]+}})
; CHECK: call void @cblas_zdotc_sub(i32 %n, ptr %[[HX2]], i32 1, ptr %y, i32 %incy,
; CHECK: call void @cblas_zdscal(i32 %n, double 2.000000e+00, ptr %"A'", i32 %{{[^,)]+}})
; CHECK: call void @cblas_zhemv(i32 %layout, i32 %uplo, i32 %n, ptr{{( readonly)?}} %byref.conj{{[^,]*}}, ptr %"A'", i32 %lda, ptr{{( readonly)?}} %y, i32 %incy, ptr %byref.constant.fp.1.0{{[^,]*}}, ptr %"x'", i32 %incx)
; CHECK: call void @cblas_zdscal(i32 %n, double 5.000000e-01, ptr %"A'", i32 %{{[^,)]+}})
; CHECK: call void @cblas_zdscal(i32 %n, double 2.000000e+00, ptr %"A'", i32 %{{[^,)]+}})
; CHECK: call void @cblas_zhemv(i32 %layout, i32 %uplo, i32 %n, ptr{{( readonly)?}} %al, ptr %"A'", i32 %lda, ptr{{( readonly)?}} %x, i32 %incx, ptr %byref.constant.fp.1.0{{[^,]*}}, ptr %"y'", i32 %incy)
; CHECK: call void @cblas_zdscal(i32 %n, double 5.000000e-01, ptr %"A'", i32 %{{[^,)]+}})

; CHECK-LABEL: define internal void @diffef_cblas_zsymm(
; CHECK: call void @cblas_zsymm(
; dA uses the real syr2k rule bracketed by TriConj(dA) and MatConj(dC). The
; diagonal, which syr2k counts twice, is doubled before and halved after, so
; there is no temporary.
; CHECK-NOT: @malloc
; CHECK: call void @cblas_dscal(i32 %{{[^,]+}}, double -1.000000e+00, ptr %conj.c.im{{[^,]*}}, i32 2)
; CHECK: call void @cblas_dscal(i32 %{{[^,]+}}, double -1.000000e+00, ptr %conj.im{{[^,]*}}, i32 2)
; CHECK: call void @cblas_zscal(i32 %{{[^,]+}}, ptr %byref.constant.fp.2.0{{[^,]*}}, ptr %"A'", i32 %{{[^,)]+}})
; CHECK: call void @cblas_zsyr2k(i32 %layout, i32 %uplo, i32 %{{[^,]+}}, i32 %{{[^,]+}}, i32 %{{[^,]+}}, ptr{{( readonly)?}} %al, ptr{{( readonly)?}} %B, i32 %ldb, ptr{{( readonly)?}} %"C'", i32 %ldc, ptr %byref.constant.fp.1.0{{[^,]*}}, ptr %"A'", i32 %lda)
; CHECK: call void @cblas_zscal(i32 %{{[^,]+}}, ptr %byref.constant.fp.0.5{{[^,]*}}, ptr %"A'", i32 %{{[^,)]+}})
; CHECK: call void @cblas_dscal(i32 %{{[^,]+}}, double -1.000000e+00, ptr %conj.im{{[^,]*}}, i32 2)
; CHECK: call void @cblas_dscal(i32 %{{[^,]+}}, double -1.000000e+00, ptr %conj.c.im{{[^,]*}}, i32 2)
; dB += conj(alpha A conj(dC)): symm between conjugations of dC and dB, with no
; temporary.
; CHECK-NOT: @malloc
; CHECK: call void @cblas_dscal(i32 %{{[^,]+}}, double -1.000000e+00, ptr %conj.im{{[^,]*}}, i32 2)
; CHECK: call void @cblas_dscal(i32 %{{[^,]+}}, double -1.000000e+00, ptr %conj.im{{[^,]*}}, i32 2)
; CHECK: call void @cblas_zsymm(i32 %layout, i32 %side, i32 %uplo, i32 %m, i32 %n, ptr{{( readonly)?}} %al, ptr{{( readonly)?}} %A, i32 %lda, ptr{{( readonly)?}} %"C'", i32 %ldc, ptr %byref.constant.fp.1{{[^,]*}}, ptr %"B'", i32 %ldb)
; CHECK: call void @cblas_dscal(i32 %{{[^,]+}}, double -1.000000e+00, ptr %conj.im{{[^,]*}}, i32 2)
; CHECK: call void @cblas_dscal(i32 %{{[^,]+}}, double -1.000000e+00, ptr %conj.im{{[^,]*}}, i32 2)
; CHECK: call void @cblas_zscal(

; CHECK-LABEL: define internal void @diffef_zhemm(
; CHECK: call void @zhemm_(
; CHECK: call void @zher2k_(ptr{{( readonly)?}} %uplo, ptr %trans{{[^,]*}}, ptr %k{{[^,]*}}, ptr %p{{[^,]*}}, ptr %eff.alpha{{[^,]*}}, ptr{{( readonly)?}} %"C'", ptr{{( readonly)?}} %ldc, ptr{{( readonly)?}} %B, ptr{{( readonly)?}} %ldb, ptr %byref.r.one{{[^,]*}}, ptr %"A'", ptr{{( readonly)?}} %lda
; CHECK: call void @zhemm_(ptr %side, ptr %uplo, ptr %m, ptr %n, ptr %byref.conj{{[^,]*}}, ptr %A, ptr %lda, ptr %"C'", ptr %ldc,
; CHECK: call void @zscal_(

; CHECK-LABEL: define internal void @diffef_cublas_zhemm(
; CHECK: call i32 @cublasZhemm_v2(
; CHECK: call void @cublasZher2k_v2(ptr %h, i32 %uplo, i32 %trans{{[^,]*}}, i32 %k{{[^,]*}}, i32 %p{{[^,]*}}, ptr %eff.alpha{{[^,]*}}, ptr{{( readonly)?}} %"C'", i32 %ldc, ptr{{( readonly)?}} %B, i32 %ldb, ptr %byref.r.one{{[^,]*}}, ptr %"A'", i32 %lda)
; CHECK: call void @cublasDaxpy_v2(
; CHECK: call void @cublasDscal_v2(
; CHECK: call void @cublasDcopy_v2(
; CHECK: call void @cublasZhemm_v2(ptr %h, i32 %side, i32 %uplo, i32 %m, i32 %n, ptr %byref.conj{{[^,]*}}, ptr %A, i32 %lda, ptr %"C'", i32 %ldc,

; CHECK-LABEL: define internal void @diffef_cblas_zsyrk(
; CHECK: call void @cblas_zsyrk(
; Alpha rule allocates one W buffer (no second conjRhs copy) and uses dotu.
; CHECK: call noalias nonnull ptr @malloc(
; CHECK-NOT: @malloc
; CHECK: call void @cblas_dscal(i32 %{{[^,]+}}, double -1.000000e+00, ptr %rka.cc.c.im{{[^,]*}}, i32 2)
; CHECK: call void @cblas_zsymm(i32 %layout, i32 %side{{[^,]*}}, i32 %uplo, i32 %mat.m{{[^,]*}}, i32 %mat.n{{[^,]*}}, ptr %byref.fp.sc{{[^,]*}}, ptr %"C'", i32 %ldc, ptr{{( readonly)?}} %A, i32 %lda,
; CHECK: call void @cblas_dscal(i32 %{{[^,]+}}, double -1.000000e+00, ptr %rka.cc2.c.im{{[^,]*}}, i32 2)
; CHECK: call <2 x double> @__enzyme_dotu_cblas_z_
; CHECK: call void @free(
; A rule conjugates tri(dC) and dA in place with no allocation at all.
; CHECK-NOT: @malloc
; CHECK: call void @cblas_dscal(i32 %{{[^,]+}}, double -1.000000e+00, ptr %syrk.cc.c.im{{[^,]*}}, i32 2)
; CHECK: call void @cblas_dscal(i32 %{{[^,]+}}, double -1.000000e+00, ptr %syrk.ca.im{{[^,]*}}, i32 2)
; CHECK: call void @cblas_zsymm(i32 %layout, i32 %side{{[^,]*}}, i32 %uplo, i32 %symm.m{{[^,]*}}, i32 %symm.n{{[^,]*}}, ptr{{( readonly)?}} %al, ptr %"C'", i32 %ldc, ptr{{( readonly)?}} %A, i32 %lda, ptr %byref.fp.one{{[^,]*}}, ptr %"A'", i32 %lda)
; CHECK: call void @cblas_dscal(i32 %{{[^,]+}}, double -1.000000e+00, ptr %syrk.ca2.im{{[^,]*}}, i32 2)
; CHECK: call void @cblas_dscal(i32 %{{[^,]+}}, double -1.000000e+00, ptr %syrk.cc2.c.im{{[^,]*}}, i32 2)

; CHECK-LABEL: define internal void @diffef_cblas_zsyr2k(
; CHECK: call void @cblas_zsyr2k(
; CHECK: call noalias nonnull ptr @malloc(
; CHECK-NOT: @malloc
; CHECK: call void @cblas_dscal(i32 %{{[^,]+}}, double -1.000000e+00, ptr %rka.cc.c.im{{[^,]*}}, i32 2)
; CHECK: call void @cblas_zsymm(i32 %layout, i32 %side{{[^,]*}}, i32 %uplo, i32 %mat.m{{[^,]*}}, i32 %mat.n{{[^,]*}}, ptr %byref.fp.sc{{[^,]*}}, ptr %"C'", i32 %ldc, ptr{{( readonly)?}} %B, i32 %ldb,
; CHECK: call void @cblas_dscal(i32 %{{[^,]+}}, double -1.000000e+00, ptr %rka.cc2.c.im{{[^,]*}}, i32 2)
; CHECK: call <2 x double> @__enzyme_dotu_cblas_z_
; CHECK: call void @free(
; CHECK-NOT: @malloc
; CHECK: call void @cblas_zsymm(i32 %layout, i32 %side{{[^,]*}}, i32 %uplo, i32 %symm.m{{[^,]*}}, i32 %symm.n{{[^,]*}}, ptr{{( readonly)?}} %al, ptr %"C'", i32 %ldc, ptr{{( readonly)?}} %B, i32 %ldb, ptr %byref.fp.one{{[^,]*}}, ptr %"A'", i32 %lda)
; CHECK-NOT: @malloc
; CHECK: call void @cblas_zsymm(i32 %layout, i32 %side{{[^,]*}}, i32 %uplo, i32 %symm.m{{[^,]*}}, i32 %symm.n{{[^,]*}}, ptr{{( readonly)?}} %al, ptr %"C'", i32 %ldc, ptr{{( readonly)?}} %A, i32 %lda, ptr %byref.fp.one{{[^,]*}}, ptr %"B'", i32 %ldb)

; CHECK-LABEL: define internal { double, double } @diffef_cblas_zherk(
; CHECK: call void @cblas_zherk(
; CHECK: call void @cblas_zhemm(i32 %layout, i32 %side{{[^,]*}}, i32 %uplo, i32 %mat.m{{[^,]*}}, i32 %mat.n{{[^,]*}}, ptr %byref.fp.sc{{[^,]*}}, ptr %"C'", i32 %ldc, ptr{{( readonly)?}} %A, i32 %lda,
; CHECK: call double @__enzyme_real_dotc_cblas_z_
; dX + dX^H is the stored triangle of dX with its diagonal doubled, so the
; adjoints that apply it are one call between two scalings of that diagonal.
; CHECK: call void @cblas_zdscal(i32 %n, double 2.000000e+00, ptr %"C'", i32 %{{[^,)]+}})
; CHECK: call void @cblas_zhemm(i32 %layout, i32 %{{[^,]+}}, i32 %uplo, i32 %{{[^,]+}}, i32 %{{[^,]+}}, ptr{{( readonly)?}} %byref.to.complex{{[^,]*}}, ptr %"C'", i32 %ldc, ptr{{( readonly)?}} %A, i32 %lda, ptr %byref.constant.fp.1.0{{[^,]*}}, ptr %"A'", i32 %lda)
; CHECK: call void @cblas_zdscal(i32 %n, double 5.000000e-01, ptr %"C'", i32 %{{[^,)]+}})
; CHECK: call void @cblas_zscal(

; CHECK-LABEL: define internal void @diffef_cublas_zherk(
; CHECK: call i32 @cublasZherk_v2(
; CHECK: call void @cublasZdscal_v2(ptr %h, i32 %n, ptr %byref.constant.rfp.2.0{{[^,]*}}, ptr %"C'", i32 %{{[^,)]+}})
; CHECK: call {{(void|i32)}} @cublasZhemm_v2(ptr %h, i32 %{{[^,]+}}, i32 %uplo, i32 %{{[^,]+}}, i32 %{{[^,]+}}, ptr{{( readonly)?}} %byref.to.complex{{[^,]*}}, ptr %"C'", i32 %ldc, ptr{{( readonly)?}} %A, i32 %lda, ptr %byref.constant.fp.1.0{{[^,]*}}, ptr %"A'", i32 %lda)
; CHECK: call void @cublasZdscal_v2(ptr %h, i32 %n, ptr %byref.constant.rfp.0.5{{[^,]*}}, ptr %"C'", i32 %{{[^,)]+}})
; CHECK: call void @cublasDscal_v2(ptr %h, i32 %n, ptr %byref.rzero{{[^,]*}},

; CHECK-LABEL: define internal void @diffef_cblas_zher2k(
; CHECK: call void @cblas_zher2k(
; CHECK: call void @cblas_zhemm(i32 %layout, i32 %side{{[^,]*}}, i32 %uplo, i32 %mat.m{{[^,]*}}, i32 %mat.n{{[^,]*}}, ptr %byref.fp.sc{{[^,]*}}, ptr %"C'", i32 %ldc, ptr{{( readonly)?}} %A, i32 %lda,
; CHECK: call <2 x double> @__enzyme_dotc_cblas_z_
; CHECK: call void @cblas_zdscal(i32 %n, double 2.000000e+00, ptr %"C'", i32 %{{[^,)]+}})
; CHECK: call void @cblas_zhemm(i32 %layout, i32 %{{[^,]+}}, i32 %uplo, i32 %{{[^,]+}}, i32 %{{[^,]+}}, ptr %{{[^,]+}}, ptr %"C'", i32 %ldc, ptr{{( readonly)?}} %B, i32 %ldb, ptr %byref.constant.fp.1.0{{[^,]*}}, ptr %"A'", i32 %lda)
; CHECK: call void @cblas_zdscal(i32 %n, double 5.000000e-01, ptr %"C'", i32 %{{[^,)]+}})
; CHECK: call void @cblas_zdscal(i32 %n, double 2.000000e+00, ptr %"C'", i32 %{{[^,)]+}})
; CHECK: call void @cblas_zhemm(i32 %layout, i32 %{{[^,]+}}, i32 %uplo, i32 %{{[^,]+}}, i32 %{{[^,]+}}, ptr %{{[^,]+}}, ptr %"C'", i32 %ldc, ptr{{( readonly)?}} %A, i32 %lda, ptr %byref.constant.fp.1.0{{[^,]*}}, ptr %"B'", i32 %ldb)
; CHECK: call void @cblas_zdscal(i32 %n, double 5.000000e-01, ptr %"C'", i32 %{{[^,)]+}})
; CHECK: call void @cblas_zscal(
