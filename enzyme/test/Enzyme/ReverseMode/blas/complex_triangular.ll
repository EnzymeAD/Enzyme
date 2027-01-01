; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -S -enzyme-detect-readthrow=0 | FileCheck %s

; Reverse-mode complex triangular BLAS/LAPACK derivatives across Fortran,
; CBLAS, and cuBLAS: trmv, trsv, trmm, trsm (active A+B and B-only), trtrs.

declare void @ztrmv_(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, i64, i64, i64)
declare void @cblas_ztrmv(i32, i32, i32, i32, i32, ptr, i32, ptr, i32)
declare i32 @cublasZtrmv_v2(ptr, i32, i32, i32, i32, ptr, i32, ptr, i32)

declare void @ztrsv_(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, i64, i64, i64)
declare i32 @cublasZtrsv_v2(ptr, i32, i32, i32, i32, ptr, i32, ptr, i32)

declare void @cblas_ztrmm(i32, i32, i32, i32, i32, i32, i32, ptr, ptr, i32, ptr, i32)

declare void @ztrsm_(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, i64, i64, i64, i64)
declare i32 @cublasZtrsm_v2(ptr, i32, i32, i32, i32, i32, i32, ptr, ptr, i32, ptr, i32)

declare void @ztrtrs_(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, i64, i64, i64)

declare void @__enzyme_autodiff(...)

define void @f_ztrmv(ptr %uplo, ptr %tr, ptr %diag, ptr %n, ptr %A, ptr %lda, ptr %x, ptr %incx) {
entry:
  call void @ztrmv_(ptr %uplo, ptr %tr, ptr %diag, ptr %n, ptr %A, ptr %lda, ptr %x, ptr %incx, i64 1, i64 1, i64 1)
  ret void
}

define void @rev_ztrmv(ptr %uplo, ptr %tr, ptr %diag, ptr %n, ptr %A, ptr %dA, ptr %lda, ptr %x, ptr %dx, ptr %incx) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_ztrmv, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %tr, metadata !"enzyme_const", ptr %diag, metadata !"enzyme_const", ptr %n, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %incx)
  ret void
}

define void @f_cublas_ztrmv(ptr %h, i32 %uplo, i32 %tr, i32 %diag, i32 %n, ptr %A, i32 %lda, ptr %x, i32 %incx) {
entry:
  %st = call i32 @cublasZtrmv_v2(ptr %h, i32 %uplo, i32 %tr, i32 %diag, i32 %n, ptr %A, i32 %lda, ptr %x, i32 %incx)
  ret void
}

define void @rev_cublas_ztrmv(ptr %h, i32 %uplo, i32 %tr, i32 %diag, i32 %n, ptr %A, ptr %dA, i32 %lda, ptr %x, ptr %dx, i32 %incx) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_cublas_ztrmv, metadata !"enzyme_const", ptr %h, metadata !"enzyme_const", i32 %uplo, metadata !"enzyme_const", i32 %tr, metadata !"enzyme_const", i32 %diag, metadata !"enzyme_const", i32 %n, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", i32 %lda, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i32 %incx)
  ret void
}

define void @f_ztrsv(ptr %uplo, ptr %tr, ptr %diag, ptr %n, ptr %A, ptr %lda, ptr %x, ptr %incx) {
entry:
  call void @ztrsv_(ptr %uplo, ptr %tr, ptr %diag, ptr %n, ptr %A, ptr %lda, ptr %x, ptr %incx, i64 1, i64 1, i64 1)
  ret void
}

define void @rev_ztrsv(ptr %uplo, ptr %tr, ptr %diag, ptr %n, ptr %A, ptr %dA, ptr %lda, ptr %x, ptr %dx, ptr %incx) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_ztrsv, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %tr, metadata !"enzyme_const", ptr %diag, metadata !"enzyme_const", ptr %n, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %incx)
  ret void
}

define void @f_cblas_ztrmm(i32 %layout, i32 %side, i32 %uplo, i32 %tr, i32 %diag, i32 %m, i32 %n, ptr %al, ptr %A, i32 %lda, ptr %B, i32 %ldb) {
entry:
  call void @cblas_ztrmm(i32 %layout, i32 %side, i32 %uplo, i32 %tr, i32 %diag, i32 %m, i32 %n, ptr %al, ptr %A, i32 %lda, ptr %B, i32 %ldb)
  ret void
}

define void @rev_cblas_ztrmm(i32 %layout, i32 %side, i32 %uplo, i32 %tr, i32 %diag, i32 %m, i32 %n, ptr %al, ptr %A, ptr %dA, i32 %lda, ptr %B, ptr %dB, i32 %ldb) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_cblas_ztrmm, metadata !"enzyme_const", i32 %layout, metadata !"enzyme_const", i32 %side, metadata !"enzyme_const", i32 %uplo, metadata !"enzyme_const", i32 %tr, metadata !"enzyme_const", i32 %diag, metadata !"enzyme_const", i32 %m, metadata !"enzyme_const", i32 %n, metadata !"enzyme_const", ptr %al, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", i32 %lda, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", i32 %ldb)
  ret void
}

define void @f_ztrsm(ptr %side, ptr %uplo, ptr %tr, ptr %diag, ptr %m, ptr %n, ptr %al, ptr %A, ptr %lda, ptr %B, ptr %ldb) {
entry:
  call void @ztrsm_(ptr %side, ptr %uplo, ptr %tr, ptr %diag, ptr %m, ptr %n, ptr %al, ptr %A, ptr %lda, ptr %B, ptr %ldb, i64 1, i64 1, i64 1, i64 1)
  ret void
}

define void @rev_ztrsm_ab(ptr %side, ptr %uplo, ptr %tr, ptr %diag, ptr %m, ptr %n, ptr %al, ptr %A, ptr %dA, ptr %lda, ptr %B, ptr %dB, ptr %ldb) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_ztrsm, metadata !"enzyme_const", ptr %side, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %tr, metadata !"enzyme_const", ptr %diag, metadata !"enzyme_const", ptr %m, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %al, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", ptr %ldb)
  ret void
}

define void @rev_ztrsm_b_only(ptr %side, ptr %uplo, ptr %tr, ptr %diag, ptr %m, ptr %n, ptr %al, ptr %A, ptr %lda, ptr %B, ptr %dB, ptr %ldb) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_ztrsm, metadata !"enzyme_const", ptr %side, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %tr, metadata !"enzyme_const", ptr %diag, metadata !"enzyme_const", ptr %m, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %al, metadata !"enzyme_const", ptr %A, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", ptr %ldb)
  ret void
}

define void @f_cublas_ztrsm(ptr %h, i32 %side, i32 %uplo, i32 %tr, i32 %diag, i32 %m, i32 %n, ptr %al, ptr %A, i32 %lda, ptr %B, i32 %ldb) {
entry:
  %st = call i32 @cublasZtrsm_v2(ptr %h, i32 %side, i32 %uplo, i32 %tr, i32 %diag, i32 %m, i32 %n, ptr %al, ptr %A, i32 %lda, ptr %B, i32 %ldb)
  ret void
}

define void @rev_cublas_ztrsm(ptr %h, i32 %side, i32 %uplo, i32 %tr, i32 %diag, i32 %m, i32 %n, ptr %al, ptr %A, ptr %dA, i32 %lda, ptr %B, ptr %dB, i32 %ldb) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_cublas_ztrsm, metadata !"enzyme_const", ptr %h, metadata !"enzyme_const", i32 %side, metadata !"enzyme_const", i32 %uplo, metadata !"enzyme_const", i32 %tr, metadata !"enzyme_const", i32 %diag, metadata !"enzyme_const", i32 %m, metadata !"enzyme_const", i32 %n, metadata !"enzyme_const", ptr %al, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", i32 %lda, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", i32 %ldb)
  ret void
}

define void @f_ztrtrs(ptr %uplo, ptr %tr, ptr %diag, ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %B, ptr %ldb, ptr %info) {
entry:
  call void @ztrtrs_(ptr %uplo, ptr %tr, ptr %diag, ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %B, ptr %ldb, ptr %info, i64 1, i64 1, i64 1)
  ret void
}

define void @rev_ztrtrs(ptr %uplo, ptr %tr, ptr %diag, ptr %n, ptr %nrhs, ptr %A, ptr %dA, ptr %lda, ptr %B, ptr %dB, ptr %ldb, ptr %info) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_ztrtrs, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %tr, metadata !"enzyme_const", ptr %diag, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %nrhs, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", ptr %ldb, metadata !"enzyme_const", ptr %info)
  ret void
}

; CHECK-LABEL: define internal void @diffef_ztrmv(
; CHECK: call void @zcopy_(
; CHECK: call void @ztrmv_(
; CHECK: call void @__enzyme_conj_axpy_z_
; CHECK: call void @zaxpy_(
; The adjoint of op(A) is applied by a single call, between conjugations of dx
; that only run if trans is 'T'.
; CHECK: call void @dscal_(ptr %byref.conj.n{{[^,]*}}, ptr %byref.conj.neg1{{[^,]*}}, ptr %conj.im{{[^,]*}}, ptr %byref.conj.inc2{{[^,)]*}})
; CHECK: call void @ztrmv_(ptr{{( readonly)?}} %uplo, ptr %byref.transpose.trans{{[^,]*}}, ptr{{( readonly)?}} %diag, ptr{{( readonly)?}} %n, ptr{{( readonly)?}} %A, ptr{{( readonly)?}} %lda, ptr %"x'", ptr{{( readonly)?}} %incx
; CHECK-NOT: call void @ztrmv_(
; CHECK: call void @dscal_(ptr %byref.conj.n{{[^,]*}}, ptr %byref.conj.neg1{{[^,]*}}, ptr %conj.im{{[^,]*}}, ptr %byref.conj.inc2{{[^,)]*}})

; CHECK-LABEL: define internal void @diffef_cublas_ztrmv(
; CHECK: call i32 @cublasZtrmv_v2(
; CHECK: call void @cublasZgerc_v2(
; CHECK: call void @cublasZgerc_v2(
; CHECK: call {{(void|i32)}} @cublasZcopy_v2(
; CHECK: call void @cublasDscal_v2(
; CHECK: call void @cublasZgeru_v2(
; CHECK: call void @cublasZaxpy_v2(
; CHECK: call void @cublasDscal_v2(ptr %h, i32 %n, ptr %byref.conj.neg1{{[^,]*}}, ptr %conj.im{{[^,]*}}, i32 %conj.inc2{{[^,)]*}})
; CHECK: call {{(void|i32)}} @cublasZtrmv_v2(ptr %h, i32 %uplo, i32 %{{[^,]+}}, i32 %diag, i32 %n, ptr{{( readonly)?}} %A, i32 %lda, ptr %"x'", i32 %incx)
; CHECK-NOT: @cublasZtrmv_v2(
; CHECK: call void @cublasDscal_v2(ptr %h, i32 %n, ptr %byref.conj.neg1{{[^,]*}}, ptr %conj.im{{[^,]*}}, i32 %conj.inc2{{[^,)]*}})

; CHECK-LABEL: define internal void @diffef_ztrsv(
; CHECK: call void @ztrsv_(
; The adjoint of op(A) is applied by a single call, between conjugations of dx
; that only run if trans is 'T'.
; CHECK: call void @dscal_(ptr %byref.conj.n{{[^,]*}}, ptr %byref.conj.neg1{{[^,]*}}, ptr %conj.im{{[^,]*}}, ptr %byref.conj.inc2{{[^,)]*}})
; CHECK: call void @ztrsv_(ptr{{( readonly)?}} %uplo, ptr %byref.transpose.trans{{[^,]*}}, ptr{{( readonly)?}} %diag, ptr{{( readonly)?}} %n, ptr{{( readonly)?}} %A, ptr{{( readonly)?}} %lda, ptr %"x'", ptr{{( readonly)?}} %incx
; CHECK-NOT: call void @ztrsv_(
; CHECK: call void @dscal_(ptr %byref.conj.n{{[^,]*}}, ptr %byref.conj.neg1{{[^,]*}}, ptr %conj.im{{[^,]*}}, ptr %byref.conj.inc2{{[^,)]*}})
; CHECK: call void @__enzyme_conj_axpy_z_
; CHECK: call void @zaxpy_(

; CHECK-LABEL: define internal void @diffef_cblas_ztrmm(
; CHECK: call void @cblas_ztrmm(
; CHECK: call void @__enzyme_conj_axpy_cblas_z_
; CHECK: call void @cblas_zaxpy(
; CHECK: call void @__enzyme_tri_rank_k_blk_cblas_z_
; CHECK: call void @cblas_dscal(i32 %{{[^,]+}}, double -1.000000e+00, ptr %conj.im{{[^,]*}}, i32 2)
; CHECK: call void @cblas_ztrmm(i32 %layout, i32 %side, i32 %uplo, i32 %{{[^,]+}}, i32 %diag, i32 %m, i32 %n, ptr %byref.conj{{[^,]*}}, ptr{{( readonly)?}} %A, i32 %lda, ptr %"B'", i32 %ldb)
; CHECK-NOT: call void @cblas_ztrmm(
; CHECK: call void @cblas_dscal(i32 %{{[^,]+}}, double -1.000000e+00, ptr %conj.im{{[^,]*}}, i32 2)

; CHECK-LABEL: define internal void @diffef_ztrsm(
; CHECK: call void @ztrsm_(
; CHECK: call void @ztrsv_(ptr{{( readonly)?}} %uplo, ptr %solve.trans{{[^,]*}}, ptr{{( readonly)?}} %diag,
; CHECK: call void @ztrsm_(ptr{{( readonly)?}} %side, ptr{{( readonly)?}} %uplo, ptr %solve.trans{{[^,]*}}, ptr{{( readonly)?}} %diag, ptr{{( readonly)?}} %m, ptr{{( readonly)?}} %n, ptr %byref.fp.one{{[^,]*}}, ptr{{( readonly)?}} %A, ptr{{( readonly)?}} %lda, ptr %"B'", ptr{{( readonly)?}} %ldb
; CHECK: call void @__enzyme_tri_rank_k_blk_z_
; CHECK: call void @zscal_(ptr %byref.eff.inner{{[^,]*}}, ptr %byref.conj.alpha{{[^,]*}},

; CHECK-LABEL: define internal void @diffef_ztrsm.1(
; CHECK: call void @ztrsm_(
; CHECK: call void @dscal_(ptr %{{[^,]+}}, ptr %byref.conj.neg1{{[^,]*}}, ptr %conj.im{{[^,]*}}, ptr %byref.conj.inc2{{[^,)]*}})
; CHECK: call void @ztrsm_(ptr{{( readonly)?}} %side, ptr{{( readonly)?}} %uplo, ptr %byref.transpose.tr{{[^,]*}}, ptr{{( readonly)?}} %diag, ptr{{( readonly)?}} %m, ptr{{( readonly)?}} %n, ptr %byref.conj{{[^,]*}}, ptr{{( readonly)?}} %A, ptr{{( readonly)?}} %lda, ptr %"B'", ptr{{( readonly)?}} %ldb
; CHECK-NOT: call void @ztrsm_(
; CHECK: call void @dscal_(ptr %{{[^,]+}}, ptr %byref.conj.neg1{{[^,]*}}, ptr %conj.im{{[^,]*}}, ptr %byref.conj.inc2{{[^,)]*}})

; CHECK-LABEL: define internal void @diffef_cublas_ztrsm(
; CHECK: call i32 @cublasZtrsm_v2(
; CHECK: call void @cublasDscal_v2(
; CHECK: call i32 @cublasZtrsv_v2(ptr %h, i32 %uplo, i32 %solve.trans{{[^,]*}}, i32 %diag,
; CHECK: call i32 @cublasZtrsm_v2(ptr %h, i32 %side, i32 %uplo, i32 %solve.trans{{[^,]*}}, i32 %diag, i32 %m, i32 %n, ptr %byref.fp.one{{[^,]*}}, ptr{{( readonly)?}} %A, i32 %lda, ptr %"B'", i32 %ldb)
; CHECK: call void @cublasZgemm_v2(
; CHECK: call void @cublasDscal_v2(
; CHECK: call void @cublasZaxpy_v2(

; CHECK-LABEL: define internal void @diffef_ztrtrs(
; CHECK: call void @ztrtrs_(
; CHECK: call void @dscal_(ptr %{{[^,]+}}, ptr %byref.conj.neg1{{[^,]*}}, ptr %conj.im{{[^,]*}}, ptr %byref.conj.inc2{{[^,)]*}})
; CHECK: call void @ztrsv_(ptr{{( readonly)?}} %uplo, ptr{{( readonly)?}} %byref.transpose.tr{{[^,]*}}, ptr{{( readonly)?}} %diag, ptr{{( readonly)?}} %n, ptr{{( readonly)?}} %A, ptr{{( readonly)?}} %lda, ptr %"B'",
; CHECK: call void @ztrsm_(ptr %byref.side.L{{[^,]*}}, ptr{{( readonly)?}} %uplo, ptr{{( readonly)?}} %byref.transpose.tr{{[^,]*}}, ptr{{( readonly)?}} %diag, ptr{{( readonly)?}} %n, ptr{{( readonly)?}} %nrhs, ptr %byref.fp.one{{[^,]*}}, ptr{{( readonly)?}} %A, ptr{{( readonly)?}} %lda, ptr %"B'", ptr{{( readonly)?}} %ldb
; CHECK: call void @dscal_(ptr %{{[^,]+}}, ptr %byref.conj.neg1{{[^,]*}}, ptr %conj.im{{[^,]*}}, ptr %byref.conj.inc2{{[^,)]*}})
; CHECK: call void @__enzyme_conj_axpy_z_
; CHECK: call void @zaxpy_(
; CHECK: call void @__enzyme_tri_rank_k_blk_z_
