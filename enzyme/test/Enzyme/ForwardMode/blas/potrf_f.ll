; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -enzyme-detect-readthrow=0 -S | FileCheck %s

declare void @dpotrf_64_(ptr, ptr, ptr, ptr, ptr, i64)
declare void @zpotrf_64_(ptr, ptr, ptr, ptr, ptr, i64)
declare void @"ejlstr$zpotrf_64_$libblastrampoline"(ptr, ptr, ptr, ptr, ptr, i64) "enzyme_math"="zpotrf_64_"
declare void @cblas_dpotrf(i32, i32, i32, ptr, i32, ptr)

declare void @__enzyme_fwddiff(...)

define void @f_real(ptr noalias %uplo, ptr noalias %n, ptr noalias %A, ptr noalias %lda, ptr noalias %info) {
entry:
  call void @dpotrf_64_(ptr %uplo, ptr %n, ptr %A, ptr %lda, ptr %info, i64 1)
  ret void
}

define void @f_complex(ptr noalias %uplo, ptr noalias %n, ptr noalias %A, ptr noalias %lda, ptr noalias %info) {
entry:
  call void @zpotrf_64_(ptr %uplo, ptr %n, ptr %A, ptr %lda, ptr %info, i64 1)
  ret void
}

define void @f_julia(ptr noalias %uplo, ptr noalias %n, ptr noalias %A, ptr noalias %lda, ptr noalias %info) {
entry:
  call void @"ejlstr$zpotrf_64_$libblastrampoline"(ptr %uplo, ptr %n, ptr %A, ptr %lda, ptr %info, i64 1)
  ret void
}

define void @f_cblas(i32 %layout, i32 %uplo, i32 %n, ptr noalias %A, i32 %lda, ptr noalias %info) {
entry:
  call void @cblas_dpotrf(i32 %layout, i32 %uplo, i32 %n, ptr %A, i32 %lda, ptr %info)
  ret void
}

define void @active_real(ptr %uplo, ptr %n, ptr %A, ptr %dA, ptr %lda, ptr %info) {
  call void (...) @__enzyme_fwddiff(ptr @f_real, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %n, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %info)
  ret void
}

define void @active_complex(ptr %uplo, ptr %n, ptr %A, ptr %dA, ptr %lda, ptr %info) {
  call void (...) @__enzyme_fwddiff(ptr @f_complex, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %n, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %info)
  ret void
}

define void @active_julia(ptr %uplo, ptr %n, ptr %A, ptr %dA, ptr %lda, ptr %info) {
  call void (...) @__enzyme_fwddiff(ptr @f_julia, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %n, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %info)
  ret void
}

define void @active_cblas(i32 %layout, i32 %uplo, i32 %n, ptr %A, ptr %dA, i32 %lda, ptr %info) {
  call void (...) @__enzyme_fwddiff(ptr @f_cblas, metadata !"enzyme_const", i32 %layout, metadata !"enzyme_const", i32 %uplo, metadata !"enzyme_const", i32 %n, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", i32 %lda, metadata !"enzyme_const", ptr %info)
  ret void
}

; CHECK-LABEL: define void @active_real(
; CHECK: call void @[[REAL:fwddiffef_real[^ (]*]](

; CHECK-LABEL: define void @active_complex(
; CHECK: call void @[[CPLX:fwddiffef_complex[^ (]*]](

; CHECK-LABEL: define void @active_julia(
; CHECK: call void @[[JULIA:fwddiffef_julia[^ (]*]](

; CHECK-LABEL: define void @active_cblas(
; CHECK: call void @[[CBLAS:fwddiffef_cblas[^ (]*]](

; Real Fortran: primal dpotrf_64_, zero malloc/lacpy/lascl, blocked dgemm/dtrsm/dsyr2k.
; CHECK: define internal void @[[REAL]](
; CHECK-NOT: @malloc
; CHECK: call void @dpotrf_64_(
; CHECK-NOT: @malloc
; CHECK-NOT: dlacpy
; CHECK-NOT: dlascl
; CHECK: call void @dgemm_64_(
; CHECK: call void @dtrsm_64_(
; CHECK: call void @dsyr2k_64_(
; CHECK: ret void

; Complex Fortran: uses zher2k_64_ (not zsyr2k_64_) with real beta = 1.0. The
; elements are only aligned as their real type.
; CHECK: define internal void @[[CPLX]](
; CHECK-NOT: @malloc
; CHECK: call void @zpotrf_64_(
; CHECK-NOT: zsyr2k
; CHECK: load <2 x double>, ptr %{{[0-9]+}}, align 8
; CHECK: store <2 x double> %{{[0-9]+}}, ptr %{{[0-9]+}}, align 8
; CHECK: call void @zgemm_64_(
; CHECK: call void @ztrsm_64_(
; CHECK: call void @zher2k_64_(
; CHECK: ret void

; Julia renaming preserved.
; CHECK: define internal void @[[JULIA]](
; CHECK: call void @"ejlstr$zpotrf_64_$libblastrampoline"(
; CHECK: call void @"ejlstr$zgemm_64_$libblastrampoline"(
; CHECK: call void @"ejlstr$ztrsm_64_$libblastrampoline"(
; CHECK: call void @"ejlstr$zher2k_64_$libblastrampoline"(
; CHECK: ret void

; Standard i32-enum CBLAS cblas_dpotrf: CblasRight=142, CblasTrans=112, CblasNonUnit=131.
; CHECK: define internal void @[[CBLAS]](
; CHECK-NOT: @malloc
; CHECK: call void @cblas_dpotrf(i32 %layout, i32 %uplo, i32 %n, ptr %A, i32 %lda, ptr %info)
; CHECK: call void @cblas_dgemm(i32 %layout, i32 111, i32 112,
; CHECK: call void @cblas_dtrsm(i32 %layout, i32 142, i32 %uplo, i32 112, i32 131,
; CHECK: call void @cblas_dsyr2k(i32 %layout, i32 %uplo, i32 111,
; CHECK: ret void
