; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -enzyme-detect-readthrow=0 -S | FileCheck %s

declare void @zpotrf_64_(ptr, ptr, ptr, ptr, ptr, i64)
declare void @cpotrf_(ptr, ptr, ptr, ptr, ptr, i64)
declare void @cblas_zpotrf(i32, i32, i32, ptr, i32, ptr)

declare void @zpotrs_64_(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, i64)
declare void @cpotrs_(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, i64)
declare void @cblas_zpotrs(i32, i32, i32, i32, ptr, i32, ptr, i32, ptr)

declare void @__enzyme_autodiff(...)

define void @f_zpotrf(ptr noalias %uplo, ptr noalias %n, ptr noalias %A, ptr noalias %lda, ptr noalias %info) {
entry:
  call void @zpotrf_64_(ptr %uplo, ptr %n, ptr %A, ptr %lda, ptr %info, i64 1)
  ret void
}

define void @f_cpotrf(ptr noalias %uplo, ptr noalias %n, ptr noalias %A, ptr noalias %lda, ptr noalias %info) {
entry:
  call void @cpotrf_(ptr %uplo, ptr %n, ptr %A, ptr %lda, ptr %info, i64 1)
  ret void
}

define void @f_cblas_zpotrf(i32 %layout, i32 %uplo, i32 %n, ptr noalias %A, i32 %lda, ptr noalias %info) {
entry:
  call void @cblas_zpotrf(i32 %layout, i32 %uplo, i32 %n, ptr %A, i32 %lda, ptr %info)
  ret void
}

define void @f_zpotrs(ptr noalias %uplo, ptr noalias %n, ptr noalias %nrhs, ptr noalias %A, ptr noalias %lda, ptr noalias %B, ptr noalias %ldb, ptr noalias %info) {
entry:
  call void @zpotrs_64_(ptr %uplo, ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %B, ptr %ldb, ptr %info, i64 1)
  ret void
}

define void @f_zpotrs_B(ptr noalias %uplo, ptr noalias %n, ptr noalias %nrhs, ptr noalias %A, ptr noalias %lda, ptr noalias %B, ptr noalias %ldb, ptr noalias %info) {
entry:
  call void @zpotrs_64_(ptr %uplo, ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %B, ptr %ldb, ptr %info, i64 1)
  ret void
}

define void @f_cpotrs(ptr noalias %uplo, ptr noalias %n, ptr noalias %nrhs, ptr noalias %A, ptr noalias %lda, ptr noalias %B, ptr noalias %ldb, ptr noalias %info) {
entry:
  call void @cpotrs_(ptr %uplo, ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %B, ptr %ldb, ptr %info, i64 1)
  ret void
}

define void @f_cblas_zpotrs(i32 %layout, i32 %uplo, i32 %n, i32 %nrhs, ptr noalias %A, i32 %lda, ptr noalias %B, i32 %ldb, ptr noalias %info) {
entry:
  call void @cblas_zpotrs(i32 %layout, i32 %uplo, i32 %n, i32 %nrhs, ptr %A, i32 %lda, ptr %B, i32 %ldb, ptr %info)
  ret void
}

define void @test_zpotrf(ptr %uplo, ptr %n, ptr %A, ptr %dA, ptr %lda, ptr %info) {
  call void (...) @__enzyme_autodiff(ptr @f_zpotrf, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %n, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %info)
  ret void
}

define void @test_cpotrf(ptr %uplo, ptr %n, ptr %A, ptr %dA, ptr %lda, ptr %info) {
  call void (...) @__enzyme_autodiff(ptr @f_cpotrf, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %n, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %info)
  ret void
}

define void @test_cblas_zpotrf(i32 %layout, i32 %uplo, i32 %n, ptr %A, ptr %dA, i32 %lda, ptr %info) {
  call void (...) @__enzyme_autodiff(ptr @f_cblas_zpotrf, metadata !"enzyme_const", i32 %layout, metadata !"enzyme_const", i32 %uplo, metadata !"enzyme_const", i32 %n, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", i32 %lda, metadata !"enzyme_const", ptr %info)
  ret void
}

define void @test_zpotrs_AB(ptr %uplo, ptr %n, ptr %nrhs, ptr %A, ptr %dA, ptr %lda, ptr %B, ptr %dB, ptr %ldb, ptr %info) {
  call void (...) @__enzyme_autodiff(ptr @f_zpotrs, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %nrhs, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", ptr %ldb, metadata !"enzyme_const", ptr %info)
  ret void
}

define void @test_zpotrs_B(ptr %uplo, ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %B, ptr %dB, ptr %ldb, ptr %info) {
  call void (...) @__enzyme_autodiff(ptr @f_zpotrs_B, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %nrhs, metadata !"enzyme_const", ptr %A, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", ptr %ldb, metadata !"enzyme_const", ptr %info)
  ret void
}

define void @test_cpotrs_AB(ptr %uplo, ptr %n, ptr %nrhs, ptr %A, ptr %dA, ptr %lda, ptr %B, ptr %dB, ptr %ldb, ptr %info) {
  call void (...) @__enzyme_autodiff(ptr @f_cpotrs, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %nrhs, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", ptr %ldb, metadata !"enzyme_const", ptr %info)
  ret void
}

define void @test_cblas_zpotrs_AB(i32 %layout, i32 %uplo, i32 %n, i32 %nrhs, ptr %A, ptr %dA, i32 %lda, ptr %B, ptr %dB, i32 %ldb, ptr %info) {
  call void (...) @__enzyme_autodiff(ptr @f_cblas_zpotrs, metadata !"enzyme_const", i32 %layout, metadata !"enzyme_const", i32 %uplo, metadata !"enzyme_const", i32 %n, metadata !"enzyme_const", i32 %nrhs, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", i32 %lda, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", i32 %ldb, metadata !"enzyme_const", ptr %info)
  ret void
}

; CHECK-LABEL: define void @test_zpotrf(
; CHECK: call void @diffef_zpotrf(

; CHECK-LABEL: define void @test_cpotrf(
; CHECK: call void @diffef_cpotrf(

; CHECK-LABEL: define void @test_cblas_zpotrf(
; CHECK: call void @diffef_cblas_zpotrf(

; CHECK-LABEL: define void @test_zpotrs_AB(
; CHECK: call void @diffef_zpotrs(

; CHECK-LABEL: define void @test_zpotrs_B(
; CHECK: call void @diffef_zpotrs_B(

; CHECK-LABEL: define void @test_cpotrs_AB(
; CHECK: call void @diffef_cpotrs(

; CHECK-LABEL: define void @test_cblas_zpotrs_AB(
; CHECK: call void @diffef_cblas_zpotrs(

; Complex zpotrf reverse: zero heap allocation, blocked hemm + trsm + gemm.
; CHECK-LABEL: define internal void @diffef_zpotrf(
; CHECK-NOT: @malloc(
; CHECK: call void @zpotrf_64_(
; CHECK-NOT: @malloc(
; CHECK: call void @dscal_64_(
; CHECK: call void @zhemm_64_(
; CHECK: call void @ztrsm_64_(
; CHECK: call void @zgemm_64_(
; CHECK: call void @dscal_64_(
; CHECK: ret void

; CHECK-LABEL: define internal void @diffef_cpotrf(
; CHECK-NOT: @malloc(
; CHECK: call void @cpotrf_(
; CHECK: call void @sscal_(
; CHECK: call void @chemm_(
; CHECK: call void @ctrsm_(
; CHECK: call void @cgemm_(
; CHECK: call void @sscal_(
; CHECK: ret void

; CHECK-LABEL: define internal void @diffef_cblas_zpotrf(
; CHECK-NOT: @malloc(
; CHECK: call void @cblas_zpotrf(
; CHECK: call void @cblas_dscal(
; CHECK: call void @cblas_zhemm(
; CHECK: call void @cblas_ztrsm(
; CHECK: call void @cblas_zgemm(
; CHECK: call void @cblas_dscal(
; CHECK: ret void

; Complex zpotrs reverse (A + B): no trailing zpotrs_64_, uses her2k (not syr2k)
; and real dscal_64_ for in-place Hermitian conjugate reflection.
; CHECK-LABEL: define internal void @diffef_zpotrs(
; CHECK: call void @zpotrs_64_(
; CHECK-NOT: zpotrs_64_
; CHECK-NOT: zsyr2k_64_
; CHECK: call void @ztrsm_64_(
; CHECK: call void @zher2k_64_(
; CHECK: call void @dscal_64_(
; CHECK: call void @ztrmm_64_(
; CHECK: call void @ztrsv_64_(
; CHECK: call void @ztrmv_64_(
; CHECK: ret void

; Complex zpotrs reverse (B only): single-RHS ztrsv_64_ fast path and multi-RHS zpotrs_64_.
; CHECK-LABEL: define internal void @diffef_zpotrs_B(
; CHECK-NOT: zher2k_64_
; CHECK-NOT: ztrsm_64_
; CHECK: call void @zpotrs_64_(
; CHECK: call void @ztrsv_64_(
; CHECK: call void @ztrsv_64_(
; CHECK: call void @zpotrs_64_(
; CHECK: ret void

; CHECK-LABEL: define internal void @diffef_cpotrs(
; CHECK: call void @cpotrs_(
; CHECK: call void @ctrsm_(
; CHECK: call void @cher2k_(
; CHECK: call void @sscal_(
; CHECK: call void @ctrmm_(
; CHECK: ret void

; CHECK-LABEL: define internal void @diffef_cblas_zpotrs(
; CHECK: call void @cblas_zpotrs(
; CHECK: call void @cblas_ztrsm(
; CHECK: call void @cblas_zher2k(
; CHECK: call void @cblas_dscal(
; CHECK: call void @cblas_ztrmm(
; CHECK: ret void
