; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -enzyme-detect-readthrow=0 -S | FileCheck %s

declare void @dgemm_64_(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, i64, i64)
declare void @zgemm_64_(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, i64, i64)
declare void @"ejlstr$dgemm_64_$libblastrampoline"(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, i64, i64) "enzyme_math"="dgemm_64_"
declare void @cblas_dgemm(i32, i32, i32, i32, i32, i32, double, ptr, i32, ptr, i32, double, ptr, i32)
declare i32 @cublasDgemm_v2(ptr, i32, i32, i32, i32, i32, ptr, ptr, i32, ptr, i32, ptr, ptr, i32)

declare void @dsymm_64_(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, i64, i64)
declare void @cblas_dsymm(i32, i32, i32, i32, i32, double, ptr, i32, ptr, i32, double, ptr, i32)

declare void @__enzyme_fwddiff(...)

define void @f_dgemm(ptr %ta, ptr %tb, ptr %m, ptr %n, ptr %k, ptr %alpha, ptr %A, ptr %lda, ptr %B, ptr %ldb, ptr %beta, ptr %C, ptr %ldc) {
entry:
  call void @dgemm_64_(ptr %ta, ptr %tb, ptr %m, ptr %n, ptr %k, ptr %alpha, ptr %A, ptr %lda, ptr %B, ptr %ldb, ptr %beta, ptr %C, ptr %ldc, i64 1, i64 1)
  ret void
}

define void @gemm_beta_only(ptr %ta, ptr %tb, ptr %m, ptr %n, ptr %k, ptr %alpha, ptr %A, ptr %lda, ptr %B, ptr %ldb, ptr %beta, ptr %dbeta, ptr %C, ptr %dC, ptr %ldc) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_dgemm, metadata !"enzyme_const", ptr %ta, metadata !"enzyme_const", ptr %tb, metadata !"enzyme_const", ptr %m, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %k, metadata !"enzyme_const", ptr %alpha, metadata !"enzyme_const", ptr %A, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %B, metadata !"enzyme_const", ptr %ldb, metadata !"enzyme_dup", ptr %beta, ptr %dbeta, metadata !"enzyme_dup", ptr %C, ptr %dC, metadata !"enzyme_const", ptr %ldc)
  ret void
}

define void @gemm_beta_A(ptr %ta, ptr %tb, ptr %m, ptr %n, ptr %k, ptr %alpha, ptr %A, ptr %dA, ptr %lda, ptr %B, ptr %ldb, ptr %beta, ptr %dbeta, ptr %C, ptr %dC, ptr %ldc) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_dgemm, metadata !"enzyme_const", ptr %ta, metadata !"enzyme_const", ptr %tb, metadata !"enzyme_const", ptr %m, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %k, metadata !"enzyme_const", ptr %alpha, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %B, metadata !"enzyme_const", ptr %ldb, metadata !"enzyme_dup", ptr %beta, ptr %dbeta, metadata !"enzyme_dup", ptr %C, ptr %dC, metadata !"enzyme_const", ptr %ldc)
  ret void
}

define void @gemm_beta_constC(ptr %ta, ptr %tb, ptr %m, ptr %n, ptr %k, ptr %alpha, ptr %A, ptr %lda, ptr %B, ptr %ldb, ptr %beta, ptr %dbeta, ptr %C, ptr %ldc) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_dgemm, metadata !"enzyme_const", ptr %ta, metadata !"enzyme_const", ptr %tb, metadata !"enzyme_const", ptr %m, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %k, metadata !"enzyme_const", ptr %alpha, metadata !"enzyme_const", ptr %A, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %B, metadata !"enzyme_const", ptr %ldb, metadata !"enzyme_dup", ptr %beta, ptr %dbeta, metadata !"enzyme_const", ptr %C, metadata !"enzyme_const", ptr %ldc)
  ret void
}

define void @gemm_vec_beta_A(ptr %ta, ptr %tb, ptr %m, ptr %n, ptr %k, ptr %alpha, ptr %A, ptr %dA0, ptr %dA1, ptr %lda, ptr %B, ptr %ldb, ptr %beta, ptr %dbeta0, ptr %dbeta1, ptr %C, ptr %dC0, ptr %dC1, ptr %ldc) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_dgemm, metadata !"enzyme_width", i64 2, metadata !"enzyme_const", ptr %ta, metadata !"enzyme_const", ptr %tb, metadata !"enzyme_const", ptr %m, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %k, metadata !"enzyme_const", ptr %alpha, metadata !"enzyme_dup", ptr %A, ptr %dA0, ptr %dA1, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %B, metadata !"enzyme_const", ptr %ldb, metadata !"enzyme_dup", ptr %beta, ptr %dbeta0, ptr %dbeta1, metadata !"enzyme_dup", ptr %C, ptr %dC0, ptr %dC1, metadata !"enzyme_const", ptr %ldc)
  ret void
}

define void @f_zgemm(ptr %ta, ptr %tb, ptr %m, ptr %n, ptr %k, ptr %alpha, ptr %A, ptr %lda, ptr %B, ptr %ldb, ptr %beta, ptr %C, ptr %ldc) {
entry:
  call void @zgemm_64_(ptr %ta, ptr %tb, ptr %m, ptr %n, ptr %k, ptr %alpha, ptr %A, ptr %lda, ptr %B, ptr %ldb, ptr %beta, ptr %C, ptr %ldc, i64 1, i64 1)
  ret void
}

define void @zgemm_beta_only(ptr %ta, ptr %tb, ptr %m, ptr %n, ptr %k, ptr %alpha, ptr %A, ptr %lda, ptr %B, ptr %ldb, ptr %beta, ptr %dbeta, ptr %C, ptr %dC, ptr %ldc) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_zgemm, metadata !"enzyme_const", ptr %ta, metadata !"enzyme_const", ptr %tb, metadata !"enzyme_const", ptr %m, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %k, metadata !"enzyme_const", ptr %alpha, metadata !"enzyme_const", ptr %A, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %B, metadata !"enzyme_const", ptr %ldb, metadata !"enzyme_dup", ptr %beta, ptr %dbeta, metadata !"enzyme_dup", ptr %C, ptr %dC, metadata !"enzyme_const", ptr %ldc)
  ret void
}

define void @f_gemm_julia(ptr %ta, ptr %tb, ptr %m, ptr %n, ptr %k, ptr %alpha, ptr %A, ptr %lda, ptr %B, ptr %ldb, ptr %beta, ptr %C, ptr %ldc) {
entry:
  call void @"ejlstr$dgemm_64_$libblastrampoline"(ptr %ta, ptr %tb, ptr %m, ptr %n, ptr %k, ptr %alpha, ptr %A, ptr %lda, ptr %B, ptr %ldb, ptr %beta, ptr %C, ptr %ldc, i64 1, i64 1)
  ret void
}

define void @gemm_julia_beta(ptr %ta, ptr %tb, ptr %m, ptr %n, ptr %k, ptr %alpha, ptr %A, ptr %lda, ptr %B, ptr %ldb, ptr %beta, ptr %dbeta, ptr %C, ptr %dC, ptr %ldc) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_gemm_julia, metadata !"enzyme_const", ptr %ta, metadata !"enzyme_const", ptr %tb, metadata !"enzyme_const", ptr %m, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %k, metadata !"enzyme_const", ptr %alpha, metadata !"enzyme_const", ptr %A, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %B, metadata !"enzyme_const", ptr %ldb, metadata !"enzyme_dup", ptr %beta, ptr %dbeta, metadata !"enzyme_dup", ptr %C, ptr %dC, metadata !"enzyme_const", ptr %ldc)
  ret void
}

define void @f_cblas_dgemm(i32 %layout, i32 %ta, i32 %tb, i32 %m, i32 %n, i32 %k, double %alpha, ptr %A, i32 %lda, ptr %B, i32 %ldb, double %beta, ptr %C, i32 %ldc) {
entry:
  call void @cblas_dgemm(i32 %layout, i32 %ta, i32 %tb, i32 %m, i32 %n, i32 %k, double %alpha, ptr %A, i32 %lda, ptr %B, i32 %ldb, double %beta, ptr %C, i32 %ldc)
  ret void
}

define void @cblas_gemm_beta_B(i32 %layout, i32 %ta, i32 %tb, i32 %m, i32 %n, i32 %k, double %alpha, ptr %A, i32 %lda, ptr %B, ptr %dB, i32 %ldb, double %beta, double %dbeta, ptr %C, ptr %dC, i32 %ldc) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_cblas_dgemm, metadata !"enzyme_const", i32 %layout, metadata !"enzyme_const", i32 %ta, metadata !"enzyme_const", i32 %tb, metadata !"enzyme_const", i32 %m, metadata !"enzyme_const", i32 %n, metadata !"enzyme_const", i32 %k, metadata !"enzyme_const", double %alpha, metadata !"enzyme_const", ptr %A, metadata !"enzyme_const", i32 %lda, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", i32 %ldb, metadata !"enzyme_dup", double %beta, double %dbeta, metadata !"enzyme_dup", ptr %C, ptr %dC, metadata !"enzyme_const", i32 %ldc)
  ret void
}

define i32 @f_cublas_dgemm(ptr %handle, i32 %ta, i32 %tb, i32 %m, i32 %n, i32 %k, ptr %alpha, ptr %A, i32 %lda, ptr %B, i32 %ldb, ptr %beta, ptr %C, i32 %ldc) {
entry:
  %r = call i32 @cublasDgemm_v2(ptr %handle, i32 %ta, i32 %tb, i32 %m, i32 %n, i32 %k, ptr %alpha, ptr %A, i32 %lda, ptr %B, i32 %ldb, ptr %beta, ptr %C, i32 %ldc)
  ret i32 %r
}

define void @cublas_gemm_beta(ptr %handle, i32 %ta, i32 %tb, i32 %m, i32 %n, i32 %k, ptr %alpha, ptr %A, i32 %lda, ptr %B, i32 %ldb, ptr %beta, ptr %dbeta, ptr %C, ptr %dC, i32 %ldc) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_cublas_dgemm, metadata !"enzyme_const", ptr %handle, metadata !"enzyme_const", i32 %ta, metadata !"enzyme_const", i32 %tb, metadata !"enzyme_const", i32 %m, metadata !"enzyme_const", i32 %n, metadata !"enzyme_const", i32 %k, metadata !"enzyme_const", ptr %alpha, metadata !"enzyme_const", ptr %A, metadata !"enzyme_const", i32 %lda, metadata !"enzyme_const", ptr %B, metadata !"enzyme_const", i32 %ldb, metadata !"enzyme_dup", ptr %beta, ptr %dbeta, metadata !"enzyme_dup", ptr %C, ptr %dC, metadata !"enzyme_const", i32 %ldc)
  ret void
}

define void @cublas_gemm_beta_A(ptr %handle, i32 %ta, i32 %tb, i32 %m, i32 %n, i32 %k, ptr %alpha, ptr %A, ptr %dA, i32 %lda, ptr %B, i32 %ldb, ptr %beta, ptr %dbeta, ptr %C, ptr %dC, i32 %ldc) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_cublas_dgemm, metadata !"enzyme_const", ptr %handle, metadata !"enzyme_const", i32 %ta, metadata !"enzyme_const", i32 %tb, metadata !"enzyme_const", i32 %m, metadata !"enzyme_const", i32 %n, metadata !"enzyme_const", i32 %k, metadata !"enzyme_const", ptr %alpha, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", i32 %lda, metadata !"enzyme_const", ptr %B, metadata !"enzyme_const", i32 %ldb, metadata !"enzyme_dup", ptr %beta, ptr %dbeta, metadata !"enzyme_dup", ptr %C, ptr %dC, metadata !"enzyme_const", i32 %ldc)
  ret void
}

define void @f_dsymm(ptr %side, ptr %uplo, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %lda, ptr %B, ptr %ldb, ptr %beta, ptr %C, ptr %ldc) {
entry:
  call void @dsymm_64_(ptr %side, ptr %uplo, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %lda, ptr %B, ptr %ldb, ptr %beta, ptr %C, ptr %ldc, i64 1, i64 1)
  ret void
}

define void @symm_beta_A(ptr %side, ptr %uplo, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %dA, ptr %lda, ptr %B, ptr %ldb, ptr %beta, ptr %dbeta, ptr %C, ptr %dC, ptr %ldc) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_dsymm, metadata !"enzyme_const", ptr %side, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %m, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %alpha, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %B, metadata !"enzyme_const", ptr %ldb, metadata !"enzyme_dup", ptr %beta, ptr %dbeta, metadata !"enzyme_dup", ptr %C, ptr %dC, metadata !"enzyme_const", ptr %ldc)
  ret void
}

define void @f_cblas_dsymm(i32 %layout, i32 %side, i32 %uplo, i32 %m, i32 %n, double %alpha, ptr %A, i32 %lda, ptr %B, i32 %ldb, double %beta, ptr %C, i32 %ldc) {
entry:
  call void @cblas_dsymm(i32 %layout, i32 %side, i32 %uplo, i32 %m, i32 %n, double %alpha, ptr %A, i32 %lda, ptr %B, i32 %ldb, double %beta, ptr %C, i32 %ldc)
  ret void
}

define void @cblas_symm_beta_only(i32 %layout, i32 %side, i32 %uplo, i32 %m, i32 %n, double %alpha, ptr %A, i32 %lda, ptr %B, i32 %ldb, double %beta, double %dbeta, ptr %C, ptr %dC, i32 %ldc) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_cblas_dsymm, metadata !"enzyme_const", i32 %layout, metadata !"enzyme_const", i32 %side, metadata !"enzyme_const", i32 %uplo, metadata !"enzyme_const", i32 %m, metadata !"enzyme_const", i32 %n, metadata !"enzyme_const", double %alpha, metadata !"enzyme_const", ptr %A, metadata !"enzyme_const", i32 %lda, metadata !"enzyme_const", ptr %B, metadata !"enzyme_const", i32 %ldb, metadata !"enzyme_dup", double %beta, double %dbeta, metadata !"enzyme_dup", ptr %C, ptr %dC, metadata !"enzyme_const", i32 %ldc)
  ret void
}

; CHECK-LABEL: define void @gemm_beta_only(
; CHECK: call void @[[GEMM_B:fwddiffef_dgemm[^ (]*]](
; CHECK-LABEL: define void @gemm_beta_A(
; CHECK: call void @[[GEMM_BA:fwddiffef_dgemm[^ (]*]](
; CHECK-LABEL: define void @gemm_beta_constC(
; CHECK: call void @[[GEMM_CONSTC:fwddiffef_dgemm[^ (]*]](
; CHECK-LABEL: define void @gemm_vec_beta_A(
; CHECK: call void @[[GEMM_VEC:fwddiffe2f_dgemm[^ (]*]](
; CHECK-LABEL: define void @zgemm_beta_only(
; CHECK: call void @[[ZGEMM_B:fwddiffef_zgemm[^ (]*]](
; CHECK-LABEL: define void @gemm_julia_beta(
; CHECK: call void @[[GEMM_JL:fwddiffef_gemm_julia[^ (]*]](
; CHECK-LABEL: define void @cblas_gemm_beta_B(
; CHECK: call void @[[CBLAS_GEMM:fwddiffef_cblas_dgemm[^ (]*]](
; CHECK-LABEL: define void @cublas_gemm_beta(
; CHECK: call void @[[CUBLAS_GEMM:fwddiffef_cublas_dgemm[^ (]*]](
; CHECK-LABEL: define void @cublas_gemm_beta_A(
; CHECK: call void @[[CUBLAS_GEMM_A:fwddiffef_cublas_dgemm[^ (]*]](
; CHECK-LABEL: define void @symm_beta_A(
; CHECK: call void @[[SYMM_BA:fwddiffef_dsymm[^ (]*]](
; CHECK-LABEL: define void @cblas_symm_beta_only(
; CHECK: call void @[[CBLAS_SYMM:fwddiffef_cblas_dsymm[^ (]*]](

; gemm active beta + C only: 8-arg MatAxpby (scal + axpy), no lascl, then primal.
; CHECK: define internal void @[[GEMM_B]](
; CHECK-NOT: dlascl_64_
; CHECK: call void @dscal_64_(ptr %{{[^,]+}}, ptr %beta, ptr %{{[^,]+}}, ptr %{{[^)]+}})
; CHECK: call void @daxpy_64_(ptr %{{[^,]+}}, ptr %"beta'", ptr %{{[^,]+}}, ptr %{{[^,]+}}, ptr %{{[^,]+}}, ptr %{{[^)]+}})
; CHECK: call void @dgemm_64_(ptr %ta, ptr %tb, ptr %m, ptr %n, ptr %k, ptr %alpha, ptr %A, ptr %lda, ptr %B, ptr %ldb, ptr %beta, ptr %C, ptr %ldc, i64 1, i64 1)
; CHECK-NEXT: ret void

; gemm active beta + A + C: derivative gemm fuses beta * dC, then 7-arg MatAxpby emits axpy only (no scal/lascl).
; CHECK: define internal void @[[GEMM_BA]](
; CHECK-NOT: dscal_64_
; CHECK-NOT: dlascl_64_
; CHECK: call void @dgemm_64_(ptr %ta, ptr %tb, ptr %m, ptr %n, ptr %k, ptr %alpha, ptr %"A'", ptr %lda, ptr %B, ptr %ldb, ptr %beta, ptr %"C'", ptr %ldc, i64 1, i64 1)
; CHECK-NOT: dscal_64_
; CHECK: call void @daxpy_64_(ptr %{{[^,]+}}, ptr %"beta'", ptr %{{[^,]+}}, ptr %{{[^,]+}}, ptr %{{[^,]+}}, ptr %{{[^)]+}})
; CHECK: call void @dgemm_64_(ptr %ta, ptr %tb, ptr %m, ptr %n, ptr %k, ptr %alpha, ptr %A, ptr %lda, ptr %B, ptr %ldb, ptr %beta, ptr %C, ptr %ldc, i64 1, i64 1)
; CHECK-NEXT: ret void

; gemm active beta + const C: only primal emitted.
; CHECK: define internal void @[[GEMM_CONSTC]](
; CHECK-NOT: dscal_64_
; CHECK-NOT: daxpy_64_
; CHECK-NOT: dlascl_64_
; CHECK: call void @dgemm_64_(ptr %ta, ptr %tb, ptr %m, ptr %n, ptr %k, ptr %alpha, ptr %A, ptr %lda, ptr %B, ptr %ldb, ptr %beta, ptr %C, ptr %ldc, i64 1, i64 1)
; CHECK-NEXT: ret void

; gemm vector mode width 2: two lanes of (dgemm_64_(beta) + axpy-only MatAxpby), then primal.
; CHECK: define internal void @[[GEMM_VEC]](
; CHECK-NOT: dscal_64_
; CHECK: call void @dgemm_64_(
; CHECK: call void @daxpy_64_(
; CHECK: call void @dgemm_64_(
; CHECK: call void @daxpy_64_(
; CHECK: call void @dgemm_64_(ptr %ta, ptr %tb, ptr %m, ptr %n, ptr %k, ptr %alpha, ptr %A, ptr %lda, ptr %B, ptr %ldb, ptr %beta, ptr %C, ptr %ldc, i64 1, i64 1)
; CHECK-NEXT: ret void

; complex zgemm beta only: zscal + zaxpy (handles complex beta without zlascl).
; CHECK: define internal void @[[ZGEMM_B]](
; CHECK-NOT: zlascl_64_
; CHECK: call void @zscal_64_(
; CHECK: call void @zaxpy_64_(
; CHECK: call void @zgemm_64_(ptr %ta, ptr %tb, ptr %m, ptr %n, ptr %k, ptr %alpha, ptr %A, ptr %lda, ptr %B, ptr %ldb, ptr %beta, ptr %C, ptr %ldc, i64 1, i64 1)
; CHECK-NEXT: ret void

; Julia renaming preserved for gemm MatAxpby.
; CHECK: define internal void @[[GEMM_JL]](
; CHECK: call void @"ejlstr$dscal_64_$libblastrampoline"(
; CHECK: call void @"ejlstr$daxpy_64_$libblastrampoline"(
; CHECK: call void @"ejlstr$dgemm_64_$libblastrampoline"(
; CHECK-NEXT: ret void

; CBLAS gemm with active beta + B + C: cblas_dgemm(beta), then axpy-only cblas_daxpy (no cblas_dscal).
; CHECK: define internal void @[[CBLAS_GEMM]](
; CHECK-NOT: cblas_dscal
; CHECK: call void @cblas_dgemm(i32 %layout, i32 %ta, i32 %tb, i32 %m, i32 %n, i32 %k, double %alpha, ptr %A, i32 %lda, ptr %"B'", i32 %ldb, double %beta, ptr %"C'", i32 %ldc)
; CHECK: icmp eq i32 %layout, 101
; CHECK-NOT: cblas_dscal
; CHECK: call void @cblas_daxpy(i32 %{{[^,]+}}, double %"beta'", ptr %{{[^,]+}}, i32 1, ptr %{{[^,]+}}, i32 1)
; CHECK: call void @cblas_dgemm(i32 %layout, i32 %ta, i32 %tb, i32 %m, i32 %n, i32 %k, double %alpha, ptr %A, i32 %lda, ptr %B, i32 %ldb, double %beta, ptr %C, i32 %ldc)
; CHECK-NEXT: ret void

; cuBLAS gemm with active beta only: single cublasDgeam(dbeta, C, beta, dC -> dC).
; CHECK: define internal void @[[CUBLAS_GEMM]](
; CHECK-NOT: cublasDscal_v2
; CHECK-NOT: cublasDaxpy_v2
; CHECK: call {{.*}}@cublasDgeam(ptr %handle, i32 0, i32 0, i32 %m, i32 %n, ptr %"beta'", ptr %C, i32 %ldc, ptr %beta, ptr %"C'", i32 %ldc, ptr %"C'", i32 %ldc)
; CHECK: call i32 @cublasDgemm_v2(ptr %handle,
; CHECK-NEXT: ret void

; cuBLAS gemm with active beta + A: derivative cublasDgemm_v2(beta) then 7-arg MatAxpby as cublasDgeam(dbeta, C, 1.0, dC -> dC).
; CHECK: define internal void @[[CUBLAS_GEMM_A]](
; CHECK-NOT: cublasDscal_v2
; CHECK-NOT: cublasDaxpy_v2
; CHECK: call {{.*}}@cublasDgemm_v2(ptr %handle, i32 %ta, i32 %tb, i32 %m, i32 %n, i32 %k, ptr %alpha, ptr %"A'", i32 %lda, ptr %B, i32 %ldb, ptr %beta, ptr %"C'", i32 %ldc)
; CHECK: store double 1.000000e+00, ptr %[[FP_ONE:.+]], align 8
; CHECK: call {{.*}}@cublasDgeam(ptr %handle, i32 0, i32 0, i32 %m, i32 %n, ptr %"beta'", ptr %C, i32 %ldc, ptr %[[FP_ONE]], ptr %"C'", i32 %ldc, ptr %"C'", i32 %ldc)
; CHECK: call i32 @cublasDgemm_v2(ptr %handle,
; CHECK-NEXT: ret void

; symm active beta + A + C: dsymm_64_(beta) then axpy-only MatAxpby (no dscal/dlascl).
; CHECK: define internal void @[[SYMM_BA]](
; CHECK-NOT: dscal_64_
; CHECK-NOT: dlascl_64_
; CHECK: call void @dsymm_64_(ptr %side, ptr %uplo, ptr %m, ptr %n, ptr %alpha, ptr %"A'", ptr %lda, ptr %B, ptr %ldb, ptr %beta, ptr %"C'", ptr %ldc, i64 1, i64 1)
; CHECK-NOT: dscal_64_
; CHECK: call void @daxpy_64_(ptr %{{[^,]+}}, ptr %"beta'", ptr %{{[^,]+}}, ptr %{{[^,]+}}, ptr %{{[^,]+}}, ptr %{{[^)]+}})
; CHECK: call void @dsymm_64_(ptr %side, ptr %uplo, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %lda, ptr %B, ptr %ldb, ptr %beta, ptr %C, ptr %ldc, i64 1, i64 1)
; CHECK-NEXT: ret void

; CBLAS symm active beta only.
; CHECK: define internal void @[[CBLAS_SYMM]](
; CHECK: icmp eq i32 %layout, 101
; CHECK: call void @cblas_dscal(i32 %{{[^,]+}}, double %beta, ptr %{{[^,]+}}, i32 1)
; CHECK: call void @cblas_daxpy(i32 %{{[^,]+}}, double %"beta'", ptr %{{[^,]+}}, i32 1, ptr %{{[^,]+}}, i32 1)
; CHECK: call void @cblas_dsymm(i32 %layout, i32 %side, i32 %uplo, i32 %m, i32 %n, double %alpha, ptr %A, i32 %lda, ptr %B, i32 %ldb, double %beta, ptr %C, i32 %ldc)
; CHECK-NEXT: ret void
