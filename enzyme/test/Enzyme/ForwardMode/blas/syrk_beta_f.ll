; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -enzyme-detect-readthrow=0 -S | FileCheck %s

declare void @dsyrk_64_(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, i64, i64)
declare void @zsyrk_64_(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, i64, i64)
declare void @"ejlstr$dsyrk_64_$libblastrampoline"(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, i64, i64) "enzyme_math"="dsyrk_64_"
declare void @cblas_dsyrk(i32, i32, i32, i32, i32, double, ptr, i32, double, ptr, i32)
declare i32 @cublasDsyrk_v2(ptr, i32, i32, i32, i32, ptr, ptr, i32, ptr, ptr, i32)
declare void @__enzyme_fwddiff(...)

define void @f_dsyrk(ptr %uplo, ptr %trans, ptr %n, ptr %k, ptr %alpha, ptr %A, ptr %lda, ptr %beta, ptr %C, ptr %ldc) {
entry:
  call void @dsyrk_64_(ptr %uplo, ptr %trans, ptr %n, ptr %k, ptr %alpha, ptr %A, ptr %lda, ptr %beta, ptr %C, ptr %ldc, i64 1, i64 1)
  ret void
}

define void @syrk_beta_only(ptr %uplo, ptr %trans, ptr %n, ptr %k, ptr %alpha, ptr %A, ptr %lda, ptr %beta, ptr %dbeta, ptr %C, ptr %dC, ptr %ldc) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_dsyrk, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %trans, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %k, metadata !"enzyme_const", ptr %alpha, metadata !"enzyme_const", ptr %A, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_dup", ptr %beta, ptr %dbeta, metadata !"enzyme_dup", ptr %C, ptr %dC, metadata !"enzyme_const", ptr %ldc)
  ret void
}

define void @syrk_beta_A(ptr %uplo, ptr %trans, ptr %n, ptr %k, ptr %alpha, ptr %A, ptr %dA, ptr %lda, ptr %beta, ptr %dbeta, ptr %C, ptr %dC, ptr %ldc) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_dsyrk, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %trans, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %k, metadata !"enzyme_const", ptr %alpha, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_dup", ptr %beta, ptr %dbeta, metadata !"enzyme_dup", ptr %C, ptr %dC, metadata !"enzyme_const", ptr %ldc)
  ret void
}

define void @syrk_beta_constC(ptr %uplo, ptr %trans, ptr %n, ptr %k, ptr %alpha, ptr %A, ptr %lda, ptr %beta, ptr %dbeta, ptr %C, ptr %ldc) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_dsyrk, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %trans, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %k, metadata !"enzyme_const", ptr %alpha, metadata !"enzyme_const", ptr %A, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_dup", ptr %beta, ptr %dbeta, metadata !"enzyme_const", ptr %C, metadata !"enzyme_const", ptr %ldc)
  ret void
}

define void @syrk_C_only(ptr %uplo, ptr %trans, ptr %n, ptr %k, ptr %alpha, ptr %A, ptr %lda, ptr %beta, ptr %C, ptr %dC, ptr %ldc) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_dsyrk, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %trans, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %k, metadata !"enzyme_const", ptr %alpha, metadata !"enzyme_const", ptr %A, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %beta, metadata !"enzyme_dup", ptr %C, ptr %dC, metadata !"enzyme_const", ptr %ldc)
  ret void
}

define void @syrk_vec_beta_A(ptr %uplo, ptr %trans, ptr %n, ptr %k, ptr %alpha, ptr %A, ptr %dA0, ptr %dA1, ptr %lda, ptr %beta, ptr %dbeta0, ptr %dbeta1, ptr %C, ptr %dC0, ptr %dC1, ptr %ldc) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_dsyrk, metadata !"enzyme_width", i64 2, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %trans, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %k, metadata !"enzyme_const", ptr %alpha, metadata !"enzyme_dup", ptr %A, ptr %dA0, ptr %dA1, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_dup", ptr %beta, ptr %dbeta0, ptr %dbeta1, metadata !"enzyme_dup", ptr %C, ptr %dC0, ptr %dC1, metadata !"enzyme_const", ptr %ldc)
  ret void
}

define void @f_zsyrk(ptr %uplo, ptr %trans, ptr %n, ptr %k, ptr %alpha, ptr %A, ptr %lda, ptr %beta, ptr %C, ptr %ldc) {
entry:
  call void @zsyrk_64_(ptr %uplo, ptr %trans, ptr %n, ptr %k, ptr %alpha, ptr %A, ptr %lda, ptr %beta, ptr %C, ptr %ldc, i64 1, i64 1)
  ret void
}

define void @zsyrk_beta_only(ptr %uplo, ptr %trans, ptr %n, ptr %k, ptr %alpha, ptr %A, ptr %lda, ptr %beta, ptr %dbeta, ptr %C, ptr %dC, ptr %ldc) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_zsyrk, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %trans, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %k, metadata !"enzyme_const", ptr %alpha, metadata !"enzyme_const", ptr %A, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_dup", ptr %beta, ptr %dbeta, metadata !"enzyme_dup", ptr %C, ptr %dC, metadata !"enzyme_const", ptr %ldc)
  ret void
}

define void @f_syrk_julia(ptr %uplo, ptr %trans, ptr %n, ptr %k, ptr %alpha, ptr %A, ptr %lda, ptr %beta, ptr %C, ptr %ldc) {
entry:
  call void @"ejlstr$dsyrk_64_$libblastrampoline"(ptr %uplo, ptr %trans, ptr %n, ptr %k, ptr %alpha, ptr %A, ptr %lda, ptr %beta, ptr %C, ptr %ldc, i64 1, i64 1)
  ret void
}

define void @syrk_julia_beta(ptr %uplo, ptr %trans, ptr %n, ptr %k, ptr %alpha, ptr %A, ptr %lda, ptr %beta, ptr %dbeta, ptr %C, ptr %dC, ptr %ldc) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_syrk_julia, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %trans, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %k, metadata !"enzyme_const", ptr %alpha, metadata !"enzyme_const", ptr %A, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_dup", ptr %beta, ptr %dbeta, metadata !"enzyme_dup", ptr %C, ptr %dC, metadata !"enzyme_const", ptr %ldc)
  ret void
}

define void @f_cblas_dsyrk(i32 %layout, i32 %uplo, i32 %trans, i32 %n, i32 %k, double %alpha, ptr %A, i32 %lda, double %beta, ptr %C, i32 %ldc) {
entry:
  call void @cblas_dsyrk(i32 %layout, i32 %uplo, i32 %trans, i32 %n, i32 %k, double %alpha, ptr %A, i32 %lda, double %beta, ptr %C, i32 %ldc)
  ret void
}

define void @cblas_syrk_beta(i32 %layout, i32 %uplo, i32 %trans, i32 %n, i32 %k, double %alpha, ptr %A, i32 %lda, double %beta, double %dbeta, ptr %C, ptr %dC, i32 %ldc) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_cblas_dsyrk, metadata !"enzyme_const", i32 %layout, metadata !"enzyme_const", i32 %uplo, metadata !"enzyme_const", i32 %trans, metadata !"enzyme_const", i32 %n, metadata !"enzyme_const", i32 %k, metadata !"enzyme_const", double %alpha, metadata !"enzyme_const", ptr %A, metadata !"enzyme_const", i32 %lda, metadata !"enzyme_dup", double %beta, double %dbeta, metadata !"enzyme_dup", ptr %C, ptr %dC, metadata !"enzyme_const", i32 %ldc)
  ret void
}

define i32 @f_cublas_dsyrk(ptr %handle, i32 %uplo, i32 %trans, i32 %n, i32 %k, ptr %alpha, ptr %A, i32 %lda, ptr %beta, ptr %C, i32 %ldc) {
entry:
  %r = call i32 @cublasDsyrk_v2(ptr %handle, i32 %uplo, i32 %trans, i32 %n, i32 %k, ptr %alpha, ptr %A, i32 %lda, ptr %beta, ptr %C, i32 %ldc)
  ret i32 %r
}

define void @cublas_syrk_beta(ptr %handle, i32 %uplo, i32 %trans, i32 %n, i32 %k, ptr %alpha, ptr %A, i32 %lda, ptr %beta, ptr %dbeta, ptr %C, ptr %dC, i32 %ldc) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_cublas_dsyrk, metadata !"enzyme_const", ptr %handle, metadata !"enzyme_const", i32 %uplo, metadata !"enzyme_const", i32 %trans, metadata !"enzyme_const", i32 %n, metadata !"enzyme_const", i32 %k, metadata !"enzyme_const", ptr %alpha, metadata !"enzyme_const", ptr %A, metadata !"enzyme_const", i32 %lda, metadata !"enzyme_dup", ptr %beta, ptr %dbeta, metadata !"enzyme_dup", ptr %C, ptr %dC, metadata !"enzyme_const", i32 %ldc)
  ret void
}

; CHECK-LABEL: define void @syrk_beta_only(
; CHECK: call void @[[SYRK_B:fwddiffef_dsyrk[^ (]*]](
; CHECK-LABEL: define void @syrk_beta_A(
; CHECK: call void @[[SYRK_BA:fwddiffef_dsyrk[^ (]*]](
; CHECK-LABEL: define void @syrk_beta_constC(
; CHECK: call void @[[SYRK_CONSTC:fwddiffef_dsyrk[^ (]*]](
; CHECK-LABEL: define void @syrk_C_only(
; CHECK: call void @[[SYRK_C:fwddiffef_dsyrk[^ (]*]](
; CHECK-LABEL: define void @syrk_vec_beta_A(
; CHECK: call void @[[SYRK_VEC:fwddiffe2f_dsyrk[^ (]*]](
; CHECK-LABEL: define void @zsyrk_beta_only(
; CHECK: call void @[[ZSYRK_B:fwddiffef_zsyrk[^ (]*]](
; CHECK-LABEL: define void @syrk_julia_beta(
; CHECK: call void @[[SYRK_JL:fwddiffef_syrk_julia[^ (]*]](
; CHECK-LABEL: define void @cblas_syrk_beta(
; CHECK: call void @[[CBLAS_SYRK:fwddiffef_cblas_dsyrk[^ (]*]](
; CHECK-LABEL: define void @cublas_syrk_beta(
; CHECK: call void @[[CUBLAS_SYRK:fwddiffef_cublas_dsyrk[^ (]*]](

; syrk active beta + C only: 8-arg TriMatAxpby (scal + axpy), no lascl.
; CHECK: define internal void @[[SYRK_B]](
; CHECK-NOT: dlascl_64_
; CHECK: call void @dscal_64_(ptr %{{[^,]+}}, ptr %beta, ptr %{{[^,]+}}, ptr %{{[^)]+}})
; CHECK: call void @daxpy_64_(ptr %{{[^,]+}}, ptr %"beta'", ptr %{{[^,]+}}, ptr %{{[^,]+}}, ptr %{{[^,]+}}, ptr %{{[^)]+}})
; CHECK: call void @dsyrk_64_(ptr %uplo, ptr %trans, ptr %n, ptr %k, ptr %alpha, ptr %A, ptr %lda, ptr %beta, ptr %C, ptr %ldc, i64 1, i64 1)
; CHECK-NEXT: ret void

; syrk active beta + A + C: dsyr2k_64_(beta) fuses beta * dC, then 7-arg TriMatAxpby emits axpy only (no scal/lascl).
; CHECK: define internal void @[[SYRK_BA]](
; CHECK-NOT: dscal_64_
; CHECK-NOT: dlascl_64_
; CHECK: call void @dsyr2k_64_(ptr %uplo, ptr %trans, ptr %n, ptr %k, ptr %alpha, ptr %A, ptr %lda, ptr %"A'", ptr %lda, ptr %beta, ptr %"C'", ptr %ldc, i64 1, i64 1)
; CHECK-NOT: dscal_64_
; CHECK: call void @daxpy_64_(ptr %{{[^,]+}}, ptr %"beta'", ptr %{{[^,]+}}, ptr %{{[^,]+}}, ptr %{{[^,]+}}, ptr %{{[^)]+}})
; CHECK: call void @dsyrk_64_(ptr %uplo, ptr %trans, ptr %n, ptr %k, ptr %alpha, ptr %A, ptr %lda, ptr %beta, ptr %C, ptr %ldc, i64 1, i64 1)
; CHECK-NEXT: ret void

; syrk active beta + const C: only primal emitted.
; CHECK: define internal void @[[SYRK_CONSTC]](
; CHECK-NOT: dscal_64_
; CHECK-NOT: daxpy_64_
; CHECK-NOT: dlascl_64_
; CHECK: call void @dsyrk_64_(ptr %uplo, ptr %trans, ptr %n, ptr %k, ptr %alpha, ptr %A, ptr %lda, ptr %beta, ptr %C, ptr %ldc, i64 1, i64 1)
; CHECK-NEXT: ret void

; syrk active C only: dC is scaled by beta, and cleared without being read if
; beta is zero so that NaNs in dC are not propagated (no scal/lascl).
; CHECK: define internal void @[[SYRK_C]](
; CHECK-NOT: dlascl_64_
; CHECK: %[[BETA:.+]] = load double, ptr %beta
; CHECK: %[[BZERO:.+]] = fcmp oeq double %[[BETA]], 0.000000e+00
; CHECK: br i1 %[[BZERO]], label %beta.zero.i, label %beta.nonzero.i
; CHECK: fcmp oeq double %[[BETA]], 1.000000e+00
; CHECK: zero.i:
; CHECK-NOT: dscal_64_
; CHECK: call void @llvm.memset.p0.i64(ptr %{{[^,]+}}, i8 0, i64 %{{[^,]+}}, i1 false)
; CHECK: loop.i:
; CHECK: call void @dscal_64_(ptr %{{[^,]+}}, ptr %beta, ptr %{{[^,]+}}, ptr %{{[^)]+}})
; CHECK-NOT: daxpy_64_
; CHECK: call void @dsyrk_64_(ptr %uplo, ptr %trans, ptr %n, ptr %k, ptr %alpha, ptr %A, ptr %lda, ptr %beta, ptr %C, ptr %ldc, i64 1, i64 1)
; CHECK-NEXT: ret void

; syrk vector mode width 2: two lanes of (dsyr2k_64_(beta) + axpy-only TriMatAxpby), then primal.
; CHECK: define internal void @[[SYRK_VEC]](
; CHECK-NOT: dscal_64_
; CHECK: call void @dsyr2k_64_(
; CHECK: call void @daxpy_64_(
; CHECK: call void @dsyr2k_64_(
; CHECK: call void @daxpy_64_(
; CHECK: call void @dsyrk_64_(ptr %uplo, ptr %trans, ptr %n, ptr %k, ptr %alpha, ptr %A, ptr %lda, ptr %beta, ptr %C, ptr %ldc, i64 1, i64 1)
; CHECK-NEXT: ret void

; complex zsyrk beta only: zscal + zaxpy (handles complex beta without zlascl).
; CHECK: define internal void @[[ZSYRK_B]](
; CHECK-NOT: zlascl_64_
; CHECK: call void @zscal_64_(
; CHECK: call void @zaxpy_64_(
; CHECK: call void @zsyrk_64_(ptr %uplo, ptr %trans, ptr %n, ptr %k, ptr %alpha, ptr %A, ptr %lda, ptr %beta, ptr %C, ptr %ldc, i64 1, i64 1)
; CHECK-NEXT: ret void

; Julia renaming preserved for syrk TriMatAxpby.
; CHECK: define internal void @[[SYRK_JL]](
; CHECK: call void @"ejlstr$dscal_64_$libblastrampoline"(
; CHECK: call void @"ejlstr$daxpy_64_$libblastrampoline"(
; CHECK: call void @"ejlstr$dsyrk_64_$libblastrampoline"(
; CHECK-NEXT: ret void

; CBLAS syrk active beta only: row-major xor lower, triangular cblas_dscal + cblas_daxpy.
; CHECK: define internal void @[[CBLAS_SYRK]](
; CHECK: icmp eq i32 %layout, 101
; CHECK: call void @cblas_dscal(i32 %{{[^,]+}}, double %beta, ptr %{{[^,]+}}, i32 1)
; CHECK: call void @cblas_daxpy(i32 %{{[^,]+}}, double %"beta'", ptr %{{[^,]+}}, i32 1, ptr %{{[^,]+}}, i32 1)
; CHECK: call void @cblas_dsyrk(i32 %layout, i32 %uplo, i32 %trans, i32 %n, i32 %k, double %alpha, ptr %A, i32 %lda, double %beta, ptr %C, i32 %ldc)
; CHECK-NEXT: ret void

; cuBLAS syrk active beta only: fuses beta * dC + dbeta * C via cublasDgeam.
; CHECK: define internal void @[[CUBLAS_SYRK]](
; CHECK: icmp eq i32 %uplo, 0
; CHECK-NOT: cublasDscal_v2
; CHECK-NOT: cublasDaxpy_v2
; CHECK: call {{.*}}@cublasDgeam(ptr %handle, i32 0, i32 0, i32 %{{[^,]+}}, i32 1, ptr %"beta'", ptr %{{[^,]+}}, i32 %{{[^,]+}}, ptr %beta, ptr %{{[^,]+}}, i32 %{{[^,]+}}, ptr %{{[^,]+}}, i32 %{{[^)]+}})
; CHECK: call i32 @cublasDsyrk_v2(ptr %handle,
; CHECK-NEXT: ret void
