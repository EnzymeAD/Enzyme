; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -enzyme-detect-readthrow=0 -S | FileCheck %s

declare i32 @cublasDtrmm_v2(ptr, i32, i32, i32, i32, i32, i32, ptr, ptr, i32, ptr, i32, ptr, i32)
declare i32 @cublasDtrmm_v2_64(ptr, i32, i32, i32, i32, i64, i64, ptr, ptr, i64, ptr, i64, ptr, i64)
declare i32 @cublasDtrmv_v2(ptr, i32, i32, i32, i32, ptr, i32, ptr, i32)
declare i32 @cublasDtrsm_v2(ptr, i32, i32, i32, i32, i32, i32, ptr, ptr, i32, ptr, i32)

declare void @__enzyme_fwddiff(...)

define void @f_trmm(ptr %h, i32 %side, i32 %uplo, i32 %trans, i32 %diag, i32 %m, i32 %n, ptr %alpha, ptr %A, i32 %lda, ptr %B, i32 %ldb, ptr %C, i32 %ldc) {
entry:
  %st = call i32 @cublasDtrmm_v2(ptr %h, i32 %side, i32 %uplo, i32 %trans, i32 %diag, i32 %m, i32 %n, ptr %alpha, ptr %A, i32 %lda, ptr %B, i32 %ldb, ptr %C, i32 %ldc)
  ret void
}

define void @trmm_B_only(ptr %h, i32 %side, i32 %uplo, i32 %trans, i32 %diag, i32 %m, i32 %n, ptr %alpha, ptr %A, i32 %lda, ptr %B, ptr %dB, i32 %ldb, ptr %C, ptr %dC, i32 %ldc) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_trmm, metadata !"enzyme_const", ptr %h, metadata !"enzyme_const", i32 %side, metadata !"enzyme_const", i32 %uplo, metadata !"enzyme_const", i32 %trans, metadata !"enzyme_const", i32 %diag, metadata !"enzyme_const", i32 %m, metadata !"enzyme_const", i32 %n, metadata !"enzyme_const", ptr %alpha, metadata !"enzyme_const", ptr %A, metadata !"enzyme_const", i32 %lda, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", i32 %ldb, metadata !"enzyme_dup", ptr %C, ptr %dC, metadata !"enzyme_const", i32 %ldc)
  ret void
}

define void @trmm_A_only(ptr %h, i32 %side, i32 %uplo, i32 %trans, i32 %diag, i32 %m, i32 %n, ptr %alpha, ptr %A, ptr %dA, i32 %lda, ptr %B, i32 %ldb, ptr %C, ptr %dC, i32 %ldc) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_trmm, metadata !"enzyme_const", ptr %h, metadata !"enzyme_const", i32 %side, metadata !"enzyme_const", i32 %uplo, metadata !"enzyme_const", i32 %trans, metadata !"enzyme_const", i32 %diag, metadata !"enzyme_const", i32 %m, metadata !"enzyme_const", i32 %n, metadata !"enzyme_const", ptr %alpha, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", i32 %lda, metadata !"enzyme_const", ptr %B, metadata !"enzyme_const", i32 %ldb, metadata !"enzyme_dup", ptr %C, ptr %dC, metadata !"enzyme_const", i32 %ldc)
  ret void
}

define void @trmm_alpha_AB(ptr %h, i32 %side, i32 %uplo, i32 %trans, i32 %diag, i32 %m, i32 %n, ptr %alpha, ptr %dalpha, ptr %A, ptr %dA, i32 %lda, ptr %B, ptr %dB, i32 %ldb, ptr %C, ptr %dC, i32 %ldc) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_trmm, metadata !"enzyme_const", ptr %h, metadata !"enzyme_const", i32 %side, metadata !"enzyme_const", i32 %uplo, metadata !"enzyme_const", i32 %trans, metadata !"enzyme_const", i32 %diag, metadata !"enzyme_const", i32 %m, metadata !"enzyme_const", i32 %n, metadata !"enzyme_dup", ptr %alpha, ptr %dalpha, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", i32 %lda, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", i32 %ldb, metadata !"enzyme_dup", ptr %C, ptr %dC, metadata !"enzyme_const", i32 %ldc)
  ret void
}

define void @trmm_C_only(ptr %h, i32 %side, i32 %uplo, i32 %trans, i32 %diag, i32 %m, i32 %n, ptr %alpha, ptr %A, i32 %lda, ptr %B, i32 %ldb, ptr %C, ptr %dC, i32 %ldc) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_trmm, metadata !"enzyme_const", ptr %h, metadata !"enzyme_const", i32 %side, metadata !"enzyme_const", i32 %uplo, metadata !"enzyme_const", i32 %trans, metadata !"enzyme_const", i32 %diag, metadata !"enzyme_const", i32 %m, metadata !"enzyme_const", i32 %n, metadata !"enzyme_const", ptr %alpha, metadata !"enzyme_const", ptr %A, metadata !"enzyme_const", i32 %lda, metadata !"enzyme_const", ptr %B, metadata !"enzyme_const", i32 %ldb, metadata !"enzyme_dup", ptr %C, ptr %dC, metadata !"enzyme_const", i32 %ldc)
  ret void
}

define void @f_trmm64(ptr %h, i32 %side, i32 %uplo, i32 %trans, i32 %diag, i64 %m, i64 %n, ptr %alpha, ptr %A, i64 %lda, ptr %B, i64 %ldb, ptr %C, i64 %ldc) {
entry:
  %st = call i32 @cublasDtrmm_v2_64(ptr %h, i32 %side, i32 %uplo, i32 %trans, i32 %diag, i64 %m, i64 %n, ptr %alpha, ptr %A, i64 %lda, ptr %B, i64 %ldb, ptr %C, i64 %ldc)
  ret void
}

define void @trmm64_alpha_AB(ptr %h, i32 %side, i32 %uplo, i32 %trans, i32 %diag, i64 %m, i64 %n, ptr %alpha, ptr %dalpha, ptr %A, ptr %dA, i64 %lda, ptr %B, ptr %dB, i64 %ldb, ptr %C, ptr %dC, i64 %ldc) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_trmm64, metadata !"enzyme_const", ptr %h, metadata !"enzyme_const", i32 %side, metadata !"enzyme_const", i32 %uplo, metadata !"enzyme_const", i32 %trans, metadata !"enzyme_const", i32 %diag, metadata !"enzyme_const", i64 %m, metadata !"enzyme_const", i64 %n, metadata !"enzyme_dup", ptr %alpha, ptr %dalpha, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", i64 %lda, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", i64 %ldb, metadata !"enzyme_dup", ptr %C, ptr %dC, metadata !"enzyme_const", i64 %ldc)
  ret void
}

define void @f_trmv(ptr %h, i32 %uplo, i32 %trans, i32 %diag, i32 %n, ptr %A, i32 %lda, ptr %x, i32 %incx) {
entry:
  %st = call i32 @cublasDtrmv_v2(ptr %h, i32 %uplo, i32 %trans, i32 %diag, i32 %n, ptr %A, i32 %lda, ptr %x, i32 %incx)
  ret void
}

define void @trmv_Ax(ptr %h, i32 %uplo, i32 %trans, i32 %diag, i32 %n, ptr %A, ptr %dA, i32 %lda, ptr %x, ptr %dx, i32 %incx) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_trmv, metadata !"enzyme_const", ptr %h, metadata !"enzyme_const", i32 %uplo, metadata !"enzyme_const", i32 %trans, metadata !"enzyme_const", i32 %diag, metadata !"enzyme_const", i32 %n, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", i32 %lda, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i32 %incx)
  ret void
}

define void @f_trsm(ptr %h, i32 %side, i32 %uplo, i32 %trans, i32 %diag, i32 %m, i32 %n, ptr %alpha, ptr %A, i32 %lda, ptr %B, i32 %ldb) {
entry:
  %st = call i32 @cublasDtrsm_v2(ptr %h, i32 %side, i32 %uplo, i32 %trans, i32 %diag, i32 %m, i32 %n, ptr %alpha, ptr %A, i32 %lda, ptr %B, i32 %ldb)
  ret void
}

define void @trsm_alpha_AB(ptr %h, i32 %side, i32 %uplo, i32 %trans, i32 %diag, i32 %m, i32 %n, ptr %alpha, ptr %dalpha, ptr %A, ptr %dA, i32 %lda, ptr %B, ptr %dB, i32 %ldb) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_trsm, metadata !"enzyme_const", ptr %h, metadata !"enzyme_const", i32 %side, metadata !"enzyme_const", i32 %uplo, metadata !"enzyme_const", i32 %trans, metadata !"enzyme_const", i32 %diag, metadata !"enzyme_const", i32 %m, metadata !"enzyme_const", i32 %n, metadata !"enzyme_dup", ptr %alpha, ptr %dalpha, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", i32 %lda, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", i32 %ldb)
  ret void
}

; CHECK-LABEL: define void @trmm_B_only(
; CHECK: call void @[[TRMM_B:fwddiffef_trmm[^ (]*]](

; CHECK-LABEL: define void @trmm_A_only(
; CHECK: call void @[[TRMM_A:fwddiffef_trmm[^ (]*]](

; CHECK-LABEL: define void @trmm_alpha_AB(
; CHECK: call void @[[TRMM_ALL:fwddiffef_trmm[^ (]*]](

; CHECK-LABEL: define void @trmm_C_only(
; CHECK: call void @[[TRMM_C:fwddiffef_trmm[^ (]*]](

; CHECK-LABEL: define void @trmm64_alpha_AB(
; CHECK: call void @[[TRMM64:fwddiffef_trmm64[^ (]*]](

; CHECK-LABEL: define void @trmv_Ax(
; CHECK: call void @[[TRMV_AX:fwddiffef_trmv[^ (]*]](

; CHECK-LABEL: define void @trsm_alpha_AB(
; CHECK: call void @[[TRSM_ALL:fwddiffef_trsm[^ (]*]](

; trmm_oop active B only: single out-of-place cublasDtrmm_v2, no geam, no cudaMalloc.
; CHECK: define internal void @[[TRMM_B]](
; CHECK-NOT: cudaMalloc
; CHECK-NOT: cublasDgeam
; CHECK: call i32 @cublasDtrmm_v2(ptr %h, i32 %side, i32 %uplo, i32 %trans, i32 %diag, i32 %m, i32 %n, ptr %alpha, ptr %A, i32 %lda, ptr %"B'", i32 %ldb, ptr %"C'", i32 %ldc)
; CHECK-NEXT: call i32 @cublasDtrmm_v2(ptr %h, i32 %side, i32 %uplo, i32 %trans, i32 %diag, i32 %m, i32 %n, ptr %alpha, ptr %A, i32 %lda, ptr %B, i32 %ldb, ptr %C, i32 %ldc)
; CHECK-NEXT: ret void

; trmm_oop active A only: zero cudaMalloc, direct out-of-place cublasDtrmm_v2 into dC (+ optional boundary zero geam for diag=='U').
; CHECK: define internal void @[[TRMM_A]](
; CHECK-NOT: cudaMalloc
; CHECK-NOT: cublasDcopy
; CHECK: call i32 @cublasDgeam(ptr %h, i32 0, i32 0,
; CHECK: call i32 @cublasDtrmm_v2(ptr %h, i32 %side, i32 %uplo, i32 %trans, i32 0,
; CHECK: call i32 @cublasDtrmm_v2(ptr %h, i32 %side, i32 %uplo, i32 %trans, i32 %diag, i32 %m, i32 %n, ptr %alpha, ptr %A, i32 %lda, ptr %B, i32 %ldb, ptr %C, i32 %ldc)
; CHECK-NEXT: ret void

; trmm_oop active alpha + A + B: 1 geam + 1 trmm + device cudaMalloc + 1 out-of-place trmm (no copy!) + 1 geam + cudaFree + primal.
; CHECK: define internal void @[[TRMM_ALL]](
; CHECK-NOT: cublasDcopy
; CHECK-NOT: @malloc
; CHECK: call i32 @cublasDgeam(ptr %h, i32 0, i32 0, i32 %m, i32 %n, ptr %"alpha'", ptr %B, i32 %ldb, ptr %alpha, ptr %"B'", i32 %ldb, ptr %"C'", i32 %ldc)
; CHECK: call i32 @cublasDtrmm_v2(ptr %h, i32 %side, i32 %uplo, i32 %trans, i32 %diag, i32 %m, i32 %n, ptr %{{.+}}, ptr %A, i32 %lda, ptr %"C'", i32 %ldc, ptr %"C'", i32 %ldc)
; CHECK: call i32 @cudaMalloc(
; CHECK: call i32 @cublasDtrmm_v2(ptr %h, i32 %side, i32 %uplo, i32 %trans, i32 0,
; CHECK: call i32 @cublasDgeam(ptr %h, i32 0, i32 0,
; CHECK: call i32 @cudaFree(
; CHECK: call i32 @cublasDtrmm_v2(ptr %h, i32 %side, i32 %uplo, i32 %trans, i32 %diag, i32 %m, i32 %n, ptr %alpha, ptr %A, i32 %lda, ptr %B, i32 %ldb, ptr %C, i32 %ldc)
; CHECK-NEXT: ret void

; trmm_oop active C only (all inputs const): 1 geam zeroing dC.
; CHECK: define internal void @[[TRMM_C]](
; CHECK-NOT: cudaMalloc
; CHECK: call i32 @cublasDgeam(ptr %h, i32 0, i32 0, i32 %m, i32 %n, ptr %{{.+}}, ptr %"C'", i32 %ldc, ptr %{{.+}}, ptr %"C'", i32 %ldc, ptr %"C'", i32 %ldc)
; CHECK: call i32 @cublasDtrmm_v2(ptr %h, i32 %side, i32 %uplo, i32 %trans, i32 %diag, i32 %m, i32 %n, ptr %alpha, ptr %A, i32 %lda, ptr %B, i32 %ldb, ptr %C, i32 %ldc)
; CHECK-NEXT: ret void

; ILP64 cublasDtrmm_v2_64 emits cublasDgeam_64 (no _v2) and cublasDtrmm_v2_64.
; CHECK: define internal void @[[TRMM64]](
; CHECK: call i32 @cublasDgeam_64(
; CHECK: call i32 @cublasDtrmm_v2_64(
; CHECK: call i32 @cudaMalloc(
; CHECK: call i32 @cublasDtrmm_v2_64(
; CHECK: call i32 @cublasDgeam_64(
; CHECK: call i32 @cudaFree(
; CHECK: call i32 @cublasDtrmm_v2_64(
; CHECK-NEXT: ret void

; cublasDtrmv_v2 uses cudaMalloc/cudaFree and cublasDcopy_v2/cublasDtrmv_v2/cublasDaxpy_v2.
; CHECK: define internal void @[[TRMV_AX]](
; CHECK-NOT: @malloc
; CHECK: call i32 @cublasDtrmv_v2(ptr %h, i32 %uplo, i32 %trans, i32 %diag, i32 %n, ptr %A, i32 %lda, ptr %"x'", i32 %incx)
; CHECK: call i32 @cudaMalloc(
; CHECK: call i32 @cublasDcopy_v2(ptr %h, i32 %n, ptr %x, i32 %incx,
; CHECK: call i32 @cublasDtrmv_v2(ptr %h, i32 %uplo, i32 %trans, i32 0,
; CHECK: call i32 @cublasDaxpy_v2(ptr %h,
; CHECK: call i32 @cudaFree(
; CHECK: call i32 @cublasDtrmv_v2(ptr %h, i32 %uplo, i32 %trans, i32 %diag, i32 %n, ptr %A, i32 %lda, ptr %x, i32 %incx)
; CHECK-NEXT: ret void

; cublasDtrsm_v2: 1 geam before primal, primal cublasDtrsm_v2, device cudaMalloc + out-of-place cublasDtrmm_v2 + 1 geam + cudaFree + cublasDtrsm_v2.
; CHECK: define internal void @[[TRSM_ALL]](
; CHECK-NOT: cublasDcopy
; CHECK-NOT: @malloc
; CHECK: call i32 @cublasDgeam(ptr %h, i32 0, i32 0, i32 %m, i32 %n, ptr %"alpha'", ptr %B, i32 %ldb, ptr %alpha, ptr %"B'", i32 %ldb, ptr %"B'", i32 %ldb)
; CHECK: call i32 @cublasDtrsm_v2(ptr %h, i32 %side, i32 %uplo, i32 %trans, i32 %diag, i32 %m, i32 %n, ptr %alpha, ptr %A, i32 %lda, ptr %B, i32 %ldb)
; CHECK: call i32 @cudaMalloc(
; CHECK: call i32 @cublasDtrmm_v2(ptr %h, i32 %side, i32 %uplo, i32 %trans, i32 0,
; CHECK: call i32 @cublasDgeam(ptr %h, i32 0, i32 0,
; CHECK: call i32 @cudaFree(
; CHECK: call i32 @cublasDtrsm_v2(ptr %h, i32 %side, i32 %uplo, i32 %trans, i32 %diag, i32 %m, i32 %n, ptr %{{.+}}, ptr %A, i32 %lda, ptr %"B'", i32 %ldb)
; CHECK-NEXT: ret void
