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

; trmm with only B active: a single out-of-place trmm of dB into dC.
; CHECK: define internal void @[[TRMM_B]](
; CHECK-NOT: cudaMalloc
; CHECK-NOT: cublasDgeam
; CHECK: call {{.*}}@cublasDtrmm_v2(ptr %h, i32 %side, i32 %uplo, i32 %trans, i32 %diag, i32 %m, i32 %n, ptr %alpha, ptr %A, i32 %lda, ptr %"B'", i32 %ldb, ptr %"C'", i32 %ldc)
; CHECK-NEXT: call i32 @cublasDtrmm_v2(ptr %h, i32 %side, i32 %uplo, i32 %trans, i32 %diag, i32 %m, i32 %n, ptr %alpha, ptr %A, i32 %lda, ptr %B, i32 %ldb, ptr %C, i32 %ldc)
; CHECK-NEXT: ret void

; trmm with only A active: dC is cleared with a geam, and the product with dA
; is added to it through a temporary on the device.
; CHECK: define internal void @[[TRMM_A]](
; CHECK-NOT: @malloc
; CHECK-NOT: cublasDcopy
; CHECK: call {{.*}}@cublasDgeam(ptr %h, i32 0, i32 0, i32 %m, i32 %n, ptr %{{.+}}, ptr %"C'", i32 %ldc, ptr %{{.+}}, ptr %"C'", i32 %ldc, ptr %"C'", i32 %ldc)
; CHECK: call ptr @__enzyme_cudaMalloc_64(
; CHECK: call {{.*}}@cublasDtrmm_v2(ptr %h, i32 %side, i32 %uplo, i32 %trans, i32 0, i32 %m.eff{{[^,]*}}, i32 %n.eff{{[^,]*}}, ptr %alpha, ptr %{{.+}}, i32 %lda, ptr %{{.+}}, i32 %ldb, ptr %[[TMP_A:.+]], i32 %m.eff{{[^,]*}})
; CHECK: call {{.*}}@cublasDgeam(ptr %h, i32 0, i32 0, i32 %m.eff{{[^,]*}}, i32 %n.eff{{[^,]*}}, ptr %{{.+}}, ptr %[[TMP_A]], i32 %m.eff{{[^,]*}}, ptr %{{.+}}, ptr %[[DC_A:.+]], i32 %ldc, ptr %[[DC_A]], i32 %ldc)
; CHECK: call i32 @cudaFree(ptr %[[TMP_A]])
; CHECK: call i32 @cublasDtrmm_v2(ptr %h, i32 %side, i32 %uplo, i32 %trans, i32 %diag, i32 %m, i32 %n, ptr %alpha, ptr %A, i32 %lda, ptr %B, i32 %ldb, ptr %C, i32 %ldc)
; CHECK-NEXT: ret void

; trmm with alpha, A, and B active: dC = alpha dB + dalpha B with a geam, a
; trmm of dC in place, and the product with dA as above.
; CHECK: define internal void @[[TRMM_ALL]](
; CHECK-NOT: cublasDcopy
; CHECK-NOT: @malloc
; CHECK: call {{.*}}@cublasDgeam(ptr %h, i32 0, i32 0, i32 %m, i32 %n, ptr %"alpha'", ptr %B, i32 %ldb, ptr %alpha, ptr %"B'", i32 %ldb, ptr %"C'", i32 %ldc)
; CHECK: call {{.*}}@cublasDtrmm_v2(ptr %h, i32 %side, i32 %uplo, i32 %trans, i32 %diag, i32 %m, i32 %n, ptr %{{.+}}, ptr %A, i32 %lda, ptr %"C'", i32 %ldc, ptr %"C'", i32 %ldc)
; CHECK: call ptr @__enzyme_cudaMalloc_64(
; CHECK: call {{.*}}@cublasDtrmm_v2(ptr %h, i32 %side, i32 %uplo, i32 %trans, i32 0,
; CHECK: call {{.*}}@cublasDgeam(ptr %h, i32 0, i32 0,
; CHECK: call i32 @cudaFree(
; CHECK: call i32 @cublasDtrmm_v2(ptr %h, i32 %side, i32 %uplo, i32 %trans, i32 %diag, i32 %m, i32 %n, ptr %alpha, ptr %A, i32 %lda, ptr %B, i32 %ldb, ptr %C, i32 %ldc)
; CHECK-NEXT: ret void

; trmm with only C active: dC is cleared with a geam.
; CHECK: define internal void @[[TRMM_C]](
; CHECK-NOT: cudaMalloc
; CHECK: call {{.*}}@cublasDgeam(ptr %h, i32 0, i32 0, i32 %m, i32 %n, ptr %{{.+}}, ptr %"C'", i32 %ldc, ptr %{{.+}}, ptr %"C'", i32 %ldc, ptr %"C'", i32 %ldc)
; CHECK: call i32 @cublasDtrmm_v2(ptr %h, i32 %side, i32 %uplo, i32 %trans, i32 %diag, i32 %m, i32 %n, ptr %alpha, ptr %A, i32 %lda, ptr %B, i32 %ldb, ptr %C, i32 %ldc)
; CHECK-NEXT: ret void

; cublasDtrmm_v2_64 calls cublasDgeam_64, which has no _v2 in its name.
; CHECK: define internal void @[[TRMM64]](
; CHECK: call {{.*}}@cublasDgeam_64(
; CHECK: call {{.*}}@cublasDtrmm_v2_64(
; CHECK: call ptr @__enzyme_cudaMalloc_64(
; CHECK: call {{.*}}@cublasDtrmm_v2_64(
; CHECK: call {{.*}}@cublasDgeam_64(
; CHECK: call i32 @cudaFree(
; CHECK: call i32 @cublasDtrmm_v2_64(
; CHECK-NEXT: ret void

; trmv with A and x active: the copy of x lives on the device.
; CHECK: define internal void @[[TRMV_AX]](
; CHECK-NOT: @malloc
; CHECK: call {{.*}}@cublasDtrmv_v2(ptr %h, i32 %uplo, i32 %trans, i32 %diag, i32 %n, ptr %A, i32 %lda, ptr %"x'", i32 %incx)
; CHECK: call ptr @__enzyme_cudaMalloc_64(
; CHECK: call {{.*}}@cublasDcopy_v2(ptr %h, i32 %n, ptr %x, i32 %incx,
; CHECK: call {{.*}}@cublasDtrmv_v2(ptr %h, i32 %uplo, i32 %trans, i32 0,
; CHECK: call {{.*}}@cublasDaxpy_v2(ptr %h,
; CHECK: call i32 @cudaFree(
; CHECK: call i32 @cublasDtrmv_v2(ptr %h, i32 %uplo, i32 %trans, i32 %diag, i32 %n, ptr %A, i32 %lda, ptr %x, i32 %incx)
; CHECK-NEXT: ret void

; trsm with alpha, A, and B active: dB = alpha dB + dalpha B with a geam before
; the call, then the product with dA through a temporary on the device and the
; solve after it.
; CHECK: define internal void @[[TRSM_ALL]](
; CHECK-NOT: cublasDcopy
; CHECK-NOT: @malloc
; CHECK: call {{.*}}@cublasDgeam(ptr %h, i32 0, i32 0, i32 %m, i32 %n, ptr %"alpha'", ptr %B, i32 %ldb, ptr %alpha, ptr %"B'", i32 %ldb, ptr %"B'", i32 %ldb)
; CHECK: call i32 @cublasDtrsm_v2(ptr %h, i32 %side, i32 %uplo, i32 %trans, i32 %diag, i32 %m, i32 %n, ptr %alpha, ptr %A, i32 %lda, ptr %B, i32 %ldb)
; CHECK: call ptr @__enzyme_cudaMalloc_64(
; CHECK: call {{.*}}@cublasDtrmm_v2(ptr %h, i32 %side, i32 %uplo, i32 %trans, i32 0,
; CHECK: call {{.*}}@cublasDgeam(ptr %h, i32 0, i32 0,
; CHECK: call i32 @cudaFree(
; CHECK: call {{.*}}@cublasDtrsm_v2(ptr %h, i32 %side, i32 %uplo, i32 %trans, i32 %diag, i32 %m, i32 %n, ptr %{{.+}}, ptr %A, i32 %lda, ptr %"B'", i32 %ldb)
; CHECK-NEXT: ret void
