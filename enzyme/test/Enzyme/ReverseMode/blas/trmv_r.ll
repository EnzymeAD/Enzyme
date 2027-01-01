; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -enzyme-detect-readthrow=0 -S | FileCheck %s

declare void @dtrmv_64_(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, i64, i64, i64)
declare void @cblas_dtrmv(i32, i32, i32, i32, i32, ptr, i32, ptr, i32)
declare i32 @cublasDtrmv_v2(ptr, i32, i32, i32, i32, ptr, i32, ptr, i32)

define void @f_real(ptr %uplo, ptr %trans, ptr %diag, ptr %n, ptr %A, ptr %lda, ptr %x, ptr %incx) {
entry:
  call void @dtrmv_64_(ptr %uplo, ptr %trans, ptr %diag, ptr %n, ptr %A, ptr %lda, ptr %x, ptr %incx, i64 1, i64 1, i64 1)
  ret void
}

define void @f_cblas(i32 %layout, i32 %uplo, i32 %trans, i32 %diag, i32 %n, ptr %A, i32 %lda, ptr %x, i32 %incx) {
entry:
  call void @cblas_dtrmv(i32 %layout, i32 %uplo, i32 %trans, i32 %diag, i32 %n, ptr %A, i32 %lda, ptr %x, i32 %incx)
  ret void
}

define void @f_cublas(ptr %h, i32 %uplo, i32 %trans, i32 %diag, i32 %n, ptr %A, i32 %lda, ptr %x, i32 %incx) {
entry:
  %st = call i32 @cublasDtrmv_v2(ptr %h, i32 %uplo, i32 %trans, i32 %diag, i32 %n, ptr %A, i32 %lda, ptr %x, i32 %incx)
  ret void
}

declare void @__enzyme_autodiff(...)

define void @active_real(ptr %uplo, ptr %trans, ptr %diag, ptr %n, ptr %A, ptr %dA, ptr %lda, ptr %x, ptr %dx, ptr %incx) {
  call void (...) @__enzyme_autodiff(ptr @f_real, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %trans, metadata !"enzyme_const", ptr %diag, metadata !"enzyme_const", ptr %n, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %incx)
  ret void
}

define void @active_cblas(i32 %layout, i32 %uplo, i32 %trans, i32 %diag, i32 %n, ptr %A, ptr %dA, i32 %lda, ptr %x, ptr %dx, i32 %incx) {
  call void (...) @__enzyme_autodiff(ptr @f_cblas, metadata !"enzyme_const", i32 %layout, metadata !"enzyme_const", i32 %uplo, metadata !"enzyme_const", i32 %trans, metadata !"enzyme_const", i32 %diag, metadata !"enzyme_const", i32 %n, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", i32 %lda, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i32 %incx)
  ret void
}

define void @active_cublas(ptr %h, i32 %uplo, i32 %trans, i32 %diag, i32 %n, ptr %A, ptr %dA, i32 %lda, ptr %x, ptr %dx, i32 %incx) {
  call void (...) @__enzyme_autodiff(ptr @f_cublas, metadata !"enzyme_const", ptr %h, metadata !"enzyme_const", i32 %uplo, metadata !"enzyme_const", i32 %trans, metadata !"enzyme_const", i32 %diag, metadata !"enzyme_const", i32 %n, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", i32 %lda, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i32 %incx)
  ret void
}

; CHECK: call void @[[REAL:diffef_real[^ (]*]](
; CHECK: call void @[[CBLAS:diffef_cblas[^ (]*]](
; CHECK: call void @[[CUBLAS:diffef_cublas[^ (]*]](

; CHECK: define internal void @[[REAL]](
; CHECK: call void @dtrmv_64_(ptr %uplo, ptr %trans, ptr %diag, ptr %n, ptr %A, ptr %lda, ptr %x, ptr %incx, i64 1, i64 1, i64 1)
; CHECK: call void @daxpy_64_(
; CHECK: call void @dtrmv_64_(ptr %uplo, ptr %byref.transpose.trans, ptr %diag, ptr %n, ptr %A, ptr %lda, ptr %"x'", ptr %incx, i64 1, i64 1, i64 1)
; CHECK: ret void

; CBLAS writes contiguous stride-1 slices for both ColMajor and RowMajor.
; CHECK: define internal void @[[CBLAS]](
; CHECK: call void @cblas_dtrmv(i32 %layout, i32 %uplo, i32 %trans, i32 %diag, i32 %n, ptr %A, i32 %lda, ptr %x, i32 %incx)
; CHECK: call void @cblas_daxpy(i32 %{{.+}}, double %{{.+}}, ptr %{{.+}}, i32 %{{.+}}, ptr %{{.+}}, i32 1)
; CHECK: call void @cblas_dtrmv(i32 %layout, i32 %uplo, i32 %{{.+}}, i32 %diag, i32 %n, ptr %A, i32 %lda, ptr %"x'", i32 %incx)
; CHECK: ret void

; cuBLAS uses ger into a zeroed device temporary instead of dereferencing device scalars.
; CHECK: define internal void @[[CUBLAS]](
; CHECK: call i32 @cublasDtrmv_v2(
; CHECK: call ptr @__enzyme_cudaMalloc_64(
; CHECK: call i32 @cublasGetStream_v2(ptr %h,
; CHECK: call i32 @cudaMemsetAsync(
; CHECK: call {{.*}}@cublasDger_v2(
; CHECK: call {{.*}}@cublasDaxpy_v2(
; CHECK: call i32 @cudaFree(
; CHECK: call {{.*}}@cublasDtrmv_v2(
; CHECK: ret void
