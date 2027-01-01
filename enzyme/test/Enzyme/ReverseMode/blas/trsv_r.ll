; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -enzyme-detect-readthrow=0 -S | FileCheck %s

declare void @dtrsv_64_(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, i64, i64, i64)
declare void @"ejlstr$dtrsv_64_$libblastrampoline"(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, i64, i64, i64) "enzyme_math"="dtrsv_64_"
declare void @cblas_dtrsv(i32, i32, i32, i32, i32, ptr, i32, ptr, i32)
declare i32 @cublasDtrsv_v2(ptr, i32, i32, i32, i32, ptr, i32, ptr, i32)
declare void @__enzyme_autodiff(...)

define void @f_real(ptr noalias %uplo, ptr noalias %trans, ptr noalias %diag, ptr noalias %n, ptr noalias %A, ptr noalias %lda, ptr noalias %x, ptr noalias %incx) {
entry:
  call void @dtrsv_64_(ptr %uplo, ptr %trans, ptr %diag, ptr %n, ptr %A, ptr %lda, ptr %x, ptr %incx, i64 1, i64 1, i64 1)
  ret void
}

define void @active_x_only(ptr %uplo, ptr %trans, ptr %diag, ptr %n, ptr %A, ptr %lda, ptr %x, ptr %dx, ptr %incx) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_real, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %trans, metadata !"enzyme_const", ptr %diag, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %A, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %incx)
  ret void
}

define void @active_Ax(ptr %uplo, ptr %trans, ptr %diag, ptr %n, ptr %A, ptr %dA, ptr %lda, ptr %x, ptr %dx, ptr %incx) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_real, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %trans, metadata !"enzyme_const", ptr %diag, metadata !"enzyme_const", ptr %n, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %incx)
  ret void
}

define void @rtact_Ax(ptr %uplo, ptr %trans, ptr %diag, ptr %n, ptr %A, ptr %dA, ptr %lda, ptr %x, ptr %dx, ptr %incx) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_real, metadata !"enzyme_runtime_activity", metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %trans, metadata !"enzyme_const", ptr %diag, metadata !"enzyme_const", ptr %n, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %incx)
  ret void
}

define void @active_A_constx(ptr %uplo, ptr %trans, ptr %diag, ptr %n, ptr %A, ptr %dA, ptr %lda, ptr %x, ptr %incx) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_real, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %trans, metadata !"enzyme_const", ptr %diag, metadata !"enzyme_const", ptr %n, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %x, metadata !"enzyme_const", ptr %incx)
  ret void
}

define void @f_overwrite(ptr %uplo, ptr %trans, ptr %diag, ptr %n, ptr %A, ptr %lda, ptr %x, ptr %incx) {
entry:
  call void @dtrsv_64_(ptr %uplo, ptr %trans, ptr %diag, ptr %n, ptr %A, ptr %lda, ptr %x, ptr %incx, i64 1, i64 1, i64 1)
  store i8 76, ptr %uplo, align 1
  store double 0.0, ptr %A, align 8
  store double 0.0, ptr %x, align 8
  ret void
}

define void @active_ow_Ax(ptr %uplo, ptr %trans, ptr %diag, ptr %n, ptr %A, ptr %dA, ptr %lda, ptr %x, ptr %dx, ptr %incx) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_overwrite, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %trans, metadata !"enzyme_const", ptr %diag, metadata !"enzyme_const", ptr %n, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %incx)
  ret void
}

define void @f_julia(ptr noalias %uplo, ptr noalias %trans, ptr noalias %diag, ptr noalias %n, ptr noalias %A, ptr noalias %lda, ptr noalias %x, ptr noalias %incx) {
entry:
  call void @"ejlstr$dtrsv_64_$libblastrampoline"(ptr %uplo, ptr %trans, ptr %diag, ptr %n, ptr %A, ptr %lda, ptr %x, ptr %incx, i64 1, i64 1, i64 1)
  ret void
}

define void @active_julia(ptr %uplo, ptr %trans, ptr %diag, ptr %n, ptr %A, ptr %dA, ptr %lda, ptr %x, ptr %dx, ptr %incx) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_julia, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %trans, metadata !"enzyme_const", ptr %diag, metadata !"enzyme_const", ptr %n, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %incx)
  ret void
}

define void @f_cblas(i32 %layout, i32 %uplo, i32 %trans, i32 %diag, i32 %n, ptr noalias %A, i32 %lda, ptr noalias %x, i32 %incx) {
entry:
  call void @cblas_dtrsv(i32 %layout, i32 %uplo, i32 %trans, i32 %diag, i32 %n, ptr %A, i32 %lda, ptr %x, i32 %incx)
  ret void
}

define void @active_cblas(i32 %layout, i32 %uplo, i32 %trans, i32 %diag, i32 %n, ptr %A, ptr %dA, i32 %lda, ptr %x, ptr %dx, i32 %incx) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_cblas, metadata !"enzyme_const", i32 %layout, metadata !"enzyme_const", i32 %uplo, metadata !"enzyme_const", i32 %trans, metadata !"enzyme_const", i32 %diag, metadata !"enzyme_const", i32 %n, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", i32 %lda, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i32 %incx)
  ret void
}

define void @f_cublas(ptr %h, i32 %uplo, i32 %trans, i32 %diag, i32 %n, ptr noalias %A, i32 %lda, ptr noalias %x, i32 %incx) {
entry:
  %st = call i32 @cublasDtrsv_v2(ptr %h, i32 %uplo, i32 %trans, i32 %diag, i32 %n, ptr %A, i32 %lda, ptr %x, i32 %incx)
  ret void
}

define void @active_cublas(ptr %h, i32 %uplo, i32 %trans, i32 %diag, i32 %n, ptr %A, ptr %dA, i32 %lda, ptr %x, ptr %dx, i32 %incx) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_cublas, metadata !"enzyme_const", ptr %h, metadata !"enzyme_const", i32 %uplo, metadata !"enzyme_const", i32 %trans, metadata !"enzyme_const", i32 %diag, metadata !"enzyme_const", i32 %n, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", i32 %lda, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i32 %incx)
  ret void
}

; CHECK-LABEL: define void @active_x_only(
; CHECK: call void @[[X_ONLY:diffef_real[^ (]*]](
; CHECK-LABEL: define void @active_Ax(
; CHECK: call void @[[AX:diffef_real[^ (]*]](
; CHECK-LABEL: define void @rtact_Ax(
; CHECK: call void @[[RT:diffef_real[^ (]*]](
; CHECK-LABEL: define void @active_A_constx(
; CHECK: call void @[[CONST_X:diffef_real[^ (]*]](
; CHECK-LABEL: define void @active_ow_Ax(
; CHECK: call void @[[OW:diffef_overwrite[^ (]*]](
; CHECK-LABEL: define void @active_julia(
; CHECK: call void @[[JL:diffef_julia[^ (]*]](
; CHECK-LABEL: define void @active_cblas(
; CHECK: call void @[[CBLAS:diffef_cblas[^ (]*]](
; CHECK-LABEL: define void @active_cublas(
; CHECK: call void @[[CUBLAS:diffef_cublas[^ (]*]](

; CHECK: define internal void @[[X_ONLY]](
; CHECK-NOT: daxpy_64_
; CHECK-NOT: malloc
; CHECK: call void @dtrsv_64_(ptr %uplo, ptr %trans, ptr %diag, ptr %n, ptr %A, ptr %lda, ptr %x, ptr %incx, i64 1, i64 1, i64 1)
; CHECK: call void @dtrsv_64_(ptr %uplo, ptr %byref.transpose.trans, ptr %diag, ptr %n, ptr %A, ptr %lda, ptr %"x'", ptr %incx, i64 1, i64 1, i64 1)
; CHECK-NEXT: ret void

; Active A + x: single reverse dtrsv_64_ on dx first, then zero-alloc daxpy loop into dA.
; CHECK: define internal void @[[AX]](
; CHECK-NOT: malloc
; CHECK-NOT: dcopy_64_
; CHECK: call void @dtrsv_64_(ptr %uplo, ptr %trans, ptr %diag, ptr %n, ptr %A, ptr %lda, ptr %x, ptr %incx, i64 1, i64 1, i64 1)
; CHECK-NOT: malloc
; CHECK: call void @dtrsv_64_(ptr %uplo, ptr %byref.transpose.trans, ptr %diag, ptr %n, ptr %A, ptr %lda, ptr %"x'", ptr %incx, i64 1, i64 1, i64 1)
; CHECK: call void @daxpy_64_(
; CHECK-NOT: dtrsv_64_
; CHECK: ret void

; CHECK: define internal void @[[RT]](
; CHECK: br i1 %rt.inactive.x,
; CHECK: call void @dtrsv_64_(
; CHECK: br i1 %rt.inactive.A,
; CHECK: call void @daxpy_64_(

; CHECK: define internal void @[[CONST_X]](
; CHECK-NOT: daxpy_64_
; CHECK: call void @dtrsv_64_(ptr %uplo, ptr %trans, ptr %diag, ptr %n, ptr %A, ptr %lda, ptr %x, ptr %incx, i64 1, i64 1, i64 1)
; CHECK-NOT: dtrsv_64_
; CHECK: ret void

; Overwritten A/x/uplo: cached AFTER primal dtrsv_64_ before overwriting stores.
; CHECK: define internal void @[[OW]](
; CHECK: call void @dtrsv_64_(ptr %uplo, ptr %trans, ptr %diag, ptr %n, ptr %A, ptr %lda, ptr %x, ptr %incx, i64 1, i64 1, i64 1)
; CHECK: %avld.uplo = load i8, ptr %uplo
; CHECK: %[[cacheA:.+]] = {{(tail )?}}call {{.*}}@malloc(
; CHECK: %[[cachex:.+]] = {{(tail )?}}call {{.*}}@malloc(
; CHECK: store i8 76, ptr %uplo
; CHECK: call void @dtrsv_64_(
; CHECK: call void @daxpy_64_(
; CHECK: {{(tail )?}}call void @free(ptr nonnull %[[cacheA]])
; CHECK: {{(tail )?}}call void @free(ptr nonnull %[[cachex]])
; CHECK: ret void

; CHECK: define internal void @[[JL]](
; CHECK: call void @"ejlstr$dtrsv_64_$libblastrampoline"(
; CHECK: call void @"ejlstr$dtrsv_64_$libblastrampoline"(
; CHECK: call void @"ejlstr$daxpy_64_$libblastrampoline"(
; CHECK: ret void

; CHECK: define internal void @[[CBLAS]](
; CHECK-NOT: malloc
; CHECK: call void @cblas_dtrsv(i32 %layout, i32 %uplo, i32 %trans, i32 %diag, i32 %n, ptr %A, i32 %lda, ptr %x, i32 %incx)
; CHECK: call void @cblas_dtrsv(i32 %layout, i32 %uplo, i32 %{{.+}}, i32 %diag, i32 %n, ptr %A, i32 %lda, ptr %"x'", i32 %incx)
; CHECK: call void @cblas_daxpy(
; CHECK: ret void

; CHECK: define internal void @[[CUBLAS]](
; CHECK: call i32 @cublasDtrsv_v2(
; CHECK: call {{.*}}@cublasDtrsv_v2(
; CHECK: call ptr @__enzyme_cudaMalloc_64(
; CHECK: call i32 @cublasGetStream_v2(ptr %h,
; CHECK: call i32 @cudaMemsetAsync(
; CHECK: call {{.*}}@cublasDger_v2(
; CHECK: call {{.*}}@cublasDaxpy_v2(
; CHECK: call i32 @cudaFree(
; CHECK: ret void
