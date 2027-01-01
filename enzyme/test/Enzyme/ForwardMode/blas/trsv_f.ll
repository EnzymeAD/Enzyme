; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -enzyme-detect-readthrow=0 -S | FileCheck %s

declare void @dtrsv_64_(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, i64, i64, i64)
declare void @ztrsv_64_(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, i64, i64, i64)
declare void @"ejlstr$dtrsv_64_$libblastrampoline"(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, i64, i64, i64) "enzyme_math"="dtrsv_64_"
declare void @cblas_dtrsv(i32, i32, i32, i32, i32, ptr, i32, ptr, i32)
declare i32 @cublasDtrsv_v2(ptr, i32, i32, i32, i32, ptr, i32, ptr, i32)
declare void @__enzyme_fwddiff(...)

define void @f_real(ptr %uplo, ptr %trans, ptr %diag, ptr %n, ptr %A, ptr %lda, ptr %x, ptr %incx) {
entry:
  call void @dtrsv_64_(ptr %uplo, ptr %trans, ptr %diag, ptr %n, ptr %A, ptr %lda, ptr %x, ptr %incx, i64 1, i64 1, i64 1)
  ret void
}

define void @active_x_only(ptr %uplo, ptr %trans, ptr %diag, ptr %n, ptr %A, ptr %lda, ptr %x, ptr %dx, ptr %incx) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_real, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %trans, metadata !"enzyme_const", ptr %diag, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %A, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %incx)
  ret void
}

define void @active_Ax(ptr %uplo, ptr %trans, ptr %diag, ptr %n, ptr %A, ptr %dA, ptr %lda, ptr %x, ptr %dx, ptr %incx) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_real, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %trans, metadata !"enzyme_const", ptr %diag, metadata !"enzyme_const", ptr %n, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %incx)
  ret void
}

define void @const_x(ptr %uplo, ptr %trans, ptr %diag, ptr %n, ptr %A, ptr %dA, ptr %lda, ptr %x, ptr %incx) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_real, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %trans, metadata !"enzyme_const", ptr %diag, metadata !"enzyme_const", ptr %n, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %x, metadata !"enzyme_const", ptr %incx)
  ret void
}

define void @vec_active_Ax(ptr %uplo, ptr %trans, ptr %diag, ptr %n, ptr %A, ptr %dA0, ptr %dA1, ptr %lda, ptr %x, ptr %dx0, ptr %dx1, ptr %incx) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_real, metadata !"enzyme_width", i64 2, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %trans, metadata !"enzyme_const", ptr %diag, metadata !"enzyme_const", ptr %n, metadata !"enzyme_dup", ptr %A, ptr %dA0, ptr %dA1, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_dup", ptr %x, ptr %dx0, ptr %dx1, metadata !"enzyme_const", ptr %incx)
  ret void
}

define void @f_complex(ptr %uplo, ptr %trans, ptr %diag, ptr %n, ptr %A, ptr %lda, ptr %x, ptr %incx) {
entry:
  call void @ztrsv_64_(ptr %uplo, ptr %trans, ptr %diag, ptr %n, ptr %A, ptr %lda, ptr %x, ptr %incx, i64 1, i64 1, i64 1)
  ret void
}

define void @active_complex(ptr %uplo, ptr %trans, ptr %diag, ptr %n, ptr %A, ptr %dA, ptr %lda, ptr %x, ptr %dx, ptr %incx) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_complex, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %trans, metadata !"enzyme_const", ptr %diag, metadata !"enzyme_const", ptr %n, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %incx)
  ret void
}

define void @f_julia(ptr %uplo, ptr %trans, ptr %diag, ptr %n, ptr %A, ptr %lda, ptr %x, ptr %incx) {
entry:
  call void @"ejlstr$dtrsv_64_$libblastrampoline"(ptr %uplo, ptr %trans, ptr %diag, ptr %n, ptr %A, ptr %lda, ptr %x, ptr %incx, i64 1, i64 1, i64 1)
  ret void
}

define void @active_julia(ptr %uplo, ptr %trans, ptr %diag, ptr %n, ptr %A, ptr %dA, ptr %lda, ptr %x, ptr %dx, ptr %incx) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_julia, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %trans, metadata !"enzyme_const", ptr %diag, metadata !"enzyme_const", ptr %n, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %incx)
  ret void
}

define void @f_cblas(i32 %layout, i32 %uplo, i32 %trans, i32 %diag, i32 %n, ptr %A, i32 %lda, ptr %x, i32 %incx) {
entry:
  call void @cblas_dtrsv(i32 %layout, i32 %uplo, i32 %trans, i32 %diag, i32 %n, ptr %A, i32 %lda, ptr %x, i32 %incx)
  ret void
}

define void @active_cblas(i32 %layout, i32 %uplo, i32 %trans, i32 %diag, i32 %n, ptr %A, ptr %dA, i32 %lda, ptr %x, ptr %dx, i32 %incx) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_cblas, metadata !"enzyme_const", i32 %layout, metadata !"enzyme_const", i32 %uplo, metadata !"enzyme_const", i32 %trans, metadata !"enzyme_const", i32 %diag, metadata !"enzyme_const", i32 %n, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", i32 %lda, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i32 %incx)
  ret void
}

define void @f_cublas(ptr %h, i32 %uplo, i32 %trans, i32 %diag, i32 %n, ptr %A, i32 %lda, ptr %x, i32 %incx) {
entry:
  %st = call i32 @cublasDtrsv_v2(ptr %h, i32 %uplo, i32 %trans, i32 %diag, i32 %n, ptr %A, i32 %lda, ptr %x, i32 %incx)
  ret void
}

define void @active_cublas(ptr %h, i32 %uplo, i32 %trans, i32 %diag, i32 %n, ptr %A, ptr %dA, i32 %lda, ptr %x, ptr %dx, i32 %incx) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_cublas, metadata !"enzyme_const", ptr %h, metadata !"enzyme_const", i32 %uplo, metadata !"enzyme_const", i32 %trans, metadata !"enzyme_const", i32 %diag, metadata !"enzyme_const", i32 %n, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", i32 %lda, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i32 %incx)
  ret void
}

; CHECK-LABEL: define void @active_x_only(
; CHECK: call void @[[X_ONLY:fwddiffef_real[^ (]*]](
; CHECK-LABEL: define void @active_Ax(
; CHECK: call void @[[AX:fwddiffef_real[^ (]*]](
; CHECK-LABEL: define void @const_x(
; CHECK: call void @[[CONST_X:fwddiffef_real[^ (]*]](
; CHECK-LABEL: define void @vec_active_Ax(
; CHECK: call void @[[VEC:fwddiffe2f_real[^ (]*]](
; CHECK-LABEL: define void @active_complex(
; CHECK: call void @[[CPLX:fwddiffef_complex[^ (]*]](
; CHECK-LABEL: define void @active_julia(
; CHECK: call void @[[JL:fwddiffef_julia[^ (]*]](
; CHECK-LABEL: define void @active_cblas(
; CHECK: call void @[[CBLAS:fwddiffef_cblas[^ (]*]](
; CHECK-LABEL: define void @active_cublas(
; CHECK: call void @[[CUBLAS:fwddiffef_cublas[^ (]*]](

; CHECK: define internal void @[[X_ONLY]](
; CHECK-NOT: dcopy_64_
; CHECK-NOT: dtrmv_64_
; CHECK-NOT: daxpy_64_
; CHECK: call void @dtrsv_64_(ptr %uplo, ptr %trans, ptr %diag, ptr %n, ptr %A, ptr %lda, ptr %x, ptr %incx, i64 1, i64 1, i64 1)
; CHECK-NEXT: call void @dtrsv_64_(ptr %uplo, ptr %trans, ptr %diag, ptr %n, ptr %A, ptr %lda, ptr %"x'", ptr %incx, i64 1, i64 1, i64 1)
; CHECK-NEXT: ret void

; CHECK: define internal void @[[AX]](
; CHECK: call void @dtrsv_64_(ptr %uplo, ptr %trans, ptr %diag, ptr %n, ptr %A, ptr %lda, ptr %x, ptr %incx, i64 1, i64 1, i64 1)
; CHECK: store double -1.000000e+00, ptr %[[MONE:byref.constant.fp.-1.0[^,]*]], align 8
; CHECK: call void @dcopy_64_(ptr %n, ptr %x, ptr %incx,
; CHECK: call void @dtrmv_64_(ptr %uplo, ptr %trans, ptr %byref.diag.N{{[^,]*}}, ptr %byref.n.eff{{[^,]*}},
; CHECK: call void @daxpy_64_(ptr %byref.n.eff{{[^,]*}}, ptr %[[MONE]], ptr %{{.+}}, ptr %byref.one{{[^,]*}}, ptr %{{.+}}, ptr %incx)
; CHECK: call void @dtrsv_64_(ptr %uplo, ptr %trans, ptr %diag, ptr %n, ptr %A, ptr %lda, ptr %"x'", ptr %incx, i64 1, i64 1, i64 1)
; CHECK-NEXT: ret void

; CHECK: define internal void @[[CONST_X]](
; CHECK-NOT: dcopy_64_
; CHECK-NOT: dtrmv_64_
; CHECK: call void @dtrsv_64_(ptr %uplo, ptr %trans, ptr %diag, ptr %n, ptr %A, ptr %lda, ptr %x, ptr %incx, i64 1, i64 1, i64 1)
; CHECK-NEXT: ret void

; CHECK: define internal void @[[VEC]](
; CHECK: call void @dtrsv_64_(
; CHECK: call void @dtrmv_64_(
; CHECK: call void @dtrsv_64_(
; CHECK: call void @dtrmv_64_(
; CHECK: call void @dtrsv_64_(
; CHECK-NEXT: ret void

; CHECK: define internal void @[[CPLX]](
; CHECK: call void @ztrsv_64_(
; CHECK: store <2 x double> <double -1.000000e+00, double 0.000000e+00>,
; CHECK: call void @ztrmv_64_(
; CHECK: call void @zaxpy_64_(
; CHECK: call void @ztrsv_64_(
; CHECK-NEXT: ret void

; CHECK: define internal void @[[JL]](
; CHECK: call void @"ejlstr$dtrsv_64_$libblastrampoline"(
; CHECK: call void @"ejlstr$dcopy_64_$libblastrampoline"(
; CHECK: call void @"ejlstr$dtrmv_64_$libblastrampoline"(
; CHECK: call void @"ejlstr$daxpy_64_$libblastrampoline"(
; CHECK: call void @"ejlstr$dtrsv_64_$libblastrampoline"(
; CHECK-NEXT: ret void

; CHECK: define internal void @[[CBLAS]](
; CHECK: call void @cblas_dtrsv(i32 %layout, i32 %uplo, i32 %trans, i32 %diag, i32 %n, ptr %A, i32 %lda, ptr %x, i32 %incx)
; CHECK: call void @cblas_dtrmv(i32 %layout, i32 %uplo, i32 %trans, i32 131,
; CHECK: call void @cblas_daxpy(i32 %{{.+}}, double -1.000000e+00,
; CHECK: call void @cblas_dtrsv(i32 %layout, i32 %uplo, i32 %trans, i32 %diag, i32 %n, ptr %A, i32 %lda, ptr %"x'", i32 %incx)
; CHECK-NEXT: ret void

; CHECK: define internal void @[[CUBLAS]](
; CHECK: call i32 @cublasDtrsv_v2(
; CHECK: call ptr @__enzyme_cudaMalloc_64(
; CHECK: call {{.*}}@cublasDcopy_v2(
; CHECK: call {{.*}}@cublasDtrmv_v2(ptr %h, i32 %uplo, i32 %trans, i32 0,
; CHECK: call {{.*}}@cublasDaxpy_v2(
; CHECK: call i32 @cudaFree(
; CHECK: call {{.*}}@cublasDtrsv_v2(ptr %h, i32 %uplo, i32 %trans, i32 %diag, i32 %n, ptr %A, i32 %lda, ptr %"x'", i32 %incx)
; CHECK-NEXT: ret void
