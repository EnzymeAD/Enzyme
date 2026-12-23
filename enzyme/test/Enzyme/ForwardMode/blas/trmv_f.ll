; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -enzyme-detect-readthrow=0 -S | FileCheck %s

declare void @dtrmv_64_(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, i64, i64, i64)
declare void @ztrmv_64_(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, i64, i64, i64)
declare void @"ejlstr$dtrmv_64_$libblastrampoline"(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, i64, i64, i64) "enzyme_math"="dtrmv_64_"
declare void @cblas_dtrmv(i32, i32, i32, i32, i32, ptr, i32, ptr, i32)

declare void @__enzyme_fwddiff(...)

define void @f_real(ptr %uplo, ptr %trans, ptr %diag, ptr %n, ptr %A, ptr %lda, ptr %x, ptr %incx) {
entry:
  call void @dtrmv_64_(ptr %uplo, ptr %trans, ptr %diag, ptr %n, ptr %A, ptr %lda, ptr %x, ptr %incx, i64 1, i64 1, i64 1)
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
  call void @ztrmv_64_(ptr %uplo, ptr %trans, ptr %diag, ptr %n, ptr %A, ptr %lda, ptr %x, ptr %incx, i64 1, i64 1, i64 1)
  ret void
}

define void @active_complex(ptr %uplo, ptr %trans, ptr %diag, ptr %n, ptr %A, ptr %dA, ptr %lda, ptr %x, ptr %dx, ptr %incx) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_complex, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %trans, metadata !"enzyme_const", ptr %diag, metadata !"enzyme_const", ptr %n, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %incx)
  ret void
}

define void @f_julia(ptr %uplo, ptr %trans, ptr %diag, ptr %n, ptr %A, ptr %lda, ptr %x, ptr %incx) {
entry:
  call void @"ejlstr$dtrmv_64_$libblastrampoline"(ptr %uplo, ptr %trans, ptr %diag, ptr %n, ptr %A, ptr %lda, ptr %x, ptr %incx, i64 1, i64 1, i64 1)
  ret void
}

define void @active_julia(ptr %uplo, ptr %trans, ptr %diag, ptr %n, ptr %A, ptr %dA, ptr %lda, ptr %x, ptr %dx, ptr %incx) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_julia, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %trans, metadata !"enzyme_const", ptr %diag, metadata !"enzyme_const", ptr %n, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %incx)
  ret void
}

define void @f_cblas(i32 %layout, i32 %uplo, i32 %trans, i32 %diag, i32 %n, ptr %A, i32 %lda, ptr %x, i32 %incx) {
entry:
  call void @cblas_dtrmv(i32 %layout, i32 %uplo, i32 %trans, i32 %diag, i32 %n, ptr %A, i32 %lda, ptr %x, i32 %incx)
  ret void
}

define void @active_cblas(i32 %layout, i32 %uplo, i32 %trans, i32 %diag, i32 %n, ptr %A, ptr %dA, i32 %lda, ptr %x, ptr %dx, i32 %incx) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_cblas, metadata !"enzyme_const", i32 %layout, metadata !"enzyme_const", i32 %uplo, metadata !"enzyme_const", i32 %trans, metadata !"enzyme_const", i32 %diag, metadata !"enzyme_const", i32 %n, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", i32 %lda, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i32 %incx)
  ret void
}

; x is a local buffer that the derivative reads. Its initialization must be
; kept even though the primal result is not needed.
define double @f_local_x(ptr %A) {
entry:
  %uplo = alloca i8, align 1
  %trans = alloca i8, align 1
  %diag = alloca i8, align 1
  %n = alloca i64, align 8
  %lda = alloca i64, align 8
  %incx = alloca i64, align 8
  %x = alloca [2 x double], align 8
  store i8 85, ptr %uplo, align 1
  store i8 78, ptr %trans, align 1
  store i8 78, ptr %diag, align 1
  store i64 2, ptr %n, align 8
  store i64 2, ptr %lda, align 8
  store i64 1, ptr %incx, align 8
  store double 2.000000e+00, ptr %x, align 8
  call void @dtrmv_64_(ptr %uplo, ptr %trans, ptr %diag, ptr %n, ptr %A, ptr %lda, ptr %x, ptr %incx, i64 1, i64 1, i64 1)
  %res = load double, ptr %x, align 8
  ret double %res
}

define double @active_local_x(ptr %A, ptr %dA) {
entry:
  %r = call double (...) @__enzyme_fwddiff(ptr @f_local_x, metadata !"enzyme_dup", ptr %A, ptr %dA)
  ret double %r
}

; CHECK-LABEL: define void @active_x_only(
; CHECK: call void @[[X_ONLY:fwddiffef_real[^ (]*]](

; CHECK-LABEL: define void @active_Ax(
; CHECK: call void @[[AX:fwddiffef_real[^ (]*]](

; CHECK-LABEL: define void @const_x(
; CHECK: call void @[[CONST_X:fwddiffef_real[^ (]*]](

; CHECK-LABEL: define void @vec_active_Ax(
; CHECK: call void @[[VEC_AX:fwddiffe2f_real[^ (]*]](

; CHECK-LABEL: define void @active_complex(
; CHECK: call void @[[COMPLEX:fwddiffef_complex[^ (]*]](

; CHECK-LABEL: define void @active_julia(
; CHECK: call void @[[JULIA:fwddiffef_julia[^ (]*]](

; CHECK-LABEL: define void @active_cblas(
; CHECK: call void @[[CBLAS:fwddiffef_cblas[^ (]*]](

; CHECK-LABEL: define double @active_local_x(
; CHECK: call {{.*}}double @[[LOCAL_X:fwddiffef_local_x[^ (]*]](

; Active x only: single dtrmv_64_ on dx using original incx, then primal; no copy/axpy.
; CHECK: define internal void @[[X_ONLY]](
; CHECK-NOT: dcopy_64_
; CHECK-NOT: daxpy_64_
; CHECK: call void @dtrmv_64_(ptr %uplo, ptr %trans, ptr %diag, ptr %n, ptr %A, ptr %lda, ptr %"x'", ptr %incx, i64 1, i64 1, i64 1)
; CHECK-NEXT: call void @dtrmv_64_(ptr %uplo, ptr %trans, ptr %diag, ptr %n, ptr %A, ptr %lda, ptr %x, ptr %incx, i64 1, i64 1, i64 1)
; CHECK-NEXT: ret void

; Active A + x: dtrmv_64_ on dx, then TriVecMulAdd using original incx (not const 1), then primal.
; CHECK: define internal void @[[AX]](
; CHECK: call void @dtrmv_64_(ptr %uplo, ptr %trans, ptr %diag, ptr %n, ptr %A, ptr %lda, ptr %"x'", ptr %incx, i64 1, i64 1, i64 1)
; CHECK: call void @dcopy_64_(ptr %n, ptr %x, ptr %incx,
; CHECK: call void @dtrmv_64_(ptr %uplo, ptr %trans, ptr %byref.diag.N{{[^,]*}}, ptr %byref.n.eff{{[^,]*}},
; CHECK: call void @daxpy_64_(ptr %byref.n.eff{{[^,]*}}, ptr %byref.constant.fp.1.0{{[^,]*}}, ptr %{{.+}}, ptr %byref.one{{[^,]*}}, ptr %{{.+}}, ptr %incx)
; CHECK: call void @dtrmv_64_(ptr %uplo, ptr %trans, ptr %diag, ptr %n, ptr %A, ptr %lda, ptr %x, ptr %incx, i64 1, i64 1, i64 1)
; CHECK-NEXT: ret void

; Const x: only primal dtrmv_64_.
; CHECK: define internal void @[[CONST_X]](
; CHECK-NOT: dcopy_64_
; CHECK-NOT: daxpy_64_
; CHECK: call void @dtrmv_64_(ptr %uplo, ptr %trans, ptr %diag, ptr %n, ptr %A, ptr %lda, ptr %x, ptr %incx, i64 1, i64 1, i64 1)
; CHECK-NEXT: ret void

; Vector forward mode (width 2): two lanes of (dtrmv_64_ + TriVecMulAdd), then primal.
; CHECK: define internal void @[[VEC_AX]](
; CHECK: call void @dtrmv_64_(ptr %uplo, ptr %trans, ptr %diag, ptr %n, ptr %A, ptr %lda, ptr %{{.+}}, ptr %incx, i64 1, i64 1, i64 1)
; CHECK: call void @dtrmv_64_(ptr %uplo, ptr %trans, ptr %byref.diag.N{{[^,]*}}, ptr %byref.n.eff{{[^,]*}},
; CHECK: call void @dtrmv_64_(ptr %uplo, ptr %trans, ptr %diag, ptr %n, ptr %A, ptr %lda, ptr %{{.+}}, ptr %incx, i64 1, i64 1, i64 1)
; CHECK: call void @dtrmv_64_(ptr %uplo, ptr %trans, ptr %byref.diag.N{{[^,]*}}, ptr %byref.n.eff{{[^,]*}},
; CHECK: call void @dtrmv_64_(ptr %uplo, ptr %trans, ptr %diag, ptr %n, ptr %A, ptr %lda, ptr %x, ptr %incx, i64 1, i64 1, i64 1)
; CHECK-NEXT: ret void

; Complex ztrmv_64_ uses {1.0, 0.0} for unit complex constant.
; CHECK: define internal void @[[COMPLEX]](
; CHECK: call void @ztrmv_64_(ptr %uplo, ptr %trans, ptr %diag, ptr %n, ptr %A, ptr %lda, ptr %"x'", ptr %incx, i64 1, i64 1, i64 1)
; CHECK: store <2 x double> <double 1.000000e+00, double 0.000000e+00>, ptr %byref.constant.fp.1.0{{[^,]*}}, align 16
; CHECK: call void @zcopy_64_(
; CHECK: call void @ztrmv_64_(ptr %uplo, ptr %trans, ptr %byref.diag.N{{[^,]*}}, ptr %byref.n.eff{{[^,]*}},
; CHECK: call void @zaxpy_64_(
; CHECK: call void @ztrmv_64_(ptr %uplo, ptr %trans, ptr %diag, ptr %n, ptr %A, ptr %lda, ptr %x, ptr %incx, i64 1, i64 1, i64 1)
; CHECK-NEXT: ret void

; Julia ejlstr$...$libblastrampoline renaming preserved.
; CHECK: define internal void @[[JULIA]](
; CHECK: call void @"ejlstr$dtrmv_64_$libblastrampoline"(
; CHECK: call void @"ejlstr$dcopy_64_$libblastrampoline"(
; CHECK: call void @"ejlstr$dtrmv_64_$libblastrampoline"(
; CHECK: call void @"ejlstr$daxpy_64_$libblastrampoline"(
; CHECK: call void @"ejlstr$dtrmv_64_$libblastrampoline"(
; CHECK-NEXT: ret void

; Standard i32-enum CBLAS cblas_dtrmv uses CblasNonUnit = 131.
; CHECK: define internal void @[[CBLAS]](
; CHECK: call void @cblas_dtrmv(i32 %layout, i32 %uplo, i32 %trans, i32 %diag, i32 %n, ptr %A, i32 %lda, ptr %"x'", i32 %incx)
; CHECK: call void @cblas_dcopy(i32 %n, ptr %x, i32 %incx,
; CHECK: call void @cblas_dtrmv(i32 %layout, i32 %uplo, i32 %trans, i32 131,
; CHECK: call void @cblas_daxpy(i32 %{{.+}}, double 1.000000e+00, ptr %{{.+}}, i32 1, ptr %{{.+}}, i32 %incx)
; CHECK: call void @cblas_dtrmv(i32 %layout, i32 %uplo, i32 %trans, i32 %diag, i32 %n, ptr %A, i32 %lda, ptr %x, i32 %incx)
; CHECK-NEXT: ret void

; The initialization of the local x is kept.
; CHECK: define internal double @[[LOCAL_X]](
; CHECK: store double 2.000000e+00, ptr %x, align 8
; CHECK: call void @dcopy_64_(
; CHECK: call void @dtrmv_64_(
; CHECK: call void @daxpy_64_(
