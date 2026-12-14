; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -enzyme-detect-readthrow=0 -S | FileCheck %s

declare void @dtrmm_64_(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, i64, i64, i64, i64)
declare void @ztrmm_64_(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, i64, i64, i64, i64)
declare void @"ejlstr$dtrmm_64_$libblastrampoline"(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, i64, i64, i64, i64) "enzyme_math"="dtrmm_64_"
declare void @cblas_dtrmm(i32, i32, i32, i32, i32, i32, i32, double, ptr, i32, ptr, i32)

declare void @__enzyme_fwddiff(...)

define void @f_real(ptr %side, ptr %uplo, ptr %trans, ptr %diag, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %lda, ptr %B, ptr %ldb) {
entry:
  call void @dtrmm_64_(ptr %side, ptr %uplo, ptr %trans, ptr %diag, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %lda, ptr %B, ptr %ldb, i64 1, i64 1, i64 1, i64 1)
  ret void
}

define void @active_B_only(ptr %side, ptr %uplo, ptr %trans, ptr %diag, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %lda, ptr %B, ptr %dB, ptr %ldb) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_real, metadata !"enzyme_const", ptr %side, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %trans, metadata !"enzyme_const", ptr %diag, metadata !"enzyme_const", ptr %m, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %alpha, metadata !"enzyme_const", ptr %A, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", ptr %ldb)
  ret void
}

define void @active_AB(ptr %side, ptr %uplo, ptr %trans, ptr %diag, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %dA, ptr %lda, ptr %B, ptr %dB, ptr %ldb) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_real, metadata !"enzyme_const", ptr %side, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %trans, metadata !"enzyme_const", ptr %diag, metadata !"enzyme_const", ptr %m, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %alpha, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", ptr %ldb)
  ret void
}

define void @active_alpha_B(ptr %side, ptr %uplo, ptr %trans, ptr %diag, ptr %m, ptr %n, ptr %alpha, ptr %dalpha, ptr %A, ptr %lda, ptr %B, ptr %dB, ptr %ldb) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_real, metadata !"enzyme_const", ptr %side, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %trans, metadata !"enzyme_const", ptr %diag, metadata !"enzyme_const", ptr %m, metadata !"enzyme_const", ptr %n, metadata !"enzyme_dup", ptr %alpha, ptr %dalpha, metadata !"enzyme_const", ptr %A, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", ptr %ldb)
  ret void
}

define void @active_alpha_AB(ptr %side, ptr %uplo, ptr %trans, ptr %diag, ptr %m, ptr %n, ptr %alpha, ptr %dalpha, ptr %A, ptr %dA, ptr %lda, ptr %B, ptr %dB, ptr %ldb) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_real, metadata !"enzyme_const", ptr %side, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %trans, metadata !"enzyme_const", ptr %diag, metadata !"enzyme_const", ptr %m, metadata !"enzyme_const", ptr %n, metadata !"enzyme_dup", ptr %alpha, ptr %dalpha, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", ptr %ldb)
  ret void
}

define void @const_B(ptr %side, ptr %uplo, ptr %trans, ptr %diag, ptr %m, ptr %n, ptr %alpha, ptr %dalpha, ptr %A, ptr %dA, ptr %lda, ptr %B, ptr %ldb) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_real, metadata !"enzyme_const", ptr %side, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %trans, metadata !"enzyme_const", ptr %diag, metadata !"enzyme_const", ptr %m, metadata !"enzyme_const", ptr %n, metadata !"enzyme_dup", ptr %alpha, ptr %dalpha, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %B, metadata !"enzyme_const", ptr %ldb)
  ret void
}

define void @vec_active_AB(ptr %side, ptr %uplo, ptr %trans, ptr %diag, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %dA0, ptr %dA1, ptr %lda, ptr %B, ptr %dB0, ptr %dB1, ptr %ldb) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_real, metadata !"enzyme_width", i64 2, metadata !"enzyme_const", ptr %side, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %trans, metadata !"enzyme_const", ptr %diag, metadata !"enzyme_const", ptr %m, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %alpha, metadata !"enzyme_dup", ptr %A, ptr %dA0, ptr %dA1, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_dup", ptr %B, ptr %dB0, ptr %dB1, metadata !"enzyme_const", ptr %ldb)
  ret void
}

define void @f_complex(ptr %side, ptr %uplo, ptr %trans, ptr %diag, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %lda, ptr %B, ptr %ldb) {
entry:
  call void @ztrmm_64_(ptr %side, ptr %uplo, ptr %trans, ptr %diag, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %lda, ptr %B, ptr %ldb, i64 1, i64 1, i64 1, i64 1)
  ret void
}

define void @active_complex(ptr %side, ptr %uplo, ptr %trans, ptr %diag, ptr %m, ptr %n, ptr %alpha, ptr %dalpha, ptr %A, ptr %dA, ptr %lda, ptr %B, ptr %dB, ptr %ldb) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_complex, metadata !"enzyme_const", ptr %side, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %trans, metadata !"enzyme_const", ptr %diag, metadata !"enzyme_const", ptr %m, metadata !"enzyme_const", ptr %n, metadata !"enzyme_dup", ptr %alpha, ptr %dalpha, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", ptr %ldb)
  ret void
}

define void @f_julia(ptr %side, ptr %uplo, ptr %trans, ptr %diag, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %lda, ptr %B, ptr %ldb) {
entry:
  call void @"ejlstr$dtrmm_64_$libblastrampoline"(ptr %side, ptr %uplo, ptr %trans, ptr %diag, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %lda, ptr %B, ptr %ldb, i64 1, i64 1, i64 1, i64 1)
  ret void
}

define void @active_julia(ptr %side, ptr %uplo, ptr %trans, ptr %diag, ptr %m, ptr %n, ptr %alpha, ptr %dalpha, ptr %A, ptr %dA, ptr %lda, ptr %B, ptr %dB, ptr %ldb) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_julia, metadata !"enzyme_const", ptr %side, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %trans, metadata !"enzyme_const", ptr %diag, metadata !"enzyme_const", ptr %m, metadata !"enzyme_const", ptr %n, metadata !"enzyme_dup", ptr %alpha, ptr %dalpha, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", ptr %ldb)
  ret void
}

define void @f_cblas(i32 %layout, i32 %side, i32 %uplo, i32 %trans, i32 %diag, i32 %m, i32 %n, double %alpha, ptr %A, i32 %lda, ptr %B, i32 %ldb) {
entry:
  call void @cblas_dtrmm(i32 %layout, i32 %side, i32 %uplo, i32 %trans, i32 %diag, i32 %m, i32 %n, double %alpha, ptr %A, i32 %lda, ptr %B, i32 %ldb)
  ret void
}

define void @active_cblas(i32 %layout, i32 %side, i32 %uplo, i32 %trans, i32 %diag, i32 %m, i32 %n, double %alpha, double %dalpha, ptr %A, ptr %dA, i32 %lda, ptr %B, ptr %dB, i32 %ldb) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_cblas, metadata !"enzyme_const", i32 %layout, metadata !"enzyme_const", i32 %side, metadata !"enzyme_const", i32 %uplo, metadata !"enzyme_const", i32 %trans, metadata !"enzyme_const", i32 %diag, metadata !"enzyme_const", i32 %m, metadata !"enzyme_const", i32 %n, metadata !"enzyme_dup", double %alpha, double %dalpha, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", i32 %lda, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", i32 %ldb)
  ret void
}

; B is a local buffer that the derivative reads. Its initialization must be
; kept even though the primal result is not needed.
define double @f_local_B(ptr %A) {
entry:
  %side = alloca i8, align 1
  %uplo = alloca i8, align 1
  %trans = alloca i8, align 1
  %diag = alloca i8, align 1
  %m = alloca i64, align 8
  %n = alloca i64, align 8
  %alpha = alloca double, align 8
  %lda = alloca i64, align 8
  %ldb = alloca i64, align 8
  %B = alloca [4 x double], align 8
  store i8 76, ptr %side, align 1
  store i8 85, ptr %uplo, align 1
  store i8 78, ptr %trans, align 1
  store i8 78, ptr %diag, align 1
  store i64 2, ptr %m, align 8
  store i64 2, ptr %n, align 8
  store double 1.000000e+00, ptr %alpha, align 8
  store i64 2, ptr %lda, align 8
  store i64 2, ptr %ldb, align 8
  store double 1.000000e+00, ptr %B, align 8
  call void @dtrmm_64_(ptr %side, ptr %uplo, ptr %trans, ptr %diag, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %lda, ptr %B, ptr %ldb, i64 1, i64 1, i64 1, i64 1)
  %res = load double, ptr %B, align 8
  ret double %res
}

define double @active_local_B(ptr %A, ptr %dA) {
entry:
  %r = call double (...) @__enzyme_fwddiff(ptr @f_local_B, metadata !"enzyme_dup", ptr %A, ptr %dA)
  ret double %r
}

; CHECK-LABEL: define void @active_B_only(
; CHECK: call void @[[B_ONLY:fwddiffef_real[^ (]*]](

; CHECK-LABEL: define void @active_AB(
; CHECK: call void @[[AB:fwddiffef_real[^ (]*]](

; CHECK-LABEL: define void @active_alpha_B(
; CHECK: call void @[[ALPHA_B:fwddiffef_real[^ (]*]](

; CHECK-LABEL: define void @active_alpha_AB(
; CHECK: call void @[[ALPHA_AB:fwddiffef_real[^ (]*]](

; CHECK-LABEL: define void @const_B(
; CHECK: call void @[[CONST_B:fwddiffef_real[^ (]*]](

; CHECK-LABEL: define void @vec_active_AB(
; CHECK: call void @[[VEC_AB:fwddiffe2f_real[^ (]*]](

; CHECK-LABEL: define void @active_complex(
; CHECK: call void @[[COMPLEX:fwddiffef_complex[^ (]*]](

; CHECK-LABEL: define void @active_julia(
; CHECK: call void @[[JULIA:fwddiffef_julia[^ (]*]](

; CHECK-LABEL: define void @active_cblas(
; CHECK: call void @[[CBLAS:fwddiffef_cblas[^ (]*]](

; CHECK-LABEL: define double @active_local_B(
; CHECK: call {{.*}}double @[[LOCAL_B:fwddiffef_local_B[^ (]*]](

; Active B only: single dtrmm_64_ on dB, then primal dtrmm_64_; no helpers/copies/scales.
; CHECK: define internal void @[[B_ONLY]](
; CHECK-NOT: dscal_64_
; CHECK-NOT: dcopy_64_
; CHECK-NOT: daxpy_64_
; CHECK: call void @dtrmm_64_(ptr %side, ptr %uplo, ptr %trans, ptr %diag, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %lda, ptr %"B'", ptr %ldb, i64 1, i64 1, i64 1, i64 1)
; CHECK-NEXT: call void @dtrmm_64_(ptr %side, ptr %uplo, ptr %trans, ptr %diag, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %lda, ptr %B, ptr %ldb, i64 1, i64 1, i64 1, i64 1)
; CHECK-NEXT: ret void

; Active A + B: dtrmm_64_ on dB, then TriMatMulAdd (copy + trmm + axpy), then primal dtrmm_64_; no scal.
; CHECK: define internal void @[[AB]](
; CHECK-NOT: dscal_64_
; CHECK: call void @dtrmm_64_(ptr %side, ptr %uplo, ptr %trans, ptr %diag, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %lda, ptr %"B'", ptr %ldb, i64 1, i64 1, i64 1, i64 1)
; CHECK: call void @dcopy_64_(
; CHECK: call void @dtrmm_64_(ptr %side, ptr %uplo, ptr %trans, ptr %byref.diag.N{{[^,]*}}, ptr %byref.m.eff{{[^,]*}}, ptr %byref.n.eff{{[^,]*}}, ptr %alpha,
; CHECK: call void @daxpy_64_(
; CHECK: call void @dtrmm_64_(ptr %side, ptr %uplo, ptr %trans, ptr %diag, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %lda, ptr %B, ptr %ldb, i64 1, i64 1, i64 1, i64 1)
; CHECK-NEXT: ret void

; Active alpha + B: MatAxpby (scal + axpy), then dtrmm_64_ with 1.0, then primal; no dcopy_64_.
; CHECK: define internal void @[[ALPHA_B]](
; CHECK-NOT: dcopy_64_
; CHECK: call void @dscal_64_(
; CHECK: call void @daxpy_64_(
; CHECK: store double 1.000000e+00, ptr %[[ONE_AB:.+]], align 8
; CHECK-NEXT: call void @dtrmm_64_(ptr %side, ptr %uplo, ptr %trans, ptr %diag, ptr %m, ptr %n, ptr %[[ONE_AB]], ptr %A, ptr %lda, ptr %"B'", ptr %ldb, i64 1, i64 1, i64 1, i64 1)
; CHECK-NEXT: call void @dtrmm_64_(ptr %side, ptr %uplo, ptr %trans, ptr %diag, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %lda, ptr %B, ptr %ldb, i64 1, i64 1, i64 1, i64 1)
; CHECK-NEXT: ret void

; Active alpha + A + B: MatAxpby, dtrmm_64_(1.0), TriMatMulAdd(alpha), primal.
; CHECK: define internal void @[[ALPHA_AB]](
; CHECK: call void @dscal_64_(
; CHECK: call void @daxpy_64_(
; CHECK: store double 1.000000e+00, ptr %[[ONE_AAB:.+]], align 8
; CHECK-NEXT: call void @dtrmm_64_(ptr %side, ptr %uplo, ptr %trans, ptr %diag, ptr %m, ptr %n, ptr %[[ONE_AAB]], ptr %A, ptr %lda, ptr %"B'", ptr %ldb, i64 1, i64 1, i64 1, i64 1)
; CHECK: call void @dcopy_64_(
; CHECK: call void @dtrmm_64_(ptr %side, ptr %uplo, ptr %trans, ptr %byref.diag.N{{[^,]*}}, ptr %byref.m.eff{{[^,]*}}, ptr %byref.n.eff{{[^,]*}}, ptr %alpha,
; CHECK: call void @daxpy_64_(
; CHECK: call void @dtrmm_64_(ptr %side, ptr %uplo, ptr %trans, ptr %diag, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %lda, ptr %B, ptr %ldb, i64 1, i64 1, i64 1, i64 1)
; CHECK-NEXT: ret void

; Const B: no derivative calls emitted at all.
; CHECK: define internal void @[[CONST_B]](
; CHECK-NOT: dscal_64_
; CHECK-NOT: dcopy_64_
; CHECK-NOT: daxpy_64_
; CHECK: call void @dtrmm_64_(ptr %side, ptr %uplo, ptr %trans, ptr %diag, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %lda, ptr %B, ptr %ldb, i64 1, i64 1, i64 1, i64 1)
; CHECK-NEXT: ret void

; Vector forward mode (width 2): two lanes of (dtrmm_64_ + TriMatMulAdd), then primal.
; CHECK: define internal void @[[VEC_AB]](
; CHECK: call void @dtrmm_64_(ptr %side, ptr %uplo, ptr %trans, ptr %diag, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %lda, ptr %{{.+}}, ptr %ldb, i64 1, i64 1, i64 1, i64 1)
; CHECK: call void @dtrmm_64_(ptr %side, ptr %uplo, ptr %trans, ptr %byref.diag.N{{[^,]*}}, ptr %byref.m.eff{{[^,]*}}, ptr %byref.n.eff{{[^,]*}}, ptr %alpha,
; CHECK: call void @dtrmm_64_(ptr %side, ptr %uplo, ptr %trans, ptr %diag, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %lda, ptr %{{.+}}, ptr %ldb, i64 1, i64 1, i64 1, i64 1)
; CHECK: call void @dtrmm_64_(ptr %side, ptr %uplo, ptr %trans, ptr %byref.diag.N{{[^,]*}}, ptr %byref.m.eff{{[^,]*}}, ptr %byref.n.eff{{[^,]*}}, ptr %alpha,
; CHECK: call void @dtrmm_64_(ptr %side, ptr %uplo, ptr %trans, ptr %diag, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %lda, ptr %B, ptr %ldb, i64 1, i64 1, i64 1, i64 1)
; CHECK-NEXT: ret void

; Complex ztrmm_64_: must use {1.0, 0.0} (not {1.0, 1.0}) for unit complex constants.
; CHECK: define internal void @[[COMPLEX]](
; CHECK: call void @zscal_64_(
; CHECK: call void @zaxpy_64_(
; CHECK: store <2 x double> <double 1.000000e+00, double 0.000000e+00>, ptr %[[ZONE:.+]], align 16
; CHECK-NEXT: call void @ztrmm_64_(ptr %side, ptr %uplo, ptr %trans, ptr %diag, ptr %m, ptr %n, ptr %[[ZONE]], ptr %A, ptr %lda, ptr %"B'", ptr %ldb, i64 1, i64 1, i64 1, i64 1)
; CHECK: store <2 x double> <double 1.000000e+00, double 0.000000e+00>, ptr %byref.fp.one{{[^,]*}}, align 16
; CHECK: call void @zcopy_64_(
; CHECK: call void @ztrmm_64_(ptr %side, ptr %uplo, ptr %trans, ptr %byref.diag.N{{[^,]*}}, ptr %byref.m.eff{{[^,]*}}, ptr %byref.n.eff{{[^,]*}}, ptr %alpha,
; CHECK: call void @zaxpy_64_(
; CHECK: call void @ztrmm_64_(ptr %side, ptr %uplo, ptr %trans, ptr %diag, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %lda, ptr %B, ptr %ldb, i64 1, i64 1, i64 1, i64 1)
; CHECK-NEXT: ret void

; Julia ejlstr$...$libblastrampoline renaming preserved in all generated BLAS calls.
; CHECK: define internal void @[[JULIA]](
; CHECK: call void @"ejlstr$dscal_64_$libblastrampoline"(
; CHECK: call void @"ejlstr$daxpy_64_$libblastrampoline"(
; CHECK: call void @"ejlstr$dtrmm_64_$libblastrampoline"(
; CHECK: call void @"ejlstr$dcopy_64_$libblastrampoline"(
; CHECK: call void @"ejlstr$dtrmm_64_$libblastrampoline"(
; CHECK: call void @"ejlstr$daxpy_64_$libblastrampoline"(
; CHECK: call void @"ejlstr$dtrmm_64_$libblastrampoline"(
; CHECK-NEXT: ret void

; Standard i32-enum CBLAS cblas_dtrmm uses CblasNonUnit = 131 in TriMatMulAdd.
; CHECK: define internal void @[[CBLAS]](
; CHECK: call void @cblas_dscal(
; CHECK: call void @cblas_daxpy(
; CHECK: call void @cblas_dtrmm(i32 %layout, i32 %side, i32 %uplo, i32 %trans, i32 %diag, i32 %m, i32 %n, double 1.000000e+00, ptr %A, i32 %lda, ptr %"B'", i32 %ldb)
; CHECK: call void @cblas_dcopy(
; CHECK: call void @cblas_dtrmm(i32 %layout, i32 %side, i32 %uplo, i32 %trans, i32 131,
; CHECK: call void @cblas_daxpy(
; CHECK: call void @cblas_dtrmm(i32 %layout, i32 %side, i32 %uplo, i32 %trans, i32 %diag, i32 %m, i32 %n, double %alpha, ptr %A, i32 %lda, ptr %B, i32 %ldb)
; CHECK-NEXT: ret void

; Local primal B initialization must be preserved when returnPrimal = false.
; CHECK: define internal double @[[LOCAL_B]](
; CHECK: store double 1.000000e+00, ptr %B, align 8
; CHECK: call void @dcopy_64_(
; CHECK: call void @dtrmm_64_(
; CHECK: call void @daxpy_64_(
