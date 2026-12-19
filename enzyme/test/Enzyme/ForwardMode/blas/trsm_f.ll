; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -enzyme-detect-readthrow=0 -S | FileCheck %s

declare void @dtrsm_64_(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, i64, i64, i64, i64)
declare void @ztrsm_64_(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, i64, i64, i64, i64)
declare void @"ejlstr$dtrsm_64_$libblastrampoline"(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, i64, i64, i64, i64) "enzyme_math"="dtrsm_64_"
declare void @cblas_dtrsm(i32, i32, i32, i32, i32, i32, i32, double, ptr, i32, ptr, i32)

declare void @__enzyme_fwddiff(...)

define void @f_real(ptr %side, ptr %uplo, ptr %trans, ptr %diag, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %lda, ptr %B, ptr %ldb) {
entry:
  call void @dtrsm_64_(ptr %side, ptr %uplo, ptr %trans, ptr %diag, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %lda, ptr %B, ptr %ldb, i64 1, i64 1, i64 1, i64 1)
  ret void
}

define void @active_B_only(ptr %side, ptr %uplo, ptr %trans, ptr %diag, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %lda, ptr %B, ptr %dB, ptr %ldb) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_real, metadata !"enzyme_const", ptr %side, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %trans, metadata !"enzyme_const", ptr %diag, metadata !"enzyme_const", ptr %m, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %alpha, metadata !"enzyme_const", ptr %A, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", ptr %ldb)
  ret void
}

define void @active_alpha_B(ptr %side, ptr %uplo, ptr %trans, ptr %diag, ptr %m, ptr %n, ptr %alpha, ptr %dalpha, ptr %A, ptr %lda, ptr %B, ptr %dB, ptr %ldb) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_real, metadata !"enzyme_const", ptr %side, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %trans, metadata !"enzyme_const", ptr %diag, metadata !"enzyme_const", ptr %m, metadata !"enzyme_const", ptr %n, metadata !"enzyme_dup", ptr %alpha, ptr %dalpha, metadata !"enzyme_const", ptr %A, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", ptr %ldb)
  ret void
}

define void @active_AB(ptr %side, ptr %uplo, ptr %trans, ptr %diag, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %dA, ptr %lda, ptr %B, ptr %dB, ptr %ldb) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_real, metadata !"enzyme_const", ptr %side, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %trans, metadata !"enzyme_const", ptr %diag, metadata !"enzyme_const", ptr %m, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %alpha, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", ptr %ldb)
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

define void @vec_active_alpha_AB(ptr %side, ptr %uplo, ptr %trans, ptr %diag, ptr %m, ptr %n, ptr %alpha, ptr %dalpha0, ptr %dalpha1, ptr %A, ptr %dA0, ptr %dA1, ptr %lda, ptr %B, ptr %dB0, ptr %dB1, ptr %ldb) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_real, metadata !"enzyme_width", i64 2, metadata !"enzyme_const", ptr %side, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %trans, metadata !"enzyme_const", ptr %diag, metadata !"enzyme_const", ptr %m, metadata !"enzyme_const", ptr %n, metadata !"enzyme_dup", ptr %alpha, ptr %dalpha0, ptr %dalpha1, metadata !"enzyme_dup", ptr %A, ptr %dA0, ptr %dA1, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_dup", ptr %B, ptr %dB0, ptr %dB1, metadata !"enzyme_const", ptr %ldb)
  ret void
}

define void @f_complex(ptr %side, ptr %uplo, ptr %trans, ptr %diag, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %lda, ptr %B, ptr %ldb) {
entry:
  call void @ztrsm_64_(ptr %side, ptr %uplo, ptr %trans, ptr %diag, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %lda, ptr %B, ptr %ldb, i64 1, i64 1, i64 1, i64 1)
  ret void
}

define void @active_complex(ptr %side, ptr %uplo, ptr %trans, ptr %diag, ptr %m, ptr %n, ptr %alpha, ptr %dalpha, ptr %A, ptr %dA, ptr %lda, ptr %B, ptr %dB, ptr %ldb) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_complex, metadata !"enzyme_const", ptr %side, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %trans, metadata !"enzyme_const", ptr %diag, metadata !"enzyme_const", ptr %m, metadata !"enzyme_const", ptr %n, metadata !"enzyme_dup", ptr %alpha, ptr %dalpha, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", ptr %ldb)
  ret void
}

define void @f_julia(ptr %side, ptr %uplo, ptr %trans, ptr %diag, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %lda, ptr %B, ptr %ldb) {
entry:
  call void @"ejlstr$dtrsm_64_$libblastrampoline"(ptr %side, ptr %uplo, ptr %trans, ptr %diag, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %lda, ptr %B, ptr %ldb, i64 1, i64 1, i64 1, i64 1)
  ret void
}

define void @active_julia(ptr %side, ptr %uplo, ptr %trans, ptr %diag, ptr %m, ptr %n, ptr %alpha, ptr %dalpha, ptr %A, ptr %dA, ptr %lda, ptr %B, ptr %dB, ptr %ldb) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_julia, metadata !"enzyme_const", ptr %side, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %trans, metadata !"enzyme_const", ptr %diag, metadata !"enzyme_const", ptr %m, metadata !"enzyme_const", ptr %n, metadata !"enzyme_dup", ptr %alpha, ptr %dalpha, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", ptr %ldb)
  ret void
}

define void @f_cblas(i32 %layout, i32 %side, i32 %uplo, i32 %trans, i32 %diag, i32 %m, i32 %n, double %alpha, ptr %A, i32 %lda, ptr %B, i32 %ldb) {
entry:
  call void @cblas_dtrsm(i32 %layout, i32 %side, i32 %uplo, i32 %trans, i32 %diag, i32 %m, i32 %n, double %alpha, ptr %A, i32 %lda, ptr %B, i32 %ldb)
  ret void
}

define void @active_cblas(i32 %layout, i32 %side, i32 %uplo, i32 %trans, i32 %diag, i32 %m, i32 %n, double %alpha, double %dalpha, ptr %A, ptr %dA, i32 %lda, ptr %B, ptr %dB, i32 %ldb) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_cblas, metadata !"enzyme_const", i32 %layout, metadata !"enzyme_const", i32 %side, metadata !"enzyme_const", i32 %uplo, metadata !"enzyme_const", i32 %trans, metadata !"enzyme_const", i32 %diag, metadata !"enzyme_const", i32 %m, metadata !"enzyme_const", i32 %n, metadata !"enzyme_dup", double %alpha, double %dalpha, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", i32 %lda, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", i32 %ldb)
  ret void
}

; CHECK-LABEL: define void @active_B_only(
; CHECK: call void @[[B_ONLY:fwddiffef_real[^ (]*]](

; CHECK-LABEL: define void @active_alpha_B(
; CHECK: call void @[[ALPHA_B:fwddiffef_real[^ (]*]](

; CHECK-LABEL: define void @active_AB(
; CHECK: call void @[[AB:fwddiffef_real[^ (]*]](

; CHECK-LABEL: define void @active_alpha_AB(
; CHECK: call void @[[ALPHA_AB:fwddiffef_real[^ (]*]](

; CHECK-LABEL: define void @const_B(
; CHECK: call void @[[CONST_B:fwddiffef_real[^ (]*]](

; CHECK-LABEL: define void @vec_active_alpha_AB(
; CHECK: call void @[[VEC:fwddiffe2f_real[^ (]*]](

; CHECK-LABEL: define void @active_complex(
; CHECK: call void @[[COMPLEX:fwddiffef_complex[^ (]*]](

; CHECK-LABEL: define void @active_julia(
; CHECK: call void @[[JULIA:fwddiffef_julia[^ (]*]](

; CHECK-LABEL: define void @active_cblas(
; CHECK: call void @[[CBLAS:fwddiffef_cblas[^ (]*]](

; Active B only: primal dtrsm_64_, then dtrsm_64_ with original alpha; no scal/copy/trmm.
; CHECK: define internal void @[[B_ONLY]](
; CHECK-NOT: dscal_64_
; CHECK-NOT: dcopy_64_
; CHECK-NOT: dtrmm_64_
; CHECK: call void @dtrsm_64_(ptr %side, ptr %uplo, ptr %trans, ptr %diag, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %lda, ptr %B, ptr %ldb, i64 1, i64 1, i64 1, i64 1)
; CHECK: call void @dtrsm_64_(ptr %side, ptr %uplo, ptr %trans, ptr %diag, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %lda, ptr %"B'", ptr %ldb, i64 1, i64 1, i64 1, i64 1)
; CHECK-NEXT: ret void

; Active alpha + B: MatAxpby before primal, primal dtrsm_64_, then dtrsm_64_ with 1.0.
; CHECK: define internal void @[[ALPHA_B]](
; CHECK-NOT: dcopy_64_
; CHECK-NOT: dtrmm_64_
; CHECK: call void @dscal_64_(
; CHECK: call void @daxpy_64_(
; CHECK: call void @dtrsm_64_(ptr %side, ptr %uplo, ptr %trans, ptr %diag, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %lda, ptr %B, ptr %ldb, i64 1, i64 1, i64 1, i64 1)
; CHECK: store double 1.000000e+00, ptr %[[ONE_AB:.+]], align 8
; CHECK: call void @dtrsm_64_(ptr %side, ptr %uplo, ptr %trans, ptr %diag, ptr %m, ptr %n, ptr %[[ONE_AB]], ptr %A, ptr %lda, ptr %"B'", ptr %ldb, i64 1, i64 1, i64 1, i64 1)
; CHECK: ret void

; Active A + B: scale dB by alpha before primal, primal dtrsm_64_, TriMatMulAdd(-1.0), dtrsm_64_(1.0).
; CHECK: define internal void @[[AB]](
; CHECK: call void @dscal_64_(
; CHECK: call void @dtrsm_64_(ptr %side, ptr %uplo, ptr %trans, ptr %diag, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %lda, ptr %B, ptr %ldb, i64 1, i64 1, i64 1, i64 1)
; CHECK: store double -1.000000e+00, ptr %[[MONE_AB:.+]], align 8
; CHECK: call void @dcopy_64_(
; CHECK: call void @dtrmm_64_(ptr %side, ptr %uplo, ptr %trans, ptr %byref.diag.N{{[^,]*}}, ptr %byref.m.eff{{[^,]*}}, ptr %byref.n.eff{{[^,]*}}, ptr %[[MONE_AB]],
; CHECK: call void @daxpy_64_(
; CHECK: store double 1.000000e+00, ptr %[[ONE_AB2:.+]], align 8
; CHECK: call void @dtrsm_64_(ptr %side, ptr %uplo, ptr %trans, ptr %diag, ptr %m, ptr %n, ptr %[[ONE_AB2]], ptr %A, ptr %lda, ptr %"B'", ptr %ldb, i64 1, i64 1, i64 1, i64 1)
; CHECK: ret void

; Active alpha + A + B: MatAxpby before primal, primal dtrsm_64_, TriMatMulAdd(-1.0), dtrsm_64_(1.0).
; CHECK: define internal void @[[ALPHA_AB]](
; CHECK: call void @dscal_64_(
; CHECK: call void @daxpy_64_(
; CHECK: call void @dtrsm_64_(ptr %side, ptr %uplo, ptr %trans, ptr %diag, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %lda, ptr %B, ptr %ldb, i64 1, i64 1, i64 1, i64 1)
; CHECK: call void @dcopy_64_(
; CHECK: call void @dtrmm_64_(
; CHECK: call void @daxpy_64_(
; CHECK: call void @dtrsm_64_(
; CHECK: ret void

; Const B: only primal dtrsm_64_.
; CHECK: define internal void @[[CONST_B]](
; CHECK-NOT: dscal_64_
; CHECK-NOT: dcopy_64_
; CHECK-NOT: dtrmm_64_
; CHECK: call void @dtrsm_64_(ptr %side, ptr %uplo, ptr %trans, ptr %diag, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %lda, ptr %B, ptr %ldb, i64 1, i64 1, i64 1, i64 1)
; CHECK-NEXT: ret void

; Vector forward mode (width 2): both lanes' MatAxpby before primal, then primal, then both lanes' TriMatMulAdd + dtrsm_64_ in lane order.
; CHECK: define internal void @[[VEC]](
; CHECK: %[[B0:.+]] = extractvalue [2 x ptr] %"B'", 0
; CHECK: call void @dscal_64_(
; CHECK: %[[B1:.+]] = extractvalue [2 x ptr] %"B'", 1
; CHECK: call void @dscal_64_(
; CHECK: call void @dtrsm_64_(ptr %side, ptr %uplo, ptr %trans, ptr %diag, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %lda, ptr %B, ptr %ldb, i64 1, i64 1, i64 1, i64 1)
; CHECK: call void @dtrmm_64_(
; CHECK: call void @dtrsm_64_(ptr %side, ptr %uplo, ptr %trans, ptr %diag, ptr %m, ptr %n, ptr %{{.+}}, ptr %A, ptr %lda, ptr %[[B0]], ptr %ldb, i64 1, i64 1, i64 1, i64 1)
; CHECK: call void @dtrmm_64_(
; CHECK: call void @dtrsm_64_(ptr %side, ptr %uplo, ptr %trans, ptr %diag, ptr %m, ptr %n, ptr %{{.+}}, ptr %A, ptr %lda, ptr %[[B1]], ptr %ldb, i64 1, i64 1, i64 1, i64 1)
; CHECK: ret void

; Complex ztrsm_64_: uses {-1.0, 0.0} and {1.0, 0.0}. alpha is only aligned as
; its real type.
; CHECK: define internal void @[[COMPLEX]](
; CHECK: load <2 x double>, ptr %alpha, align 8
; CHECK: call void @zscal_64_(
; CHECK: call void @zaxpy_64_(
; CHECK: call void @ztrsm_64_(ptr %side, ptr %uplo, ptr %trans, ptr %diag, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %lda, ptr %B, ptr %ldb, i64 1, i64 1, i64 1, i64 1)
; CHECK: store <2 x double> <double -1.000000e+00, double 0.000000e+00>,
; CHECK: call void @ztrmm_64_(
; CHECK: store <2 x double> <double 1.000000e+00, double 0.000000e+00>,
; CHECK: call void @ztrsm_64_(
; CHECK: ret void

; Julia ejlstr$...$libblastrampoline renaming preserved.
; CHECK: define internal void @[[JULIA]](
; CHECK: call void @"ejlstr$dscal_64_$libblastrampoline"(
; CHECK: call void @"ejlstr$daxpy_64_$libblastrampoline"(
; CHECK: call void @"ejlstr$dtrsm_64_$libblastrampoline"(
; CHECK: call void @"ejlstr$dcopy_64_$libblastrampoline"(
; CHECK: call void @"ejlstr$dtrmm_64_$libblastrampoline"(
; CHECK: call void @"ejlstr$daxpy_64_$libblastrampoline"(
; CHECK: call void @"ejlstr$dtrsm_64_$libblastrampoline"(
; CHECK: ret void

; Standard i32-enum CBLAS cblas_dtrsm.
; CHECK: define internal void @[[CBLAS]](
; CHECK: call void @cblas_dscal(
; CHECK: call void @cblas_daxpy(
; CHECK: call void @cblas_dtrsm(i32 %layout, i32 %side, i32 %uplo, i32 %trans, i32 %diag, i32 %m, i32 %n, double %alpha, ptr %A, i32 %lda, ptr %B, i32 %ldb)
; CHECK: call void @cblas_dtrmm(i32 %layout, i32 %side, i32 %uplo, i32 %trans, i32 131,
; CHECK: call void @cblas_dtrsm(i32 %layout, i32 %side, i32 %uplo, i32 %trans, i32 %diag, i32 %m, i32 %n, double 1.000000e+00, ptr %A, i32 %lda, ptr %"B'", i32 %ldb)
; CHECK: ret void
