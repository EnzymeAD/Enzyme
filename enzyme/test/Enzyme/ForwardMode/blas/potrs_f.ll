; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -enzyme-detect-readthrow=0 -S | FileCheck %s

declare void @dpotrs_64_(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, i64)
declare void @zpotrs_64_(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, i64)
declare void @"ejlstr$dpotrs_64_$libblastrampoline"(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, i64) "enzyme_math"="dpotrs_64_"
declare void @cblas_dpotrs(i32, i32, i32, i32, ptr, i32, ptr, i32, ptr)

declare void @__enzyme_fwddiff(...)

define void @f_real(ptr %uplo, ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %B, ptr %ldb, ptr %info) {
entry:
  call void @dpotrs_64_(ptr %uplo, ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %B, ptr %ldb, ptr %info, i64 1)
  ret void
}

define void @active_B_only(ptr %uplo, ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %B, ptr %dB, ptr %ldb, ptr %info) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_real, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %nrhs, metadata !"enzyme_const", ptr %A, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", ptr %ldb, metadata !"enzyme_const", ptr %info)
  ret void
}

define void @active_AB(ptr %uplo, ptr %n, ptr %nrhs, ptr %A, ptr %dA, ptr %lda, ptr %B, ptr %dB, ptr %ldb, ptr %info) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_real, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %nrhs, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", ptr %ldb, metadata !"enzyme_const", ptr %info)
  ret void
}

define void @const_B(ptr %uplo, ptr %n, ptr %nrhs, ptr %A, ptr %dA, ptr %lda, ptr %B, ptr %ldb, ptr %info) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_real, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %nrhs, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %B, metadata !"enzyme_const", ptr %ldb, metadata !"enzyme_const", ptr %info)
  ret void
}

define void @vec_active_AB(ptr %uplo, ptr %n, ptr %nrhs, ptr %A, ptr %dA0, ptr %dA1, ptr %lda, ptr %B, ptr %dB0, ptr %dB1, ptr %ldb, ptr %info) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_real, metadata !"enzyme_width", i64 2, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %nrhs, metadata !"enzyme_dup", ptr %A, ptr %dA0, ptr %dA1, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_dup", ptr %B, ptr %dB0, ptr %dB1, metadata !"enzyme_const", ptr %ldb, metadata !"enzyme_const", ptr %info)
  ret void
}

define void @f_complex(ptr %uplo, ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %B, ptr %ldb, ptr %info) {
entry:
  call void @zpotrs_64_(ptr %uplo, ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %B, ptr %ldb, ptr %info, i64 1)
  ret void
}

define void @active_complex(ptr %uplo, ptr %n, ptr %nrhs, ptr %A, ptr %dA, ptr %lda, ptr %B, ptr %dB, ptr %ldb, ptr %info) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_complex, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %nrhs, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", ptr %ldb, metadata !"enzyme_const", ptr %info)
  ret void
}

define void @f_julia(ptr %uplo, ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %B, ptr %ldb, ptr %info) {
entry:
  call void @"ejlstr$dpotrs_64_$libblastrampoline"(ptr %uplo, ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %B, ptr %ldb, ptr %info, i64 1)
  ret void
}

define void @active_julia(ptr %uplo, ptr %n, ptr %nrhs, ptr %A, ptr %dA, ptr %lda, ptr %B, ptr %dB, ptr %ldb, ptr %info) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_julia, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %nrhs, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", ptr %ldb, metadata !"enzyme_const", ptr %info)
  ret void
}

define void @f_cblas(i32 %layout, i32 %uplo, i32 %n, i32 %nrhs, ptr %A, i32 %lda, ptr %B, i32 %ldb, ptr %info) {
entry:
  call void @cblas_dpotrs(i32 %layout, i32 %uplo, i32 %n, i32 %nrhs, ptr %A, i32 %lda, ptr %B, i32 %ldb, ptr %info)
  ret void
}

define void @active_cblas(i32 %layout, i32 %uplo, i32 %n, i32 %nrhs, ptr %A, ptr %dA, i32 %lda, ptr %B, ptr %dB, i32 %ldb, ptr %info) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_cblas, metadata !"enzyme_const", i32 %layout, metadata !"enzyme_const", i32 %uplo, metadata !"enzyme_const", i32 %n, metadata !"enzyme_const", i32 %nrhs, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", i32 %lda, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", i32 %ldb, metadata !"enzyme_const", ptr %info)
  ret void
}

define double @f_local_B(ptr %A) {
entry:
  %uplo = alloca i8, align 1
  %n = alloca i64, align 8
  %nrhs = alloca i64, align 8
  %lda = alloca i64, align 8
  %ldb = alloca i64, align 8
  %info = alloca i64, align 8
  %B = alloca [2 x double], align 8
  store i8 76, ptr %uplo, align 1
  store i64 2, ptr %n, align 8
  store i64 1, ptr %nrhs, align 8
  store i64 2, ptr %lda, align 8
  store i64 2, ptr %ldb, align 8
  store double 3.000000e+00, ptr %B, align 8
  call void @dpotrs_64_(ptr %uplo, ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %B, ptr %ldb, ptr %info, i64 1)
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
; CHECK-LABEL: define void @const_B(
; CHECK: call void @[[CONST_B:fwddiffef_real[^ (]*]](
; CHECK-LABEL: define void @vec_active_AB(
; CHECK: call void @[[VEC:fwddiffe2f_real[^ (]*]](
; CHECK-LABEL: define void @active_complex(
; CHECK: call void @[[CPLX:fwddiffef_complex[^ (]*]](
; CHECK-LABEL: define void @active_julia(
; CHECK: call void @[[JL:fwddiffef_julia[^ (]*]](
; CHECK-LABEL: define void @active_cblas(
; CHECK: call void @[[CBLAS:fwddiffef_cblas[^ (]*]](
; CHECK-LABEL: define double @active_local_B(
; CHECK: call {{.*}}double @[[LOCAL:fwddiffef_local_B[^ (]*]](

; Active B only: single-RHS trsv fast path and multi-RHS dpotrs_64_, no trmm/trsm.
; CHECK: define internal void @[[B_ONLY]](
; CHECK-NOT: dtrmm_64_
; CHECK-NOT: dtrsm_64_
; CHECK: call void @dpotrs_64_(ptr %uplo, ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %B, ptr %ldb, ptr %info, i64 1)
; CHECK: call void @dtrsv_64_(
; CHECK: call void @dtrsv_64_(
; CHECK: call void @dpotrs_64_(ptr %uplo, ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %"B'", ptr %ldb, ptr %{{.+}}, i64 1)
; CHECK: ret void

; Active A + B: primal dpotrs_64_ first, then nrhs==1 trmv/trsv fast path and general 3 dtrmm + 2 dtrsm path (no second dpotrs).
; CHECK: define internal void @[[AB]](
; CHECK: call void @dpotrs_64_(ptr %uplo, ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %B, ptr %ldb, ptr %info, i64 1)
; CHECK: call void @dtrmv_64_(
; CHECK: call void @dtrmv_64_(
; CHECK: call void @daxpy_64_(
; CHECK: call void @dtrsv_64_(
; CHECK: call void @dtrmv_64_(
; CHECK: call void @daxpy_64_(
; CHECK: call void @dtrsv_64_(
; CHECK: call void @dtrmm_64_(
; CHECK: call void @dtrmm_64_(
; CHECK: call void @daxpy_64_(
; CHECK: call void @dtrsm_64_(
; CHECK: call void @dtrmm_64_(
; CHECK: call void @daxpy_64_(
; CHECK: call void @dtrsm_64_(
; CHECK-NOT: dpotrs_64_
; CHECK: ret void

; Const B: only primal dpotrs_64_.
; CHECK: define internal void @[[CONST_B]](
; CHECK-NOT: dtrmm_64_
; CHECK-NOT: dtrsm_64_
; CHECK: call void @dpotrs_64_(ptr %uplo, ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %B, ptr %ldb, ptr %info, i64 1)
; CHECK-NEXT: ret void

; Vector mode (width 2): primal, then two lanes of PotrsFwd.
; CHECK: define internal void @[[VEC]](
; CHECK: call void @dpotrs_64_(
; CHECK: call void @dtrsm_64_(
; CHECK: call void @dtrsm_64_(
; CHECK: call void @dtrsm_64_(
; CHECK: call void @dtrsm_64_(
; CHECK-NOT: dpotrs_64_
; CHECK: ret void

; Complex zpotrs_64_ uses 'C' (67) and complex constants.
; CHECK: define internal void @[[CPLX]](
; CHECK: call void @zpotrs_64_(
; CHECK: store i8 67, ptr %byref.trans.C{{[^,]*}}, align 1
; CHECK: call void @ztrmm_64_(
; CHECK: call void @ztrmm_64_(
; CHECK: call void @ztrsm_64_(
; CHECK: call void @ztrmm_64_(
; CHECK: call void @ztrsm_64_(
; CHECK: ret void

; Julia renaming preserved.
; CHECK: define internal void @[[JL]](
; CHECK: call void @"ejlstr$dpotrs_64_$libblastrampoline"(
; CHECK: call void @"ejlstr$dcopy_64_$libblastrampoline"(
; CHECK: call void @"ejlstr$dtrmm_64_$libblastrampoline"(
; CHECK: call void @"ejlstr$daxpy_64_$libblastrampoline"(
; CHECK: call void @"ejlstr$dtrsm_64_$libblastrampoline"(
; CHECK: ret void

; CBLAS i32 enums: CblasLeft=141, CblasNonUnit=131.
; CHECK: define internal void @[[CBLAS]](
; CHECK: call void @cblas_dpotrs(i32 %layout, i32 %uplo, i32 %n, i32 %nrhs, ptr %A, i32 %lda, ptr %B, i32 %ldb, ptr %info)
; CHECK: call void @cblas_dtrmm(i32 %layout, i32 141, i32 %uplo, i32 %{{.+}}, i32 131,
; CHECK: call void @cblas_dtrsm(i32 %layout, i32 141, i32 %uplo, i32 %{{.+}}, i32 131,
; CHECK: ret void

; Local primal B initialization preserved when returnPrimal = false.
; CHECK: define internal double @[[LOCAL]](
; CHECK: store double 3.000000e+00, ptr %B, align 8
; CHECK: call void @dpotrs_64_(
; CHECK: call void @dtrmm_64_(
