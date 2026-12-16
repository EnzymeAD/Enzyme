; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -enzyme-detect-readthrow=0 -S | FileCheck %s

declare void @dtrtrs_64_(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, i64, i64, i64)
declare void @ztrtrs_64_(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, i64, i64, i64)
declare void @"ejlstr$dtrtrs_64_$libblastrampoline"(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, i64, i64, i64) "enzyme_math"="dtrtrs_64_"
declare void @cblas_dtrtrs(i32, i32, i32, i32, i32, i32, ptr, i32, ptr, i32, ptr)

declare void @__enzyme_fwddiff(...)

define void @f_real(ptr %uplo, ptr %trans, ptr %diag, ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %B, ptr %ldb, ptr %info) {
entry:
  call void @dtrtrs_64_(ptr %uplo, ptr %trans, ptr %diag, ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %B, ptr %ldb, ptr %info, i64 1, i64 1, i64 1)
  ret void
}

define void @active_B_only(ptr %uplo, ptr %trans, ptr %diag, ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %B, ptr %dB, ptr %ldb, ptr %info) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_real, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %trans, metadata !"enzyme_const", ptr %diag, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %nrhs, metadata !"enzyme_const", ptr %A, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", ptr %ldb, metadata !"enzyme_const", ptr %info)
  ret void
}

define void @active_AB(ptr %uplo, ptr %trans, ptr %diag, ptr %n, ptr %nrhs, ptr %A, ptr %dA, ptr %lda, ptr %B, ptr %dB, ptr %ldb, ptr %info) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_real, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %trans, metadata !"enzyme_const", ptr %diag, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %nrhs, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", ptr %ldb, metadata !"enzyme_const", ptr %info)
  ret void
}

define void @const_B(ptr %uplo, ptr %trans, ptr %diag, ptr %n, ptr %nrhs, ptr %A, ptr %dA, ptr %lda, ptr %B, ptr %ldb, ptr %info) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_real, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %trans, metadata !"enzyme_const", ptr %diag, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %nrhs, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %B, metadata !"enzyme_const", ptr %ldb, metadata !"enzyme_const", ptr %info)
  ret void
}

define void @vec_active_AB(ptr %uplo, ptr %trans, ptr %diag, ptr %n, ptr %nrhs, ptr %A, ptr %dA0, ptr %dA1, ptr %lda, ptr %B, ptr %dB0, ptr %dB1, ptr %ldb, ptr %info) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_real, metadata !"enzyme_width", i64 2, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %trans, metadata !"enzyme_const", ptr %diag, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %nrhs, metadata !"enzyme_dup", ptr %A, ptr %dA0, ptr %dA1, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_dup", ptr %B, ptr %dB0, ptr %dB1, metadata !"enzyme_const", ptr %ldb, metadata !"enzyme_const", ptr %info)
  ret void
}

define void @f_complex(ptr %uplo, ptr %trans, ptr %diag, ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %B, ptr %ldb, ptr %info) {
entry:
  call void @ztrtrs_64_(ptr %uplo, ptr %trans, ptr %diag, ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %B, ptr %ldb, ptr %info, i64 1, i64 1, i64 1)
  ret void
}

define void @active_complex(ptr %uplo, ptr %trans, ptr %diag, ptr %n, ptr %nrhs, ptr %A, ptr %dA, ptr %lda, ptr %B, ptr %dB, ptr %ldb, ptr %info) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_complex, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %trans, metadata !"enzyme_const", ptr %diag, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %nrhs, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", ptr %ldb, metadata !"enzyme_const", ptr %info)
  ret void
}

define void @f_julia(ptr %uplo, ptr %trans, ptr %diag, ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %B, ptr %ldb, ptr %info) {
entry:
  call void @"ejlstr$dtrtrs_64_$libblastrampoline"(ptr %uplo, ptr %trans, ptr %diag, ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %B, ptr %ldb, ptr %info, i64 1, i64 1, i64 1)
  ret void
}

define void @active_julia(ptr %uplo, ptr %trans, ptr %diag, ptr %n, ptr %nrhs, ptr %A, ptr %dA, ptr %lda, ptr %B, ptr %dB, ptr %ldb, ptr %info) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_julia, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %trans, metadata !"enzyme_const", ptr %diag, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %nrhs, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", ptr %ldb, metadata !"enzyme_const", ptr %info)
  ret void
}

define void @f_cblas(i32 %layout, i32 %uplo, i32 %trans, i32 %diag, i32 %n, i32 %nrhs, ptr %A, i32 %lda, ptr %B, i32 %ldb, ptr %info) {
entry:
  call void @cblas_dtrtrs(i32 %layout, i32 %uplo, i32 %trans, i32 %diag, i32 %n, i32 %nrhs, ptr %A, i32 %lda, ptr %B, i32 %ldb, ptr %info)
  ret void
}

define void @active_cblas(i32 %layout, i32 %uplo, i32 %trans, i32 %diag, i32 %n, i32 %nrhs, ptr %A, ptr %dA, i32 %lda, ptr %B, ptr %dB, i32 %ldb, ptr %info) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_cblas, metadata !"enzyme_const", i32 %layout, metadata !"enzyme_const", i32 %uplo, metadata !"enzyme_const", i32 %trans, metadata !"enzyme_const", i32 %diag, metadata !"enzyme_const", i32 %n, metadata !"enzyme_const", i32 %nrhs, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", i32 %lda, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", i32 %ldb, metadata !"enzyme_const", ptr %info)
  ret void
}

; B is a local buffer that the derivative reads. Its initialization must be
; kept even though the primal result is not needed.
define double @f_local_B(ptr %A) {
entry:
  %uplo = alloca i8, align 1
  %trans = alloca i8, align 1
  %diag = alloca i8, align 1
  %n = alloca i64, align 8
  %nrhs = alloca i64, align 8
  %lda = alloca i64, align 8
  %ldb = alloca i64, align 8
  %info = alloca i64, align 8
  %B = alloca [2 x double], align 8
  store i8 85, ptr %uplo, align 1
  store i8 78, ptr %trans, align 1
  store i8 78, ptr %diag, align 1
  store i64 2, ptr %n, align 8
  store i64 1, ptr %nrhs, align 8
  store i64 2, ptr %lda, align 8
  store i64 2, ptr %ldb, align 8
  store double 3.000000e+00, ptr %B, align 8
  call void @dtrtrs_64_(ptr %uplo, ptr %trans, ptr %diag, ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %B, ptr %ldb, ptr %info, i64 1, i64 1, i64 1)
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
; CHECK: call void @[[VEC_AB:fwddiffe2f_real[^ (]*]](

; CHECK-LABEL: define void @active_complex(
; CHECK: call void @[[COMPLEX:fwddiffef_complex[^ (]*]](

; CHECK-LABEL: define void @active_julia(
; CHECK: call void @[[JULIA:fwddiffef_julia[^ (]*]](

; CHECK-LABEL: define void @active_cblas(
; CHECK: call void @[[CBLAS:fwddiffef_cblas[^ (]*]](

; CHECK-LABEL: define double @active_local_B(
; CHECK: call {{.*}}double @[[LOCAL_B:fwddiffef_local_B[^ (]*]](

; Active B only: primal dtrtrs_64_, then TriSolve (dtrsv_64_ for nrhs==1, dtrsm_64_ otherwise) on dB; no copy/trmm/axpy.
; CHECK: define internal void @[[B_ONLY]](
; CHECK-NOT: dcopy_64_
; CHECK-NOT: dtrmm_64_
; CHECK-NOT: daxpy_64_
; CHECK: call void @dtrtrs_64_(ptr %uplo, ptr %trans, ptr %diag, ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %B, ptr %ldb, ptr %info, i64 1, i64 1, i64 1)
; CHECK: call void @dtrsv_64_(ptr %uplo, ptr %trans, ptr %diag, ptr %n, ptr %A, ptr %lda, ptr %"B'", ptr %byref.incb{{[^,]*}}, i64 1, i64 1, i64 1)
; CHECK: store i8 76, ptr %[[SIDE_B:.+]], align 1
; CHECK: store double 1.000000e+00, ptr %[[ONE_B:.+]], align 8
; CHECK: call void @dtrsm_64_(ptr %[[SIDE_B]], ptr %uplo, ptr %trans, ptr %diag, ptr %n, ptr %nrhs, ptr %[[ONE_B]], ptr %A, ptr %lda, ptr %"B'", ptr %ldb, i64 1, i64 1, i64 1, i64 1)
; CHECK: ret void

; Active A + B: primal dtrtrs_64_ FIRST, then TriMatMulAdd (dtrmv/dtrmm) with -1.0, then TriSolve (dtrsv/dtrsm) on dB.
; CHECK: define internal void @[[AB]](
; CHECK: call void @dtrtrs_64_(ptr %uplo, ptr %trans, ptr %diag, ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %B, ptr %ldb, ptr %info, i64 1, i64 1, i64 1)
; CHECK: store i8 76, ptr %[[SIDE_L:.+]], align 1
; CHECK: store double -1.000000e+00, ptr %[[MONE:.+]], align 8
; CHECK: call void @dcopy_64_(
; CHECK: call void @dtrmv_64_(ptr %uplo, ptr %trmv.trans{{[^,]*}}, ptr %byref.diag.N{{[^,]*}}, ptr %byref.vec.len{{[^,]*}},
; CHECK: call void @daxpy_64_(
; CHECK: call void @dcopy_64_(
; CHECK: call void @dtrmm_64_(ptr %[[SIDE_L]], ptr %uplo, ptr %trans, ptr %byref.diag.N{{[^,]*}}, ptr %byref.m.eff{{[^,]*}}, ptr %byref.n.eff{{[^,]*}}, ptr %[[MONE]],
; CHECK: call void @daxpy_64_(
; CHECK: call void @dtrsv_64_(ptr %uplo, ptr %trans, ptr %diag, ptr %n, ptr %A, ptr %lda, ptr %"B'", ptr %byref.incb{{[^,]*}}, i64 1, i64 1, i64 1)
; CHECK: call void @dtrsm_64_(ptr %{{.+}}, ptr %uplo, ptr %trans, ptr %diag, ptr %n, ptr %nrhs, ptr %{{.+}}, ptr %A, ptr %lda, ptr %"B'", ptr %ldb, i64 1, i64 1, i64 1, i64 1)
; CHECK: ret void

; Const B: only primal dtrtrs_64_.
; CHECK: define internal void @[[CONST_B]](
; CHECK-NOT: dcopy_64_
; CHECK-NOT: dtrmm_64_
; CHECK-NOT: daxpy_64_
; CHECK: call void @dtrtrs_64_(ptr %uplo, ptr %trans, ptr %diag, ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %B, ptr %ldb, ptr %info, i64 1, i64 1, i64 1)
; CHECK-NEXT: ret void

; Vector forward mode (width 2): primal first, then two lanes of TriMatMulAdd + TriSolve.
; CHECK: define internal void @[[VEC_AB]](
; CHECK: call void @dtrtrs_64_(ptr %uplo, ptr %trans, ptr %diag, ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %B, ptr %ldb, ptr %info, i64 1, i64 1, i64 1)
; CHECK: call void @dtrmm_64_(
; CHECK: call void @dtrsm_64_(ptr %{{.+}}, ptr %uplo, ptr %trans, ptr %diag, ptr %n, ptr %nrhs, ptr %{{.+}}, ptr %A, ptr %lda, ptr %{{.+}}, ptr %ldb, i64 1, i64 1, i64 1, i64 1)
; CHECK: call void @dtrmm_64_(
; CHECK: call void @dtrsm_64_(ptr %{{.+}}, ptr %uplo, ptr %trans, ptr %diag, ptr %n, ptr %nrhs, ptr %{{.+}}, ptr %A, ptr %lda, ptr %{{.+}}, ptr %ldb, i64 1, i64 1, i64 1, i64 1)
; CHECK: ret void

; Complex ztrtrs_64_: must use {-1.0, 0.0} and {1.0, 0.0} complex constants.
; CHECK: define internal void @[[COMPLEX]](
; CHECK: call void @ztrtrs_64_(ptr %uplo, ptr %trans, ptr %diag, ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %B, ptr %ldb, ptr %info, i64 1, i64 1, i64 1)
; CHECK: store <2 x double> <double -1.000000e+00, double 0.000000e+00>, ptr %[[ZMONE:.+]], align 16
; CHECK: store <2 x double> <double 1.000000e+00, double 0.000000e+00>, ptr %byref.fp.one{{[^,]*}}, align 16
; CHECK: call void @zcopy_64_(
; CHECK: call void @ztrmv_64_(
; CHECK: call void @ztrmm_64_(ptr %{{.+}}, ptr %uplo, ptr %trans, ptr %byref.diag.N{{[^,]*}}, ptr %byref.m.eff{{[^,]*}}, ptr %byref.n.eff{{[^,]*}}, ptr %[[ZMONE]],
; CHECK: call void @zaxpy_64_(
; CHECK: call void @ztrsv_64_(
; CHECK: call void @ztrsm_64_(ptr %{{.+}}, ptr %uplo, ptr %trans, ptr %diag, ptr %n, ptr %nrhs, ptr %{{.+}}, ptr %A, ptr %lda, ptr %"B'", ptr %ldb, i64 1, i64 1, i64 1, i64 1)
; CHECK: ret void

; Julia ejlstr$...$libblastrampoline renaming preserved.
; CHECK: define internal void @[[JULIA]](
; CHECK: call void @"ejlstr$dtrtrs_64_$libblastrampoline"(
; CHECK: call void @"ejlstr$dcopy_64_$libblastrampoline"(
; CHECK: call void @"ejlstr$dtrmv_64_$libblastrampoline"(
; CHECK: call void @"ejlstr$dtrmm_64_$libblastrampoline"(
; CHECK: call void @"ejlstr$daxpy_64_$libblastrampoline"(
; CHECK: call void @"ejlstr$dtrsv_64_$libblastrampoline"(
; CHECK: call void @"ejlstr$dtrsm_64_$libblastrampoline"(
; CHECK: ret void

; Standard i32-enum CBLAS cblas_dtrtrs: CblasLeft=141 and CblasNonUnit=131 in cblas_dtrmm, CblasLeft=141 in cblas_dtrsm.
; CHECK: define internal void @[[CBLAS]](
; CHECK: call void @cblas_dtrtrs(i32 %layout, i32 %uplo, i32 %trans, i32 %diag, i32 %n, i32 %nrhs, ptr %A, i32 %lda, ptr %B, i32 %ldb, ptr %info)
; CHECK: call void @cblas_dcopy(
; CHECK: call void @cblas_dtrmv(i32 %layout, i32 %uplo, i32 %{{.+}}, i32 131,
; CHECK: call void @cblas_dtrmm(i32 %layout, i32 141, i32 %uplo, i32 %trans, i32 131,
; CHECK: call void @cblas_daxpy(
; CHECK: call void @cblas_dtrsv(i32 %layout, i32 %uplo, i32 %trans, i32 %diag, i32 %n, ptr %A, i32 %lda, ptr %"B'", i32 %{{.+}})
; CHECK: call void @cblas_dtrsm(i32 %layout, i32 141, i32 %uplo, i32 %trans, i32 %diag, i32 %n, i32 %nrhs, double 1.000000e+00, ptr %A, i32 %lda, ptr %"B'", i32 %ldb)
; CHECK: ret void

; Local primal B initialization and primal trtrs call must be preserved when returnPrimal = false.
; CHECK: define internal double @[[LOCAL_B]](
; CHECK: store double 3.000000e+00, ptr %B, align 8
; CHECK: call void @dtrtrs_64_(
; CHECK: call void @dcopy_64_(
; CHECK: call void @dtrmm_64_(
; CHECK: call void @daxpy_64_(
; CHECK: call void @dtrsm_64_(
