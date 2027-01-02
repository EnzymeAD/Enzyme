; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -enzyme-detect-readthrow=0 -S | FileCheck %s

declare void @dtrsm_64_(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, i64, i64, i64, i64)
declare void @"ejlstr$dtrsm_64_$libblastrampoline"(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, i64, i64, i64, i64) "enzyme_math"="dtrsm_64_"
declare void @cblas_dtrsm(i32, i32, i32, i32, i32, i32, i32, double, ptr, i32, ptr, i32)
declare i32 @cublasDtrsm_v2(ptr, i32, i32, i32, i32, i32, i32, ptr, ptr, i32, ptr, i32)

declare void @__enzyme_autodiff(...)

define void @f_real(ptr noalias %side, ptr noalias %uplo, ptr noalias %trans, ptr noalias %diag, ptr noalias %m, ptr noalias %n, ptr noalias %alpha, ptr noalias %A, ptr noalias %lda, ptr noalias %B, ptr noalias %ldb) {
entry:
  call void @dtrsm_64_(ptr %side, ptr %uplo, ptr %trans, ptr %diag, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %lda, ptr %B, ptr %ldb, i64 1, i64 1, i64 1, i64 1)
  ret void
}

define void @active_B_only(ptr %side, ptr %uplo, ptr %trans, ptr %diag, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %lda, ptr %B, ptr %dB, ptr %ldb) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_real, metadata !"enzyme_const", ptr %side, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %trans, metadata !"enzyme_const", ptr %diag, metadata !"enzyme_const", ptr %m, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %alpha, metadata !"enzyme_const", ptr %A, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", ptr %ldb)
  ret void
}

define void @active_AB(ptr %side, ptr %uplo, ptr %trans, ptr %diag, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %dA, ptr %lda, ptr %B, ptr %dB, ptr %ldb) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_real, metadata !"enzyme_const", ptr %side, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %trans, metadata !"enzyme_const", ptr %diag, metadata !"enzyme_const", ptr %m, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %alpha, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", ptr %ldb)
  ret void
}

define void @rtact_AB(ptr %side, ptr %uplo, ptr %trans, ptr %diag, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %dA, ptr %lda, ptr %B, ptr %dB, ptr %ldb) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_real, metadata !"enzyme_runtime_activity", metadata !"enzyme_const", ptr %side, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %trans, metadata !"enzyme_const", ptr %diag, metadata !"enzyme_const", ptr %m, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %alpha, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", ptr %ldb)
  ret void
}

define void @active_A_constB(ptr %side, ptr %uplo, ptr %trans, ptr %diag, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %dA, ptr %lda, ptr %B, ptr %ldb) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_real, metadata !"enzyme_const", ptr %side, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %trans, metadata !"enzyme_const", ptr %diag, metadata !"enzyme_const", ptr %m, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %alpha, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %B, metadata !"enzyme_const", ptr %ldb)
  ret void
}

define void @vec_active_AB(ptr %side, ptr %uplo, ptr %trans, ptr %diag, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %dA0, ptr %dA1, ptr %lda, ptr %B, ptr %dB0, ptr %dB1, ptr %ldb) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_real, metadata !"enzyme_width", i64 2, metadata !"enzyme_const", ptr %side, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %trans, metadata !"enzyme_const", ptr %diag, metadata !"enzyme_const", ptr %m, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %alpha, metadata !"enzyme_dup", ptr %A, ptr %dA0, ptr %dA1, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_dup", ptr %B, ptr %dB0, ptr %dB1, metadata !"enzyme_const", ptr %ldb)
  ret void
}

; Overwrite flags, A, and B after dtrsm_64_ to exercise post-primal caching of
; side/uplo/trans/diag, A, and post-call X (= B).
define void @f_overwrite(ptr %side, ptr %uplo, ptr %trans, ptr %diag, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %lda, ptr %B, ptr %ldb) {
entry:
  call void @dtrsm_64_(ptr %side, ptr %uplo, ptr %trans, ptr %diag, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %lda, ptr %B, ptr %ldb, i64 1, i64 1, i64 1, i64 1)
  store i8 82, ptr %side, align 1
  store i8 76, ptr %uplo, align 1
  store i8 84, ptr %trans, align 1
  store i8 85, ptr %diag, align 1
  store double 0.0, ptr %A, align 8
  store double 0.0, ptr %B, align 8
  ret void
}

define void @active_ow_AB(ptr %side, ptr %uplo, ptr %trans, ptr %diag, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %dA, ptr %lda, ptr %B, ptr %dB, ptr %ldb) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_overwrite, metadata !"enzyme_const", ptr %side, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %trans, metadata !"enzyme_const", ptr %diag, metadata !"enzyme_const", ptr %m, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %alpha, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", ptr %ldb)
  ret void
}

define void @f_julia(ptr noalias %side, ptr noalias %uplo, ptr noalias %trans, ptr noalias %diag, ptr noalias %m, ptr noalias %n, ptr noalias %alpha, ptr noalias %A, ptr noalias %lda, ptr noalias %B, ptr noalias %ldb) {
entry:
  call void @"ejlstr$dtrsm_64_$libblastrampoline"(ptr %side, ptr %uplo, ptr %trans, ptr %diag, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %lda, ptr %B, ptr %ldb, i64 1, i64 1, i64 1, i64 1)
  ret void
}

define void @active_julia(ptr %side, ptr %uplo, ptr %trans, ptr %diag, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %dA, ptr %lda, ptr %B, ptr %dB, ptr %ldb) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_julia, metadata !"enzyme_const", ptr %side, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %trans, metadata !"enzyme_const", ptr %diag, metadata !"enzyme_const", ptr %m, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %alpha, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", ptr %ldb)
  ret void
}

define void @f_cblas(i32 %layout, i32 %side, i32 %uplo, i32 %trans, i32 %diag, i32 %m, i32 %n, double %alpha, ptr noalias %A, i32 %lda, ptr noalias %B, i32 %ldb) {
entry:
  call void @cblas_dtrsm(i32 %layout, i32 %side, i32 %uplo, i32 %trans, i32 %diag, i32 %m, i32 %n, double %alpha, ptr %A, i32 %lda, ptr %B, i32 %ldb)
  ret void
}

define void @active_cblas(i32 %layout, i32 %side, i32 %uplo, i32 %trans, i32 %diag, i32 %m, i32 %n, double %alpha, ptr %A, ptr %dA, i32 %lda, ptr %B, ptr %dB, i32 %ldb) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_cblas, metadata !"enzyme_const", i32 %layout, metadata !"enzyme_const", i32 %side, metadata !"enzyme_const", i32 %uplo, metadata !"enzyme_const", i32 %trans, metadata !"enzyme_const", i32 %diag, metadata !"enzyme_const", i32 %m, metadata !"enzyme_const", i32 %n, metadata !"enzyme_const", double %alpha, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", i32 %lda, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", i32 %ldb)
  ret void
}

define void @active_alpha_only(ptr %side, ptr %uplo, ptr %trans, ptr %diag, ptr %m, ptr %n, ptr %alpha, ptr %dalpha, ptr %A, ptr %lda, ptr %B, ptr %dB, ptr %ldb) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_real, metadata !"enzyme_const", ptr %side, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %trans, metadata !"enzyme_const", ptr %diag, metadata !"enzyme_const", ptr %m, metadata !"enzyme_const", ptr %n, metadata !"enzyme_dup", ptr %alpha, ptr %dalpha, metadata !"enzyme_const", ptr %A, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", ptr %ldb)
  ret void
}

define void @active_alpha_constB(ptr %side, ptr %uplo, ptr %trans, ptr %diag, ptr %m, ptr %n, ptr %alpha, ptr %dalpha, ptr %A, ptr %lda, ptr %B, ptr %ldb) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_real, metadata !"enzyme_const", ptr %side, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %trans, metadata !"enzyme_const", ptr %diag, metadata !"enzyme_const", ptr %m, metadata !"enzyme_const", ptr %n, metadata !"enzyme_dup", ptr %alpha, ptr %dalpha, metadata !"enzyme_const", ptr %A, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %B, metadata !"enzyme_const", ptr %ldb)
  ret void
}

define void @active_alpha_ow_AB(ptr %side, ptr %uplo, ptr %trans, ptr %diag, ptr %m, ptr %n, ptr %alpha, ptr %dalpha, ptr %A, ptr %dA, ptr %lda, ptr %B, ptr %dB, ptr %ldb) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_overwrite, metadata !"enzyme_const", ptr %side, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %trans, metadata !"enzyme_const", ptr %diag, metadata !"enzyme_const", ptr %m, metadata !"enzyme_const", ptr %n, metadata !"enzyme_dup", ptr %alpha, ptr %dalpha, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", ptr %ldb)
  ret void
}

define void @rtact_alpha_AB(ptr %side, ptr %uplo, ptr %trans, ptr %diag, ptr %m, ptr %n, ptr %alpha, ptr %dalpha, ptr %A, ptr %dA, ptr %lda, ptr %B, ptr %dB, ptr %ldb) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_real, metadata !"enzyme_runtime_activity", metadata !"enzyme_const", ptr %side, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %trans, metadata !"enzyme_const", ptr %diag, metadata !"enzyme_const", ptr %m, metadata !"enzyme_const", ptr %n, metadata !"enzyme_dup", ptr %alpha, ptr %dalpha, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", ptr %ldb)
  ret void
}

define void @f_cublas(ptr %h, i32 %side, i32 %uplo, i32 %trans, i32 %diag, i32 %m, i32 %n, ptr %alpha, ptr %A, i32 %lda, ptr %B, i32 %ldb) {
entry:
  %st = call i32 @cublasDtrsm_v2(ptr %h, i32 %side, i32 %uplo, i32 %trans, i32 %diag, i32 %m, i32 %n, ptr %alpha, ptr %A, i32 %lda, ptr %B, i32 %ldb)
  ret void
}

define void @active_cublas_alpha(ptr %h, i32 %side, i32 %uplo, i32 %trans, i32 %diag, i32 %m, i32 %n, ptr %alpha, ptr %dalpha, ptr %A, i32 %lda, ptr %B, ptr %dB, i32 %ldb) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_cublas, metadata !"enzyme_const", ptr %h, metadata !"enzyme_const", i32 %side, metadata !"enzyme_const", i32 %uplo, metadata !"enzyme_const", i32 %trans, metadata !"enzyme_const", i32 %diag, metadata !"enzyme_const", i32 %m, metadata !"enzyme_const", i32 %n, metadata !"enzyme_dup", ptr %alpha, ptr %dalpha, metadata !"enzyme_const", ptr %A, metadata !"enzyme_const", i32 %lda, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", i32 %ldb)
  ret void
}

; CHECK-LABEL: define void @active_B_only(
; CHECK: call void @[[B_ONLY:diffef_real[^ (]*]](

; CHECK-LABEL: define void @active_AB(
; CHECK: call void @[[AB:diffef_real[^ (]*]](

; CHECK-LABEL: define void @rtact_AB(
; CHECK: call void @[[RTACT:diffef_real[^ (]*]](

; CHECK-LABEL: define void @active_A_constB(
; CHECK: call void @[[CONST_B:diffef_real[^ (]*]](

; CHECK-LABEL: define void @vec_active_AB(
; CHECK: call void @[[VEC:diffe2f_real[^ (]*]](

; CHECK-LABEL: define void @active_ow_AB(
; CHECK: call void @[[OW:diffef_overwrite[^ (]*]](

; CHECK-LABEL: define void @active_julia(
; CHECK: call void @[[JULIA:diffef_julia[^ (]*]](

; CHECK-LABEL: define void @active_cblas(
; CHECK: call void @[[CBLAS:diffef_cblas[^ (]*]](

; CHECK-LABEL: define void @active_alpha_only(
; CHECK: call void @[[ALPHA_ONLY:diffef_real[^ (]*]](

; CHECK-LABEL: define void @active_alpha_constB(
; CHECK: call void @[[ALPHA_CONSTB:diffef_real[^ (]*]](

; CHECK-LABEL: define void @active_alpha_ow_AB(
; CHECK: call void @[[ALPHA_OW:diffef_overwrite[^ (]*]](

; CHECK-LABEL: define void @rtact_alpha_AB(
; CHECK: call void @[[RTACT_ALPHA:diffef_real[^ (]*]](

; CHECK-LABEL: define void @active_cublas_alpha(
; CHECK: call void @[[CUBLAS_ALPHA:diffef_cublas[^ (]*]](

; Active B only: single-RHS dtrsv_64_ fast path and multi-RHS dtrsm_64_, no copy/gemm/axpy.
; CHECK: define internal void @[[B_ONLY]](
; CHECK-NOT: dcopy_64_
; CHECK-NOT: dgemm_64_
; CHECK-NOT: daxpy_64_
; CHECK: call void @dtrsm_64_(ptr %side, ptr %uplo, ptr %trans, ptr %diag, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %lda, ptr %B, ptr %ldb, i64 1, i64 1, i64 1, i64 1)
; CHECK: call void @dtrsm_64_(ptr %side, ptr %uplo, ptr %byref.transpose.transa, ptr %diag, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %lda, ptr %"B'", ptr %ldb, i64 1, i64 1, i64 1, i64 1)
; CHECK: call void @dtrsv_64_(
; CHECK: ret void

; Active A + B: primal dtrsm_64_, then single in-place TriSolveAdjA (no dcopy, single reverse dtrsm(1.0) on dB, TriRankKUpdate, dscal by alpha).
; CHECK: define internal void @[[AB]](
; CHECK-NOT: dcopy_64_
; CHECK: call void @dtrsm_64_(ptr %side, ptr %uplo, ptr %trans, ptr %diag, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %lda, ptr %B, ptr %ldb, i64 1, i64 1, i64 1, i64 1)
; CHECK-NOT: dcopy_64_
; CHECK: call void @dtrsm_64_(ptr %side, ptr %uplo, ptr %byref.transpose.transa, ptr %diag, ptr %m, ptr %n, ptr %byref.fp.one{{[^,]*}}, ptr %A, ptr %lda, ptr %"B'", ptr %ldb, i64 1, i64 1, i64 1, i64 1)
; CHECK: call void @__enzyme_tri_rank_k_blk_d_64_{{[^\(]*}}(
; CHECK: call void @daxpy_64_(
; CHECK: call void @dscal_64_(
; CHECK-NOT: dtrsm_64_
; CHECK: ret void

; CHECK: define internal void @__enzyme_tri_rank_k_rec_d_64_{{[^\(]*}}(
; CHECK: call void @dgemm_64_(
; CHECK: call void @dgemm_64_(

; Runtime activity guard: TriSolveAdjA runs when A and B are both runtime-active; the standalone B solve runs only when A is runtime-inactive and B is runtime-active.
; CHECK: define internal void @[[RTACT]](
; CHECK: %rt.tmp.inactive.A = icmp eq ptr %"A'", %A
; CHECK: %rt.tmp.inactive.B = icmp eq ptr %"B'", %B
; CHECK: %rt.inactive.A = or i1 %rt.tmp.inactive.A, %rt.tmp.inactive.B
; CHECK: br i1 %rt.inactive.A,
; CHECK: call void @__enzyme_tri_rank_k_blk_d_64_{{[^\(]*}}(
; CHECK: %rt.skip.B = or i1 %rt.inactive.B,
; CHECK: br i1 %rt.skip.B,
; CHECK: call void @dtrsm_64_(

; Active A, const B: only primal dtrsm_64_.
; CHECK: define internal void @[[CONST_B]](
; CHECK-NOT: dcopy_64_
; CHECK-NOT: dgemm_64_
; CHECK-NOT: daxpy_64_
; CHECK: call void @dtrsm_64_(ptr %side, ptr %uplo, ptr %trans, ptr %diag, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %lda, ptr %B, ptr %ldb, i64 1, i64 1, i64 1, i64 1)
; CHECK-NOT: dtrsm_64_
; CHECK: ret void

; Vector reverse mode (width 2): two lanes of single-solve TriSolveAdjA (each with dtrsm + TriRankKUpdate + dscal).
; CHECK: define internal void @[[VEC]](
; CHECK-NOT: dcopy_64_
; CHECK: call void @dtrsm_64_(ptr %side, ptr %uplo, ptr %trans, ptr %diag, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %lda, ptr %B, ptr %ldb, i64 1, i64 1, i64 1, i64 1)
; CHECK: call void @dtrsm_64_(
; CHECK: call void @__enzyme_tri_rank_k_blk_d_64_{{[^\(]*}}(
; CHECK: call void @dscal_64_(
; CHECK: call void @dtrsm_64_(
; CHECK: call void @__enzyme_tri_rank_k_blk_d_64_{{[^\(]*}}(
; CHECK: call void @dscal_64_(
; CHECK-NOT: dtrsm_64_
; CHECK: ret void

; Overwritten flags/A/B: primal dtrsm_64_, then post-primal loads of side/uplo/trans/diag and cache allocations for A and B before the overwriting stores.
; CHECK: define internal void @[[OW]](
; CHECK-NOT: dcopy_64_
; CHECK: call void @dtrsm_64_(ptr %side, ptr %uplo, ptr %trans, ptr %diag, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %lda, ptr %B, ptr %ldb, i64 1, i64 1, i64 1, i64 1)
; CHECK: %avld.side = load i8, ptr %side
; CHECK: %avld.uplo = load i8, ptr %uplo
; CHECK: %avld.transa = load i8, ptr %trans
; CHECK: %avld.diag = load i8, ptr %diag
; CHECK: %[[cacheA:.+]] = {{(tail )?}}call {{.*}}@malloc(
; CHECK: %[[cacheB:.+]] = {{(tail )?}}call {{.*}}@malloc(
; CHECK: store i8 82, ptr %side
; CHECK: call void @dtrsm_64_(
; CHECK: call void @__enzyme_tri_rank_k_blk_d_64_{{[^\(]*}}(
; CHECK: call void @dscal_64_(
; CHECK: {{(tail )?}}call void @free(ptr nonnull %[[cacheA]])
; CHECK: {{(tail )?}}call void @free(ptr nonnull %[[cacheB]])
; CHECK: ret void

; Julia renaming preserved across all emitted BLAS calls.
; CHECK: define internal void @[[JULIA]](
; CHECK-NOT: ejlstr$dcopy_64_
; CHECK: call void @"ejlstr$dtrsm_64_$libblastrampoline"(
; CHECK: call void @"ejlstr$dtrsm_64_$libblastrampoline"(
; CHECK: call void @__enzyme_tri_rank_k_blk_d_64__ejlstr_libblastrampoline_{{[^\(]*}}(
; CHECK: call void @"ejlstr$daxpy_64_$libblastrampoline"(
; CHECK: call void @"ejlstr$dscal_64_$libblastrampoline"(
; CHECK-NOT: ejlstr$dtrsm_64_
; CHECK: ret void

; CHECK: define internal void @__enzyme_tri_rank_k_rec_d_64__ejlstr_libblastrampoline_{{[^\(]*}}(
; CHECK: call void @"ejlstr$dgemm_64_$libblastrampoline"(

; Standard i32-enum CBLAS cblas_dtrsm.
; CHECK: define internal void @[[CBLAS]](
; CHECK-NOT: cblas_dcopy
; CHECK: call void @cblas_dtrsm(i32 %layout, i32 %side, i32 %uplo, i32 %trans, i32 %diag, i32 %m, i32 %n, double %alpha, ptr %A, i32 %lda, ptr %B, i32 %ldb)
; CHECK: call void @cblas_dtrsm(i32 %layout, i32 %side, i32 %uplo, i32 %{{.+}}, i32 %diag, i32 %m, i32 %n, double 1.000000e+00, ptr %A, i32 %lda, ptr %"B'", i32 %ldb)
; CHECK: call void @__enzyme_tri_rank_k_blk_cblas_d_{{[^\(]*}}(
; CHECK: call void @cblas_daxpy(
; CHECK: call void @cblas_dscal(
; CHECK-NOT: cblas_dtrsm
; CHECK: ret void

; CHECK: define internal void @__enzyme_tri_rank_k_rec_cblas_d_{{[^\(]*}}(
; CHECK: call void @cblas_dgemm(i32 %{{.+}},

; Active alpha + B (const A): pre-primal cache of B before dtrsm_64_, single
; in-place solve on dB (dispatching single-RHS to dtrsv_64_) with alpha = 1,
; dot with cached B_in into dalpha, scale dB by alpha, and free B_in (no
; temporary AB allocation or second solve).
; CHECK: define internal void @[[ALPHA_ONLY]](
; CHECK: %[[inB:.+]] = {{(tail )?}}call {{.*}}@malloc(
; CHECK: call void @dtrsm_64_(ptr %side, ptr %uplo, ptr %trans, ptr %diag, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %lda, ptr %B, ptr %ldb, i64 1, i64 1, i64 1, i64 1)
; CHECK-NOT: @malloc(
; CHECK: call void @dtrsm_64_(ptr %side, ptr %uplo, ptr %byref.transpose.transa, ptr %diag, ptr %m, ptr %n, ptr %byref.constant.fp.1.0{{[^,]*}}, ptr %A, ptr %lda, ptr %"B'", ptr %ldb, i64 1, i64 1, i64 1, i64 1)
; CHECK: call void @dtrsv_64_(
; CHECK: call fast double @ddot_64_(ptr %byref.mat.size{{[^,]*}}, ptr %"B'", ptr %byref.constant.one{{[^,]*}}, ptr %[[inB]], ptr %byref.constant.one{{[^)]*}})
; CHECK: call void @dscal_64_(
; CHECK-NOT: dtrsm_64_
; CHECK: {{(tail )?}}call void @free(ptr nonnull %[[inB]])
; CHECK-NEXT: ret void

; Active alpha with const B: no pre-primal cache and no reverse calls.
; CHECK: define internal void @[[ALPHA_CONSTB]](
; CHECK-NOT: @malloc(
; CHECK: call void @dtrsm_64_(ptr %side, ptr %uplo, ptr %trans, ptr %diag, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %lda, ptr %B, ptr %ldb, i64 1, i64 1, i64 1, i64 1)
; CHECK-NOT: @malloc(
; CHECK-NOT: dtrsm_64_
; CHECK: ret void

; Dual pre-primal (input B) + post-primal (A and X = B) caching when flags/A/B
; are overwritten after dtrsm_64_ and alpha, A, and B are all active: single
; in-place solve on dB shared by dalpha, dA (TriRankKUpdate), and dB scaling.
; CHECK: define internal void @[[ALPHA_OW]](
; CHECK: %[[owInB:.+]] = {{(tail )?}}call {{.*}}@malloc(
; CHECK: call void @dtrsm_64_(ptr %side, ptr %uplo, ptr %trans, ptr %diag, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %lda, ptr %B, ptr %ldb, i64 1, i64 1, i64 1, i64 1)
; CHECK: %avld.side = load i8, ptr %side
; CHECK: %avld.uplo = load i8, ptr %uplo
; CHECK: %avld.transa = load i8, ptr %trans
; CHECK: %avld.diag = load i8, ptr %diag
; CHECK: %[[owA:.+]] = {{(tail )?}}call {{.*}}@malloc(
; CHECK: %[[owB:.+]] = {{(tail )?}}call {{.*}}@malloc(
; CHECK: store i8 82, ptr %side
; CHECK-NOT: @malloc(
; CHECK: call void @dtrsm_64_(ptr %byref.side, ptr %byref.uplo, ptr %byref.transpose.transa, ptr %byref.diag, ptr %byref.m, ptr %byref.n, ptr %byref.constant.fp.1.0{{[^,]*}}, ptr %[[owA]], ptr %{{.+}}, ptr %"B'", ptr %byref.ldb, i64 1, i64 1, i64 1, i64 1)
; CHECK: call fast double @ddot_64_(
; CHECK: call void @__enzyme_tri_rank_k_blk_d_64_{{[^\(]*}}(
; CHECK: call void @dscal_64_(
; CHECK-NOT: dtrsm_64_
; CHECK: {{(tail )?}}call void @free(ptr nonnull %[[owInB]])
; CHECK: {{(tail )?}}call void @free(ptr nonnull %[[owA]])
; CHECK: {{(tail )?}}call void @free(ptr nonnull %[[owB]])
; CHECK: ret void

; Runtime activity with active alpha, A, and B: standalone A skips when alpha
; is runtime-active, and standalone B skips when either alpha or A is
; runtime-active.
; CHECK: define internal void @[[RTACT_ALPHA]](
; CHECK: %rt.skip.A.alpha = xor i1 %rt.inactive.alpha, true
; CHECK: %rt.skip.A = or i1 %rt.inactive.A, %rt.skip.A.alpha
; CHECK: %rt.skip.B.alpha = xor i1 %rt.inactive.alpha, true
; CHECK: %rt.skip.B = or i1 %rt.inactive.B, %rt.skip.B.alpha
; CHECK: %rt.skip.B.A = xor i1 %rt.inactive.A, true
; CHECK: %rt.skip.B{{[0-9]+}} = or i1 %rt.skip.B, %rt.skip.B.A

; cuBLAS active alpha: pre-primal cache, single in-place solve on dB, dot, scale,
; and free all stay on the device (no temporary AB allocation, no host malloc/free).
; CHECK: define internal void @[[CUBLAS_ALPHA]](
; CHECK-NOT: @malloc(
; CHECK: call i32 @cudaMalloc(ptr %[[CU_INB_SLOT:.+]],
; CHECK-NEXT: %[[CU_INB:.+]] = load ptr, ptr %[[CU_INB_SLOT]]
; CHECK: call void @cublasDgeam(ptr %h, i32 0, i32 0, i32 %m, i32 %n, ptr %byref.cache.one, ptr %B, i32 %ldb, ptr %byref.cache.zero, ptr %[[CU_INB]], i32 %m, ptr %[[CU_INB]], i32 %m)
; CHECK: call i32 @cublasDtrsm_v2(ptr %h, i32 %side, i32 %uplo, i32 %trans, i32 %diag, i32 %m, i32 %n, ptr %alpha, ptr %A, i32 %lda, ptr %B, i32 %ldb)
; CHECK-NOT: @cudaMalloc(
; CHECK: call {{(void|i32)}} @cublasDtrsm_v2(ptr %h, i32 %side, i32 %uplo, i32 %{{.+}}, i32 %diag, i32 %m, i32 %n, ptr %byref.constant.fp.1.0{{[^,]*}}, ptr %A, i32 %lda, ptr %"B'", i32 %ldb)
; CHECK-NOT: cublasDtrsm_v2(
; CHECK: call void @cublasDdot_v2(
; CHECK: call void @cublasDgeam(ptr %h, i32 0, i32 0, i32 %m, i32 %n, ptr %byref.fp.zero{{[^,]*}}, ptr %"B'", i32 %ldb, ptr %alpha, ptr %"B'", i32 %ldb, ptr %"B'", i32 %ldb)
; CHECK: call i32 @cudaFree(ptr %[[CU_INB]])
; CHECK-NOT: @free(
; CHECK: ret void
