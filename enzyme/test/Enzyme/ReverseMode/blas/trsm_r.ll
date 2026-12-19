; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -enzyme-detect-readthrow=0 -S | FileCheck %s

declare void @dtrsm_64_(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, i64, i64, i64, i64)
declare void @"ejlstr$dtrsm_64_$libblastrampoline"(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, i64, i64, i64, i64) "enzyme_math"="dtrsm_64_"
declare void @cblas_dtrsm(i32, i32, i32, i32, i32, i32, i32, double, ptr, i32, ptr, i32)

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

; Active B only: single reverse dtrsm_64_ with alpha, no copy/gemm/axpy.
; CHECK: define internal void @[[B_ONLY]](
; CHECK-NOT: dcopy_64_
; CHECK-NOT: dgemm_64_
; CHECK-NOT: daxpy_64_
; CHECK: call void @dtrsm_64_(ptr %side, ptr %uplo, ptr %trans, ptr %diag, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %lda, ptr %B, ptr %ldb, i64 1, i64 1, i64 1, i64 1)
; CHECK: call void @dtrsm_64_(ptr %side, ptr %uplo, ptr %byref.transpose.transa, ptr %diag, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %lda, ptr %"B'", ptr %ldb, i64 1, i64 1, i64 1, i64 1)
; CHECK-NEXT: ret void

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
