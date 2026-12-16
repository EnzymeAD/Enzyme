; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -enzyme-detect-readthrow=0 -S | FileCheck %s

declare void @dtrmm_64_(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, i64, i64, i64, i64)
declare void @dtrtrs_64_(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, i64, i64, i64)
declare void @cblas_dtrtrs(i32, i32, i32, i32, i32, i32, ptr, i32, ptr, i32, ptr)

declare void @__enzyme_autodiff(...)

define void @f_trmm(ptr noalias %side, ptr noalias %uplo, ptr noalias %trans, ptr noalias %diag, ptr noalias %m, ptr noalias %n, ptr noalias %alpha, ptr noalias %A, ptr noalias %lda, ptr noalias %B, ptr noalias %ldb) {
entry:
  call void @dtrmm_64_(ptr %side, ptr %uplo, ptr %trans, ptr %diag, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %lda, ptr %B, ptr %ldb, i64 1, i64 1, i64 1, i64 1)
  ret void
}

define void @f_trtrs(ptr noalias %uplo, ptr noalias %trans, ptr noalias %diag, ptr noalias %n, ptr noalias %nrhs, ptr noalias %A, ptr noalias %lda, ptr noalias %B, ptr noalias %ldb, ptr noalias %info) {
entry:
  call void @dtrtrs_64_(ptr %uplo, ptr %trans, ptr %diag, ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %B, ptr %ldb, ptr %info, i64 1, i64 1, i64 1)
  ret void
}

define void @f_cblas_trtrs(i32 %layout, i32 %uplo, i32 %trans, i32 %diag, i32 %n, i32 %nrhs, ptr noalias %A, i32 %lda, ptr noalias %B, i32 %ldb, ptr noalias %info) {
entry:
  call void @cblas_dtrtrs(i32 %layout, i32 %uplo, i32 %trans, i32 %diag, i32 %n, i32 %nrhs, ptr %A, i32 %lda, ptr %B, i32 %ldb, ptr %info)
  ret void
}

define void @active_trmm(ptr %side, ptr %uplo, ptr %trans, ptr %diag, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %dA, ptr %lda, ptr %B, ptr %dB, ptr %ldb) {
  call void (...) @__enzyme_autodiff(ptr @f_trmm, metadata !"enzyme_const", ptr %side, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %trans, metadata !"enzyme_const", ptr %diag, metadata !"enzyme_const", ptr %m, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %alpha, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", ptr %ldb)
  ret void
}

define void @active_trtrs(ptr %uplo, ptr %trans, ptr %diag, ptr %n, ptr %nrhs, ptr %A, ptr %dA, ptr %lda, ptr %B, ptr %dB, ptr %ldb, ptr %info) {
  call void (...) @__enzyme_autodiff(ptr @f_trtrs, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %trans, metadata !"enzyme_const", ptr %diag, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %nrhs, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", ptr %ldb, metadata !"enzyme_const", ptr %info)
  ret void
}

define void @active_cblas_trtrs(i32 %layout, i32 %uplo, i32 %trans, i32 %diag, i32 %n, i32 %nrhs, ptr %A, ptr %dA, i32 %lda, ptr %B, ptr %dB, i32 %ldb, ptr %info) {
  call void (...) @__enzyme_autodiff(ptr @f_cblas_trtrs, metadata !"enzyme_const", i32 %layout, metadata !"enzyme_const", i32 %uplo, metadata !"enzyme_const", i32 %trans, metadata !"enzyme_const", i32 %diag, metadata !"enzyme_const", i32 %n, metadata !"enzyme_const", i32 %nrhs, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", i32 %lda, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", i32 %ldb, metadata !"enzyme_const", ptr %info)
  ret void
}

; CHECK-LABEL: define void @active_trmm(
; CHECK: call void @[[TRMM:diffef_trmm[^ (]*]](

; CHECK-LABEL: define void @active_trtrs(
; CHECK: call void @[[TRTRS:diffef_trtrs[^ (]*]](

; CHECK-LABEL: define void @active_cblas_trtrs(
; CHECK: call void @[[CT:diffef_cblas_trtrs[^ (]*]](

; trmm reverse: recursive TriRankKUpdate helper (dgemm + inline add, no dgemv loop), then dtrmm_64_.
; CHECK: define internal void @[[TRMM]](
; CHECK-NOT: dgemv_64_
; CHECK: call void @dtrmm_64_(
; CHECK: call void @[[TRK_BLK:__enzyme_tri_rank_k_blk_d_64_[^ (]*]](
; CHECK: call void @daxpy_64_(
; CHECK: call void @dtrmm_64_(
; CHECK: ret void

; CHECK: define internal void @[[TRK_BLK]](
; CHECK: alloca [16384 x double]
; CHECK: call void @[[TRK_REC:__enzyme_tri_rank_k_rec_d_64_[^ (]*]](
; CHECK: ret void

; CHECK: define internal void @[[TRK_REC]](
; CHECK: icmp sle i64 %{{.*}}, 128
; CHECK: call void @dgemm_64_(
; CHECK: call void @dgemm_64_(
; CHECK: call void @[[TRK_REC]](
; CHECK: call void @[[TRK_REC]](
; CHECK: ret void

; trtrs reverse: solves dB via TriSolve (dtrsv_64_/dtrsm_64_) and updates dA via TriRankKUpdate (no malloc/dlacpy).
; CHECK: define internal void @[[TRTRS]](
; CHECK-NOT: @malloc
; CHECK-NOT: dlacpy_64_
; CHECK: call void @dtrtrs_64_(
; CHECK-NOT: dtrtrs_64_
; CHECK: call void @dtrsv_64_(
; CHECK: call void @dtrsm_64_(
; CHECK: call void @[[TRK_BLK]](
; CHECK: call void @daxpy_64_(
; CHECK: ret void

; CBLAS i32-enum trtrs reverse: CblasLeft = 141 passed to cblas_dtrsm, cblas_dtrsv for nrhs == 1.
; CHECK: define internal void @[[CT]](
; CHECK-NOT: @malloc
; CHECK: call void @cblas_dtrtrs(i32 %layout, i32 %uplo, i32 %trans, i32 %diag, i32 %n, i32 %nrhs, ptr %A, i32 %lda, ptr %B, i32 %ldb, ptr %info)
; CHECK-NOT: cblas_dtrtrs
; CHECK: call void @cblas_dtrsv(i32 %layout, i32 %uplo,
; CHECK: call void @cblas_dtrsm(i32 %layout, i32 141, i32 %uplo,
; CHECK: call void @[[CTRK_BLK:__enzyme_tri_rank_k_blk_cblas_d_[^ (]*]](i32 %layout,
; CHECK: call void @cblas_daxpy(
; CHECK: ret void

; CHECK: define internal void @[[CTRK_BLK]](
; CHECK: alloca [16384 x double]
; CHECK: call void @[[CTRK_REC:__enzyme_tri_rank_k_rec_cblas_d_[^ (]*]](
; CHECK: ret void

; CHECK: define internal void @[[CTRK_REC]](i32 %[[LAY:[^,]+]],
; CHECK: icmp sle i32 %{{.*}}, 128
; CHECK: call void @cblas_dgemm(i32 %[[LAY]],
; CHECK: call void @cblas_dgemm(i32 %[[LAY]],
; CHECK: call void @[[CTRK_REC]](
; CHECK: call void @[[CTRK_REC]](
; CHECK: ret void
