; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -enzyme-detect-readthrow=0 -S | FileCheck %s

; getrs has no derivative rule of its own: its calls in the function that is
; differentiated are redirected to a function that calls the row interchanges
; and the triangular solves it consists of, which is differentiated instead.

declare void @dgetrs_64_(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, i64)
declare void @__enzyme_autodiff(...)

define void @f_real(ptr %trans, ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %ipiv, ptr %B, ptr %ldb, ptr %info) {
entry:
  call void @dgetrs_64_(ptr %trans, ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %ipiv, ptr %B, ptr %ldb, ptr %info, i64 1)
  ret void
}

define void @const_AB(ptr %trans, ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %ipiv, ptr %B, ptr %ldb, ptr %info) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_real, metadata !"enzyme_const", ptr %trans, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %nrhs, metadata !"enzyme_const", ptr %A, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %ipiv, metadata !"enzyme_const", ptr %B, metadata !"enzyme_const", ptr %ldb, metadata !"enzyme_const", ptr %info)
  ret void
}

define void @active_B(ptr %trans, ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %ipiv, ptr %B, ptr %dB, ptr %ldb, ptr %info) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_real, metadata !"enzyme_const", ptr %trans, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %nrhs, metadata !"enzyme_const", ptr %A, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %ipiv, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", ptr %ldb, metadata !"enzyme_const", ptr %info)
  ret void
}

define void @active_AB(ptr %trans, ptr %n, ptr %nrhs, ptr %A, ptr %dA, ptr %lda, ptr %ipiv, ptr %B, ptr %dB, ptr %ldb, ptr %info) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_real, metadata !"enzyme_const", ptr %trans, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %nrhs, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %ipiv, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", ptr %ldb, metadata !"enzyme_const", ptr %info)
  ret void
}

; CHECK-LABEL: define void @const_AB(
; CHECK: call void @[[CONST:diffef_real[^ (]*]](
; CHECK-LABEL: define void @active_B(
; CHECK: call void @[[ACTB:diffef_real[^ (]*]](
; CHECK-LABEL: define void @active_AB(
; CHECK: call void @[[ACTAB:diffef_real[^ (]*]](

; Nothing is differentiated if neither the factors nor the right-hand side are
; active. The function that getrs is redirected to frees nothing, so it is
; called as it is.
; CHECK: define internal void @[[CONST]](ptr %trans, ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %ipiv, ptr %B, ptr %ldb, ptr %info)
; CHECK-NEXT: entry:
; CHECK-NEXT:   call void @__enzyme_lowered_dgetrs_64_(ptr %trans, ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %ipiv, ptr %B, ptr %ldb, ptr %info)

; CHECK: define internal void @[[ACTB]](
; CHECK: call void @[[LOWB:diffe__enzyme_lowered_dgetrs_64_[^ (]*]](ptr %trans, ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %ipiv, ptr %B, ptr %"B'", ptr %ldb, ptr %info)

; The forward pass interchanges the rows and then solves with L and with U, or
; solves with U and with L and then interchanges the rows back if the system
; is transposed. The reverse pass undoes these in the opposite order, with the
; transposed solves. No call of the forward pass is followed by a copy of its
; arguments: the solves are known not to overwrite the factors or the pivots.
; CHECK: define internal void @[[LOWB]](
; CHECK: %[[UPLO1:.+]] = select i1 %[[NORMAL:.+]], ptr @getrs.L, ptr @getrs.U
; CHECK-NEXT:   %[[UPLO2:.+]] = select i1 %[[NORMAL]], ptr @getrs.U, ptr @getrs.L
; CHECK-NEXT:   %[[DIAG1:.+]] = select i1 %[[NORMAL]], ptr @getrs.U, ptr @getrs.N
; CHECK-NEXT:   %[[DIAG2:.+]] = select i1 %[[NORMAL]], ptr @getrs.N, ptr @getrs.U
; CHECK: br i1 %[[NORMAL]], label %interchange, label %interchange.end

; CHECK: interchange:
; CHECK-NEXT:   call void @dlaswp_64_(ptr %nrhs, ptr %B, ptr %ldb, ptr @getrs.one, ptr %n, ptr %ipiv, ptr @getrs.one)
; CHECK-NEXT:   br label %interchange.end

; CHECK: vector:
; CHECK-NEXT:   call void @dtrsv_64_(ptr %[[UPLO1]], ptr %trans, ptr %[[DIAG1]], ptr %n, ptr %A, ptr %lda, ptr %B, ptr @getrs.one, i64 1, i64 1, i64 1)
; CHECK-NEXT:   call void @dtrsv_64_(ptr %[[UPLO2]], ptr %trans, ptr %[[DIAG2]], ptr %n, ptr %A, ptr %lda, ptr %B, ptr @getrs.one, i64 1, i64 1, i64 1)
; CHECK-NEXT:   br label %solved

; CHECK: matrix:
; CHECK-NEXT:   call void @dtrsm_64_(ptr @getrs.L, ptr %[[UPLO1]], ptr %trans, ptr %[[DIAG1]], ptr %n, ptr %nrhs, ptr @getrs.fp.one, ptr %A, ptr %lda, ptr %B, ptr %ldb, i64 1, i64 1, i64 1, i64 1)
; CHECK-NEXT:   call void @dtrsm_64_(ptr @getrs.L, ptr %[[UPLO2]], ptr %trans, ptr %[[DIAG2]], ptr %n, ptr %nrhs, ptr @getrs.fp.one, ptr %A, ptr %lda, ptr %B, ptr %ldb, i64 1, i64 1, i64 1, i64 1)
; CHECK-NEXT:   br label %solved

; CHECK: call void @dlaswp_64_(ptr %nrhs, ptr %B, ptr %ldb, ptr @getrs.one, ptr %n, ptr %ipiv, ptr @getrs.minus.one)
; CHECK: store i64 0, ptr %info, align 4

; CHECK: invertentry:
; CHECK-NEXT:   ret void

; CHECK: invertinterchange:
; CHECK: %[[INC:.+]] = load i64, ptr @getrs.one, align 4
; CHECK-NEXT:   %[[NEG:.+]] = sub i64 %{{.+}}, %[[INC]]
; CHECK-NEXT:   store i64 %[[NEG]], ptr %byref.Sub, align 4
; CHECK-NEXT:   call void @dlaswp_64_(ptr %nrhs, ptr %"B'", ptr %ldb, ptr @getrs.one, ptr %n, ptr %ipiv, ptr %byref.Sub)
; CHECK-NEXT:   br label %invertentry

; CHECK: invertvector:
; CHECK: call void @dtrsv_64_(ptr %[[UPLO2]], ptr %byref.transpose.trans, ptr %[[DIAG2]], ptr %n, ptr %A, ptr %lda, ptr %"B'", ptr @getrs.one, i64 1, i64 1, i64 1)
; CHECK: call void @dtrsv_64_(ptr %[[UPLO1]], ptr %byref.transpose.trans{{[0-9]+}}, ptr %[[DIAG1]], ptr %n, ptr %A, ptr %lda, ptr %"B'", ptr @getrs.one, i64 1, i64 1, i64 1)

; CHECK: invertmatrix:
; CHECK: call void @dtrsm_64_(ptr @getrs.L, ptr %[[UPLO2]], ptr %byref.transpose.transa, ptr %[[DIAG2]], ptr %n, ptr %nrhs, ptr @getrs.fp.one, ptr %A, ptr %lda, ptr %"B'", ptr %ldb, i64 1, i64 1, i64 1, i64 1)
; CHECK: call void @dtrsm_64_(ptr @getrs.L, ptr %[[UPLO1]], ptr %byref.transpose.transa{{[0-9]+}}, ptr %[[DIAG1]], ptr %n, ptr %nrhs, ptr @getrs.fp.one, ptr %A, ptr %lda, ptr %"B'", ptr %ldb, i64 1, i64 1, i64 1, i64 1)

; CHECK: %[[BACK:.+]] = load i64, ptr @getrs.minus.one, align 4
; CHECK-NEXT:   %[[FWD:.+]] = sub i64 %{{.+}}, %[[BACK]]
; CHECK-NEXT:   store i64 %[[FWD]], ptr %[[SUB:byref.Sub[0-9]+]], align 4
; CHECK-NEXT:   call void @dlaswp_64_(ptr %nrhs, ptr %"B'", ptr %ldb, ptr @getrs.one, ptr %n, ptr %ipiv, ptr %[[SUB]])

; CHECK: define internal void @[[ACTAB]](
; CHECK: call void @[[LOWAB:diffe__enzyme_lowered_dgetrs_64_[^ (]*]](ptr %trans, ptr %n, ptr %nrhs, ptr %A, ptr %"A'", ptr %lda, ptr %ipiv, ptr %B, ptr %"B'", ptr %ldb, ptr %info)

; With active factors, the solution of each solve is kept for the adjoint of
; its factor.
; CHECK: define internal void @[[LOWAB]](
; CHECK: vector:
; CHECK-NEXT:   call void @dtrsv_64_(ptr %[[UPLO1:.+]], ptr %trans, ptr %[[DIAG1:.+]], ptr %n, ptr %A, ptr %lda, ptr %B, ptr @getrs.one, i64 1, i64 1, i64 1)
; CHECK: %[[Y:malloccall[0-9]*]] = tail call noalias nonnull ptr @malloc(
; CHECK: call void @dcopy_64_(ptr %n, ptr %B, ptr @getrs.one, ptr %[[Y]],
; CHECK-NEXT:   call void @dtrsv_64_(ptr %[[UPLO2:.+]], ptr %trans, ptr %[[DIAG2:.+]], ptr %n, ptr %A, ptr %lda, ptr %B, ptr @getrs.one, i64 1, i64 1, i64 1)
; CHECK: %[[X:malloccall[0-9]*]] = tail call noalias nonnull ptr @malloc(
; CHECK: call void @dcopy_64_(ptr %n, ptr %B, ptr @getrs.one, ptr %[[X]],

; CHECK: matrix:
; CHECK-NEXT:   call void @dtrsm_64_(ptr @getrs.L, ptr %[[UPLO1]], ptr %trans, ptr %[[DIAG1]], ptr %n, ptr %nrhs, ptr @getrs.fp.one, ptr %A, ptr %lda, ptr %B, ptr %ldb, i64 1, i64 1, i64 1, i64 1)
; CHECK: tail call noalias nonnull ptr @malloc(
; CHECK: call void @dtrsm_64_(ptr @getrs.L, ptr %[[UPLO2]], ptr %trans, ptr %[[DIAG2]], ptr %n, ptr %nrhs, ptr @getrs.fp.one, ptr %A, ptr %lda, ptr %B, ptr %ldb, i64 1, i64 1, i64 1, i64 1)
; CHECK: tail call noalias nonnull ptr @malloc(

; CHECK: invertvector:
; CHECK: call void @dtrsv_64_(ptr %[[UPLO2]], ptr %byref.transpose.trans, ptr %[[DIAG2]], ptr %n, ptr %A, ptr %lda, ptr %"B'", ptr @getrs.one, i64 1, i64 1, i64 1)
; CHECK: call void @daxpy_64_(
; CHECK: tail call void @free(
; CHECK: call void @dtrsv_64_(ptr %[[UPLO1]], ptr %byref.transpose.trans{{[0-9]+}}, ptr %[[DIAG1]], ptr %n, ptr %A, ptr %lda, ptr %"B'", ptr @getrs.one, i64 1, i64 1, i64 1)
; CHECK: call void @daxpy_64_(
; CHECK: tail call void @free(

; CHECK: invertmatrix:
; CHECK: call void @dtrsm_64_(ptr @getrs.L, ptr %[[UPLO2]], ptr %byref.transpose.transa, ptr %[[DIAG2]], ptr %n, ptr %nrhs, ptr %{{.+}}, ptr %A, ptr %lda, ptr %"B'", ptr %ldb, i64 1, i64 1, i64 1, i64 1)
; CHECK: call void @__enzyme_tri_rank_k_blk_d_64_
; CHECK: tail call void @free(
; CHECK: call void @dtrsm_64_(ptr @getrs.L, ptr %[[UPLO1]], ptr %byref.transpose.transa{{[0-9]+}}, ptr %[[DIAG1]], ptr %n, ptr %nrhs, ptr %{{.+}}, ptr %A, ptr %lda, ptr %"B'", ptr %ldb, i64 1, i64 1, i64 1, i64 1)
; CHECK: call void @__enzyme_tri_rank_k_blk_d_64_
; CHECK: tail call void @free(
