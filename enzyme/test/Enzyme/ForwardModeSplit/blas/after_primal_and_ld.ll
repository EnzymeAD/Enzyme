; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -enzyme-detect-readthrow=0 -S | FileCheck %s

; 1) ForwardModeSplit of a routine with AfterPrimal (dtrsm_) must free the
;    cached post-primal array after the AfterPrimal tangent operations, not
;    before them.
; 2) ForwardModeSplit of a routine whose primal matrix is cached (dtrmm_ with
;    ldb > m) must pass the contiguous cached leading dimension to the tangent
;    rule rather than the original ldb.

declare void @dtrsm_(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, i64, i64, i64, i64)
declare void @dtrmm_(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, i64, i64, i64, i64)
declare void @__enzyme_fwdsplit(...)

define void @f_trsm(ptr %side, ptr %uplo, ptr %transa, ptr %diag, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %lda, ptr %B, ptr %ldb) {
entry:
  call void @dtrsm_(ptr %side, ptr %uplo, ptr %transa, ptr %diag, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %lda, ptr %B, ptr %ldb, i64 1, i64 1, i64 1, i64 1)
  ret void
}

define void @active_trsm(ptr %side, ptr %uplo, ptr %transa, ptr %diag, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %dA, ptr %lda, ptr %B, ptr %dB, ptr %ldb, ptr %tape) {
entry:
  call void (...) @__enzyme_fwdsplit(ptr @f_trsm,
    metadata !"enzyme_const", ptr %side,
    metadata !"enzyme_const", ptr %uplo,
    metadata !"enzyme_const", ptr %transa,
    metadata !"enzyme_const", ptr %diag,
    metadata !"enzyme_const", ptr %m,
    metadata !"enzyme_const", ptr %n,
    metadata !"enzyme_const", ptr %alpha,
    metadata !"enzyme_dup", ptr %A, ptr %dA,
    metadata !"enzyme_const", ptr %lda,
    metadata !"enzyme_dup", ptr %B, ptr %dB,
    metadata !"enzyme_const", ptr %ldb,
    ptr %tape)
  ret void
}

define void @f_trmm(ptr %side, ptr %uplo, ptr %transa, ptr %diag, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %lda, ptr %B, ptr %ldb) {
entry:
  call void @dtrmm_(ptr %side, ptr %uplo, ptr %transa, ptr %diag, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %lda, ptr %B, ptr %ldb, i64 1, i64 1, i64 1, i64 1)
  ret void
}

define void @active_trmm(ptr %side, ptr %uplo, ptr %transa, ptr %diag, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %dA, ptr %lda, ptr %B, ptr %dB, ptr %ldb, ptr %tape) {
entry:
  call void (...) @__enzyme_fwdsplit(ptr @f_trmm,
    metadata !"enzyme_const", ptr %side,
    metadata !"enzyme_const", ptr %uplo,
    metadata !"enzyme_const", ptr %transa,
    metadata !"enzyme_const", ptr %diag,
    metadata !"enzyme_const", ptr %m,
    metadata !"enzyme_const", ptr %n,
    metadata !"enzyme_const", ptr %alpha,
    metadata !"enzyme_dup", ptr %A, ptr %dA,
    metadata !"enzyme_const", ptr %lda,
    metadata !"enzyme_dup", ptr %B, ptr %dB,
    metadata !"enzyme_const", ptr %ldb,
    ptr %tape)
  ret void
}

; CHECK-LABEL: define internal void @fwddiffef_trsm(
; CHECK: tail call void @free(ptr nonnull %tapeArg)
; CHECK-NOT: tail call void @free(ptr nonnull %tape.ext
; CHECK: call void @dtrmm_(
; CHECK-NOT: tail call void @free(ptr nonnull %tape.ext
; CHECK: call void @dtrsm_(ptr %byref.side, ptr %byref.uplo, ptr %byref.transa, ptr %byref.diag, ptr %byref.m, ptr %byref.n, ptr %byref.constant.fp.1.0, ptr %tape.ext.A, ptr %{{.+}}, ptr %"B'", ptr %byref.ldb, i64 1, i64 1, i64 1, i64 1)
; CHECK: tail call void @free(ptr nonnull %tape.ext.A)
; CHECK: tail call void @free(ptr nonnull %tape.ext.B)
; CHECK: ret void

; CHECK-LABEL: define internal void @fwddiffef_trmm(
; CHECK: tail call void @free(ptr nonnull %tapeArg)
; CHECK: call void @dtrmm_(ptr %byref.side, ptr %byref.uplo, ptr %byref.transa, ptr %byref.diag, ptr %byref.m, ptr %byref.n, ptr %byref.alpha, ptr %tape.ext.A, ptr %{{.+}}, ptr %"B'", ptr %byref.ldb, i64 1, i64 1, i64 1, i64 1)
; CHECK: call void @dtrmm_(ptr %byref.side, ptr %byref.uplo, ptr %byref.transa, ptr %byref.diag.N.i, ptr %byref.m.eff.i, ptr %byref.n.eff.i, ptr %byref.alpha, ptr %{{.+}}, ptr %byref.lda, ptr %{{.+}}, ptr %byref.inner.i, i64 1, i64 1, i64 1, i64 1)
; CHECK: tail call void @free(ptr nonnull %tape.ext.A)
; CHECK: tail call void @free(ptr nonnull %tape.ext.B1)
; CHECK: ret void
