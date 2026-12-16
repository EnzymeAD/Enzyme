; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme,instcombine" -enzyme-preopt=false -enzyme-detect-readthrow=0 -S | FileCheck %s

declare void @cblas_dtrmv(i32, i32, i32, i32, i32, ptr, i32, ptr, i32)
declare void @__enzyme_autodiff(...)

define void @f_rowmajor(i32 %uplo, i32 %trans, i32 %diag, i32 %n, ptr noalias %A, i32 %lda, ptr noalias %x, i32 %incx) {
entry:
  call void @cblas_dtrmv(i32 101, i32 %uplo, i32 %trans, i32 %diag, i32 %n, ptr %A, i32 %lda, ptr %x, i32 %incx)
  ret void
}

define void @df_rowmajor(i32 %uplo, i32 %trans, i32 %diag, i32 %n, ptr %A, ptr %dA, i32 %lda, ptr %x, ptr %dx, i32 %incx) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_rowmajor, metadata !"enzyme_const", i32 %uplo, metadata !"enzyme_const", i32 %trans, metadata !"enzyme_const", i32 %diag, metadata !"enzyme_const", i32 %n, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", i32 %lda, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i32 %incx)
  ret void
}

define void @f_colmajor(i32 %uplo, i32 %trans, i32 %diag, i32 %n, ptr noalias %A, i32 %lda, ptr noalias %x, i32 %incx) {
entry:
  call void @cblas_dtrmv(i32 102, i32 %uplo, i32 %trans, i32 %diag, i32 %n, ptr %A, i32 %lda, ptr %x, i32 %incx)
  ret void
}

define void @df_colmajor(i32 %uplo, i32 %trans, i32 %diag, i32 %n, ptr %A, ptr %dA, i32 %lda, ptr %x, ptr %dx, i32 %incx) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_colmajor, metadata !"enzyme_const", i32 %uplo, metadata !"enzyme_const", i32 %trans, metadata !"enzyme_const", i32 %diag, metadata !"enzyme_const", i32 %n, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", i32 %lda, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i32 %incx)
  ret void
}

; CHECK-LABEL: define internal void @diffef_rowmajor(
; CblasRowMajor (101): TriRank1Update iterates over rows so dA updates are contiguous (stride 1).
; CHECK: call void @cblas_daxpy(i32 %{{.+}}, double %{{.+}}, ptr %{{.+}}, i32 %{{.+}}, ptr %{{.+}}, i32 1)

; CHECK-LABEL: define internal void @diffef_colmajor(
; CblasColMajor (102): column updates to dA use stride 1.
; CHECK: call void @cblas_daxpy(i32 %{{.+}}, double %{{.+}}, ptr %{{.+}}, i32 %{{.+}}, ptr %{{.+}}, i32 1)
