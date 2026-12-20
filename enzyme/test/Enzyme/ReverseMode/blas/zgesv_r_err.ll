; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme,verify" -enzyme-preopt=false -enzyme-detect-readthrow=0 -enzyme-runtime-error -S | FileCheck %s

; Complex reverse mode for BLAS is not supported yet; with
; -enzyme-runtime-error the handler still emits the helpers after reporting the
; error, and the module must still verify.

declare void @zgesv_64_(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr)
declare void @__enzyme_autodiff(...)

define void @f_complex(ptr noalias %n, ptr noalias %nrhs, ptr noalias %A, ptr noalias %lda, ptr noalias %ipiv, ptr noalias %B, ptr noalias %ldb, ptr noalias %info) {
entry:
  call void @zgesv_64_(ptr %n, ptr %nrhs, ptr %A, ptr %lda, ptr %ipiv, ptr %B, ptr %ldb, ptr %info)
  ret void
}

define void @active_both(ptr %n, ptr %nrhs, ptr %A, ptr %dA, ptr %lda, ptr %ipiv, ptr %B, ptr %dB, ptr %ldb, ptr %info) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_complex, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %nrhs, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %ipiv, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", ptr %ldb, metadata !"enzyme_const", ptr %info)
  ret void
}

; CHECK: Complex inputs not yet supported in reverse mode for BLAS calls
; CHECK: define internal void @diffef_complex(
; CHECK: call i32 @puts(
; CHECK: call void @exit(i32 1)
