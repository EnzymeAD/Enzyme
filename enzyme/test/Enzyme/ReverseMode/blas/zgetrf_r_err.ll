; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme,verify" -enzyme-preopt=false -enzyme-detect-readthrow=0 -enzyme-runtime-error -S | FileCheck %s

; Complex reverse mode for BLAS is not supported yet; with
; -enzyme-runtime-error the handler still emits the helper after reporting the
; error, and the module must still verify.

declare void @zgetrf_64_(ptr, ptr, ptr, ptr, ptr, ptr)
declare void @__enzyme_autodiff(...)

define void @f_complex(ptr noalias %m, ptr noalias %n, ptr noalias %A, ptr noalias %lda, ptr noalias %ipiv, ptr noalias %info) {
entry:
  call void @zgetrf_64_(ptr %m, ptr %n, ptr %A, ptr %lda, ptr %ipiv, ptr %info)
  ret void
}

define void @active_complex(ptr %m, ptr %n, ptr %A, ptr %dA, ptr %lda, ptr %ipiv, ptr %info) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_complex, metadata !"enzyme_const", ptr %m, metadata !"enzyme_const", ptr %n, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %ipiv, metadata !"enzyme_const", ptr %info)
  ret void
}

; CHECK: Complex inputs not yet supported in reverse mode for BLAS calls
; CHECK: define internal void @diffef_complex(
; CHECK: call i32 @puts(
; CHECK: call void @exit(i32 1)
; CHECK: define internal void @__enzyme_getrf_rev_z_64__p0_p0_p0_p0_p0_p0_p0(
; CHECK: fcmp une <2 x double> %{{.+}}, zeroinitializer
; CHECK-NEXT: call i1 @llvm.vector.reduce.or.v2i1(
