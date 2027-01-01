; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -enzyme-detect-readthrow=0 -S | FileCheck %s

; Fortran syr2 takes a character uplo argument and therefore expects a trailing
; hidden string length of 1.

declare void @dsymv_64_(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, i64)
declare void @__enzyme_autodiff(...)

define void @f(ptr %uplo, ptr %n, ptr %alpha, ptr %A, ptr %lda, ptr %x, ptr %incx, ptr %beta, ptr %y, ptr %incy) {
entry:
  call void @dsymv_64_(ptr %uplo, ptr %n, ptr %alpha, ptr %A, ptr %lda, ptr %x, ptr %incx, ptr %beta, ptr %y, ptr %incy, i64 1)
  ret void
}

define void @active(ptr %uplo, ptr %n, ptr %alpha, ptr %A, ptr %dA, ptr %lda, ptr %x, ptr %incx, ptr %beta, ptr %y, ptr %dy, ptr %incy) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %alpha, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %x, metadata !"enzyme_const", ptr %incx, metadata !"enzyme_const", ptr %beta, metadata !"enzyme_dup", ptr %y, ptr %dy, metadata !"enzyme_const", ptr %incy)
  ret void
}

; CHECK: define internal void @diffef(
; CHECK: call void @dscal_64_(ptr %n, ptr %byref.constant.fp.2.0, ptr %"A'", ptr %byref.Add)
; CHECK: call void @dsyr2_64_(ptr %uplo, ptr %n, ptr %alpha, ptr %x, ptr %incx, ptr %"y'", ptr %incy, ptr %"A'", ptr %lda, i64 1)
; CHECK: call void @dscal_64_(ptr %n, ptr %byref.constant.fp.0.5, ptr %"A'", ptr %byref.Add{{[0-9]+}})
