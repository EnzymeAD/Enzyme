; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -enzyme-detect-readthrow=0 -S | FileCheck %s

; In forward mode the derivative of a call is emitted next to the call, where
; the arguments of the call are still available. They must be used as they
; are, with their own increments, and not as if they had been cached into a
; contiguous buffer (as is done for the reverse pass).

declare void @dgemv_64_(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, i64)
declare void @__enzyme_fwddiff(...)

define void @f(ptr %trans, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %lda, ptr %x, ptr %incx, ptr %beta, ptr %y, ptr %incy) {
entry:
  call void @dgemv_64_(ptr %trans, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %lda, ptr %x, ptr %incx, ptr %beta, ptr %y, ptr %incy, i64 1)
  ret void
}

define void @active_beta(ptr %trans, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %lda, ptr %x, ptr %incx, ptr %beta, ptr %dbeta, ptr %y, ptr %dy, ptr %incy) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f, metadata !"enzyme_const", ptr %trans, metadata !"enzyme_const", ptr %m, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %alpha, metadata !"enzyme_const", ptr %A, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %x, metadata !"enzyme_const", ptr %incx, metadata !"enzyme_dup", ptr %beta, ptr %dbeta, metadata !"enzyme_dup", ptr %y, ptr %dy, metadata !"enzyme_const", ptr %incy)
  ret void
}

; CHECK: define internal void @fwddiffef(ptr %trans, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %lda, ptr %x, ptr %incx, ptr %beta, ptr %"beta'", ptr %y, ptr %"y'", ptr %incy)
; CHECK: load i64, ptr %incy
; CHECK: call void @dscal_64_(ptr %byref.eff.len, ptr %beta, ptr %"y'", ptr %byref.abs.inc.i)
; CHECK: call void @daxpy_64_(ptr %byref.eff.len{{[0-9]*}}, ptr %"beta'", ptr %y, ptr %incy, ptr %"y'", ptr %incy)
; CHECK: call void @dgemv_64_(ptr %trans, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %lda, ptr %x, ptr %incx, ptr %beta, ptr %y, ptr %incy, i64 1)
