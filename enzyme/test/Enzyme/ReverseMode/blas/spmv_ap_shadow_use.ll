; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -enzyme-detect-readthrow=0 -S | FileCheck %s

; The derivative of spmv with respect to the packed matrix accumulates into its
; shadow. Here the packed matrix is loaded from memory, so its shadow only
; exists if the call is known to use it.

declare void @dspmv_64_(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, i64)

define void @f(ptr %uplo, ptr %n, ptr %alpha, ptr %app, ptr %x, ptr %incx, ptr %beta, ptr %y, ptr %incy) {
entry:
  %ap = load ptr, ptr %app
  call void @dspmv_64_(ptr %uplo, ptr %n, ptr %alpha, ptr %ap, ptr %x, ptr %incx, ptr %beta, ptr %y, ptr %incy, i64 1)
  ret void
}

declare void @__enzyme_autodiff(...)

define void @active(ptr %uplo, ptr %n, ptr %alpha, ptr %app, ptr %dapp, ptr %x, ptr %incx, ptr %beta, ptr %y, ptr %dy, ptr %incy) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %alpha, metadata !"enzyme_dup", ptr %app, ptr %dapp, metadata !"enzyme_const", ptr %x, metadata !"enzyme_const", ptr %incx, metadata !"enzyme_const", ptr %beta, metadata !"enzyme_dup", ptr %y, ptr %dy, metadata !"enzyme_const", ptr %incy)
  ret void
}

; CHECK: define internal void @diffef(
; CHECK: %[[dap:.+]] = load ptr, ptr %"app'"
; CHECK: call void @dspmv_64_(ptr %uplo, ptr %n, ptr %alpha, ptr %ap, ptr %x, ptr %incx, ptr %beta, ptr %y, ptr %incy, i64 1)
; CHECK: call void @dspr2_64_(ptr %uplo, ptr %n, ptr %alpha, ptr %x, ptr %incx, ptr %"y'", ptr %incy, ptr %[[dap]], i64 1)
; CHECK: ret void
