; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -enzyme-detect-readthrow=0 -S | FileCheck %s

; With runtime activity the reverse pass compares the shadow of every active
; argument with the argument itself. y is the only active argument of this
; axpy, for which no derivative is emitted, so nothing else uses the shadow of
; y: it has to be kept for the comparison.

declare void @cblas_daxpy(i32, double, ptr, i32, ptr, i32)

define void @f(ptr %xp, ptr %yp) {
entry:
  %x = load ptr, ptr %xp
  %y = load ptr, ptr %yp
  call void @cblas_daxpy(i32 3, double 2.000000e+00, ptr %x, i32 1, ptr %y, i32 1)
  ret void
}

declare void @__enzyme_autodiff(...)

define void @active(ptr %xp, ptr %yp, ptr %dyp) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f, metadata !"enzyme_runtime_activity", metadata !"enzyme_const", ptr %xp, metadata !"enzyme_dup", ptr %yp, ptr %dyp)
  ret void
}

; CHECK: define internal void @diffef(ptr %xp, ptr %yp, ptr %"yp'")
; CHECK: %[[dy:.+]] = load ptr, ptr %"yp'"
; CHECK: %y = load ptr, ptr %yp
; CHECK: icmp eq ptr %[[dy]], %y
; CHECK: call void @cblas_daxpy(i32 3, double 2.000000e+00, ptr %x, i32 1, ptr %y, i32 1)
; CHECK: ret void
