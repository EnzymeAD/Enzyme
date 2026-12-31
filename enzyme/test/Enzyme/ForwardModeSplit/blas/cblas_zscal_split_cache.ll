; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -enzyme-detect-readthrow=0 -S | FileCheck %s

; alpha of a CBLAS complex routine is passed by pointer: if it is overwritten
; before the tangent is computed, the tangent must use a cached copy of it.

declare void @cblas_zscal(i32, ptr, ptr, i32)
declare void @__enzyme_fwdsplit(...)

define void @f(i32 %n, ptr %alpha, ptr %x) {
entry:
  call void @cblas_zscal(i32 %n, ptr %alpha, ptr %x, i32 1)
  store double 0.0, ptr %alpha
  ret void
}

define void @active(i32 %n, ptr %alpha, ptr %dalpha, ptr %x, ptr %dx, ptr %tape) {
entry:
  call void (...) @__enzyme_fwdsplit(ptr @f, metadata !"enzyme_const", i32 %n, metadata !"enzyme_dup", ptr %alpha, ptr %dalpha, metadata !"enzyme_dup", ptr %x, ptr %dx, ptr %tape)
  ret void
}

; CHECK: define internal ptr @augmented_f(
; CHECK: %avld.alpha = load <2 x double>, ptr %alpha, align 8
; CHECK: call void @cblas_zscal(i32 %n, ptr %alpha, ptr %x, i32 1)

; CHECK: define internal void @fwddiffef(
; CHECK: %byref.alpha = alloca <2 x double>, align 16
; CHECK: store <2 x double> %tape.ext.alpha, ptr %byref.alpha, align 16
; CHECK: call void @cblas_zscal(i32 %n, ptr %byref.alpha, ptr %"x'", i32 1)
; CHECK-NEXT: call void @cblas_zaxpy(i32 %n, ptr %"alpha'", ptr %tape.ext.x1, i32 1, ptr %"x'", i32 1)
