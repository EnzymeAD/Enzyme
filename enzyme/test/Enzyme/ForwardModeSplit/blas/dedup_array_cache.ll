; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -enzyme-detect-readthrow=0 -S | FileCheck %s

; ForwardModeSplit executes in forward order (nrm2 tangent, then scal tangent).
; When the augmented primal deduplicates the shared x cache between nrm2 and
; scal, ForwardModeSplit must NOT free the shared buffer at nrm2 (which would
; cause a use-after-free in scal), and must free it exactly once after scal.

declare double @cblas_dnrm2(i32, ptr, i32)
declare void @cblas_dscal(i32, double, ptr, i32)
declare void @__enzyme_fwdsplit(...)

define void @f_normalize(i32 %n, ptr %x) {
entry:
  %r = call double @cblas_dnrm2(i32 %n, ptr %x, i32 1)
  %inv = fdiv double 1.0, %r
  call void @cblas_dscal(i32 %n, double %inv, ptr %x, i32 1)
  ret void
}

define void @active_normalize(i32 %n, ptr %x, ptr %dx, ptr %tape) {
entry:
  call void (...) @__enzyme_fwdsplit(ptr @f_normalize,
    metadata !"enzyme_const", i32 %n,
    metadata !"enzyme_dup", ptr %x, ptr %dx,
    ptr %tape)
  ret void
}

; CHECK-LABEL: define internal void @fwddiffef_normalize(
; CHECK: call fast double @cblas_ddot(
; CHECK-NOT: !enzyme_cache_free
; CHECK: call void @cblas_dscal(
; CHECK: call void @cblas_daxpy(
; CHECK: call void @free(ptr nonnull %{{.*}}), !enzyme_cache_free
; CHECK-NOT: !enzyme_cache_free
; CHECK: ret void
