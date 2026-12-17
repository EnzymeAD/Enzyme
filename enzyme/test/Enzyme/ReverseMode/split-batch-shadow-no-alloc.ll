; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s

; In split mode (width > 1), the shadow of %p comes from the tape, so
; @diffe2helper and @fwddiffe2helper must not allocate unused shadow memory.

declare void @__enzyme_autodiff(...)
declare ptr @__enzyme_augmentfwd(...)
declare void @__enzyme_fwdsplit(...)

declare noalias ptr @malloc(i64)
declare void @free(ptr)
declare void @keep(ptr) nofree "enzyme_inactive"

define internal void @helper(ptr %x) noinline {
entry:
  %p = call noalias ptr @malloc(i64 8)
  call void @keep(ptr %p)
  %v = load double, ptr %x, align 8
  %m = fmul double %v, 2.000000e+00
  store double %m, ptr %p, align 8
  %res = load double, ptr %p, align 8
  store double %res, ptr %x, align 8
  call void @free(ptr %p)
  ret void
}

define void @caller(ptr %x) {
entry:
  call void @helper(ptr %x)
  %v = load double, ptr %x, align 8
  %m = fmul double %v, %v
  store double %m, ptr %x, align 8
  ret void
}

define void @test_reverse_batch(ptr %x, ptr %dx1, ptr %dx2) {
entry:
  call void (...) @__enzyme_autodiff(ptr @caller, metadata !"enzyme_width", i64 2, metadata !"enzyme_dup", ptr %x, ptr %dx1, ptr %dx2)
  ret void
}

define void @test_fwdsplit_batch(ptr %x, ptr %dx1, ptr %dx2) {
entry:
  %t = call ptr (...) @__enzyme_augmentfwd(ptr @helper, metadata !"enzyme_width", i64 2, metadata !"enzyme_dup", ptr %x, ptr %dx1, ptr %dx2)
  call void (...) @__enzyme_fwdsplit(ptr @helper, metadata !"enzyme_nofree", metadata !"enzyme_width", i64 2, metadata !"enzyme_dup", ptr %x, ptr %dx1, ptr %dx2, ptr %t)
  ret void
}

; CHECK-LABEL: define internal void @diffe2helper(
; CHECK-NOT: @malloc(
; CHECK:   call void @free(
; CHECK:   call void @free(
; CHECK:   ret void

; CHECK-LABEL: define internal void @fwddiffe2helper(
; CHECK-NOT: @malloc(
; CHECK:   ret void
