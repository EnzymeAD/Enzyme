; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -S | FileCheck %s

; Only y, the vector that axpy updates, is active: dy is left as it is, and no derivative call
; is emitted. The shadow of y is therefore not used, and must not be asked for: the pointer to
; y is the result of a call, whose shadow only exists if a user needs it.

declare void @cblas_daxpy(i32, double, ptr, i32, ptr, i32)

declare void @__enzyme_fwddiff(...)

define internal ptr @getbuf(ptr %obj) noinline {
entry:
  %p = load ptr, ptr %obj, align 8
  ret ptr %p
}

define void @f(ptr %obj, ptr %x, i32 %n, double %a) {
entry:
  %y = call ptr @getbuf(ptr %obj)
  call void @cblas_daxpy(i32 %n, double %a, ptr %x, i32 1, ptr %y, i32 1)
  ret void
}

define void @caller(ptr %obj, ptr %dobj, ptr %x, i32 %n, double %a) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f, ptr %obj, ptr %dobj, metadata !"enzyme_const", ptr %x, i32 %n, metadata !"enzyme_const", double %a)
  ret void
}

; CHECK: define internal void @fwddiffef(ptr{{.*}} %obj, ptr{{.*}} %"obj'", ptr{{.*}} %x, i32 %n, double %a)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %y = call ptr @getbuf(ptr %obj)
; CHECK-NEXT:   call void @cblas_daxpy(i32 %n, double %a, ptr %x, i32 1, ptr %y, i32 1)
; CHECK-NEXT:   ret void
