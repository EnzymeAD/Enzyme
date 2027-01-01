; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -S | FileCheck %s

; alpha is passed by value and is the result of a call. The forward mode rule of axpy uses its
; shadow, so the call has to return it: it used to be taken to be zero, which dropped the
; dalpha * x term of dy.

declare void @cblas_daxpy(i32, double, ptr, i32, ptr, i32)

declare void @__enzyme_fwddiff(...)

define internal double @square(ptr %p) noinline {
entry:
  %v = load double, ptr %p, align 8
  %sq = fmul double %v, %v
  ret double %sq
}

define void @f(ptr %p, ptr %x, i32 %n, ptr %y) {
entry:
  %alpha = call double @square(ptr %p)
  call void @cblas_daxpy(i32 %n, double %alpha, ptr %x, i32 1, ptr %y, i32 1)
  ret void
}

define void @caller(ptr %p, ptr %dp, ptr %x, i32 %n, ptr %y, ptr %dy) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f, ptr %p, ptr %dp, metadata !"enzyme_const", ptr %x, i32 %n, ptr %y, ptr %dy)
  ret void
}

; CHECK: define internal void @fwddiffef(ptr{{.*}} %p, ptr{{.*}} %"p'", ptr{{.*}} %x, i32 %n, ptr{{.*}} %y, ptr{{.*}} %"y'")
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[RES:.+]] = call {{.*}}{ double, double } @fwddiffesquare(ptr %p, ptr %"p'")
; CHECK-NEXT:   %[[ALPHA:.+]] = extractvalue { double, double } %[[RES]], 0
; CHECK-NEXT:   %[[DALPHA:.+]] = extractvalue { double, double } %[[RES]], 1
; CHECK-NEXT:   call void @cblas_daxpy(i32 %n, double %[[DALPHA]], ptr %x, i32 1, ptr %"y'", i32 1)
; CHECK-NEXT:   call void @cblas_daxpy(i32 %n, double %[[ALPHA]], ptr %x, i32 1, ptr %y, i32 1)
; CHECK-NEXT:   ret void
