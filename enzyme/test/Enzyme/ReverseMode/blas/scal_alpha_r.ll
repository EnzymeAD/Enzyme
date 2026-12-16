; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -enzyme-detect-readthrow=0 -S | FileCheck %s

; The derivative of x := alpha * x with respect to alpha is dot(x, dx) for the
; x that scal was given. scal overwrites it, so it is copied before the call
; even though nothing else writes to x.

declare void @cblas_dscal(i32, double, ptr, i32)

define void @f(i32 %n, double %alpha, ptr %x, i32 %incx) {
entry:
  call void @cblas_dscal(i32 %n, double %alpha, ptr %x, i32 %incx)
  ret void
}

declare double @__enzyme_autodiff(...)

define double @active(i32 %n, double %alpha, ptr %x, ptr %dx, i32 %incx) {
entry:
  %r = call double (...) @__enzyme_autodiff(ptr @f, i32 %n, double %alpha, ptr %x, ptr %dx, i32 %incx)
  ret double %r
}

; CHECK: define internal { double } @diffef(i32 %n, double %alpha, ptr %x, ptr %"x'", i32 %incx)
; CHECK: %[[cache:.+]] = {{(tail )?}}call {{.*}}@malloc(
; CHECK-NEXT: call void @cblas_dcopy(i32 %n, ptr %x, i32 %incx, ptr %[[cache]], i32 1)
; CHECK-NEXT: call void @cblas_dscal(i32 %n, double %alpha, ptr %x, i32 %incx)
; CHECK: call fast double @cblas_ddot(i32 %n, ptr {{.*}}%[[cache]], i32 1, ptr {{.*}}%"x'", i32 %incx)
; CHECK: call void @cblas_dscal(i32 %n, double %alpha, ptr %"x'", i32 %incx)
; CHECK: call void @free(ptr nonnull %[[cache]])
