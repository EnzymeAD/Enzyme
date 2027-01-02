; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -S | FileCheck %s

; Verifies that getAllLoadedValuesFrom skips readonly nocapture call arguments
; and addValueToCache forwards a unique Constant or Argument from simplifyLoad
; directly instead of emitting a load.

declare void @dscal_(ptr, ptr, ptr, ptr)
declare void @__enzyme_autodiff(...)

define void @f_const_postwrite(i1 %cond, i32 %n, ptr %x) {
entry:
  %n_a = alloca i32, align 4
  %inc_a = alloca i32, align 4
  %al_a = alloca double, align 8
  store i32 %n, ptr %n_a, align 4
  store i32 1, ptr %inc_a, align 4
  store double 3.0, ptr %al_a, align 8
  br i1 %cond, label %do_call, label %after
do_call:
  call void @dscal_(ptr %n_a, ptr %al_a, ptr %x, ptr %inc_a)
  br label %after
after:
  store double 3.0, ptr %al_a, align 8
  ret void
}

define void @rev_const_postwrite(i1 %cond, i32 %n, ptr %x, ptr %dx) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_const_postwrite, i1 %cond, i32 %n, metadata !"enzyme_dup", ptr %x, ptr %dx)
  ret void
}

define void @f_arg_postwrite(i1 %cond, i32 %n, double %alpha, ptr %x) {
entry:
  %n_a = alloca i32, align 4
  %inc_a = alloca i32, align 4
  %al_a = alloca double, align 8
  store i32 %n, ptr %n_a, align 4
  store i32 1, ptr %inc_a, align 4
  store double %alpha, ptr %al_a, align 8
  br i1 %cond, label %do_call, label %after
do_call:
  call void @dscal_(ptr %n_a, ptr %al_a, ptr %x, ptr %inc_a)
  br label %after
after:
  store double %alpha, ptr %al_a, align 8
  ret void
}

define void @rev_arg_postwrite(i1 %cond, i32 %n, double %alpha, ptr %x, ptr %dx) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_arg_postwrite, i1 %cond, i32 %n, metadata !"enzyme_const", double %alpha, metadata !"enzyme_dup", ptr %x, ptr %dx)
  ret void
}

; CHECK-LABEL: define internal void @diffef_const_postwrite(
; CHECK-NOT: %avld.alpha
; CHECK: invertdo_call:
; CHECK: store double 3.000000e+00, ptr %byref.alpha
; CHECK: call void @dscal_(ptr %n_a, ptr %byref.alpha, ptr %"x'", ptr %inc_a)

; CHECK-LABEL: define internal void @diffef_arg_postwrite(
; CHECK-NOT: %avld.alpha
; CHECK: invertdo_call:
; CHECK: store double %alpha, ptr %byref.alpha
; CHECK: call void @dscal_(ptr %n_a, ptr %byref.alpha, ptr %"x'", ptr %inc_a)
