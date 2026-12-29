; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,verify" -S | FileCheck %s; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,verify,default<O2>" -S | %lli - | FileCheck %s --check-prefix=EXEC; fi

; With runtime activity, a callee compares its pointer argument with the shadow.
; It cannot know that the argument is an allocation of its caller, so the caller
; has to keep the primal allocation for the call, also when the callee only
; writes to it and the caller itself does not need it. A constant pointer has no
; shadow to compare with, so its primal is still not kept for the reverse pass.

@fmt = private unnamed_addr constant [6 x i8] c"%.2f\0A\00"

declare double @__enzyme_autodiff(...)
declare ptr @__enzyme_augmentfwd(...)
declare i32 @printf(ptr, ...)

define internal void @write_out(ptr nocapture writeonly %slot, double %x) noinline {
entry:
  %sq = fmul double %x, %x
  store double %sq, ptr %slot, align 8
  ret void
}

define double @caller(double %x) {
entry:
  %a = alloca double, align 8
  call void @write_out(ptr %a, double %x)
  %r = load double, ptr %a, align 8
  ret double %r
}

define internal void @write_two(ptr nocapture writeonly %slot, ptr nocapture writeonly %cslot, double %x) noinline {
entry:
  %sq = fmul double %x, %x
  store double %sq, ptr %slot, align 8
  store double %x, ptr %cslot, align 8
  ret void
}

define void @const_arg(ptr %holder, ptr %cholder, double %x) {
entry:
  %p = load ptr, ptr %holder, align 8
  %cp = load ptr, ptr %cholder, align 8
  call void @write_two(ptr %p, ptr %cp, double %x)
  ret void
}

define void @split(ptr %holder, ptr %dholder, ptr %cholder, double %x) {
entry:
  call ptr (...) @__enzyme_augmentfwd(ptr @const_arg, metadata !"enzyme_runtime_activity", metadata !"enzyme_dup", ptr %holder, ptr %dholder, metadata !"enzyme_const", ptr %cholder, double %x)
  ret void
}

define i32 @main() {
entry:
  ; d/dx x^2 = 6 at x = 3
  %d = call double (...) @__enzyme_autodiff(ptr @caller, metadata !"enzyme_runtime_activity", double 3.000000e+00)
  call i32 (ptr, ...) @printf(ptr @fmt, double %d)
  ret i32 0
}

; CHECK: define internal ptr @augmented_const_arg(
; CHECK: store ptr %p, ptr
; CHECK-NOT: store ptr %cp, ptr
; CHECK: ret ptr

; CHECK: define internal { double } @diffecaller(
; CHECK: %a = alloca double
; CHECK: call { double } @diffewrite_out(ptr %a, ptr %"a'ipa", double %x)

; EXEC: 6.00
