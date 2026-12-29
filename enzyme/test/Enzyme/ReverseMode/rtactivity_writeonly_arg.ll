; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,verify" -S | FileCheck %s; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,verify,default<O2>" -S | %lli - | FileCheck %s --check-prefix=EXEC; fi

; With runtime activity, the reverse pass of a callee compares the primal of an
; active pointer argument with its shadow before it uses the shadow. The reverse
; call therefore needs the primal of such an argument, also when the callee only
; writes to it. A constant pointer has no shadow to compare with.

@fmt = private unnamed_addr constant [11 x i8] c"%.2f %.2f\0A\00"

declare double @__enzyme_autodiff(...)
declare i32 @printf(ptr, ...)

; A later call without nofree keeps @write_out in split mode.
define internal void @keep_split() noinline {
entry:
  ret void
}

define internal void @write_out(ptr nocapture writeonly %slot, ptr nocapture writeonly %cslot, double %x) noinline {
entry:
  %sq = fmul double %x, %x
  store double %sq, ptr %slot, align 8
  store double %x, ptr %cslot, align 8
  ret void
}

define double @caller(ptr %out, ptr %cout, double %x) {
entry:
  call void @write_out(ptr %out, ptr %cout, double %x)
  call void @keep_split()
  ret double %x
}

define i32 @main() {
entry:
  %out = alloca double, align 8
  %dout = alloca double, align 8
  %cout = alloca double, align 8
  store double 1.000000e+00, ptr %dout, align 8
  ; out is active: d/dx (x + 1 * x^2) = 7 at x = 3
  %active = call double (...) @__enzyme_autodiff(ptr @caller, metadata !"enzyme_runtime_activity", metadata !"enzyme_dup", ptr %out, ptr %dout, metadata !"enzyme_const", ptr %cout, double 3.000000e+00)
  ; out is its own shadow, so inactive at runtime: d/dx x = 1
  %inactive = call double (...) @__enzyme_autodiff(ptr @caller, metadata !"enzyme_runtime_activity", metadata !"enzyme_dup", ptr %out, ptr %out, metadata !"enzyme_const", ptr %cout, double 3.000000e+00)
  call i32 (ptr, ...) @printf(ptr @fmt, double %active, double %inactive)
  ret i32 0
}

; CHECK: define internal { double } @diffecaller(
; CHECK: call { double } @diffewrite_out(ptr %out, ptr %"out'", ptr undef, double %x

; EXEC: 7.00 1.00
