; RUN: if [ %llvmver -lt 16 ]; then not %opt < %s %OPloadEnzyme -enzyme -S 2>&1 | FileCheck %s; fi
; RUN: not %opt < %s %OPnewLoadEnzyme -passes="enzyme" -S 2>&1 | FileCheck %s
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-runtime-error -passes="enzyme,verify" -S | FileCheck %s --check-prefix=RUNTIME

; Differentiating a non-const variadic call with an active or duplicated
; variadic argument (such as a duplicated pointer @futex passed to syscall, or
; an active double passed in the variadic position) must emit an early
; diagnostic and return instead of falling through into CreateAugmentedPrimal /
; CreateForwardDiff and asserting.

@futex = global i32 0, align 4

declare i64 @syscall(i64, ...)

define double @vararg_helper(double %x, ...) noinline {
entry:
  %sq = fmul double %x, %x
  ret double %sq
}

define double @with_syscall(ptr %x) {
entry:
  %v = load double, ptr %x, align 8
  %neg = fcmp olt double %v, 0.0
  br i1 %neg, label %wait, label %done

wait:
  %r = call i64 (i64, ...) @syscall(i64 202, ptr @futex, i32 128, i32 0, ptr null, ptr null, i32 0)
  %ok = icmp eq i64 %r, 0
  br i1 %ok, label %done, label %done

done:
  %sq = fmul double %v, %v
  ret double %sq
}

define double @with_active_vararg(double %x) {
entry:
  %r = call double (double, ...) @vararg_helper(double %x, double %x)
  ret double %r
}

declare double @__enzyme_autodiff(ptr, ...)
declare double @__enzyme_fwddiff(ptr, ...)
declare { ptr, double } @__enzyme_augmentfwd(ptr, ...)
declare void @__enzyme_reverse(ptr, ...)

define double @diff_rev(ptr %x, ptr %dx) {
entry:
  %r = call double (ptr, ...) @__enzyme_autodiff(ptr @with_syscall, metadata !"enzyme_dup", ptr %x, ptr %dx)
  ret double %r
}

define double @diff_fwd(ptr %x, ptr %dx) {
entry:
  %r = call double (ptr, ...) @__enzyme_fwddiff(ptr @with_syscall, metadata !"enzyme_dup", ptr %x, ptr %dx)
  ret double %r
}

define double @diff_split(ptr %x, ptr %dx) {
entry:
  %aug = call { ptr, double } (ptr, ...) @__enzyme_augmentfwd(ptr @with_syscall, metadata !"enzyme_allocated", i64 -1, metadata !"enzyme_dup", ptr %x, ptr %dx)
  %tape = extractvalue { ptr, double } %aug, 0
  %ret = extractvalue { ptr, double } %aug, 1
  call void (ptr, ...) @__enzyme_reverse(ptr @with_syscall, metadata !"enzyme_allocated", i64 -1, metadata !"enzyme_dup", ptr %x, ptr %dx, double 1.0, ptr %tape)
  ret double %ret
}

define double @diff_active_float_vararg(double %x) {
entry:
  %r = call double (ptr, ...) @__enzyme_autodiff(ptr @with_active_vararg, metadata !"enzyme_out", double %x)
  ret double %r
}

; CHECK: Enzyme: Cannot differentiate variadic call with active or duplicated variadic argument 1
; CHECK: call i64 (i64, ...) @syscall(
; CHECK-NOT: nowrite_shadows.size()
; CHECK-NOT: Assertion

; RUNTIME-LABEL: define internal void @diffewith_syscall(
; RUNTIME: call i32 @puts(
; RUNTIME: call void @exit(i32 1)
; RUNTIME-LABEL: define internal { double } @diffewith_active_vararg(
; RUNTIME: call i32 @puts(
; RUNTIME: call void @exit(i32 1)
