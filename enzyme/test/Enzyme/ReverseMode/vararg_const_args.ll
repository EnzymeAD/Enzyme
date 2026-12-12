; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -enzyme -S | FileCheck %s; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme,verify" -S | FileCheck %s

; Differentiating a non-const variadic call whose variadic arguments are all
; constant succeeds in reverse, forward, and split modes, passing constant
; variadic arguments after fixed parameters (including differeturn and tapeArg).

define double @vararg_val(double %x, i32 %tag, ...) noinline {
entry:
  %sq = fmul double %x, %x
  ret double %sq
}

define double @vararg_mem(ptr %x, i32 %tag, ...) noinline {
entry:
  %v = load double, ptr %x, align 8
  %sq = fmul double %v, %v
  store double %sq, ptr %x, align 8
  ret double %sq
}

define double @call_val(double %x, i64 %c) {
entry:
  %r = call double (double, i32, ...) @vararg_val(double %x, i32 1, i64 %c, i32 7)
  ret double %r
}

define double @call_mem(ptr %x, i64 %c) {
entry:
  %r = call double (ptr, i32, ...) @vararg_mem(ptr %x, i32 2, i64 %c, i32 9)
  %out = fadd double %r, 1.0
  ret double %out
}

declare double @__enzyme_autodiff(ptr, ...)
declare double @__enzyme_fwddiff(ptr, ...)
declare { ptr, double } @__enzyme_augmentfwd(ptr, ...)
declare void @__enzyme_reverse(ptr, ...)

define double @diff_rev_val(double %x, i64 %c) {
entry:
  %r = call double (ptr, ...) @__enzyme_autodiff(ptr @call_val, metadata !"enzyme_out", double %x, metadata !"enzyme_const", i64 %c)
  ret double %r
}

define double @diff_fwd_val(double %x, double %dx, i64 %c) {
entry:
  %r = call double (ptr, ...) @__enzyme_fwddiff(ptr @call_val, metadata !"enzyme_dup", double %x, double %dx, metadata !"enzyme_const", i64 %c)
  ret double %r
}

define double @diff_split_mem(ptr %x, ptr %dx, i64 %c) {
entry:
  %aug = call { ptr, double } (ptr, ...) @__enzyme_augmentfwd(ptr @call_mem, metadata !"enzyme_allocated", i64 -1, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i64 %c)
  %tape = extractvalue { ptr, double } %aug, 0
  %ret = extractvalue { ptr, double } %aug, 1
  call void (ptr, ...) @__enzyme_reverse(ptr @call_mem, metadata !"enzyme_allocated", i64 -1, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i64 %c, double 1.0, ptr %tape)
  ret double %ret
}

; CHECK-LABEL: define internal { double } @diffecall_val(
; CHECK: call {{(fast )?}}{ double } (double, i32, double, ...) @diffevararg_val(double %x, i32 1, double %{{.*}}, i64 %c, i32 7)

; CHECK-LABEL: define internal double @fwddiffecall_val(
; CHECK: call {{(fast )?}}double (double, double, i32, ...) @fwddiffevararg_val(double %x, double %"x'", i32 1, i64 %c, i32 7)

; CHECK-LABEL: define internal { ptr, double } @augmented_call_mem(
; CHECK: call {{(fast )?}}{ double, double } (ptr, ptr, i32, ...) @augmented_vararg_mem(ptr %x, ptr %"x'", i32 2, i64 %c, i32 9)

; CHECK-LABEL: define internal void @diffecall_mem(
; CHECK: call void (ptr, ptr, i32, double, double, ...) @diffevararg_mem(ptr %x, ptr %"x'", i32 2, double %{{.*}}, double %{{.*}}, i64 %c, i32 9)
