; RUN: if [ %llvmver -lt 16 ]; then not %opt < %s %OPloadEnzyme -enzyme -S 2>&1 | FileCheck %s; fi
; RUN: not %opt < %s %OPnewLoadEnzyme -passes="enzyme" -S 2>&1 | FileCheck %s
; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -enzyme-runtime-error -enzyme -verify -S | FileCheck %s --check-prefix=RUNTIME; fi
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-runtime-error -passes="enzyme,verify" -S | FileCheck %s --check-prefix=RUNTIME

; Unhandled active instructions (such as active cmpxchg or atomicrmw xchg) in
; reverse mode emit a diagnostic via EmitNoDerivativeError, resolve their
; shadow placeholder to zero so downstream invertPointerM traversals (including
; consumers visited earlier in reverse block order) do not abort, preserve the
; primal in ReverseModePrimal, and keep tape restoration intact in
; ReverseModeGradient. Active empty-typed instructions in forward mode (such as
; va_arg {}) are treated as constant values and do not crash in setDiffe.

@counter = global i64 1, align 8
@slot = global i64 0, align 8

declare void @sink(ptr)

define void @helper_loop(ptr %arg) noinline {
entry:
  %init = load atomic i64, ptr @counter monotonic, align 8
  br label %cas_loop

cas_loop:
  %old = phi i64 [ %init, %entry ], [ %prev, %cas_loop ]
  %next = add nuw i64 %old, 1
  %cx = cmpxchg weak ptr @counter, i64 %old, i64 %next monotonic monotonic, align 8
  %prev = extractvalue { i64, i1 } %cx, 0
  %ok = extractvalue { i64, i1 } %cx, 1
  br i1 %ok, label %done, label %cas_loop

done:
  store i64 %next, ptr @slot, align 8
  call void @sink(ptr %arg)
  ret void
}

define double @outer_loop(ptr %x) {
entry:
  call void @helper_loop(ptr %x)
  %v = load double, ptr %x, align 8
  %sq = fmul double %v, %v
  ret double %sq
}

; Same-BB consumer: store is visited before cmpxchg in reverse block order.
define void @helper_same_bb(ptr %arg) noinline {
entry:
  %init = load atomic i64, ptr @counter monotonic, align 8
  %next = add nuw i64 %init, 1
  %cx = cmpxchg weak ptr @counter, i64 %init, i64 %next monotonic monotonic, align 8
  %prev = extractvalue { i64, i1 } %cx, 0
  store i64 %prev, ptr @slot, align 8
  call void @sink(ptr %arg)
  ret void
}

define double @outer_same_bb(ptr %x) {
entry:
  call void @helper_same_bb(ptr %x)
  %v = load double, ptr %x, align 8
  %sq = fmul double %v, %v
  ret double %sq
}

; Same-BB consumer of an unhandled active atomicrmw.
define void @helper_rmw(ptr %arg) noinline {
entry:
  %init = load atomic i64, ptr @counter monotonic, align 8
  %rmw = atomicrmw xchg ptr @counter, i64 %init monotonic, align 8
  store i64 %rmw, ptr @slot, align 8
  call void @sink(ptr %arg)
  ret void
}

define double @outer_rmw(ptr %x) {
entry:
  call void @helper_rmw(ptr %x)
  %v = load double, ptr %x, align 8
  %sq = fmul double %v, %v
  ret double %sq
}

define double @outer_empty_va_arg(ptr %ap, double %x) {
entry:
  %e = va_arg ptr %ap, {}, !enzyme_active !0
  %sq = fmul double %x, %x
  ret double %sq
}

declare double @__enzyme_autodiff(ptr, ...)
declare double @__enzyme_fwddiff(ptr, ...)

define double @caller_loop(ptr %x, ptr %dx) {
entry:
  %r = call double (ptr, ...) @__enzyme_autodiff(ptr @outer_loop, metadata !"enzyme_dup", ptr %x, ptr %dx)
  ret double %r
}

define double @caller_same_bb(ptr %x, ptr %dx) {
entry:
  %r = call double (ptr, ...) @__enzyme_autodiff(ptr @outer_same_bb, metadata !"enzyme_dup", ptr %x, ptr %dx)
  ret double %r
}

define double @caller_rmw(ptr %x, ptr %dx) {
entry:
  %r = call double (ptr, ...) @__enzyme_autodiff(ptr @outer_rmw, metadata !"enzyme_dup", ptr %x, ptr %dx)
  ret double %r
}

define double @caller_empty_va_arg(ptr %ap, ptr %dap, double %x, double %dx) {
entry:
  %r = call double (ptr, ...) @__enzyme_fwddiff(ptr @outer_empty_va_arg, metadata !"enzyme_dup", ptr %ap, ptr %dap, double %x, double %dx)
  ret double %r
}

!0 = !{}

; CHECK: Enzyme: in Mode: ReverseModePrimal
; CHECK: cannot handle unknown instruction
; CHECK: cmpxchg weak ptr @counter
; CHECK-NOT: cannot find deal with ptr that isnt arg
; CHECK-NOT: Assertion

; RUNTIME-LABEL: define internal {{.*}}@augmented_helper_loop(
; RUNTIME: %cx = cmpxchg weak ptr @counter, i64 %old, i64 %next monotonic monotonic, align 8
; RUNTIME: call i32 @puts(
; RUNTIME-NEXT: call void @exit(i32 1)
; RUNTIME-NEXT: %prev = extractvalue { i64, i1 } %cx, 0

; RUNTIME-LABEL: define internal void @diffehelper_loop(
; RUNTIME: %[[CX:.*]] = load { i64, i1 }, ptr
; RUNTIME-NEXT: call i32 @puts(
; RUNTIME-NEXT: call void @exit(i32 1)
; RUNTIME-NEXT: %prev = extractvalue { i64, i1 } %[[CX]], 0
; RUNTIME-NEXT: %ok = extractvalue { i64, i1 } %[[CX]], 1

; RUNTIME-LABEL: define internal {{.*}}@augmented_helper_same_bb(
; RUNTIME: %cx = cmpxchg weak ptr @counter, i64 %init, i64 %next monotonic monotonic, align 8
; RUNTIME-NEXT: call i32 @puts(
; RUNTIME-NEXT: call void @exit(i32 1)
; RUNTIME-NEXT: %prev = extractvalue { i64, i1 } %cx, 0
; RUNTIME-NEXT: store i64 0, ptr @slot_shadow, align 8

; RUNTIME-LABEL: define internal {{.*}}@augmented_helper_rmw(
; RUNTIME: %rmw = atomicrmw xchg ptr @counter, i64 %init monotonic, align 8
; RUNTIME-NEXT: call i32 @puts(
; RUNTIME-NEXT: call void @exit(i32 1)
; RUNTIME-NEXT: store i64 0, ptr @slot_shadow, align 8

; RUNTIME-LABEL: define internal double @fwddiffeouter_empty_va_arg(
; RUNTIME: %e = va_arg ptr %ap, {}
; RUNTIME-NEXT: call i32 @puts(
; RUNTIME-NEXT: call void @exit(i32 1)
