; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,function(verify)" -enzyme-preopt=false -S | FileCheck %s --check-prefixes=CHECK,DEFAULT; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,function(verify)" -enzyme-preopt=false -enzyme-max-cache -S | FileCheck %s --check-prefixes=CHECK,MAXCACHE; fi

; Regression tests for merging skip loops separated by LLVM's LoopSimplify
; (e.g. a loop with a `continue` edge where a loop-carried flag/counter is
; unchanged along the continue backedge), restoring static loop trip counts and
; avoiding dynamic realloc caches in reverse mode.

declare void @__enzyme_autodiff(...)
declare i64 @llvm.umax.i64(i64, i64)

define internal void @fill(ptr noalias nofree nonnull align 8 %g, double %x) noinline {
entry:
  %mul = fmul double %x, %x
  store double %x, ptr %g, align 8
  %p1 = getelementptr inbounds double, ptr %g, i64 1
  store double %mul, ptr %p1, align 8
  ret void
}

; 1. Unrotated separated skip loop with IndVarSimplify LFTR `icmp eq IV, umax(start, n)`
;    and an `any` flag unchanged along the continue backedge.
define void @f_unrotated_umax(ptr noalias readonly %x, i64 %n, ptr noalias %out) noinline {
entry:
  %g = alloca [2 x double], align 8
  %p1 = getelementptr inbounds [2 x double], ptr %g, i64 0, i64 1
  br label %outer.header

outer.header:
  %i.ph = phi i64 [ 0, %entry ], [ %i.next.lcssa, %body ]
  %any.ph = phi i1 [ false, %entry ], [ true, %body ]
  %sum.ph = phi double [ 0.0, %entry ], [ %sum.next, %body ]
  %umax = call i64 @llvm.umax.i64(i64 %i.ph, i64 %n)
  br label %inner.header

inner.header:
  %i = phi i64 [ %i.ph, %outer.header ], [ %i.next, %inner.body ]
  %done = icmp eq i64 %i, %umax
  br i1 %done, label %exit, label %inner.body

inner.body:
  %i.next = add i64 %i, 1
  %xp.ptr = getelementptr inbounds double, ptr %x, i64 %i
  %xp = load double, ptr %xp.ptr, align 8
  %skip = fcmp olt double %xp, 0.0
  br i1 %skip, label %inner.header, label %body

body:
  %i.next.lcssa = phi i64 [ %i.next, %inner.body ]
  %xp.lcssa = phi double [ %xp, %inner.body ]
  call void @fill(ptr %g, double %xp.lcssa)
  %g0 = load double, ptr %g, align 8
  %g1 = load double, ptr %p1, align 8
  %prod = fmul double %g0, %g1
  %sum.next = fadd double %sum.ph, %prod
  br label %outer.header

exit:
  %sum.exit = phi double [ %sum.ph, %inner.header ]
  %any.exit = phi i1 [ %any.ph, %inner.header ]
  br i1 %any.exit, label %store.sum, label %store.zero

store.sum:
  store double %sum.exit, ptr %out, align 8
  br label %ret.bb

store.zero:
  store double 0.0, ptr %out, align 8
  br label %ret.bb

ret.bb:
  ret void
}

; 2. Rotated separated skip loop with distinct exit blocks and a survivor counter.
define void @f_rotated_counter(ptr noalias readonly %x, i64 %n, ptr noalias %out) noinline {
entry:
  %g = alloca [2 x double], align 8
  %p1 = getelementptr inbounds [2 x double], ptr %g, i64 0, i64 1
  %empty = icmp eq i64 %n, 0
  br i1 %empty, label %ret.bb, label %outer.header

outer.header:
  %i.ph = phi i64 [ 0, %entry ], [ %i.next.outer, %body ]
  %cnt.ph = phi i64 [ 0, %entry ], [ %cnt.next, %body ]
  %sum.ph = phi double [ 0.0, %entry ], [ %sum.next, %body ]
  br label %inner.header

inner.header:
  %i = phi i64 [ %i.ph, %outer.header ], [ %i.next.inner, %inner.latch ]
  %xp.ptr = getelementptr inbounds double, ptr %x, i64 %i
  %xp = load double, ptr %xp.ptr, align 8
  %skip = fcmp olt double %xp, 0.0
  br i1 %skip, label %inner.latch, label %body

inner.latch:
  %i.next.inner = add nuw nsw i64 %i, 1
  %cont.inner = icmp ult i64 %i.next.inner, %n
  br i1 %cont.inner, label %inner.header, label %exit.from.inner

body:
  %i.lcssa = phi i64 [ %i, %inner.header ]
  %xp.lcssa = phi double [ %xp, %inner.header ]
  call void @fill(ptr %g, double %xp.lcssa)
  %g0 = load double, ptr %g, align 8
  %g1 = load double, ptr %p1, align 8
  %prod = fmul double %g0, %g1
  %sum.next = fadd double %sum.ph, %prod
  %cnt.next = add nuw nsw i64 %cnt.ph, 1
  %i.next.outer = add nuw nsw i64 %i.lcssa, 1
  %cont.outer = icmp ult i64 %i.next.outer, %n
  br i1 %cont.outer, label %outer.header, label %exit.from.outer

exit.from.inner:
  %sum.i = phi double [ %sum.ph, %inner.latch ]
  %cnt.i = phi i64 [ %cnt.ph, %inner.latch ]
  br label %exit

exit.from.outer:
  %sum.o = phi double [ %sum.next, %body ]
  %cnt.o = phi i64 [ %cnt.next, %body ]
  br label %exit

exit:
  %sum.exit = phi double [ %sum.i, %exit.from.inner ], [ %sum.o, %exit.from.outer ]
  %cnt.exit = phi i64 [ %cnt.i, %exit.from.inner ], [ %cnt.o, %exit.from.outer ]
  %has = icmp ne i64 %cnt.exit, 0
  br i1 %has, label %div.bb, label %ret.bb

div.bb:
  %cnt.f = uitofp i64 %cnt.exit to double
  %avg = fdiv double %sum.exit, %cnt.f
  store double %avg, ptr %out, align 8
  br label %ret.bb

ret.bb:
  ret void
}

; 3. Pointer-IV separated skip loop (slice iterator pattern: `for &xp in x`).
define void @f_ptr_iv(ptr noalias readonly %x, i64 %n, ptr noalias %out) noinline {
entry:
  %g = alloca [2 x double], align 8
  %p1 = getelementptr inbounds [2 x double], ptr %g, i64 0, i64 1
  %end = getelementptr inbounds double, ptr %x, i64 %n
  br label %outer.header

outer.header:
  %ptr.ph = phi ptr [ %x, %entry ], [ %ptr.next.lcssa, %body ]
  %any.ph = phi i1 [ false, %entry ], [ true, %body ]
  %sum.ph = phi double [ 0.0, %entry ], [ %sum.next, %body ]
  br label %inner.header

inner.header:
  %ptr = phi ptr [ %ptr.ph, %outer.header ], [ %ptr.next, %inner.body ]
  %done = icmp eq ptr %ptr, %end
  br i1 %done, label %exit, label %inner.body

inner.body:
  %ptr.next = getelementptr inbounds double, ptr %ptr, i64 1
  %xp = load double, ptr %ptr, align 8
  %skip = fcmp olt double %xp, 0.0
  br i1 %skip, label %inner.header, label %body

body:
  %ptr.next.lcssa = phi ptr [ %ptr.next, %inner.body ]
  %xp.lcssa = phi double [ %xp, %inner.body ]
  call void @fill(ptr %g, double %xp.lcssa)
  %g0 = load double, ptr %g, align 8
  %g1 = load double, ptr %p1, align 8
  %prod = fmul double %g0, %g1
  %sum.next = fadd double %sum.ph, %prod
  br label %outer.header

exit:
  %sum.exit = phi double [ %sum.ph, %inner.header ]
  %any.exit = phi i1 [ %any.ph, %inner.header ]
  br i1 %any.exit, label %store.sum, label %store.zero

store.sum:
  store double %sum.exit, ptr %out, align 8
  br label %ret.bb

store.zero:
  store double 0.0, ptr %out, align 8
  br label %ret.bb

ret.bb:
  ret void
}

; 4. Three-level separated skip loop with a guarded middle header (Shape 2)
;    produced when two flags are updated along different continue/body paths.
define void @f_three_level_guarded(ptr noalias readonly %x, i64 %n, ptr noalias %out) noinline {
entry:
  %g = alloca [2 x double], align 8
  %p1 = getelementptr inbounds [2 x double], ptr %g, i64 0, i64 1
  br label %outer.outer

outer.outer:
  %i.ph0 = phi i64 [ 0, %entry ], [ %i.next.lcssa2, %body ]
  %f1.ph0 = phi i1 [ false, %entry ], [ %f1.ph1, %body ]
  %f2.ph0 = phi i1 [ false, %entry ], [ true, %body ]
  %sum.ph0 = phi double [ 0.0, %entry ], [ %sum.next, %body ]
  br label %outer

outer:
  %i.ph1 = phi i64 [ %i.ph0, %outer.outer ], [ %i.next.lcssa1, %flag1.latch ]
  %f1.ph1 = phi i1 [ %f1.ph0, %outer.outer ], [ true, %flag1.latch ]
  %guard = icmp ult i64 %i.ph1, %n
  br i1 %guard, label %inner.ph, label %exit

inner.ph:
  br label %inner

inner:
  %i = phi i64 [ %i.ph1, %inner.ph ], [ %i.next, %inner.latch ]
  %xp.ptr = getelementptr inbounds double, ptr %x, i64 %i
  %xp = load double, ptr %xp.ptr, align 8
  %i.next = add nuw nsw i64 %i, 1
  %skip = fcmp olt double %xp, 0.0
  br i1 %skip, label %inner.latch, label %check.f1

inner.latch:
  %cont.inner = icmp ult i64 %i.next, %n
  br i1 %cont.inner, label %inner, label %exit

check.f1:
  %is.small = fcmp olt double %xp, 1.0
  br i1 %is.small, label %flag1.latch, label %body

flag1.latch:
  %i.next.lcssa1 = phi i64 [ %i.next, %check.f1 ]
  br label %outer

body:
  %i.next.lcssa2 = phi i64 [ %i.next, %check.f1 ]
  %xp.lcssa = phi double [ %xp, %check.f1 ]
  call void @fill(ptr %g, double %xp.lcssa)
  %g0 = load double, ptr %g, align 8
  %g1 = load double, ptr %p1, align 8
  %prod = fmul double %g0, %g1
  %sum.next = fadd double %sum.ph0, %prod
  br label %outer.outer

exit:
  %sum.exit = phi double [ %sum.ph0, %outer ], [ %sum.ph0, %inner.latch ]
  %f1.exit = phi i1 [ %f1.ph1, %outer ], [ %f1.ph1, %inner.latch ]
  %f2.exit = phi i1 [ %f2.ph0, %outer ], [ %f2.ph0, %inner.latch ]
  %either = or i1 %f1.exit, %f2.exit
  br i1 %either, label %store.sum, label %store.zero

store.sum:
  store double %sum.exit, ptr %out, align 8
  br label %ret.bb

store.zero:
  store double 0.0, ptr %out, align 8
  br label %ret.bb

ret.bb:
  ret void
}

; 5. Separated skip loop with an additional dynamic `break` exit:
;    cannot compute an exact trip count (so stays unmerged by default),
;    but gains a loop-entry-available max trip count under `-enzyme-max-cache`.
define void @f_continue_and_break(ptr noalias readonly %x, i64 %n, ptr noalias %out) noinline {
entry:
  %g = alloca [2 x double], align 8
  %p1 = getelementptr inbounds [2 x double], ptr %g, i64 0, i64 1
  br label %outer.header

outer.header:
  %i.ph = phi i64 [ 0, %entry ], [ %i.next.lcssa, %body ]
  %any.ph = phi i1 [ false, %entry ], [ true, %body ]
  %sum.ph = phi double [ 0.0, %entry ], [ %sum.next, %body ]
  %umax = call i64 @llvm.umax.i64(i64 %i.ph, i64 %n)
  br label %inner.header

inner.header:
  %i = phi i64 [ %i.ph, %outer.header ], [ %i.next, %inner.body ]
  %done = icmp eq i64 %i, %umax
  br i1 %done, label %exit, label %inner.body

inner.body:
  %i.next = add i64 %i, 1
  %xp.ptr = getelementptr inbounds double, ptr %x, i64 %i
  %xp = load double, ptr %xp.ptr, align 8
  %skip = fcmp olt double %xp, 0.0
  br i1 %skip, label %inner.header, label %check.break

check.break:
  %brk = fcmp ogt double %xp, 5.0
  br i1 %brk, label %exit, label %body

body:
  %i.next.lcssa = phi i64 [ %i.next, %check.break ]
  %xp.lcssa = phi double [ %xp, %check.break ]
  call void @fill(ptr %g, double %xp.lcssa)
  %g0 = load double, ptr %g, align 8
  %g1 = load double, ptr %p1, align 8
  %prod = fmul double %g0, %g1
  %sum.next = fadd double %sum.ph, %prod
  br label %outer.header

exit:
  %sum.exit = phi double [ %sum.ph, %inner.header ], [ %sum.ph, %check.break ]
  %any.exit = phi i1 [ %any.ph, %inner.header ], [ %any.ph, %check.break ]
  br i1 %any.exit, label %store.sum, label %store.zero

store.sum:
  store double %sum.exit, ptr %out, align 8
  br label %ret.bb

store.zero:
  store double 0.0, ptr %out, align 8
  br label %ret.bb

ret.bb:
  ret void
}

define void @test_all(ptr %x, ptr %dx, i64 %n, ptr %out, ptr %dout) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_unrotated_umax, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i64 %n, metadata !"enzyme_dup", ptr %out, ptr %dout)
  call void (...) @__enzyme_autodiff(ptr @f_rotated_counter, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i64 %n, metadata !"enzyme_dup", ptr %out, ptr %dout)
  call void (...) @__enzyme_autodiff(ptr @f_ptr_iv, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i64 %n, metadata !"enzyme_dup", ptr %out, ptr %dout)
  call void (...) @__enzyme_autodiff(ptr @f_three_level_guarded, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i64 %n, metadata !"enzyme_dup", ptr %out, ptr %dout)
  call void (...) @__enzyme_autodiff(ptr @f_continue_and_break, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i64 %n, metadata !"enzyme_dup", ptr %out, ptr %dout)
  ret void
}

; CHECK-LABEL: define internal void @diffef_unrotated_umax(
; CHECK-NOT: @realloc(
; CHECK: call {{.*}}ptr @malloc(
; CHECK-NOT: @realloc(

; CHECK-LABEL: define internal void @diffef_rotated_counter(
; CHECK-NOT: @realloc(
; CHECK: call {{.*}}ptr @malloc(
; CHECK-NOT: @realloc(

; CHECK-LABEL: define internal void @diffef_ptr_iv(
; CHECK-NOT: @realloc(
; CHECK: call {{.*}}ptr @malloc(
; CHECK-NOT: @realloc(

; CHECK-LABEL: define internal void @diffef_three_level_guarded(
; CHECK-NOT: @realloc(
; CHECK: call {{.*}}ptr @malloc(
; CHECK-NOT: @realloc(

; CHECK-LABEL: define internal void @diffef_continue_and_break(
; DEFAULT: call {{.*}}ptr @realloc(
; MAXCACHE-NOT: @realloc(
; MAXCACHE: call {{.*}}ptr @malloc(
; MAXCACHE-NOT: @realloc(
