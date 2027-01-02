; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -S | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -enzyme-skip-inactive-loop-reverse=false -S | FileCheck %s --check-prefix=NOSKIP; fi

; Verify that read-only, single-exit inactive loops are bypassed in the reverse
; pass (and in split-mode reverse forward skeletons), avoiding dynamic loop
; limit caches and 2D branch-condition realloc caches when an exit PHI has
; multiple incoming values from the loop. Also verify soundness guards when the
; loop contains active ops, stores, active exit PHIs, or nested subloops.

declare double @__enzyme_autodiff(...)

define internal void @inner_multiexit(ptr noalias readonly %knots, ptr noalias readonly %days, i64 %nb, ptr noalias %out, i64 %n) noinline {
entry:
  %limit = add nsw i64 %nb, -1
  %cmp0 = icmp sgt i64 %n, 0
  br i1 %cmp0, label %outer.preheader, label %exit

outer.preheader:
  br label %outer

outer:
  %t = phi i64 [ 0, %outer.preheader ], [ %t.next, %after_inner ]
  %t.next = add nuw nsw i64 %t, 1
  %tagA = add i64 %t, 100
  %tagB = add i64 %t, 200
  br label %while.hdr

while.hdr:
  %b = phi i64 [ 0, %outer ], [ %b.next, %while.body ]
  %b.next = add nuw nsw i64 %b, 1
  %done1 = icmp eq i64 %b.next, %limit
  br i1 %done1, label %after_inner, label %while.body

while.body:
  %day.ptr = getelementptr inbounds i64, ptr %days, i64 %b.next
  %day.val = load i64, ptr %day.ptr, align 8
  %cont = icmp slt i64 %day.val, %t.next
  br i1 %cont, label %while.hdr, label %after_inner

after_inner:
  %idx = phi i64 [ %limit, %while.hdr ], [ %b.next, %while.body ]
  %tag = phi i64 [ %tagA, %while.hdr ], [ %tagB, %while.body ]
  %k.ptr = getelementptr inbounds double, ptr %knots, i64 %idx
  %k.val = load double, ptr %k.ptr, align 8
  %t.flt = sitofp i64 %tag to double
  %prod = fmul double %k.val, %t.flt
  %out.ptr = getelementptr inbounds double, ptr %out, i64 %t
  store double %prod, ptr %out.ptr, align 8
  %outer.done = icmp eq i64 %t.next, %n
  br i1 %outer.done, label %exit, label %outer

exit:
  ret void
}

define double @split_caller(ptr %knots, ptr %days, i64 %nb, ptr %out, i64 %n) {
entry:
  call void @inner_multiexit(ptr %knots, ptr %days, i64 %nb, ptr %out, i64 %n)
  ; Overwrite days after the call so loads from days inside the inner while
  ; loop cannot be recomputed in the split reverse pass.
  store i64 0, ptr %days, align 8
  %v = load double, ptr %out, align 8
  ret double %v
}

define double @driver_split(ptr %knots, ptr %dknots, ptr %days, i64 %nb, ptr %out, ptr %dout, i64 %n) {
  %r = call double (...) @__enzyme_autodiff(ptr @split_caller, metadata !"enzyme_dup", ptr %knots, ptr %dknots, metadata !"enzyme_const", ptr %days, i64 %nb, metadata !"enzyme_dup", ptr %out, ptr %dout, i64 %n)
  ret double %r
}

; Combined mode: same nested multi-exit read-only inactive dynamic loop.
define double @combined_multiexit(ptr noalias readonly %knots, ptr noalias readonly %days, i64 %nb, i64 %n) {
entry:
  %limit = add nsw i64 %nb, -1
  br label %outer

outer:
  %t = phi i64 [ 0, %entry ], [ %t.next, %after_inner ]
  %acc = phi double [ 0.0, %entry ], [ %acc.next, %after_inner ]
  %t.next = add nuw nsw i64 %t, 1
  br label %while.hdr

while.hdr:
  %b = phi i64 [ 0, %outer ], [ %b.next, %while.body ]
  %b.next = add nuw nsw i64 %b, 1
  %done1 = icmp eq i64 %b.next, %limit
  br i1 %done1, label %after_inner, label %while.body

while.body:
  %day.ptr = getelementptr inbounds i64, ptr %days, i64 %b.next
  %day.val = load i64, ptr %day.ptr, align 8
  %cont = icmp slt i64 %day.val, %t.next
  br i1 %cont, label %while.hdr, label %after_inner

after_inner:
  %idx = phi i64 [ %limit, %while.hdr ], [ %b.next, %while.body ]
  %k.ptr = getelementptr inbounds double, ptr %knots, i64 %idx
  %k.val = load double, ptr %k.ptr, align 8
  %acc.next = fadd double %acc, %k.val
  %outer.done = icmp eq i64 %t.next, %n
  br i1 %outer.done, label %exit, label %outer

exit:
  ret double %acc.next
}

define double @driver_combined(ptr %knots, ptr %dknots, ptr %days, i64 %nb, i64 %n) {
  %r = call double (...) @__enzyme_autodiff(ptr @combined_multiexit, metadata !"enzyme_dup", ptr %knots, ptr %dknots, metadata !"enzyme_const", ptr %days, i64 %nb, i64 %n)
  ret double %r
}

; Negative 1: active instruction inside the loop must NOT be skipped.
define double @neg_active_in_loop(double %x, i64 %n) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %sum = phi double [ 0.0, %entry ], [ %sum.next, %loop ]
  %sum.next = fadd double %sum, %x
  %i.next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %i.next, %n
  br i1 %done, label %exit, label %loop

exit:
  ret double %sum.next
}

define double @driver_neg_active(double %x, i64 %n) {
  %r = call double (...) @__enzyme_autodiff(ptr @neg_active_in_loop, double %x, i64 %n)
  ret double %r
}

; Negative 2: constant store to local alloca in a split-mode callee must NOT be
; bypassed because the reverse pass reads the populated alloca.
define internal void @neg_store_callee(ptr noalias readonly %x, ptr noalias %out) noinline {
entry:
  %buf = alloca [4 x i64], align 16
  br label %fill

fill:
  %i = phi i64 [ 0, %entry ], [ %i.next, %fill ]
  %sq = mul i64 %i, %i
  %p = getelementptr inbounds [4 x i64], ptr %buf, i64 0, i64 %i
  store i64 %sq, ptr %p, align 8
  %i.next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %i.next, 4
  br i1 %done, label %use, label %fill

use:
  %p2 = getelementptr inbounds [4 x i64], ptr %buf, i64 0, i64 2
  %w = load i64, ptr %p2, align 8
  %wf = sitofp i64 %w to double
  %xv = load double, ptr %x, align 8
  %res = fmul double %xv, %wf
  store double %res, ptr %out, align 8
  ret void
}

define double @neg_store_caller(ptr %x, ptr %out) {
entry:
  call void @neg_store_callee(ptr %x, ptr %out)
  %v = load double, ptr %out, align 8
  ret double %v
}

define double @driver_neg_store(ptr %x, ptr %dx, ptr %out, ptr %dout) {
  %r = call double (...) @__enzyme_autodiff(ptr @neg_store_caller, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %out, ptr %dout)
  ret double %r
}

; Negative 3: active exit PHI must NOT skip the loop reverse pass.
define double @neg_active_exit_phi(double %a, double %b, ptr readonly %days, i64 %n) {
entry:
  br label %while.hdr

while.hdr:
  %i = phi i64 [ 0, %entry ], [ %i.next, %while.body ]
  %i.next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %i.next, %n
  br i1 %done, label %exit, label %while.body

while.body:
  %p = getelementptr inbounds i64, ptr %days, i64 %i.next
  %v = load i64, ptr %p, align 8
  %cont = icmp slt i64 %v, 10
  br i1 %cont, label %while.hdr, label %exit

exit:
  %sel = phi double [ %a, %while.hdr ], [ %b, %while.body ]
  ret double %sel
}

define { double, double } @driver_neg_active_phi(double %a, double %b, ptr %days, i64 %n) {
  %r = call { double, double } (...) @__enzyme_autodiff(ptr @neg_active_exit_phi, double %a, double %b, metadata !"enzyme_const", ptr %days, i64 %n)
  ret { double, double } %r
}

; CHECK-LABEL: define internal {{.*}} @augmented_inner_multiexit(
; CHECK-NOT: @realloc
; CHECK: }

; CHECK-LABEL: define internal void @diffeinner_multiexit(
; CHECK-NOT: loopLimit
; CHECK-NOT: while.hdr:
; CHECK-NOT: while.body:
; CHECK-NOT: invertwhile.hdr:
; CHECK-NOT: invertwhile.body:
; CHECK: outer:
; CHECK: br label %after_inner
; CHECK: invertafter_inner:
; CHECK: br label %invertouter
; CHECK: }

; CHECK-LABEL: define internal void @diffecombined_multiexit(
; CHECK-NOT: loopLimit
; CHECK-NOT: invertwhile.hdr:
; CHECK-NOT: invertwhile.body:
; CHECK: invertafter_inner:
; CHECK: br label %invertouter
; CHECK: }

; CHECK-LABEL: define internal { double } @diffeneg_active_in_loop(
; CHECK: invertloop:
; CHECK: }

; CHECK-LABEL: define internal void @diffeneg_store_callee(
; CHECK: fill:
; CHECK: store i64
; CHECK: invertfill:
; CHECK: }

; CHECK-LABEL: define internal { double, double } @diffeneg_active_exit_phi(
; CHECK: invertwhile.hdr:
; CHECK: invertwhile.body:
; CHECK: }

; NOSKIP-LABEL: define internal {{.*}} @augmented_inner_multiexit(
; NOSKIP: @realloc
; NOSKIP: }

; NOSKIP-LABEL: define internal void @diffeinner_multiexit(
; NOSKIP: loopLimit
; NOSKIP: invertwhile.hdr:
; NOSKIP: }
