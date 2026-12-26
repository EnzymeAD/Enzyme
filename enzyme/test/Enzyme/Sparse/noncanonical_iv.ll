; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-auto-sparsity=1 -S | FileCheck %s; fi

; Regression test for InductVarSCEV expanding a loop-header PHINode when the
; loop has no pre-existing canonical {0,+,1} induction variable (here %i starts
; at 1). Creating an unpopulated PHINode placeholder in the header caused
; Loop::getCanonicalInductionVariable() inside SCEVExpander to crash, and
; registering the placeholder via pushcse left a dangling pointer in Q.

declare ptr @__enzyme_todense(...)

declare void @accumulate(i64, i64, double, ptr) #0

define internal double @seed_load(i64 %off, i64 %col) #1 {
  %idx = lshr exact i64 %off, 3
  %c = icmp eq i64 %idx, %col
  %r = uitofp i1 %c to double
  ret double %r
}

define internal void @nostore(double %v, i64 %off, i64 %col) #1 {
  ret void
}

define internal double @zero_load(i64 %off, i64 %col, ptr %acc) #1 {
  ret double 0.000000e+00
}

define internal void @acc_store(double %v, i64 %off, i64 %col, ptr %acc) #1 {
entry:
  %nz = fcmp une double %v, 0.000000e+00
  br i1 %nz, label %do, label %end

do:
  call void @accumulate(i64 %off, i64 %col, double %v, ptr %acc)
  br label %end

end:
  ret void
}

define void @jac(i64 %n, ptr %acc) {
entry:
  br label %outer

outer:
  %c = phi i64 [ 0, %entry ], [ %c.next, %outer.latch ]
  %dx = call ptr (...) @__enzyme_todense(ptr @seed_load, ptr @nostore, i64 %c)
  %dy = call ptr (...) @__enzyme_todense(ptr @zero_load, ptr @acc_store, i64 %c, ptr %acc)
  br label %inner

inner:
  %i = phi i64 [ 1, %outer ], [ %i.next, %inner ]
  %i.next = add nuw nsw i64 %i, 1
  %pa = getelementptr inbounds double, ptr %dx, i64 %i
  %a = load double, ptr %pa, align 8
  %q = getelementptr inbounds double, ptr %dy, i64 %i
  store double %a, ptr %q, align 8
  %done = icmp eq i64 %i.next, %n
  br i1 %done, label %outer.latch, label %inner

outer.latch:
  %c.next = add nuw nsw i64 %c, 1
  %cdone = icmp eq i64 %c.next, %n
  br i1 %cdone, label %exit, label %outer

exit:
  ret void
}

attributes #0 = { noinline "enzyme_sparse_accumulate" }
attributes #1 = { alwaysinline }

; CHECK: define void @jac(i64 %n, ptr {{.*}}%acc)
; CHECK: outer:
; CHECK-NEXT:   %c = phi i64 [ 0, %entry ], [ %c.next, %outer.latch ]
; CHECK-NEXT:   %[[CM1:.+]] = add i64 %c, -1
; CHECK:        call void @jac.inner(i64 %{{.+}}, i64 %[[CM1]], i64 %c, i64 0, ptr %acc, i64 %n)
; CHECK-NOT:    call void @jac.inner

; CHECK: define internal void @jac.inner(
; CHECK:   %[[I:.+]] = add i64 %loop.idx, 1
; CHECK:   %[[OFF:.+]] = shl nuw nsw i64 %[[I]], 3
; CHECK-NEXT:   call void @accumulate(i64 %[[OFF]], i64 %c, double {{.*}}, ptr %acc)
