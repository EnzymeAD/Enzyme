; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s; fi

; The loop phi %r depends on itself through %r.next, so it cannot be recomputed
; in the reverse pass, and it or what it is needed for must be cached. Asking
; whether %x0 is needed reaches %r from %r.next while the query of %arg, the
; only user of %r, is still in progress. %r must not be recorded as unneeded
; then.
;
; In @direct, %arg is needed by the call it is an argument of. In @indirect, it
; is only needed to recompute %d, which is in turn needed to recompute %z.

declare void @__enzyme_autodiff(...)
declare void @keep_split() readnone

define double @g(double %v) {
entry:
  %w = fmul double %v, %v
  ret double %w
}

define double @direct(ptr %x, i64 %n) {
entry:
  %x0 = load double, ptr %x, align 8
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %r = phi double [ 0.000000e+00, %entry ], [ %r.next, %loop ]
  %arg = fadd double %r, %x0
  %d = call double @g(double %arg)
  %z = fcmp oeq double %d, 0.000000e+00
  %r.next = select i1 %z, double %d, double 1.000000e+00
  %i.next = add nuw nsw i64 %i, 1
  %cmp = icmp eq i64 %i.next, %n
  br i1 %cmp, label %exit, label %loop

exit:
  ret double %r.next
}

define double @indirect(ptr %x, i64 %n) {
entry:
  %x0 = load double, ptr %x, align 8
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %r = phi double [ 0.000000e+00, %entry ], [ %r.next, %loop ]
  %arg = fadd double %r, %x0
  %d = fadd double %arg, %x0
  %z = fcmp oeq double %d, 0.000000e+00
  %r.next = select i1 %z, double %d, double 1.000000e+00
  %i.next = add nuw nsw i64 %i, 1
  %cmp = icmp eq i64 %i.next, %n
  br i1 %cmp, label %exit, label %loop

exit:
  ret double %r.next
}

define void @f(ptr %x, ptr %y, i64 %n) {
entry:
  %a = call double @direct(ptr %x, i64 %n)
  %b = call double @indirect(ptr %x, i64 %n)
  %s = fadd double %a, %b
  store double %s, ptr %y, align 8
  call void @keep_split()
  ret void
}

define void @df(ptr %x, ptr %dx, ptr %y, ptr %dy, i64 %n) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f, ptr %x, ptr %dx, ptr %y, ptr %dy, i64 %n)
  ret void
}

; CHECK-LABEL: define internal {{.*}} @augmented_indirect(
; CHECK: store i1 %z, ptr %{{.+}}, align 1

; The loop of the reverse pass must not recompute %r.
; CHECK-LABEL: define internal void @diffeindirect(
; CHECK: loop:
; CHECK-NEXT:   %iv = phi i64 [ %iv.next, %loop ], [ 0, %entry ]
; CHECK-NEXT:   %iv.next = add nuw nsw i64 %iv, 1
; CHECK-NEXT:   %cmp = icmp eq i64 %iv.next, %n
; CHECK-NEXT:   br i1 %cmp, label %invertloop, label %loop
; CHECK: invertloop:
; CHECK:   %[[z:.+]] = load i1, ptr %{{.+}}, align 1
; CHECK:   %{{.+}} = select{{( fast)?}} i1 %[[z]], double %"r.next'de.0", double 0.000000e+00

; CHECK-LABEL: define internal {{.*}} @augmented_direct(
; CHECK: store double %arg, ptr %{{.+}}, align 8
; CHECK: store i1 %z, ptr %{{.+}}, align 1

; CHECK-LABEL: define internal void @diffedirect(
; CHECK: loop:
; CHECK-NEXT:   %iv = phi i64 [ %iv.next, %loop ], [ 0, %entry ]
; CHECK-NEXT:   %iv.next = add nuw nsw i64 %iv, 1
; CHECK-NEXT:   %cmp = icmp eq i64 %iv.next, %n
; CHECK-NEXT:   br i1 %cmp, label %invertloop, label %loop
; CHECK: invertloop:
; CHECK:   %[[z2:.+]] = load i1, ptr %{{.+}}, align 1
; CHECK:   %[[dd:.+]] = select{{( fast)?}} i1 %[[z2]], double %"r.next'de.0", double 0.000000e+00
; CHECK:   %[[arg:.+]] = load double, ptr %{{.+}}, align 8
; CHECK:   %{{.+}} = call {{(fast )?}}{ double } @diffeg(double %[[arg]], double %[[dd]])
