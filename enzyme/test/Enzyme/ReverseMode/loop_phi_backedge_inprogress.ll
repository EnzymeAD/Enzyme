; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s; fi

; The loop phi %r depends on itself through %r.next, so it cannot be recomputed
; in the reverse pass, where %arg, which is computed from it, is needed. Asking
; whether %x0 is needed first reaches %arg and, through its users, %r.next, the
; value of %r for the next iteration, and from there %r, whose only user is
; %arg, before %arg is found to be needed. %r must not be recorded as unneeded
; then, or neither it nor a value computed from it is cached.
;
; In @direct, %arg is needed by the call it is an argument of. In @indirect, it
; is only needed to recompute %d, which is in turn needed to recompute %z.

declare void @__enzyme_autodiff(...)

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
  %x1p = getelementptr inbounds double, ptr %x, i64 1
  %x1 = load double, ptr %x1p, align 8
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %r = phi double [ 0.000000e+00, %entry ], [ %r.next, %loop ]
  %arg = fadd double %r, %x0
  %d = fadd double %arg, %x0
  %c = call double @g(double %x1)
  %zc = fcmp oeq double %c, 0.000000e+00
  %z = fcmp oeq double %d, 0.000000e+00
  %s = select i1 %zc, double %d, double %c
  %r.next = select i1 %z, double %s, double 1.000000e+00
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
  ret void
}

define void @df(ptr %x, ptr %dx, ptr %y, ptr %dy, i64 %n) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f, ptr %x, ptr %dx, ptr %y, ptr %dy, i64 %n)
  ret void
}

; CHECK-LABEL: define internal {{.*}} @augmented_indirect(
; CHECK: loop:
; CHECK:   %zc = fcmp oeq double %c, 0.000000e+00
; CHECK-NEXT:   %[[zcp:.+]] = getelementptr inbounds {{(nuw )?}}i1, ptr %{{.+}}, i64 %iv
; CHECK-NEXT:   store i1 %zc, ptr %[[zcp]], align 1
; CHECK-NEXT:   %z = fcmp oeq double %d, 0.000000e+00
; CHECK-NEXT:   %[[zp:.+]] = getelementptr inbounds {{(nuw )?}}i1, ptr %{{.+}}, i64 %iv
; CHECK-NEXT:   store i1 %z, ptr %[[zp]], align 1

; CHECK-LABEL: define internal void @diffeindirect(
; CHECK: loop:
; CHECK-NEXT:   %iv = phi i64 [ %iv.next, %loop ], [ 0, %entry ]
; CHECK-NEXT:   %iv.next = add nuw nsw i64 %iv, 1
; CHECK-NEXT:   %cmp = icmp eq i64 %iv.next, %n
; CHECK-NEXT:   br i1 %cmp, label %invertloop, label %loop
; CHECK: invertloop:
; CHECK:   %[[z:.+]] = load i1, ptr %{{.+}}, align 1
; CHECK-NEXT:   %[[ds:.+]] = select{{( fast)?}} i1 %[[z]], double %"r.next'de.0", double 0.000000e+00
; CHECK:   %[[zc:.+]] = load i1, ptr %{{.+}}, align 1
; CHECK-NEXT:   %[[dd:.+]] = select{{( fast)?}} i1 %[[zc]], double %[[ds]], double 0.000000e+00
; CHECK-NEXT:   %[[dc:.+]] = select{{( fast)?}} i1 %[[zc]], double 0.000000e+00, double %[[ds]]
; CHECK-NEXT:   %{{.+}} = call {{(fast )?}}{ double } @diffeg(double %x1, double %[[dc]])

; CHECK-LABEL: define internal {{.*}} @augmented_direct(
; CHECK: loop:
; CHECK:   %arg = fadd double %r, %x0
; CHECK-NEXT:   %[[argp:.+]] = getelementptr inbounds {{(nuw )?}}double, ptr %{{.+}}, i64 %iv
; CHECK-NEXT:   store double %arg, ptr %[[argp]], align 8
; CHECK-NEXT:   %d = call {{.*}}double @augmented_g(double %arg)
; CHECK-NEXT:   %z = fcmp oeq double %d, 0.000000e+00
; CHECK-NEXT:   %[[zp2:.+]] = getelementptr inbounds {{(nuw )?}}i1, ptr %{{.+}}, i64 %iv
; CHECK-NEXT:   store i1 %z, ptr %[[zp2]], align 1

; CHECK-LABEL: define internal void @diffedirect(
; CHECK: loop:
; CHECK-NEXT:   %iv = phi i64 [ %iv.next, %loop ], [ 0, %entry ]
; CHECK-NEXT:   %iv.next = add nuw nsw i64 %iv, 1
; CHECK-NEXT:   %cmp = icmp eq i64 %iv.next, %n
; CHECK-NEXT:   br i1 %cmp, label %invertloop, label %loop
; CHECK: invertloop:
; CHECK:   %[[z2:.+]] = load i1, ptr %{{.+}}, align 1
; CHECK-NEXT:   %[[dd2:.+]] = select{{( fast)?}} i1 %[[z2]], double %"r.next'de.0", double 0.000000e+00
; CHECK:   %[[arg:.+]] = load double, ptr %{{.+}}, align 8
; CHECK-NEXT:   %{{.+}} = call {{(fast )?}}{ double } @diffeg(double %[[arg]], double %[[dd2]])
