; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme-skip-zero-adjoint-loops" -S | FileCheck %s; fi

; The reverse of `min`: the adjoint is `select(c, x, -0.0)`, so the loop is
; skipped when %c is false.
define void @select_neg_zero(ptr %dc, ptr %x, i1 %c, i64 %n) {
entry:
  br label %loop

loop:
  %i = phi i64 [ %n, %entry ], [ %i.next, %loop ]
  %i.next = add nsw i64 %i, -1
  %xp = getelementptr inbounds double, ptr %x, i64 %i.next
  %xv = load double, ptr %xp
  %dp = getelementptr inbounds double, ptr %dc, i64 %i.next
  %old = load double, ptr %dp
  %m = fmul fast double %xv, -2.000000e+00
  %t = select i1 %c, double %m, double -0.000000e+00
  %new = fadd fast double %t, %old
  store double %new, ptr %dp
  %done = icmp eq i64 %i.next, 0
  br i1 %done, label %exit, label %loop

exit:
  ret void
}

; CHECK-LABEL: define void @select_neg_zero(
; CHECK-NEXT: entry:
; CHECK-NEXT:   br i1 %c, label %loop, label %exit

; The zero is in the true operand, so the loop is skipped when %c is true.
define void @select_true_zero(ptr %dc, ptr %x, i1 %c, i64 %n) {
entry:
  br label %loop

loop:
  %i = phi i64 [ %n, %entry ], [ %i.next, %loop ]
  %i.next = add nsw i64 %i, -1
  %xp = getelementptr inbounds double, ptr %x, i64 %i.next
  %xv = load double, ptr %xp
  %dp = getelementptr inbounds double, ptr %dc, i64 %i.next
  %old = load double, ptr %dp
  %t = select i1 %c, double 0.000000e+00, double %xv
  %new = fsub fast double %old, %t
  store double %new, ptr %dp
  %done = icmp eq i64 %i.next, 0
  br i1 %done, label %exit, label %loop

exit:
  ret void
}

; CHECK-LABEL: define void @select_true_zero(
; CHECK-NEXT: entry:
; CHECK-NEXT:   br i1 %c, label %exit, label %loop

; Forward-over-reverse: the adjoint and its tangent are both multiples of one
; select computed before the loop.
define void @select_factor(ptr %dc, ptr %ddc, ptr %x, ptr %dx, i1 %c, i64 %n) {
entry:
  %s = select i1 %c, double 1.000000e+00, double 0.000000e+00
  %a = fmul fast double %s, -2.000000e+00
  %b = fmul fast double %s, 2.000000e+00
  br label %loop

loop:
  %i = phi i64 [ %n, %entry ], [ %i.next, %loop ]
  %i.next = add nsw i64 %i, -1
  %xp = getelementptr inbounds double, ptr %x, i64 %i.next
  %xv = load double, ptr %xp
  %dxp = getelementptr inbounds double, ptr %dx, i64 %i.next
  %dxv = load double, ptr %dxp
  %dp = getelementptr inbounds double, ptr %dc, i64 %i.next
  %old = load double, ptr %dp
  %t = fmul fast double %a, %xv
  %new = fadd fast double %old, %t
  store double %new, ptr %dp
  %ddp = getelementptr inbounds double, ptr %ddc, i64 %i.next
  %dold = load double, ptr %ddp
  %dt = fmul fast double %b, %dxv
  %dnew = fadd fast double %dold, %dt
  store double %dnew, ptr %ddp
  %done = icmp eq i64 %i.next, 0
  br i1 %done, label %exit, label %loop

exit:
  ret void
}

; CHECK-LABEL: define void @select_factor(
; CHECK: entry:
; CHECK: %b = fmul fast double %s, 2.000000e+00
; CHECK-NEXT: br i1 %c, label %loop, label %exit

; Without a select, the loop is skipped when the loop-invariant factor is zero.
define void @factor(ptr %dc, ptr %x, double %z, i64 %n) {
entry:
  br label %loop

loop:
  %i = phi i64 [ %n, %entry ], [ %i.next, %loop ]
  %i.next = add nsw i64 %i, -1
  %xp = getelementptr inbounds double, ptr %x, i64 %i.next
  %xv = load double, ptr %xp
  %dp = getelementptr inbounds double, ptr %dc, i64 %i.next
  %old = load double, ptr %dp
  %t = fmul fast double %z, %xv
  %new = fadd fast double %old, %t
  store double %new, ptr %dp
  %done = icmp eq i64 %i.next, 0
  br i1 %done, label %exit, label %loop

exit:
  ret void
}

; CHECK-LABEL: define void @factor(
; CHECK-NEXT: entry:
; CHECK-NEXT:   %nonzero.adjoint = fcmp une double %z, 0.000000e+00
; CHECK-NEXT:   br i1 %nonzero.adjoint, label %loop, label %exit

; The exit block keeps a value from before the loop.
define double @exit_phi(ptr %dc, ptr %x, i1 %c, i64 %n, double %v) {
entry:
  br label %loop

loop:
  %i = phi i64 [ %n, %entry ], [ %i.next, %loop ]
  %i.next = add nsw i64 %i, -1
  %xp = getelementptr inbounds double, ptr %x, i64 %i.next
  %xv = load double, ptr %xp
  %dp = getelementptr inbounds double, ptr %dc, i64 %i.next
  %old = load double, ptr %dp
  %t = select i1 %c, double %xv, double -0.000000e+00
  %new = fadd double %old, %t
  store double %new, ptr %dp
  %done = icmp eq i64 %i.next, 0
  br i1 %done, label %exit, label %loop

exit:
  %r = phi double [ %v, %loop ]
  ret double %r
}

; CHECK-LABEL: define double @exit_phi(
; CHECK-NEXT: entry:
; CHECK-NEXT:   br i1 %c, label %loop, label %exit
; CHECK: exit:
; CHECK-NEXT:   %r = phi double [ %v, %loop ], [ %v, %entry ]
