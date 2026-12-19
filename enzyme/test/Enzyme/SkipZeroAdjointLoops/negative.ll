; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme-skip-zero-adjoint-loops" -S | FileCheck %s; fi

; Without nnan and ninf, `0 * x` is NaN for an infinite or NaN `x`, so the
; product is not known to be zero.
define void @no_fast_math(ptr %dc, ptr %x, i1 %c, i64 %n) {
entry:
  %s = select i1 %c, double 1.000000e+00, double 0.000000e+00
  br label %loop

loop:
  %i = phi i64 [ %n, %entry ], [ %i.next, %loop ]
  %i.next = add nsw i64 %i, -1
  %xp = getelementptr inbounds double, ptr %x, i64 %i.next
  %xv = load double, ptr %xp
  %dp = getelementptr inbounds double, ptr %dc, i64 %i.next
  %old = load double, ptr %dp
  %t = fmul double %s, %xv
  %new = fadd double %old, %t
  store double %new, ptr %dp
  %done = icmp eq i64 %i.next, 0
  br i1 %done, label %exit, label %loop

exit:
  ret void
}

; CHECK-LABEL: define void @no_fast_math(
; CHECK: entry:
; CHECK-NEXT: %s = select
; CHECK-NEXT: br label %loop

; Adding +0.0 turns an accumulator of -0.0 into +0.0, so without nsz the
; loop changes memory.
define void @positive_zero_no_nsz(ptr %dc, ptr %x, i1 %c, i64 %n) {
entry:
  br label %loop

loop:
  %i = phi i64 [ %n, %entry ], [ %i.next, %loop ]
  %i.next = add nsw i64 %i, -1
  %xp = getelementptr inbounds double, ptr %x, i64 %i.next
  %xv = load double, ptr %xp
  %dp = getelementptr inbounds double, ptr %dc, i64 %i.next
  %old = load double, ptr %dp
  %t = select i1 %c, double %xv, double 0.000000e+00
  %new = fadd double %old, %t
  store double %new, ptr %dp
  %done = icmp eq i64 %i.next, 0
  br i1 %done, label %exit, label %loop

exit:
  ret void
}

; CHECK-LABEL: define void @positive_zero_no_nsz(
; CHECK-NEXT: entry:
; CHECK-NEXT: br label %loop

; A store that is not an accumulation.
define void @other_store(ptr %dc, ptr %x, ptr %y, i1 %c, i64 %n) {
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
  %new = fadd fast double %old, %t
  store double %new, ptr %dp
  %yp = getelementptr inbounds double, ptr %y, i64 %i.next
  store double %xv, ptr %yp
  %done = icmp eq i64 %i.next, 0
  br i1 %done, label %exit, label %loop

exit:
  ret void
}

; CHECK-LABEL: define void @other_store(
; CHECK-NEXT: entry:
; CHECK-NEXT: br label %loop

; A value computed in the loop is used after it.
define double @live_out(ptr %dc, ptr %x, i1 %c, i64 %n) {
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
  %new = fadd fast double %old, %t
  store double %new, ptr %dp
  %done = icmp eq i64 %i.next, 0
  br i1 %done, label %exit, label %loop

exit:
  %r = phi double [ %xv, %loop ]
  ret double %r
}

; CHECK-LABEL: define double @live_out(
; CHECK-NEXT: entry:
; CHECK-NEXT: br label %loop

; A call that may write memory (here, freeing a cache).
define void @free_in_loop(ptr %dc, ptr %x, ptr %cache, i1 %c, i64 %n) {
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
  %new = fadd fast double %old, %t
  store double %new, ptr %dp
  %cp = getelementptr inbounds ptr, ptr %cache, i64 %i.next
  %cv = load ptr, ptr %cp
  call void @free(ptr %cv)
  %done = icmp eq i64 %i.next, 0
  br i1 %done, label %exit, label %loop

exit:
  ret void
}

declare void @free(ptr)

; CHECK-LABEL: define void @free_in_loop(
; CHECK-NEXT: entry:
; CHECK-NEXT: br label %loop
