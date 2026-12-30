; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,verify" -S | %lli - | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-coalesce-tape=false -passes="enzyme,verify" -S | %lli - | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S | FileCheck %s --check-prefix=TAPE; fi

; The derivatives computed from a tape in which the caches of loops share a
; slot: each of the three mutually exclusive branches of @f and the block they
; all reach has a loop which caches the values it overwrites, the loop of the
; last branch for a number of iterations known only as it runs. Only the caches
; of different branches may share a slot.

@.fmt = private unnamed_addr constant [16 x i8] c"%.2f %.2f %.2f\0A\00", align 1

declare i32 @printf(ptr, ...)
declare ptr @__enzyme_augmentfwd(...)
declare void @__enzyme_reverse(...)

define void @f(ptr %p, i64 %n, i32 %tag) noinline {
entry:
  switch i32 %tag, label %b2 [
    i32 0, label %b0
    i32 1, label %b1
  ]

; p[i] = p[i] * p[i]. The block which the branches reach comes before them, so
; that its tape value is seen before theirs.
end:
  %i3 = phi i64 [ 0, %loop0 ], [ 0, %loop1 ], [ 0, %loop2 ], [ %i3.next, %end ]
  %g3 = getelementptr inbounds double, ptr %p, i64 %i3
  %a3 = load double, ptr %g3, align 8
  %r3 = fmul double %a3, %a3
  store double %r3, ptr %g3, align 8
  %i3.next = add nuw nsw i64 %i3, 1
  %d3 = icmp eq i64 %i3.next, %n
  br i1 %d3, label %exit, label %end

; p[i] = p[i] * p[i]
b0:
  br label %loop0

loop0:
  %i0 = phi i64 [ 0, %b0 ], [ %i0.next, %loop0 ]
  %g0 = getelementptr inbounds double, ptr %p, i64 %i0
  %a0 = load double, ptr %g0, align 8
  %r0 = fmul double %a0, %a0
  store double %r0, ptr %g0, align 8
  %i0.next = add nuw nsw i64 %i0, 1
  %d0 = icmp eq i64 %i0.next, %n
  br i1 %d0, label %end, label %loop0

; p[i] = p[i] * p[i] * p[i]
b1:
  br label %loop1

loop1:
  %i1 = phi i64 [ 0, %b1 ], [ %i1.next, %loop1 ]
  %g1 = getelementptr inbounds double, ptr %p, i64 %i1
  %a1 = load double, ptr %g1, align 8
  %aa1 = fmul double %a1, %a1
  %r1 = fmul double %aa1, %a1
  store double %r1, ptr %g1, align 8
  %i1.next = add nuw nsw i64 %i1, 1
  %d1 = icmp eq i64 %i1.next, %n
  br i1 %d1, label %end, label %loop1

; p[i] = 2 * p[i] * p[i], up to and including the first p[i] of at least 2.5
b2:
  br label %loop2

loop2:
  %i2 = phi i64 [ 0, %b2 ], [ %i2.next, %loop2 ]
  %g2 = getelementptr inbounds double, ptr %p, i64 %i2
  %a2 = load double, ptr %g2, align 8
  %aa2 = fmul double %a2, %a2
  %r2 = fmul double %aa2, 2.000000e+00
  store double %r2, ptr %g2, align 8
  %i2.next = add nuw nsw i64 %i2, 1
  %c2 = fcmp olt double %a2, 2.500000e+00
  br i1 %c2, label %loop2, label %end

exit:
  ret void
}

; Prints the derivatives of p[0] + p[1] + p[2] after @f with respect to
; p = (1.5, 2, 3) before it.
define void @grad(i32 %tag) {
  %p = alloca [3 x double], align 8
  %dp = alloca [3 x double], align 8
  %p1 = getelementptr inbounds double, ptr %p, i64 1
  %p2 = getelementptr inbounds double, ptr %p, i64 2
  %dp1 = getelementptr inbounds double, ptr %dp, i64 1
  %dp2 = getelementptr inbounds double, ptr %dp, i64 2
  store double 1.500000e+00, ptr %p, align 8
  store double 2.000000e+00, ptr %p1, align 8
  store double 3.000000e+00, ptr %p2, align 8
  store double 1.000000e+00, ptr %dp, align 8
  store double 1.000000e+00, ptr %dp1, align 8
  store double 1.000000e+00, ptr %dp2, align 8
  %tape = call ptr (...) @__enzyme_augmentfwd(ptr @f, metadata !"enzyme_dup", ptr %p, ptr %dp, i64 3, i32 %tag)
  call void (...) @__enzyme_reverse(ptr @f, metadata !"enzyme_dup", ptr %p, ptr %dp, i64 3, i32 %tag, ptr %tape)
  %d0 = load double, ptr %dp, align 8
  %d1 = load double, ptr %dp1, align 8
  %d2 = load double, ptr %dp2, align 8
  call i32 (ptr, ...) @printf(ptr @.fmt, double %d0, double %d1, double %d2)
  ret void
}

define i32 @main() {
  call void @grad(i32 0)
  call void @grad(i32 1)
  call void @grad(i32 2)
  ret i32 0
}

; CHECK: 13.50 32.00 108.00
; CHECK-NEXT: 45.56 192.00 1458.00
; CHECK-NEXT: 54.00 128.00 432.00

; TAPE-LABEL: define internal void @diffef(
; TAPE: %truetape = load { ptr, ptr }, ptr %tapeArg
