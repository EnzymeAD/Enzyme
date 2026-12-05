; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -enzyme-preopt=false -S | FileCheck %s; fi

; @inloop is differentiated in split mode, as it is called in a loop. The
; reverse pass rematerializes %mask for each iteration of %loop, and recomputes
; the branch on it there. The replay of the forward pass in the reverse
; function @diffeinloop caches nothing which depends on %mask, so the stores
; into it are not kept there.

declare void @__enzyme_autodiff(...)

@wet = global [4 x double] zeroinitializer, align 8
@idx = global [2 x i64] zeroinitializer, align 8

define internal double @inloop(ptr %x) {
entry:
  %mask = alloca [2 x double], align 8
  br label %loop

loop:
  %p = phi i64 [ 0, %entry ], [ %p.next, %join0 ]
  %J = phi double [ 0.000000e+00, %entry ], [ %J0, %join0 ]
  call void @llvm.lifetime.start.p0(i64 16, ptr %mask)
  %p0 = shl nuw nsw i64 %p, 1
  %p1 = add nuw nsw i64 %p0, 1
  %wp0 = getelementptr inbounds double, ptr @wet, i64 %p0
  %w0 = load double, ptr %wp0, align 8
  %wp1 = getelementptr inbounds double, ptr @wet, i64 %p1
  %w1 = load double, ptr %wp1, align 8
  %ip = getelementptr inbounds i64, ptr @idx, i64 %p
  %i0 = load i64, ptr %ip, align 8
  %c0 = fcmp ogt double %w0, 0.000000e+00
  %m0 = uitofp i1 %c0 to double
  store double %m0, ptr %mask, align 8
  %c1 = fcmp ogt double %w1, 0.000000e+00
  %m1 = uitofp i1 %c1 to double
  %mask1 = getelementptr inbounds double, ptr %mask, i64 1
  store double %m1, ptr %mask1, align 8
  %mp0 = getelementptr inbounds double, ptr %mask, i64 %i0
  %v0 = load double, ptr %mp0, align 8
  %cm0 = fcmp oeq double %v0, 1.000000e+00
  %xp0 = getelementptr inbounds double, ptr %x, i64 %p0
  %xs0 = load double, ptr %xp0, align 8
  br i1 %cm0, label %sq0, label %lin0

sq0:
  %x20 = fmul double %xs0, %xs0
  br label %join0

lin0:
  %x30 = fmul double %xs0, 3.000000e+00
  br label %join0

join0:
  %out0 = phi double [ %x20, %sq0 ], [ %x30, %lin0 ]
  %J0 = fadd double %J, %out0
  call void @llvm.lifetime.end.p0(i64 16, ptr %mask)
  %p.next = add nuw nsw i64 %p, 1
  %done = icmp eq i64 %p.next, 2
  br i1 %done, label %exit, label %loop

exit:
  ret double %J0
}

define double @cost(ptr %x, i64 %n) {
entry:
  br label %loop

loop:
  %s = phi i64 [ 0, %entry ], [ %s.next, %loop ]
  %J = phi double [ 0.000000e+00, %entry ], [ %J.next, %loop ]
  %r = call double @inloop(ptr %x)
  %J.next = fadd double %J, %r
  %s.next = add nuw nsw i64 %s, 1
  %done = icmp eq i64 %s.next, %n
  br i1 %done, label %exit, label %loop

exit:
  ret double %J.next
}

define void @dcost(ptr %x, ptr %dx, i64 %n) {
entry:
  call void (...) @__enzyme_autodiff(ptr @cost, ptr %x, ptr %dx, i64 %n)
  ret void
}

declare void @llvm.lifetime.start.p0(i64, ptr)
declare void @llvm.lifetime.end.p0(i64, ptr)

; CHECK-LABEL: define internal void @diffeinloop(
; CHECK: loop:
; CHECK-NEXT:   %iv = phi i64 [ %iv.next, %loop ], [ 0, %entry ]
; CHECK-NEXT:   %iv.next = add nuw nsw i64 %iv, 1
; CHECK-NEXT:   %done = icmp eq i64 %iv.next, 2
; CHECK-NEXT:   br i1 %done, label %remat_enter, label %loop
; CHECK: remat_enter:
; CHECK:   store double %m0_unwrap, ptr %{{.+}}, align 8
