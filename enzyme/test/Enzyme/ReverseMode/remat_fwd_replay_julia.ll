; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -enzyme-preopt=false -enzyme-julia-addr-load -S | FileCheck %s; fi

; @inloop is differentiated in split mode, as it is called in a loop. Its
; reverse function @diffeinloop first replays the control flow of the forward
; pass, to record which predecessor %join0 and %join1 were entered from. That
; control flow branches on a load of %mask, a garbage collected allocation made
; within %loop, which the reverse pass allocates anew and rematerializes for
; each iteration of %loop. The replay must have an allocation of its own and
; run the stores into it, instead of loading from an undefined pointer.

declare void @__enzyme_autodiff(...)

@wet = global [4 x double] zeroinitializer, align 8
@idx = global [2 x i64] zeroinitializer, align 8
@flag = global [4 x double] zeroinitializer, align 8

define internal double @inloop(ptr %x) {
entry:
  br label %loop

loop:
  %p = phi i64 [ 0, %entry ], [ %p.next, %join1 ]
  %J = phi double [ 0.000000e+00, %entry ], [ %J1, %join1 ]
  %mask = call noalias nonnull ptr addrspace(10) @julia.gc_alloc_obj(ptr null, i64 16, ptr addrspace(10) null)
  %p0 = shl nuw nsw i64 %p, 1
  %p1 = add nuw nsw i64 %p0, 1
  %wp0 = getelementptr inbounds double, ptr @wet, i64 %p0
  %w0 = load double, ptr %wp0, align 8
  %wp1 = getelementptr inbounds double, ptr @wet, i64 %p1
  %w1 = load double, ptr %wp1, align 8
  %ip = getelementptr inbounds i64, ptr @idx, i64 %p
  %i0 = load i64, ptr %ip, align 8
  %i1 = xor i64 %i0, 1
  %c0 = fcmp ogt double %w0, 0.000000e+00
  %m0 = uitofp i1 %c0 to double
  store double %m0, ptr addrspace(10) %mask, align 8
  %c1 = fcmp ogt double %w1, 0.000000e+00
  %m1 = uitofp i1 %c1 to double
  %mask1 = getelementptr inbounds double, ptr addrspace(10) %mask, i64 1
  store double %m1, ptr addrspace(10) %mask1, align 8
  %fp0 = getelementptr inbounds double, ptr @flag, i64 %p0
  store double 0.000000e+00, ptr %fp0, align 8
  %mp0 = getelementptr inbounds double, ptr addrspace(10) %mask, i64 %i0
  %v0 = load double, ptr addrspace(10) %mp0, align 8
  %cm0 = fcmp oeq double %v0, 1.000000e+00
  %xp0 = getelementptr inbounds double, ptr %x, i64 %p0
  br i1 %cm0, label %sq0, label %else0

sq0:
  %xs0 = load double, ptr %xp0, align 8
  %x20 = fmul double %xs0, %xs0
  br label %set0

else0:
  %ce0 = fcmp olt double %w0, 5.000000e-01
  br i1 %ce0, label %lin0, label %join0

lin0:
  %xl0 = load double, ptr %xp0, align 8
  %x30 = fmul double %xl0, 3.000000e+00
  br label %set0

set0:
  %fv0 = phi double [ 1.000000e+00, %sq0 ], [ 2.000000e+00, %lin0 ]
  %ov0 = phi double [ %x20, %sq0 ], [ %x30, %lin0 ]
  store double %fv0, ptr %fp0, align 8
  br label %join0

join0:
  %f0 = phi double [ 0.000000e+00, %else0 ], [ %fv0, %set0 ]
  %out0 = phi double [ 0.000000e+00, %else0 ], [ %ov0, %set0 ]
  %t0 = fmul double %f0, %out0
  %J0 = fadd double %J, %t0
  %fp1 = getelementptr inbounds double, ptr @flag, i64 %p1
  store double 0.000000e+00, ptr %fp1, align 8
  %mp1 = getelementptr inbounds double, ptr addrspace(10) %mask, i64 %i1
  %v1 = load double, ptr addrspace(10) %mp1, align 8
  %cm1 = fcmp oeq double %v1, 1.000000e+00
  %xp1 = getelementptr inbounds double, ptr %x, i64 %p1
  br i1 %cm1, label %sq1, label %else1

sq1:
  %xs1 = load double, ptr %xp1, align 8
  %x21 = fmul double %xs1, %xs1
  br label %set1

else1:
  %ce1 = fcmp olt double %w1, 5.000000e-01
  br i1 %ce1, label %lin1, label %join1

lin1:
  %xl1 = load double, ptr %xp1, align 8
  %x31 = fmul double %xl1, 3.000000e+00
  br label %set1

set1:
  %fv1 = phi double [ 1.000000e+00, %sq1 ], [ 2.000000e+00, %lin1 ]
  %ov1 = phi double [ %x21, %sq1 ], [ %x31, %lin1 ]
  store double %fv1, ptr %fp1, align 8
  br label %join1

join1:
  %f1 = phi double [ 0.000000e+00, %else1 ], [ %fv1, %set1 ]
  %out1 = phi double [ 0.000000e+00, %else1 ], [ %ov1, %set1 ]
  %t1 = fmul double %f1, %out1
  %J1 = fadd double %J0, %t1
  %p.next = add nuw nsw i64 %p, 1
  %done = icmp eq i64 %p.next, 2
  br i1 %done, label %exit, label %loop

exit:
  ret double %J1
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

declare noalias ptr @malloc(i64)

declare void @free(ptr)

declare noalias nonnull ptr addrspace(10) @julia.gc_alloc_obj(ptr, i64, ptr addrspace(10))

; CHECK-LABEL: define internal void @diffeinloop(
; CHECK: loop:
; CHECK:   [[MASK:%.+]] = call noalias nonnull ptr addrspace(10) @julia.gc_alloc_obj(ptr null, i64 16, ptr addrspace(10) null)
; CHECK:   store double %m0, ptr addrspace(10) [[MASK]], align 8
; CHECK:   [[MASK1:%.+]] = getelementptr inbounds double, ptr addrspace(10) [[MASK]], i64 1
; CHECK-NEXT:   store double %m1, ptr addrspace(10) [[MASK1]], align 8
; CHECK:   [[MP0:%.+]] = getelementptr inbounds double, ptr addrspace(10) [[MASK]], i64 %i0
; CHECK-NEXT:   %v0 = load double, ptr addrspace(10) [[MP0]], align 8
; CHECK-NEXT:   %cm0 = fcmp oeq double %v0, 1.000000e+00
; CHECK-NEXT:   br i1 %cm0
; CHECK: join0:
; CHECK:   [[MP1:%.+]] = getelementptr inbounds double, ptr addrspace(10) [[MASK]], i64 %i1
; CHECK-NEXT:   %v1 = load double, ptr addrspace(10) [[MP1]], align 8
; CHECK-LABEL: invertentry:
; CHECK: remat_enter:
; CHECK:   %remat_mask = call noalias nonnull ptr addrspace(10) @julia.gc_alloc_obj(ptr null, i64 16, ptr addrspace(10) null)
; CHECK:   store double %m0_unwrap, ptr addrspace(10) %remat_mask, align 8
