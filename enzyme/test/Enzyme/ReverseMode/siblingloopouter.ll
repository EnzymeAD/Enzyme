; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg)" -S | FileCheck %s; fi

; Loop A is inside an outer loop and loop B, which loads the same h[2*i], is
; not. A cache of the load in A that is indexed by the outer loop's induction
; variable too has no value for it in the reverse of B, so B caches its own
; load instead of reading A's cache. The cache of A is filled ahead of the
; outer loop here, but loads are not matched up across such loops.

; CHECK: define internal void @diffef(
; CHECK: @malloc(i64 64), !enzyme_cache_alloc
; CHECK: [[CACHEB:%.+]] = tail call {{.*}} ptr @malloc(i64 64), !enzyme_cache_alloc
; CHECK: invertloopB:
; CHECK-NOT: undef
; CHECK: [[IVB:%.+]] = phi i64 [ 7, %{{.+}} ], [ %{{.+}}, %incinvertloopB ]
; CHECK-NOT: undef
; CHECK: [[BASEB:%.+]] = getelementptr inbounds {{.*}}, ptr [[CACHEB]], i64 0
; CHECK-NEXT: [[GEPB:%.+]] = getelementptr inbounds {{.*}}, ptr [[BASEB]], i64 [[IVB]]
; CHECK-NEXT: load double, ptr [[GEPB]]
; CHECK-NOT: undef
; CHECK: incinvertloopB:

define void @f(ptr %h, ptr %u, ptr %out) {
entry:
  %x = alloca [8 x double], align 8
  %y = alloca [8 x double], align 8
  %acc = alloca double, align 8
  store double 0.0, ptr %acc, align 8
  br label %outerA

outerA:
  %a = phi i64 [ 0, %entry ], [ %a.next, %latchA ]
  %uap = getelementptr inbounds double, ptr %u, i64 %a
  %ua = load double, ptr %uap, align 8
  br label %loopA

loopA:
  %i = phi i64 [ 0, %outerA ], [ %i.next, %loopA ]
  %i2 = shl nuw nsw i64 %i, 1
  %hp = getelementptr inbounds double, ptr %h, i64 %i2
  %hv = load double, ptr %hp, align 8
  %m = fmul double %hv, %ua
  %xp = getelementptr inbounds double, ptr %x, i64 %i
  store double %m, ptr %xp, align 8
  %i.next = add nuw nsw i64 %i, 1
  %c1 = icmp eq i64 %i.next, 8
  br i1 %c1, label %latchA, label %loopA

latchA:
  %x3p = getelementptr inbounds double, ptr %x, i64 3
  %x3 = load double, ptr %x3p, align 8
  %sa = fmul double %x3, %x3
  %o1 = load double, ptr %acc, align 8
  %o1s = fadd double %o1, %sa
  store double %o1s, ptr %acc, align 8
  %a.next = add nuw nsw i64 %a, 1
  %ca = icmp eq i64 %a.next, 2
  br i1 %ca, label %outerB.pre, label %outerA

outerB.pre:
  %b2p = getelementptr inbounds double, ptr %u, i64 2
  %ub = load double, ptr %b2p, align 8
  br label %loopB

loopB:
  %j = phi i64 [ 0, %outerB.pre ], [ %j.next, %loopB ]
  %j2 = shl nuw nsw i64 %j, 1
  %hp2 = getelementptr inbounds double, ptr %h, i64 %j2
  %hv2 = load double, ptr %hp2, align 8
  %m2 = fmul double %hv2, %ub
  %yp = getelementptr inbounds double, ptr %y, i64 %j
  store double %m2, ptr %yp, align 8
  %j.next = add nuw nsw i64 %j, 1
  %c2 = icmp eq i64 %j.next, 8
  br i1 %c2, label %afterB, label %loopB

afterB:
  %y5p = getelementptr inbounds double, ptr %y, i64 5
  %y5 = load double, ptr %y5p, align 8
  %sb = fmul double %y5, %y5
  %o2 = load double, ptr %acc, align 8
  %o2s = fadd double %o2, %sb
  store double %o2s, ptr %acc, align 8
  br label %exit

exit:
  %r = load double, ptr %acc, align 8
  store double %r, ptr %out, align 8
  ret void
}

define void @grad(ptr %h, ptr %dh, ptr %u, ptr %du, ptr %out, ptr %dout) {
  call void (...) @__enzyme_autodiff(ptr @f, metadata !"enzyme_dup", ptr %h, ptr %dh, metadata !"enzyme_dup", ptr %u, ptr %du, metadata !"enzyme_dup", ptr %out, ptr %dout)
  ret void
}

declare void @__enzyme_autodiff(...)
