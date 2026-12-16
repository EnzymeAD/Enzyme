; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg)" -S | FileCheck %s --check-prefix=OUTER; fi

; Two sibling loops load the same h[2*i]. Only the load in the first loop is
; cached, by a strided copy ahead of that loop; the reverse of the second loop
; reuses that cache and must index it with the second loop's induction variable.

; CHECK: define internal void @diffef(
; CHECK:   [[CACHE:%.+]] = tail call {{.*}} ptr @malloc(i64 64), !enzyme_cache_alloc
; CHECK-NOT: !enzyme_cache_alloc
; CHECK:   [[I:%.+]] = phi i64
; CHECK:   [[HV:%.+]] = load double, ptr
; CHECK:   [[SLOT:%.+]] = getelementptr inbounds {{.*}}, ptr [[CACHE]], i64 [[I]]
; CHECK:   store double [[HV]], ptr [[SLOT]]
; CHECK: loop1:

; CHECK: invertloop1:
; CHECK:   [[IV1:%.+]] = phi i64 [ %{{.+}}, %incinvertloop1 ], [ 7, %invertloop2 ]
; CHECK:   [[GEP1:%.+]] = getelementptr inbounds {{.*}}, ptr [[CACHE]], i64 [[IV1]]
; CHECK-NEXT:   load double, ptr [[GEP1]]

; CHECK: invertloop2:
; CHECK:   [[IV2:%.+]] = phi i64 [ 7, %exit ], [ %{{.+}}, %incinvertloop2 ]
; CHECK:   [[GEP2:%.+]] = getelementptr inbounds {{.*}}, ptr [[CACHE]], i64 [[IV2]]
; CHECK-NEXT:   load double, ptr [[GEP2]]

define void @f(ptr %h, ptr %u, ptr %out) {
entry:
  %x = alloca [8 x double], align 8
  %y = alloca [8 x double], align 8
  %u0 = load double, ptr %u, align 8
  br label %loop1

loop1:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop1 ]
  %i2 = shl nuw nsw i64 %i, 1
  %hp = getelementptr inbounds double, ptr %h, i64 %i2
  %hv = load double, ptr %hp, align 8
  %m = fmul double %hv, %u0
  %xp = getelementptr inbounds double, ptr %x, i64 %i
  store double %m, ptr %xp, align 8
  %i.next = add nuw nsw i64 %i, 1
  %c1 = icmp eq i64 %i.next, 8
  br i1 %c1, label %loop2, label %loop1

loop2:
  %j = phi i64 [ 0, %loop1 ], [ %j.next, %loop2 ]
  %j2 = shl nuw nsw i64 %j, 1
  %hp2 = getelementptr inbounds double, ptr %h, i64 %j2
  %hv2 = load double, ptr %hp2, align 8
  %m2 = fmul double %hv2, %u0
  %yp = getelementptr inbounds double, ptr %y, i64 %j
  store double %m2, ptr %yp, align 8
  %j.next = add nuw nsw i64 %j, 1
  %c2 = icmp eq i64 %j.next, 8
  br i1 %c2, label %exit, label %loop2

exit:
  %x3p = getelementptr inbounds double, ptr %x, i64 3
  %x3 = load double, ptr %x3p, align 8
  %a = fmul double %x3, %x3
  %y5p = getelementptr inbounds double, ptr %y, i64 5
  %y5 = load double, ptr %y5p, align 8
  %b = fmul double %y5, %y5
  %r = fadd double %a, %b
  store double %r, ptr %out, align 8
  ret void
}

define void @grad(ptr %h, ptr %dh, ptr %u, ptr %du, ptr %out, ptr %dout) {
  call void (...) @__enzyme_autodiff(ptr @f, metadata !"enzyme_dup", ptr %h, ptr %dh, metadata !"enzyme_dup", ptr %u, ptr %du, metadata !"enzyme_dup", ptr %out, ptr %dout)
  ret void
}

declare void @__enzyme_autodiff(...)

; Loop A is at top level and loop B is inside an outer loop. The cache of the
; load in A is indexed by A's induction variable only, so B reuses it.

; OUTER: define internal void @diffek(
; OUTER: [[CACHE:%.+]] = tail call {{.*}} ptr @malloc(i64 64), !enzyme_cache_alloc
; OUTER-NOT: @malloc(i64 64)
; OUTER: invertloopB:
; OUTER-NOT: undef
; OUTER: [[IVB:%.+]] = phi i64 [ 7, %{{.+}} ], [ %{{.+}}, %incinvertloopB ]
; OUTER-NOT: undef
; OUTER: [[BASEB:%.+]] = getelementptr inbounds {{.*}}, ptr [[CACHE]], i64 0
; OUTER-NEXT: [[GEPB:%.+]] = getelementptr inbounds {{.*}}, ptr [[BASEB]], i64 [[IVB]]
; OUTER-NEXT: load double, ptr [[GEPB]]
; OUTER-NOT: undef
; OUTER: incinvertloopB:

define void @k(ptr %h, ptr %u, ptr %out) {
entry:
  %x = alloca [8 x double], align 8
  %y = alloca [8 x double], align 8
  %acc = alloca double, align 8
  store double 0.0, ptr %acc, align 8
  %ua = load double, ptr %u, align 8
  br label %loopA

loopA:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loopA ]
  %i2 = shl nuw nsw i64 %i, 1
  %hp = getelementptr inbounds double, ptr %h, i64 %i2
  %hv = load double, ptr %hp, align 8
  %m = fmul double %hv, %ua
  %xp = getelementptr inbounds double, ptr %x, i64 %i
  store double %m, ptr %xp, align 8
  %i.next = add nuw nsw i64 %i, 1
  %c1 = icmp eq i64 %i.next, 8
  br i1 %c1, label %afterA, label %loopA

afterA:
  %x3p = getelementptr inbounds double, ptr %x, i64 3
  %x3 = load double, ptr %x3p, align 8
  %sa = fmul double %x3, %x3
  store double %sa, ptr %acc, align 8
  br label %outerB.pre

outerB.pre:
  br label %outerB

outerB:
  %b = phi i64 [ 0, %outerB.pre ], [ %b.next, %latchB ]
  %b2 = add nuw nsw i64 %b, 2
  %ubp = getelementptr inbounds double, ptr %u, i64 %b2
  %ub = load double, ptr %ubp, align 8
  br label %loopB

loopB:
  %j = phi i64 [ 0, %outerB ], [ %j.next, %loopB ]
  %j2 = shl nuw nsw i64 %j, 1
  %hp2 = getelementptr inbounds double, ptr %h, i64 %j2
  %hv2 = load double, ptr %hp2, align 8
  %m2 = fmul double %hv2, %ub
  %yp = getelementptr inbounds double, ptr %y, i64 %j
  store double %m2, ptr %yp, align 8
  %j.next = add nuw nsw i64 %j, 1
  %c2 = icmp eq i64 %j.next, 8
  br i1 %c2, label %latchB, label %loopB

latchB:
  %y5p = getelementptr inbounds double, ptr %y, i64 5
  %y5 = load double, ptr %y5p, align 8
  %sb = fmul double %y5, %y5
  %o2 = load double, ptr %acc, align 8
  %o2s = fadd double %o2, %sb
  store double %o2s, ptr %acc, align 8
  %b.next = add nuw nsw i64 %b, 1
  %cb = icmp eq i64 %b.next, 2
  br i1 %cb, label %exit, label %outerB

exit:
  %r = load double, ptr %acc, align 8
  store double %r, ptr %out, align 8
  ret void
}

define void @grad2(ptr %h, ptr %dh, ptr %u, ptr %du, ptr %out, ptr %dout) {
  call void (...) @__enzyme_autodiff(ptr @k, metadata !"enzyme_dup", ptr %h, ptr %dh, metadata !"enzyme_dup", ptr %u, ptr %du, metadata !"enzyme_dup", ptr %out, ptr %dout)
  ret void
}
