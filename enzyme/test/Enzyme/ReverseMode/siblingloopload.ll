; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s; fi

; Two sibling loops load the same h[2*i]. Only the load in the first loop is
; cached; the reverse of the second loop reuses that cache, and must index it
; with the second loop's induction variable.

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

; CHECK: define internal void @diffef(
; CHECK:   %[[cache:.+]] = tail call {{.*}} ptr @malloc(i64 64), !enzyme_cache_alloc
; CHECK-NOT: !enzyme_cache_alloc
; CHECK: loop1:
; CHECK:   %[[i:.+]] = phi i64
; CHECK:   %hv = load double, ptr %hp
; CHECK:   %[[slot:.+]] = getelementptr inbounds {{.*}}, ptr %[[cache]], i64 %[[i]]
; CHECK:   store double %hv, ptr %[[slot]]

; CHECK: invertloop1:
; CHECK:   %[[iv1:.+]] = phi i64 [ %{{.+}}, %incinvertloop1 ], [ 7, %invertloop2 ]
; CHECK:   %[[g1:.+]] = getelementptr inbounds {{.*}}, ptr %[[cache]], i64 %[[iv1]]
; CHECK-NEXT:   %{{.+}} = load double, ptr %[[g1]]

; CHECK: invertloop2:
; CHECK:   %[[iv2:.+]] = phi i64 [ 7, %exit ], [ %{{.+}}, %incinvertloop2 ]
; CHECK:   %[[g2:.+]] = getelementptr inbounds {{.*}}, ptr %[[cache]], i64 %[[iv2]]
; CHECK-NEXT:   %{{.+}} = load double, ptr %[[g2]]
