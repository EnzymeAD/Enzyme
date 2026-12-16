; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s; fi

; The load from h[k][i] is cached with one memcpy of row k before the inner
; loop. The row address %hk is computed inside the inner loop, so the memcpy
; source must be computed again in the preheader, not reuse %hk.

define void @f(ptr %h, ptr %u, ptr %out) {
entry:
  %x = alloca [8 x double], align 8
  %acc = alloca double, align 8
  store double 0.0, ptr %acc, align 8
  br label %outer

outer:
  %k = phi i64 [ 0, %entry ], [ %k.next, %latch ]
  %up = getelementptr inbounds double, ptr %u, i64 %k
  %uk = load double, ptr %up, align 8
  br label %inner

inner:
  %i = phi i64 [ 0, %outer ], [ %i.next, %inner ]
  %hk = getelementptr inbounds [8 x double], ptr %h, i64 %k
  %hp = getelementptr inbounds double, ptr %hk, i64 %i
  %hv = load double, ptr %hp, align 8
  %m = fmul double %hv, %uk
  %xp = getelementptr inbounds double, ptr %x, i64 %i
  store double %m, ptr %xp, align 8
  %i.next = add nuw nsw i64 %i, 1
  %c1 = icmp eq i64 %i.next, 8
  br i1 %c1, label %latch, label %inner

latch:
  %x3p = getelementptr inbounds double, ptr %x, i64 3
  %x3 = load double, ptr %x3p, align 8
  %sq = fmul double %x3, %x3
  %o = load double, ptr %acc, align 8
  %s = fadd double %o, %sq
  store double %s, ptr %acc, align 8
  %k.next = add nuw nsw i64 %k, 1
  %c2 = icmp eq i64 %k.next, 2
  br i1 %c2, label %exit, label %outer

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

; CHECK-LABEL: define internal void @diffef(
; CHECK: outer:
; CHECK-NEXT:   %[[k:.+]] = phi i64
; CHECK:   %[[off:.+]] = shl nuw nsw i64 %[[k]], 6
; CHECK-NEXT:   %[[row:.+]] = getelementptr {{(nuw )?}}i8, ptr %h, i64 %[[off]]
; CHECK:   call void @llvm.memcpy.p0.p0.i64(ptr nonnull align 8 %{{.+}}, ptr nonnull align 8 %[[row]], i64 64, i1 false)
; CHECK-NEXT:   br label %inner
