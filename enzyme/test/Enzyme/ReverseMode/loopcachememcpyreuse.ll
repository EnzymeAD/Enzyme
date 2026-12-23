; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S | FileCheck %s; fi

; The reverse pass needs the value of the load in the reverse of both blocks of
; the loop, and so looks it up twice. The second lookup reuses the cache that
; the first one hoisted out of the loop, without computing its size again.

declare void @__enzyme_autodiff(...)

define void @f(ptr noalias %x, ptr noalias %z, i64 %n) {
entry:
  br label %loop

loop:
  %j = phi i64 [ 0, %entry ], [ %j1, %next ]
  %x.gep = getelementptr inbounds double, ptr %x, i64 %j
  %xj = load double, ptr %x.gep, align 8
  %sq = fmul double %xj, %xj
  br label %next

next:
  %cube = fmul double %sq, %xj
  %z.gep = getelementptr inbounds double, ptr %z, i64 %j
  store double %cube, ptr %z.gep, align 8
  %j1 = add nuw nsw i64 %j, 1
  %done = icmp eq i64 %j1, %n
  br i1 %done, label %exit, label %loop

exit:
  store double 0.000000e+00, ptr %x, align 8
  ret void
}

define void @caller(ptr %x, ptr %dx, ptr %z, ptr %dz, i64 %n) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %z, ptr %dz, i64 %n)
  ret void
}

; CHECK: define internal void @diffef(
; CHECK-NEXT: entry:
; CHECK: %[[lim:.+]] = add nuw nsw i64 %{{.+}}, 1
; CHECK: call void @llvm.memcpy.p0.p0.i64(
; CHECK-NOT: add nuw nsw
; CHECK: br label %loop

; CHECK: invertloop:
; CHECK: load ptr, ptr %xj_cache
; CHECK: invertnext:
; CHECK: load ptr, ptr %xj_cache
