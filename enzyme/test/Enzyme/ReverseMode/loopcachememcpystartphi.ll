; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,adce,%simplifycfg)" -S | FileCheck %s; fi

; The loop cache of a load can be filled by one memcpy ahead of the loop, from
; the address the load starts at. Here that address, x + k * k, is a recurrence
; of the outer loop which is not affine, and can only be computed ahead of the
; inner loop with a new induction variable for the outer one. The load is cached
; without a memcpy instead.

declare void @__enzyme_autodiff(...)

define void @f(ptr noalias %x, ptr noalias %y, ptr noalias %z, i64 %m, i64 %n) {
entry:
  br label %outer

outer:
  %k = phi i64 [ 0, %entry ], [ %k1, %outer.latch ]
  %kk = mul nuw nsw i64 %k, %k
  %y.gep = getelementptr inbounds double, ptr %y, i64 %k
  %yk = load double, ptr %y.gep, align 8
  br label %inner

inner:
  %j = phi i64 [ 0, %outer ], [ %j1, %inner ]
  %idx = add nuw nsw i64 %j, %kk
  %x.gep = getelementptr inbounds double, ptr %x, i64 %idx
  %xj = load double, ptr %x.gep, align 8
  %prod = fmul double %yk, %xj
  %jk = add nuw nsw i64 %j, %k
  %z.gep = getelementptr inbounds double, ptr %z, i64 %jk
  store double %prod, ptr %z.gep, align 8
  %j1 = add nuw nsw i64 %j, 1
  %done = icmp eq i64 %j1, %n
  br i1 %done, label %outer.latch, label %inner

outer.latch:
  %k1 = add nuw nsw i64 %k, 1
  %odone = icmp eq i64 %k1, %m
  br i1 %odone, label %exit, label %outer

exit:
  store double 0.000000e+00, ptr %x, align 8
  ret void
}

define void @caller(ptr %x, ptr %dx, ptr %y, ptr %dy, ptr %z, ptr %dz, i64 %m, i64 %n) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %y, ptr %dy, metadata !"enzyme_dup", ptr %z, ptr %dz, i64 %m, i64 %n)
  ret void
}

; CHECK: define internal void @diffef(
; CHECK-NOT: call void @llvm.memcpy
; CHECK: inner:
; CHECK: %xj = load double, ptr %x.gep
; CHECK: store double %xj, ptr %{{.+}}, align 8
; CHECK-NOT: call void @llvm.memcpy
; CHECK: invertinner:
