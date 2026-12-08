; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,adce,%simplifycfg)" -S | FileCheck %s; fi

; The loop cache of a load can be filled by one memcpy ahead of the loop. As the
; memcpy reads the memory of every iteration, this is only legal if the loop
; itself reads the memory of every iteration.

declare void @__enzyme_autodiff(...)

; The load only executes on some iterations.
define void @cond(ptr noalias %x, ptr noalias %c, ptr noalias %z, i64 %n) {
entry:
  br label %loop

loop:
  %j = phi i64 [ 0, %entry ], [ %j1, %latch ]
  %c.gep = getelementptr inbounds i8, ptr %c, i64 %j
  %cj = load i8, ptr %c.gep, align 1
  %skip = icmp eq i8 %cj, 0
  br i1 %skip, label %latch, label %body

body:
  %x.gep = getelementptr inbounds double, ptr %x, i64 %j
  %xj = load double, ptr %x.gep, align 8
  %sq = fmul double %xj, %xj
  %z.gep = getelementptr inbounds double, ptr %z, i64 %j
  store double %sq, ptr %z.gep, align 8
  br label %latch

latch:
  %j1 = add nuw nsw i64 %j, 1
  %done = icmp eq i64 %j1, %n
  br i1 %done, label %exit, label %loop

exit:
  store double 0.000000e+00, ptr %x, align 8
  ret void
}

; The loop is left from its header: the load executes one time less than the
; header does.
define void @header(ptr noalias %x, ptr noalias %z, i64 %n) {
entry:
  br label %loop

loop:
  %j = phi i64 [ 0, %entry ], [ %j1, %body ]
  %done = icmp eq i64 %j, %n
  br i1 %done, label %exit, label %body

body:
  %x.gep = getelementptr inbounds double, ptr %x, i64 %j
  %xj = load double, ptr %x.gep, align 8
  %sq = fmul double %xj, %xj
  %z.gep = getelementptr inbounds double, ptr %z, i64 %j
  store double %sq, ptr %z.gep, align 8
  %j1 = add nuw nsw i64 %j, 1
  br label %loop

exit:
  store double 0.000000e+00, ptr %x, align 8
  ret void
}

; The inner loop only executes on some iterations of the outer one: the memcpy
; cannot be hoisted out of the outer loop.
define void @guard(ptr noalias %x, ptr noalias %y, ptr noalias %z, i64 %m, i64 %n) {
entry:
  br label %outer

outer:
  %k = phi i64 [ 0, %entry ], [ %k1, %outer.latch ]
  %y.gep = getelementptr inbounds double, ptr %y, i64 %k
  %yk = load double, ptr %y.gep, align 8
  %empty = icmp slt i64 %n, 1
  br i1 %empty, label %outer.latch, label %inner.ph

inner.ph:
  br label %inner

inner:
  %j = phi i64 [ 0, %inner.ph ], [ %j1, %inner ]
  %x.gep = getelementptr inbounds double, ptr %x, i64 %j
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

; Every load executes: one memcpy ahead of both loops.
define void @all(ptr noalias %x, ptr noalias %y, ptr noalias %z, i64 %m, i64 %n) {
entry:
  br label %outer

outer:
  %k = phi i64 [ 0, %entry ], [ %k1, %outer.latch ]
  %y.gep = getelementptr inbounds double, ptr %y, i64 %k
  %yk = load double, ptr %y.gep, align 8
  br label %inner

inner:
  %j = phi i64 [ 0, %outer ], [ %j1, %inner ]
  %x.gep = getelementptr inbounds double, ptr %x, i64 %j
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

define void @caller(ptr %x, ptr %dx, ptr %y, ptr %dy, ptr %z, ptr %dz, ptr %c, i64 %m, i64 %n) {
entry:
  call void (...) @__enzyme_autodiff(ptr @cond, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %c, metadata !"enzyme_dup", ptr %z, ptr %dz, i64 %n)
  call void (...) @__enzyme_autodiff(ptr @header, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %z, ptr %dz, i64 %n)
  call void (...) @__enzyme_autodiff(ptr @guard, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %y, ptr %dy, metadata !"enzyme_dup", ptr %z, ptr %dz, i64 %m, i64 %n)
  call void (...) @__enzyme_autodiff(ptr @all, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %y, ptr %dy, metadata !"enzyme_dup", ptr %z, ptr %dz, i64 %m, i64 %n)
  ret void
}

; CHECK-LABEL: define internal void @diffecond(
; CHECK-NOT: call void @llvm.memcpy
; CHECK: body:
; CHECK: %xj = load double, ptr %x.gep
; CHECK: store double %xj, ptr %{{.+}}, align 8
; CHECK-NOT: call void @llvm.memcpy

; CHECK-LABEL: define internal void @diffeheader(
; CHECK-NOT: call void @llvm.memcpy
; CHECK: body:
; CHECK: %xj = load double, ptr %x.gep
; CHECK: store double %xj, ptr %{{.+}}, align 8
; CHECK-NOT: call void @llvm.memcpy

; CHECK-LABEL: define internal void @diffeguard(
; CHECK-NEXT: entry:
; CHECK-NOT: call void @llvm.memcpy
; CHECK: outer:

; CHECK-LABEL: define internal void @diffeall(
; CHECK-NEXT: entry:
; CHECK: call void @llvm.memcpy.p0.p0.i64(ptr nonnull align 8 %{{.+}}, ptr nonnull align 8 %x, i64 %{{.+}}, i1 false)
; CHECK: br label %outer
