; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s; fi

; The loop level rematerialized allocation %m is read by a branch condition in
; the forward replay of the reverse pass, so its stores (and, if allocated in
; the loop, its allocation and free) must be performed there as well, not only
; in the reverse pass.

declare noalias ptr @malloc(i64)
declare void @free(ptr)
declare void @llvm.lifetime.start.p0(i64, ptr)
declare void @llvm.lifetime.end.p0(i64, ptr)
declare ptr @__enzyme_augmentfwd(...)
declare void @__enzyme_reverse(...)

define void @stack(ptr %x, ptr %out, ptr %lim) {
entry:
  %m = alloca [2 x double], align 8
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %latch ]
  call void @llvm.lifetime.start.p0(i64 16, ptr %m)
  %lp = getelementptr inbounds double, ptr %lim, i64 %i
  %l = load double, ptr %lp
  store double 1.000000e+00, ptr %m
  %m1 = getelementptr inbounds double, ptr %m, i64 1
  store double %l, ptr %m1
  %xp = getelementptr inbounds double, ptr %x, i64 %i
  %xv = load double, ptr %xp
  %pos = fcmp ogt double %xv, 0.000000e+00
  %k = zext i1 %pos to i64
  %mp = getelementptr inbounds double, ptr %m, i64 %k
  %mv = load double, ptr %mp
  %on = fcmp oeq double %mv, 1.000000e+00
  br i1 %on, label %sq, label %notsq

notsq:
  %pos2 = fcmp ogt double %mv, 1.000000e+00
  br i1 %pos2, label %lin, label %neg

sq:
  %sqv = fmul double %xv, %xv
  %w = fmul double %sqv, %mv
  br label %latch

lin:
  %w2 = fmul double %xv, %mv
  br label %latch

neg:
  %w3 = fmul double %xv, %xv
  %w4 = fmul double %w3, %xv
  br label %latch

latch:
  %r = phi double [ %w, %sq ], [ %w2, %lin ], [ %w4, %neg ]
  %op = getelementptr inbounds double, ptr %out, i64 %i
  store double %r, ptr %op
  call void @llvm.lifetime.end.p0(i64 16, ptr %m)
  %i.next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %i.next, 4
  br i1 %done, label %exit, label %loop

exit:
  ret void
}

define void @heap(ptr %x, ptr %out, ptr %lim) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %latch ]
  %m = call noalias ptr @malloc(i64 16)
  %lp = getelementptr inbounds double, ptr %lim, i64 %i
  %l = load double, ptr %lp
  store double 1.000000e+00, ptr %m
  %m1 = getelementptr inbounds double, ptr %m, i64 1
  store double %l, ptr %m1
  %xp = getelementptr inbounds double, ptr %x, i64 %i
  %xv = load double, ptr %xp
  %pos = fcmp ogt double %xv, 0.000000e+00
  %k = zext i1 %pos to i64
  %mp = getelementptr inbounds double, ptr %m, i64 %k
  %mv = load double, ptr %mp
  %on = fcmp oeq double %mv, 1.000000e+00
  br i1 %on, label %sq, label %lin

sq:
  %sqv = fmul double %xv, %xv
  %w = fmul double %sqv, %mv
  br label %latch

lin:
  %w2 = fmul double %xv, %mv
  br label %latch

latch:
  %r = phi double [ %w, %sq ], [ %w2, %lin ]
  %op = getelementptr inbounds double, ptr %out, i64 %i
  store double %r, ptr %op
  call void @free(ptr %m)
  %i.next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %i.next, 4
  br i1 %done, label %exit, label %loop

exit:
  ret void
}

define void @dstack(ptr %x, ptr %dx, ptr %out, ptr %dout, ptr %lim) {
  %tape = call ptr (...) @__enzyme_augmentfwd(ptr @stack, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %out, ptr %dout, metadata !"enzyme_const", ptr %lim)
  call void (...) @__enzyme_reverse(ptr @stack, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %out, ptr %dout, metadata !"enzyme_const", ptr %lim, ptr %tape)
  ret void
}

define void @dheap(ptr %x, ptr %dx, ptr %out, ptr %dout, ptr %lim) {
  %tape = call ptr (...) @__enzyme_augmentfwd(ptr @heap, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %out, ptr %dout, metadata !"enzyme_const", ptr %lim)
  call void (...) @__enzyme_reverse(ptr @heap, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %out, ptr %dout, metadata !"enzyme_const", ptr %lim, ptr %tape)
  ret void
}

; CHECK-LABEL: define internal void @diffestack(
; CHECK:   [[M:%[^ ]+]] = alloca [2 x double]
; CHECK: loop:
; CHECK:   store double 1.000000e+00, ptr [[M]], align 8
; CHECK-NEXT:   %m1 = getelementptr inbounds double, ptr [[M]], i64 1
; CHECK-NEXT:   store double %l, ptr %m1, align 8
; CHECK:   %mp = getelementptr inbounds double, ptr [[M]], i64 %k
; CHECK-NEXT:   %mv = load double, ptr %mp, align 8
; CHECK:   br i1 %done, label %remat_enter, label %loop

; CHECK-LABEL: define internal void @diffeheap(
; CHECK: loop:
; CHECK:   %m = call noalias ptr @malloc(i64 16)
; CHECK:   store double 1.000000e+00, ptr %m, align 8
; CHECK-NEXT:   %m1 = getelementptr inbounds double, ptr %m, i64 1
; CHECK-NEXT:   store double %l, ptr %m1, align 8
; CHECK-NEXT:   call void @free(ptr %m)
; CHECK:   br i1 %done, label %remat_enter, label %loop
