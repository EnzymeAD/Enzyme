; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -enzyme-preopt=false -S | FileCheck %s; fi

; A cached value that is the same in every iteration of its innermost loops
; gets one cache slot per iteration of the loops it varies in, instead of one
; per iteration of the whole loop nest.

declare double @__enzyme_autodiff(...)

; %wk and %kk are loaded in %inner, from addresses that only depend on %outer.
; %c is a phi whose incoming values and controlling branch only depend on %kk.
define double @nest(ptr noalias %x, ptr noalias %w, ptr noalias %kind, i64 %m, i64 %n) {
entry:
  br label %outer

outer:
  %k = phi i64 [ 0, %entry ], [ %k.next, %outer.latch ]
  %acc.k = phi double [ 0.000000e+00, %entry ], [ %acc.next, %outer.latch ]
  br label %inner

inner:
  %i = phi i64 [ 0, %outer ], [ %i.next, %join ]
  %acc = phi double [ %acc.k, %outer ], [ %acc.next, %join ]
  %wp = getelementptr inbounds double, ptr %w, i64 %k
  %wk = load double, ptr %wp, align 8
  %kp = getelementptr inbounds i64, ptr %kind, i64 %k
  %kk = load i64, ptr %kp, align 8
  %is3 = icmp eq i64 %kk, 3
  br i1 %is3, label %join, label %other

other:
  %is4 = icmp eq i64 %kk, 4
  %sel = select i1 %is4, double 5.000000e+00, double 0.000000e+00
  br label %join

join:
  %c = phi double [ 2.000000e+00, %inner ], [ %sel, %other ]
  %xp = getelementptr inbounds double, ptr %x, i64 %i
  %xi = load double, ptr %xp, align 8
  %t0 = fmul double %xi, %wk
  %t1 = fmul double %t0, %c
  %acc.next = fadd double %acc, %t1
  %i.next = add nuw nsw i64 %i, 1
  %i.done = icmp eq i64 %i.next, %n
  br i1 %i.done, label %outer.latch, label %inner

outer.latch:
  %k.next = add nuw nsw i64 %k, 1
  %k.done = icmp eq i64 %k.next, %m
  br i1 %k.done, label %exit, label %outer

exit:
  ret double %acc.next
}

; The stores after the call make @nest cache its loads, in split mode.
define double @nestsplit(ptr noalias %x, ptr noalias %w, ptr noalias %kind, i64 %m, i64 %n) {
entry:
  %r = call double @nest(ptr %x, ptr %w, ptr %kind, i64 %m, i64 %n)
  store double 0.000000e+00, ptr %w, align 8
  store i64 0, ptr %kind, align 8
  ret double %r
}

; %wk does not vary in any loop: the tape holds the value itself.
define double @once(ptr noalias %x, ptr noalias %w, i64 %n) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %acc = phi double [ 0.000000e+00, %entry ], [ %acc.next, %loop ]
  %wk = load double, ptr %w, align 8
  %xp = getelementptr inbounds double, ptr %x, i64 %i
  %xi = load double, ptr %xp, align 8
  %t0 = fmul double %xi, %wk
  %acc.next = fadd double %acc, %t0
  %i.next = add nuw nsw i64 %i, 1
  %i.done = icmp eq i64 %i.next, %n
  br i1 %i.done, label %exit, label %loop

exit:
  ret double %acc.next
}

define double @oncesplit(ptr noalias %x, ptr noalias %w, i64 %n) {
entry:
  %r = call double @once(ptr %x, ptr %w, i64 %n)
  store double 0.000000e+00, ptr %w, align 8
  ret double %r
}

; As @once, differentiated in combined mode.
define double @oncecombined(ptr noalias %x, ptr noalias %w, i64 %n) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %acc = phi double [ 0.000000e+00, %entry ], [ %acc.next, %loop ]
  %wk = load double, ptr %w, align 8
  %xp = getelementptr inbounds double, ptr %x, i64 %i
  %xi = load double, ptr %xp, align 8
  %t0 = fmul double %xi, %wk
  %acc.next = fadd double %acc, %t0
  %i.next = add nuw nsw i64 %i, 1
  %i.done = icmp eq i64 %i.next, %n
  br i1 %i.done, label %exit, label %loop

exit:
  store double 0.000000e+00, ptr %w, align 8
  ret double %acc.next
}

; The loop stores to the address of %wk, so %wk needs a slot per iteration.
define double @written(ptr noalias %x, ptr noalias %w, i64 %n) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %acc = phi double [ 0.000000e+00, %entry ], [ %acc.next, %loop ]
  %wk = load double, ptr %w, align 8
  %xp = getelementptr inbounds double, ptr %x, i64 %i
  %xi = load double, ptr %xp, align 8
  %t0 = fmul double %xi, %wk
  %acc.next = fadd double %acc, %t0
  %wn = fadd double %wk, 1.000000e+00
  store double %wn, ptr %w, align 8
  %i.next = add nuw nsw i64 %i, 1
  %i.done = icmp eq i64 %i.next, %n
  br i1 %i.done, label %exit, label %loop

exit:
  ret double %acc.next
}

define void @caller(ptr %x, ptr %dx, ptr %w, ptr %kind, i64 %m, i64 %n) {
entry:
  call double (...) @__enzyme_autodiff(ptr @nestsplit, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %w, metadata !"enzyme_const", ptr %kind, i64 %m, i64 %n)
  call double (...) @__enzyme_autodiff(ptr @oncesplit, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %w, i64 %n)
  call double (...) @__enzyme_autodiff(ptr @oncecombined, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %w, i64 %n)
  call double (...) @__enzyme_autodiff(ptr @written, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %w, i64 %n)
  ret void
}

; CHECK-LABEL: define internal { ptr, ptr } @augmented_nest(
; CHECK: [[WSIZE:%.+]] = mul nuw nsw i64 %m, 8
; CHECK-NEXT: [[WCACHE:%.+]] = tail call noalias nonnull ptr @malloc(i64 [[WSIZE]])
; CHECK: [[KSIZE:%.+]] = mul nuw nsw i64 %m, 8
; CHECK-NEXT: [[KCACHE:%.+]] = tail call noalias nonnull ptr @malloc(i64 [[KSIZE]])
; CHECK-NOT: @malloc
; CHECK: inner:
; CHECK: [[WSLOT:%.+]] = getelementptr inbounds{{.*}} double, ptr [[WCACHE]], i64 %iv
; CHECK-NEXT: store double %wk, ptr [[WSLOT]]
; CHECK: [[KSLOT:%.+]] = getelementptr inbounds{{.*}} i64, ptr [[KCACHE]], i64 %iv
; CHECK-NEXT: store i64 %kk, ptr [[KSLOT]]

; CHECK-LABEL: define internal void @diffenest(
; CHECK: invertjoin:
; CHECK: [[KTAPE:%.+]] = extractvalue { ptr, ptr } %tapeArg, 1
; CHECK-NEXT: [[KPTR:%.+]] = getelementptr inbounds{{.*}} i64, ptr [[KTAPE]], i64 %"iv'ac.0"
; CHECK-NEXT: load i64, ptr [[KPTR]]
; CHECK: [[WTAPE:%.+]] = extractvalue { ptr, ptr } %tapeArg, 0
; CHECK-NEXT: [[WPTR:%.+]] = getelementptr inbounds{{.*}} double, ptr [[WTAPE]], i64 %"iv'ac.0"
; CHECK-NEXT: load double, ptr [[WPTR]]

; CHECK-LABEL: define internal double @augmented_once(
; CHECK-NOT: @malloc
; CHECK: ret double %wk

; CHECK-LABEL: define internal void @diffeonce(
; CHECK-SAME: double %wk)
; CHECK: fmul fast double %"acc.next'de.0", %wk

; CHECK-LABEL: define internal void @diffeoncecombined(
; CHECK-NOT: @malloc
; CHECK: fmul fast double %"acc.next'de.0", %wk

; CHECK-LABEL: define internal void @diffewritten(
; CHECK: [[SIZE:%.+]] = mul nuw nsw i64 %n, 8
; CHECK-NEXT: tail call noalias nonnull ptr @malloc(i64 [[SIZE]])
