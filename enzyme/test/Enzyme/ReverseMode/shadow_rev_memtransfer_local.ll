; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -enzyme-preopt=false -S | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -S | %lli - | FileCheck %s --check-prefix=EVAL; fi

; Memory transfers of floating point data whose source and destination are
; both local arrays (see shadow_rev_memtransfer.ll). Each function computes
; out[i] = in[i]^2 for i < 4.
;
; @within:  the copy is from one half of %a to its other half. The shadow of
;           %a is allocated in the reverse pass, and the reverse of the copy
;           uses it for both operands.
; @between: the copy is from %a to %b. Both shadows are allocated in the
;           reverse pass.
; @kept:    %c is also stored through %slot, so its shadow is allocated in the
;           augmented forward pass and kept for the reverse pass, while that
;           of %a is allocated in the reverse pass. The reverse of the copy
;           from %a to %c uses both.

declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)
declare noalias ptr @malloc(i64)
declare void @free(ptr)
declare i32 @printf(ptr, ...)
declare void @__enzyme_autodiff(...)

@.fmt = private unnamed_addr constant [21 x i8] c"%.1f %.1f %.1f %.1f\0A\00"
@in = global [4 x double] [double 1.0, double 2.0, double 3.0, double 4.0]
@out = global [12 x double] zeroinitializer
@din = global [4 x double] zeroinitializer
@dout = global [12 x double] [double 1.0, double 1.0, double 1.0, double 1.0, double 1.0, double 1.0, double 1.0, double 1.0, double 1.0, double 1.0, double 1.0, double 1.0]
@slot = global ptr null
@dslot = global ptr null

define void @within(ptr noalias nocapture readonly %in, ptr noalias nocapture %out) noinline {
entry:
  %a = call noalias ptr @malloc(i64 64)
  call void @llvm.memcpy.p0.p0.i64(ptr %a, ptr %in, i64 32, i1 false)
  %hi = getelementptr inbounds double, ptr %a, i64 4
  call void @llvm.memcpy.p0.p0.i64(ptr %hi, ptr %a, i64 32, i1 false)
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %inext, %loop ]
  %lp = getelementptr inbounds double, ptr %a, i64 %i
  %l = load double, ptr %lp, align 8
  %hp = getelementptr inbounds double, ptr %hi, i64 %i
  %h = load double, ptr %hp, align 8
  %m = fmul double %l, %h
  %op = getelementptr inbounds double, ptr %out, i64 %i
  store double %m, ptr %op, align 8
  %inext = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %inext, 4
  br i1 %done, label %exit, label %loop

exit:
  call void @free(ptr %a)
  ret void
}

define void @between(ptr noalias nocapture readonly %in, ptr noalias nocapture %out) noinline {
entry:
  %a = call noalias ptr @malloc(i64 32)
  %b = call noalias ptr @malloc(i64 32)
  call void @llvm.memcpy.p0.p0.i64(ptr %a, ptr %in, i64 32, i1 false)
  call void @llvm.memcpy.p0.p0.i64(ptr %b, ptr %a, i64 32, i1 false)
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %inext, %loop ]
  %lp = getelementptr inbounds double, ptr %a, i64 %i
  %l = load double, ptr %lp, align 8
  %hp = getelementptr inbounds double, ptr %b, i64 %i
  %h = load double, ptr %hp, align 8
  %m = fmul double %l, %h
  %op = getelementptr inbounds double, ptr %out, i64 %i
  store double %m, ptr %op, align 8
  %inext = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %inext, 4
  br i1 %done, label %exit, label %loop

exit:
  call void @free(ptr %a)
  call void @free(ptr %b)
  ret void
}

define void @kept(ptr noalias nocapture readonly %in, ptr noalias nocapture %out, ptr noalias %slot) noinline {
entry:
  %a = call noalias ptr @malloc(i64 32)
  %c = call noalias ptr @malloc(i64 32)
  store ptr %c, ptr %slot, align 8
  call void @llvm.memcpy.p0.p0.i64(ptr %a, ptr %in, i64 32, i1 false)
  call void @llvm.memcpy.p0.p0.i64(ptr %c, ptr %a, i64 32, i1 false)
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %inext, %loop ]
  %lp = getelementptr inbounds double, ptr %a, i64 %i
  %l = load double, ptr %lp, align 8
  %hp = getelementptr inbounds double, ptr %c, i64 %i
  %h = load double, ptr %hp, align 8
  %m = fmul double %l, %h
  %op = getelementptr inbounds double, ptr %out, i64 %i
  store double %m, ptr %op, align 8
  %inext = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %inext, 4
  br i1 %done, label %exit, label %loop

exit:
  call void @free(ptr %a)
  call void @free(ptr %c)
  ret void
}

define void @caller(ptr %in, ptr %out, ptr %slot, i64 %n) {
entry:
  %out4 = getelementptr inbounds double, ptr %out, i64 4
  %out8 = getelementptr inbounds double, ptr %out, i64 8
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %inext, %loop ]
  call void @within(ptr %in, ptr %out)
  call void @between(ptr %in, ptr %out4)
  call void @kept(ptr %in, ptr %out8, ptr %slot)
  %inext = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %inext, %n
  br i1 %done, label %exit, label %loop

exit:
  ret void
}

define i32 @main() {
entry:
  call void (...) @__enzyme_autodiff(ptr @caller, metadata !"enzyme_dup", ptr @in, ptr @din, metadata !"enzyme_dup", ptr @out, ptr @dout, metadata !"enzyme_dup", ptr @slot, ptr @dslot, i64 2)
  %d0 = load double, ptr @din, align 8
  %p1 = getelementptr inbounds double, ptr @din, i64 1
  %d1 = load double, ptr %p1, align 8
  %p2 = getelementptr inbounds double, ptr @din, i64 2
  %d2 = load double, ptr %p2, align 8
  %p3 = getelementptr inbounds double, ptr @din, i64 3
  %d3 = load double, ptr %p3, align 8
  %r = call i32 (ptr, ...) @printf(ptr @.fmt, double %d0, double %d1, double %d2, double %d3)
  ret i32 0
}

; CHECK-LABEL: define internal {{.*}} @augmented_kept(
; CHECK-NOT: a'mi
; CHECK:   %"c'mi" = call noalias nonnull {{.*}}ptr @malloc(i64 32)
; CHECK-NOT: a'mi
; CHECK:   ret

; CHECK-LABEL: define internal void @diffekept(
; CHECK-NEXT: entry:
; CHECK-NEXT:   %"a'mi" = call noalias nonnull {{.*}}ptr @malloc(i64 32)
; CHECK-NEXT:   call void @llvm.memset.p0.i64(ptr {{.*}}%"a'mi", i8 0, i64 32, i1 false)
; CHECK:   %"c'mi" = extractvalue {{.*}} %tapeArg

; The reverse of the copy from %a to %c.
; CHECK:   %[[KDST:.+]] = getelementptr inbounds {{.*}}, ptr %"c'mi", i64 %[[KIDX:.+]]
; CHECK-NEXT:   %[[KDSTL:.+]] = load double, ptr %[[KDST]], align 1
; CHECK-NEXT:   store double 0.000000e+00, ptr %[[KDST]], align 1
; CHECK-NEXT:   %[[KSRC:.+]] = getelementptr inbounds {{.*}}, ptr %"a'mi", i64 %[[KIDX]]
; CHECK-NEXT:   %[[KSRCL:.+]] = load double, ptr %[[KSRC]], align 1
; CHECK-NEXT:   %[[KSUM:.+]] = fadd fast double %[[KSRCL]], %[[KDSTL]]
; CHECK-NEXT:   store double %[[KSUM]], ptr %[[KSRC]], align 1

; CHECK-LABEL: define internal {{.*}} @augmented_between(
; CHECK-NOT: 'mi
; CHECK:   ret

; CHECK-LABEL: define internal void @diffebetween(
; CHECK-NEXT: entry:
; CHECK-NEXT:   %"a'mi" = call noalias nonnull {{.*}}ptr @malloc(i64 32)
; CHECK-NEXT:   call void @llvm.memset.p0.i64(ptr {{.*}}%"a'mi", i8 0, i64 32, i1 false)
; CHECK:   %"b'mi" = call noalias nonnull {{.*}}ptr @malloc(i64 32)
; CHECK-NEXT:   call void @llvm.memset.p0.i64(ptr {{.*}}%"b'mi", i8 0, i64 32, i1 false)

; The reverse of the copy from %a to %b.
; CHECK:   %[[BDST:.+]] = getelementptr inbounds {{.*}}, ptr %"b'mi", i64 %[[BIDX:.+]]
; CHECK-NEXT:   %[[BDSTL:.+]] = load double, ptr %[[BDST]], align 1
; CHECK-NEXT:   store double 0.000000e+00, ptr %[[BDST]], align 1
; CHECK-NEXT:   %[[BSRC:.+]] = getelementptr inbounds {{.*}}, ptr %"a'mi", i64 %[[BIDX]]
; CHECK-NEXT:   %[[BSRCL:.+]] = load double, ptr %[[BSRC]], align 1
; CHECK-NEXT:   %[[BSUM:.+]] = fadd fast double %[[BSRCL]], %[[BDSTL]]
; CHECK-NEXT:   store double %[[BSUM]], ptr %[[BSRC]], align 1

; CHECK-LABEL: define internal {{.*}} @augmented_within(
; CHECK-NOT: 'mi
; CHECK:   ret

; CHECK-LABEL: define internal void @diffewithin(
; CHECK-NEXT: entry:
; CHECK-NEXT:   %"a'mi" = call noalias nonnull {{.*}}ptr @malloc(i64 64)
; CHECK-NEXT:   call void @llvm.memset.p0.i64(ptr {{.*}}%"a'mi", i8 0, i64 64, i1 false)
; CHECK-NEXT:   %"hi'ipg" = getelementptr inbounds double, ptr %"a'mi", i64 4

; The reverse of the copy from %a to %hi.
; CHECK:   %[[WDST:.+]] = getelementptr inbounds {{.*}}, ptr %"hi'ipg", i64 %[[WIDX:.+]]
; CHECK-NEXT:   %[[WDSTL:.+]] = load double, ptr %[[WDST]], align 1
; CHECK-NEXT:   store double 0.000000e+00, ptr %[[WDST]], align 1
; CHECK-NEXT:   %[[WSRC:.+]] = getelementptr inbounds {{.*}}, ptr %"a'mi", i64 %[[WIDX]]
; CHECK-NEXT:   %[[WSRCL:.+]] = load double, ptr %[[WSRC]], align 1
; CHECK-NEXT:   %[[WSUM:.+]] = fadd fast double %[[WSRCL]], %[[WDSTL]]
; CHECK-NEXT:   store double %[[WSUM]], ptr %[[WSRC]], align 1

; EVAL: 6.0 12.0 18.0 24.0
