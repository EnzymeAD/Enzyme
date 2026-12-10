; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -enzyme-preopt=false -S | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -S | %lli - | FileCheck %s --check-prefix=EVAL; fi

; %s is allocated in every iteration of a loop and holds non-floating-point data
; that is read back (an integer or an active pointer), next to floating-point
; data. Because of that load, the shadow of %s is created by the forward pass as
; well as by the reverse pass (primalInitialize), and both allocate it in the
; loop.
;
; The shadow used for reverse accumulation must be zeroed. The augmented forward
; pass's own copy in split mode is not handed to the reverse pass, so it only
; needs zeroing when un-mirrored float bytes could be read (e.g. via a
; non-writeonly subcall, as in @sub).
;
; Each function computes out[k] = in[2k] * in[2k+1]:
;   @f:        combined mode, integer field read back (zeroed in @diffef)
;   @g:        split mode, integer field read back (not zeroed in @augmented_g,
;              zeroed in @diffeg)
;   @ptrfield: split mode, active pointer field read back (not zeroed in
;              @augmented_ptrfield, zeroed in @diffeptrfield)
;   @sub:      split mode, mixed struct read by a nocapture callee (zeroed in
;              both @augmented_sub and @diffesub)

declare noalias ptr @malloc(i64)
declare void @free(ptr)
declare i32 @printf(ptr, ...)
declare void @__enzyme_autodiff(...)

@.fmt = private unnamed_addr constant [21 x i8] c"%.1f %.1f %.1f %.1f\0A\00"
@in = global [8 x double] [double 1.0, double 2.0, double 3.0, double 4.0, double 5.0, double 6.0, double 7.0, double 8.0]
@out = global [4 x double] zeroinitializer
@din = global [8 x double] zeroinitializer
@dout = global [4 x double] [double 1.0, double 1.0, double 1.0, double 1.0]
@din2 = global [8 x double] zeroinitializer
@dout2 = global [4 x double] [double 1.0, double 1.0, double 1.0, double 1.0]
@din3 = global [8 x double] zeroinitializer
@dout3 = global [4 x double] [double 1.0, double 1.0, double 1.0, double 1.0]
@din4 = global [8 x double] zeroinitializer
@dout4 = global [4 x double] [double 1.0, double 1.0, double 1.0, double 1.0]

define void @f(ptr noalias nocapture readonly %in, ptr noalias nocapture %out, i64 %n) {
entry:
  br label %loop

loop:
  %k = phi i64 [ 0, %entry ], [ %knext, %loop ]
  %s = call noalias ptr @malloc(i64 24)
  store i64 2, ptr %s, align 8
  %step = load i64, ptr %s, align 8
  %idx = mul nuw nsw i64 %k, %step
  %inp0 = getelementptr inbounds double, ptr %in, i64 %idx
  %v0 = load double, ptr %inp0, align 8
  %inp1 = getelementptr inbounds double, ptr %inp0, i64 1
  %v1 = load double, ptr %inp1, align 8
  %x0 = getelementptr inbounds i8, ptr %s, i64 8
  store double %v0, ptr %x0, align 8
  %x1 = getelementptr inbounds i8, ptr %s, i64 16
  store double %v1, ptr %x1, align 8
  %l0 = load double, ptr %x0, align 8
  %l1 = load double, ptr %x1, align 8
  %m = fmul double %l0, %l1
  %outp = getelementptr inbounds double, ptr %out, i64 %k
  store double %m, ptr %outp, align 8
  call void @free(ptr %s)
  %knext = add nuw nsw i64 %k, 1
  %done = icmp eq i64 %knext, %n
  br i1 %done, label %exit, label %loop

exit:
  ret void
}

define void @g(ptr noalias nocapture readonly %in, ptr noalias nocapture %out, i64 %n) noinline {
entry:
  br label %loop

loop:
  %k = phi i64 [ 0, %entry ], [ %knext, %loop ]
  %s = call noalias ptr @malloc(i64 24)
  store i64 2, ptr %s, align 8
  %step = load i64, ptr %s, align 8
  %idx = mul nuw nsw i64 %k, %step
  %inp0 = getelementptr inbounds double, ptr %in, i64 %idx
  %v0 = load double, ptr %inp0, align 8
  %inp1 = getelementptr inbounds double, ptr %inp0, i64 1
  %v1 = load double, ptr %inp1, align 8
  %x0 = getelementptr inbounds i8, ptr %s, i64 8
  store double %v0, ptr %x0, align 8
  %x1 = getelementptr inbounds i8, ptr %s, i64 16
  store double %v1, ptr %x1, align 8
  %l0 = load double, ptr %x0, align 8
  %l1 = load double, ptr %x1, align 8
  %m = fmul double %l0, %l1
  %outp = getelementptr inbounds double, ptr %out, i64 %k
  store double %m, ptr %outp, align 8
  call void @free(ptr %s)
  %knext = add nuw nsw i64 %k, 1
  %done = icmp eq i64 %knext, %n
  br i1 %done, label %exit, label %loop

exit:
  ret void
}

define void @ptrfield(ptr noalias nocapture readonly %in, ptr noalias nocapture %out, i64 %n) noinline {
entry:
  br label %loop

loop:
  %k = phi i64 [ 0, %entry ], [ %knext, %loop ]
  %s = call noalias ptr @malloc(i64 24)
  %outp = getelementptr inbounds double, ptr %out, i64 %k
  store ptr %outp, ptr %s, align 8
  %q = load ptr, ptr %s, align 8
  %idx = shl nuw nsw i64 %k, 1
  %inp0 = getelementptr inbounds double, ptr %in, i64 %idx
  %v0 = load double, ptr %inp0, align 8
  %inp1 = getelementptr inbounds double, ptr %inp0, i64 1
  %v1 = load double, ptr %inp1, align 8
  %x0 = getelementptr inbounds i8, ptr %s, i64 8
  store double %v0, ptr %x0, align 8
  %x1 = getelementptr inbounds i8, ptr %s, i64 16
  store double %v1, ptr %x1, align 8
  %l0 = load double, ptr %x0, align 8
  %l1 = load double, ptr %x1, align 8
  %m = fmul double %l0, %l1
  store double %m, ptr %q, align 8
  call void @free(ptr %s)
  %knext = add nuw nsw i64 %k, 1
  %done = icmp eq i64 %knext, %n
  br i1 %done, label %exit, label %loop

exit:
  ret void
}

define double @read_prod(ptr nocapture readonly %s) noinline {
entry:
  %x0 = getelementptr inbounds i8, ptr %s, i64 8
  %l0 = load double, ptr %x0, align 8
  %x1 = getelementptr inbounds i8, ptr %s, i64 16
  %l1 = load double, ptr %x1, align 8
  %m = fmul double %l0, %l1
  ret double %m
}

define void @sub(ptr noalias nocapture readonly %in, ptr noalias nocapture %out, i64 %n) noinline {
entry:
  br label %loop

loop:
  %k = phi i64 [ 0, %entry ], [ %knext, %loop ]
  %s = call noalias ptr @malloc(i64 24)
  store i64 2, ptr %s, align 8
  %step = load i64, ptr %s, align 8
  %idx = mul nuw nsw i64 %k, %step
  %inp0 = getelementptr inbounds double, ptr %in, i64 %idx
  %v0 = load double, ptr %inp0, align 8
  %inp1 = getelementptr inbounds double, ptr %inp0, i64 1
  %v1 = load double, ptr %inp1, align 8
  %x0 = getelementptr inbounds i8, ptr %s, i64 8
  store double %v0, ptr %x0, align 8
  %x1 = getelementptr inbounds i8, ptr %s, i64 16
  store double %v1, ptr %x1, align 8
  %m = call double @read_prod(ptr nocapture readonly %s)
  %outp = getelementptr inbounds double, ptr %out, i64 %k
  store double %m, ptr %outp, align 8
  call void @free(ptr %s)
  %knext = add nuw nsw i64 %k, 1
  %done = icmp eq i64 %knext, %n
  br i1 %done, label %exit, label %loop

exit:
  ret void
}

define void @caller_g(ptr %in, ptr %out, i64 %n) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %inext, %loop ]
  %ioff = shl nuw nsw i64 %i, 2
  %inp = getelementptr inbounds double, ptr %in, i64 %ioff
  %ooff = shl nuw nsw i64 %i, 1
  %outp = getelementptr inbounds double, ptr %out, i64 %ooff
  call void @g(ptr %inp, ptr %outp, i64 2)
  %inext = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %inext, %n
  br i1 %done, label %exit, label %loop

exit:
  ret void
}

define void @caller_ptrfield(ptr %in, ptr %out, i64 %n) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %inext, %loop ]
  %ioff = shl nuw nsw i64 %i, 2
  %inp = getelementptr inbounds double, ptr %in, i64 %ioff
  %ooff = shl nuw nsw i64 %i, 1
  %outp = getelementptr inbounds double, ptr %out, i64 %ooff
  call void @ptrfield(ptr %inp, ptr %outp, i64 2)
  %inext = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %inext, %n
  br i1 %done, label %exit, label %loop

exit:
  ret void
}

define void @caller_sub(ptr %in, ptr %out, i64 %n) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %inext, %loop ]
  %ioff = shl nuw nsw i64 %i, 2
  %inp = getelementptr inbounds double, ptr %in, i64 %ioff
  %ooff = shl nuw nsw i64 %i, 1
  %outp = getelementptr inbounds double, ptr %out, i64 %ooff
  call void @sub(ptr %inp, ptr %outp, i64 2)
  %inext = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %inext, %n
  br i1 %done, label %exit, label %loop

exit:
  ret void
}

; Leaves non-zero bytes in freed blocks of the size of %s, to be found by a
; shadow that is not zeroed.
define void @dirty() {
entry:
  %blocks = alloca [8 x ptr], align 8
  br label %fill

fill:
  %i = phi i64 [ 0, %entry ], [ %inext, %fill ]
  %b = call noalias ptr @malloc(i64 24)
  %bx = getelementptr inbounds i8, ptr %b, i64 16
  store double 1.000000e+03, ptr %bx, align 8
  %slot = getelementptr inbounds [8 x ptr], ptr %blocks, i64 0, i64 %i
  store ptr %b, ptr %slot, align 8
  %inext = add nuw nsw i64 %i, 1
  %filled = icmp eq i64 %inext, 8
  br i1 %filled, label %release, label %fill

release:
  %j = phi i64 [ 0, %fill ], [ %jnext, %release ]
  %slot2 = getelementptr inbounds [8 x ptr], ptr %blocks, i64 0, i64 %j
  %b2 = load ptr, ptr %slot2, align 8
  call void @free(ptr %b2)
  %jnext = add nuw nsw i64 %j, 1
  %released = icmp eq i64 %jnext, 8
  br i1 %released, label %exit, label %release

exit:
  ret void
}

define void @print8(ptr %p) {
entry:
  %d0 = load double, ptr %p, align 8
  %p1 = getelementptr inbounds double, ptr %p, i64 1
  %d1 = load double, ptr %p1, align 8
  %p2 = getelementptr inbounds double, ptr %p, i64 2
  %d2 = load double, ptr %p2, align 8
  %p3 = getelementptr inbounds double, ptr %p, i64 3
  %d3 = load double, ptr %p3, align 8
  %p4 = getelementptr inbounds double, ptr %p, i64 4
  %d4 = load double, ptr %p4, align 8
  %p5 = getelementptr inbounds double, ptr %p, i64 5
  %d5 = load double, ptr %p5, align 8
  %p6 = getelementptr inbounds double, ptr %p, i64 6
  %d6 = load double, ptr %p6, align 8
  %p7 = getelementptr inbounds double, ptr %p, i64 7
  %d7 = load double, ptr %p7, align 8
  %r0 = call i32 (ptr, ...) @printf(ptr @.fmt, double %d0, double %d1, double %d2, double %d3)
  %r1 = call i32 (ptr, ...) @printf(ptr @.fmt, double %d4, double %d5, double %d6, double %d7)
  ret void
}

define i32 @main() {
entry:
  call void @dirty()
  call void (...) @__enzyme_autodiff(ptr @f, metadata !"enzyme_dup", ptr @in, ptr @din, metadata !"enzyme_dup", ptr @out, ptr @dout, i64 4)
  call void @print8(ptr @din)
  call void @dirty()
  call void (...) @__enzyme_autodiff(ptr @caller_g, metadata !"enzyme_dup", ptr @in, ptr @din2, metadata !"enzyme_dup", ptr @out, ptr @dout2, i64 2)
  call void @print8(ptr @din2)
  call void @dirty()
  call void (...) @__enzyme_autodiff(ptr @caller_ptrfield, metadata !"enzyme_dup", ptr @in, ptr @din3, metadata !"enzyme_dup", ptr @out, ptr @dout3, i64 2)
  call void @print8(ptr @din3)
  call void @dirty()
  call void (...) @__enzyme_autodiff(ptr @caller_sub, metadata !"enzyme_dup", ptr @in, ptr @din4, metadata !"enzyme_dup", ptr @out, ptr @dout4, i64 2)
  call void @print8(ptr @din4)
  ret i32 0
}

; CHECK-LABEL: define internal void @diffef(
; CHECK: loop:
; CHECK: %"s'mi" = call noalias nonnull {{.*}}ptr @malloc(i64 24)
; CHECK-NEXT: call void @llvm.memset.p0.i64(ptr {{.*}}%"s'mi", i8 0, i64 24, i1 false)

; CHECK-LABEL: define internal ptr @augmented_g(
; CHECK: loop:
; CHECK: %"s'mi" = call noalias nonnull {{.*}}ptr @malloc(i64 24)
; CHECK-NOT: @llvm.memset
; CHECK: call void @free(ptr %"s'mi")

; CHECK-LABEL: define internal void @diffeg(
; CHECK: loop:
; CHECK: %"s'mi" = call noalias nonnull {{.*}}ptr @malloc(i64 24)
; CHECK-NEXT: call void @llvm.memset.p0.i64(ptr {{.*}}%"s'mi", i8 0, i64 24, i1 false)

; CHECK-LABEL: define internal {{.*}} @augmented_ptrfield(
; CHECK: loop:
; CHECK: %"s'mi" = call noalias nonnull {{.*}}ptr @malloc(i64 24)
; CHECK-NOT: @llvm.memset
; CHECK: call void @free(ptr %"s'mi")

; CHECK-LABEL: define internal void @diffeptrfield(
; CHECK: loop:
; CHECK: %"s'mi" = call noalias nonnull {{.*}}ptr @malloc(i64 24)
; CHECK-NEXT: call void @llvm.memset.p0.i64(ptr {{.*}}%"s'mi", i8 0, i64 24, i1 false)

; CHECK-LABEL: define internal {{.*}} @augmented_sub(
; CHECK: loop:
; CHECK: %"s'mi" = call noalias nonnull {{.*}}ptr @malloc(i64 24)
; CHECK-NEXT: call void @llvm.memset.p0.i64(ptr {{.*}}%"s'mi", i8 0, i64 24, i1 false)

; CHECK-LABEL: define internal void @diffesub(
; CHECK: loop:
; CHECK: %"s'mi" = call noalias nonnull {{.*}}ptr @malloc(i64 24)
; CHECK-NEXT: call void @llvm.memset.p0.i64(ptr {{.*}}%"s'mi", i8 0, i64 24, i1 false)

; EVAL: 2.0 1.0 4.0 3.0
; EVAL-NEXT: 6.0 5.0 8.0 7.0
; EVAL-NEXT: 2.0 1.0 4.0 3.0
; EVAL-NEXT: 6.0 5.0 8.0 7.0
; EVAL-NEXT: 2.0 1.0 4.0 3.0
; EVAL-NEXT: 6.0 5.0 8.0 7.0
; EVAL-NEXT: 2.0 1.0 4.0 3.0
; EVAL-NEXT: 6.0 5.0 8.0 7.0
