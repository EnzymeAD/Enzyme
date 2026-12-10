; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -enzyme-preopt=false -S | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -S | %lli - | FileCheck %s --check-prefix=EVAL; fi

; Memory transfers of floating point data to and from an allocation that also
; holds an integer which is read back (see shadow_rev_memtransfer.ll). %s is
; allocated in every iteration of a loop: @into copies its floating point data
; in, @outof copies it out.
;
; The memory transfers leave the shadow of %s out of the tape, but because of
; the integer load the forward pass creates a shadow of %s as well as the
; reverse pass (primalInitialize). Each of them allocates and zeroes it in the
; loop, and the augmented forward pass of split mode frees its own.
;
; @into and @outof are differentiated in combined mode, and through @caller,
; which calls them in a loop, in split mode.

declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)
declare noalias ptr @malloc(i64)
declare void @free(ptr)
declare i32 @printf(ptr, ...)
declare void @__enzyme_autodiff(...)

@.fmt = private unnamed_addr constant [21 x i8] c"%.1f %.1f %.1f %.1f\0A\00"
@in = global [4 x double] [double 1.0, double 2.0, double 3.0, double 4.0]
@out = global [8 x double] zeroinitializer
@din1 = global [4 x double] zeroinitializer
@dout1 = global [8 x double] [double 1.0, double 1.0, double 1.0, double 1.0, double 1.0, double 1.0, double 1.0, double 1.0]
@din2 = global [4 x double] zeroinitializer
@dout2 = global [8 x double] [double 1.0, double 1.0, double 1.0, double 1.0, double 1.0, double 1.0, double 1.0, double 1.0]
@din3 = global [4 x double] zeroinitializer
@dout3 = global [8 x double] [double 1.0, double 1.0, double 1.0, double 1.0, double 1.0, double 1.0, double 1.0, double 1.0]

; out[k] = in[2k] * in[2k+1]
define void @into(ptr noalias nocapture readonly %in, ptr noalias nocapture %out, i64 %n) noinline {
entry:
  br label %loop

loop:
  %k = phi i64 [ 0, %entry ], [ %knext, %loop ]
  %s = call noalias ptr @malloc(i64 24)
  store i64 2, ptr %s, align 8
  %len = load i64, ptr %s, align 8
  %off = mul nuw nsw i64 %k, %len
  %src = getelementptr inbounds double, ptr %in, i64 %off
  %x0 = getelementptr inbounds i8, ptr %s, i64 8
  call void @llvm.memcpy.p0.p0.i64(ptr %x0, ptr %src, i64 16, i1 false)
  %l0 = load double, ptr %x0, align 8
  %x1 = getelementptr inbounds i8, ptr %s, i64 16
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

; out[2k] = in[2k] * in[2k+1], out[2k+1] = in[2k] + in[2k+1]
define void @outof(ptr noalias nocapture readonly %in, ptr noalias nocapture %out, i64 %n) noinline {
entry:
  br label %loop

loop:
  %k = phi i64 [ 0, %entry ], [ %knext, %loop ]
  %s = call noalias ptr @malloc(i64 24)
  store i64 2, ptr %s, align 8
  %len = load i64, ptr %s, align 8
  %off = mul nuw nsw i64 %k, %len
  %inp0 = getelementptr inbounds double, ptr %in, i64 %off
  %v0 = load double, ptr %inp0, align 8
  %inp1 = getelementptr inbounds double, ptr %inp0, i64 1
  %v1 = load double, ptr %inp1, align 8
  %prod = fmul double %v0, %v1
  %sum = fadd double %v0, %v1
  %x0 = getelementptr inbounds i8, ptr %s, i64 8
  store double %prod, ptr %x0, align 8
  %x1 = getelementptr inbounds i8, ptr %s, i64 16
  store double %sum, ptr %x1, align 8
  %dst = getelementptr inbounds double, ptr %out, i64 %off
  call void @llvm.memcpy.p0.p0.i64(ptr %dst, ptr %x0, i64 16, i1 false)
  call void @free(ptr %s)
  %knext = add nuw nsw i64 %k, 1
  %done = icmp eq i64 %knext, %n
  br i1 %done, label %exit, label %loop

exit:
  ret void
}

define void @caller(ptr %in, ptr %out, i64 %n) {
entry:
  %out4 = getelementptr inbounds double, ptr %out, i64 4
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %inext, %loop ]
  call void @into(ptr %in, ptr %out, i64 2)
  call void @outof(ptr %in, ptr %out4, i64 2)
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

define void @print4(ptr %p) {
entry:
  %d0 = load double, ptr %p, align 8
  %p1 = getelementptr inbounds double, ptr %p, i64 1
  %d1 = load double, ptr %p1, align 8
  %p2 = getelementptr inbounds double, ptr %p, i64 2
  %d2 = load double, ptr %p2, align 8
  %p3 = getelementptr inbounds double, ptr %p, i64 3
  %d3 = load double, ptr %p3, align 8
  %r = call i32 (ptr, ...) @printf(ptr @.fmt, double %d0, double %d1, double %d2, double %d3)
  ret void
}

define i32 @main() {
entry:
  call void @dirty()
  call void (...) @__enzyme_autodiff(ptr @into, metadata !"enzyme_dup", ptr @in, ptr @din1, metadata !"enzyme_dup", ptr @out, ptr @dout1, i64 2)
  call void @print4(ptr @din1)
  call void @dirty()
  call void (...) @__enzyme_autodiff(ptr @outof, metadata !"enzyme_dup", ptr @in, ptr @din2, metadata !"enzyme_dup", ptr @out, ptr @dout2, i64 2)
  call void @print4(ptr @din2)
  call void @dirty()
  call void (...) @__enzyme_autodiff(ptr @caller, metadata !"enzyme_dup", ptr @in, ptr @din3, metadata !"enzyme_dup", ptr @out, ptr @dout3, i64 2)
  call void @print4(ptr @din3)
  ret i32 0
}

; CHECK-LABEL: define internal void @diffeinto(
; CHECK: loop:
; CHECK:   %"s'mi" = call noalias nonnull {{.*}}ptr @malloc(i64 24)
; CHECK-NEXT:   call void @llvm.memset.p0.i64(ptr {{.*}}%"s'mi", i8 0, i64 24, i1 false)

; CHECK-LABEL: define internal void @diffeoutof(
; CHECK: loop:
; CHECK:   %"s'mi" = call noalias nonnull {{.*}}ptr @malloc(i64 24)
; CHECK-NEXT:   call void @llvm.memset.p0.i64(ptr {{.*}}%"s'mi", i8 0, i64 24, i1 false)

; CHECK-LABEL: define internal {{.*}} @augmented_outof(
; CHECK: loop:
; CHECK:   %"s'mi" = call noalias nonnull {{.*}}ptr @malloc(i64 24)
; CHECK-NEXT:   call void @llvm.memset.p0.i64(ptr {{.*}}%"s'mi", i8 0, i64 24, i1 false)
; CHECK:   call void @free(ptr %s)
; CHECK-NEXT:   call void @free(ptr %"s'mi")

; CHECK-LABEL: define internal void @diffeoutof.{{[0-9]+}}(
; CHECK: loop:
; CHECK:   %"s'mi" = call noalias nonnull {{.*}}ptr @malloc(i64 24)
; CHECK-NEXT:   call void @llvm.memset.p0.i64(ptr {{.*}}%"s'mi", i8 0, i64 24, i1 false)

; CHECK-LABEL: define internal {{.*}} @augmented_into(
; CHECK: loop:
; CHECK:   %"s'mi" = call noalias nonnull {{.*}}ptr @malloc(i64 24)
; CHECK-NEXT:   call void @llvm.memset.p0.i64(ptr {{.*}}%"s'mi", i8 0, i64 24, i1 false)
; CHECK:   call void @free(ptr %s)
; CHECK-NEXT:   call void @free(ptr %"s'mi")

; CHECK-LABEL: define internal void @diffeinto.{{[0-9]+}}(
; CHECK: loop:
; CHECK:   %"s'mi" = call noalias nonnull {{.*}}ptr @malloc(i64 24)
; CHECK-NEXT:   call void @llvm.memset.p0.i64(ptr {{.*}}%"s'mi", i8 0, i64 24, i1 false)

; EVAL: 2.0 1.0 4.0 3.0
; EVAL-NEXT: 3.0 2.0 5.0 4.0
; EVAL-NEXT: 5.0 3.0 9.0 7.0
