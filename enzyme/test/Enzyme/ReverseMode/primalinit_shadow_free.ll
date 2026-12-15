; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -enzyme-preopt=false -S | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -S | %lli - | FileCheck %s --check-prefix=EVAL; fi

; Each of %s, %a and (in @merged) %b below holds an integer that is read
; back, next to floating point data. Because of that load its shadow is
; created by the forward pass as well as by the reverse pass
; (primalInitialize). The functions are called in a loop, so they are
; differentiated in split mode, where the augmented forward pass has its own
; copy of that shadow. Nothing hands this copy to the reverse pass, so the
; augmented forward pass frees it where the primal is freed:
;
; @plain:   also when the primal is not rematerialized, as here, where it is
;           kept for the reverse pass instead,
; @sized:   passing on the size of a sized operator delete,
; @merged:  through a phi of two such allocations,
; @vector:  once per shadow in vector mode.
;
; In @foreign a free may also release %b, which only holds floating point
; data. The forward pass has no shadow of %b, so it frees no shadow there.

declare noalias ptr @malloc(i64)
declare void @free(ptr)
declare noalias ptr @_Znwm(i64)
declare void @_ZdlPvm(ptr, i64)
declare i32 @printf(ptr, ...)
declare void @__enzyme_autodiff(...)

@.fmt = private unnamed_addr constant [11 x i8] c"%.1f %.1f\0A\00"
@in = global [2 x double] [double 3.0, double 5.0]
@out = global [12 x double] zeroinitializer
@din = global [2 x double] zeroinitializer
@dout = global [12 x double] [double 1.0, double 1.0, double 1.0, double 1.0, double 1.0, double 1.0, double 1.0, double 1.0, double 1.0, double 1.0, double 1.0, double 1.0]
@vdin1 = global [2 x double] zeroinitializer
@vdin2 = global [2 x double] zeroinitializer
@vdout1 = global [12 x double] [double 1.0, double 1.0, double 1.0, double 1.0, double 1.0, double 1.0, double 1.0, double 1.0, double 1.0, double 1.0, double 1.0, double 1.0]
@vdout2 = global [12 x double] [double 2.0, double 2.0, double 2.0, double 2.0, double 2.0, double 2.0, double 2.0, double 2.0, double 2.0, double 2.0, double 2.0, double 2.0]

; out[1] = 2 * in[0]
define void @plain(ptr noalias nocapture readonly %in, ptr noalias nocapture %out) noinline {
entry:
  %s = call noalias ptr @malloc(i64 16)
  store i64 1, ptr %s, align 8
  %step = load i64, ptr %s, align 8
  %v = load double, ptr %in, align 8
  %x = getelementptr inbounds i8, ptr %s, i64 8
  store double %v, ptr %x, align 8
  %l = load double, ptr %x, align 8
  %r = fmul double %l, 2.000000e+00
  store double %r, ptr %x, align 8
  %l2 = load double, ptr %x, align 8
  %o = getelementptr inbounds double, ptr %out, i64 %step
  store double %l2, ptr %o, align 8
  call void @free(ptr %s)
  ret void
}

; out[1] = 2 * in[0]
define void @sized(ptr noalias nocapture readonly %in, ptr noalias nocapture %out) noinline {
entry:
  %s = call noalias ptr @_Znwm(i64 16)
  store i64 1, ptr %s, align 8
  %step = load i64, ptr %s, align 8
  %v = load double, ptr %in, align 8
  %x = getelementptr inbounds i8, ptr %s, i64 8
  store double %v, ptr %x, align 8
  %l = load double, ptr %x, align 8
  %r = fmul double %l, 2.000000e+00
  %o = getelementptr inbounds double, ptr %out, i64 %step
  store double %r, ptr %o, align 8
  call void @_ZdlPvm(ptr %s, i64 16)
  ret void
}

; out[1] = 2 * in[0], out[2] = 2 * in[1]
define void @merged(ptr noalias nocapture readonly %in, ptr noalias nocapture %out, i1 %c) noinline {
entry:
  %a = call noalias ptr @malloc(i64 16)
  store i64 1, ptr %a, align 8
  %stepa = load i64, ptr %a, align 8
  %va = load double, ptr %in, align 8
  %xa = getelementptr inbounds i8, ptr %a, i64 8
  store double %va, ptr %xa, align 8
  %la = load double, ptr %xa, align 8
  %ra = fmul double %la, 2.000000e+00
  %oa = getelementptr inbounds double, ptr %out, i64 %stepa
  store double %ra, ptr %oa, align 8
  %b = call noalias ptr @malloc(i64 16)
  store i64 2, ptr %b, align 8
  %stepb = load i64, ptr %b, align 8
  %in1 = getelementptr inbounds double, ptr %in, i64 1
  %vb = load double, ptr %in1, align 8
  %xb = getelementptr inbounds i8, ptr %b, i64 8
  store double %vb, ptr %xb, align 8
  %lb = load double, ptr %xb, align 8
  %rb = fmul double %lb, 2.000000e+00
  %ob = getelementptr inbounds double, ptr %out, i64 %stepb
  store double %rb, ptr %ob, align 8
  br i1 %c, label %left, label %right

left:
  br label %join

right:
  br label %join

join:
  %first = phi ptr [ %a, %left ], [ %b, %right ]
  %second = phi ptr [ %b, %left ], [ %a, %right ]
  call void @free(ptr %first)
  call void @free(ptr %second)
  ret void
}

; out[1] = 2 * in[0], out[2] = 2 * in[1]
define void @foreign(ptr noalias nocapture readonly %in, ptr noalias nocapture %out, i1 %c) noinline {
entry:
  %a = call noalias ptr @malloc(i64 16)
  store i64 1, ptr %a, align 8
  %stepa = load i64, ptr %a, align 8
  %va = load double, ptr %in, align 8
  %xa = getelementptr inbounds i8, ptr %a, i64 8
  store double %va, ptr %xa, align 8
  %la = load double, ptr %xa, align 8
  %ra = fmul double %la, 2.000000e+00
  %oa = getelementptr inbounds double, ptr %out, i64 %stepa
  store double %ra, ptr %oa, align 8
  %b = call noalias ptr @malloc(i64 16)
  %in1 = getelementptr inbounds double, ptr %in, i64 1
  %vb = load double, ptr %in1, align 8
  store double %vb, ptr %b, align 8
  %lb = load double, ptr %b, align 8
  %rb = fmul double %lb, 2.000000e+00
  %ob = getelementptr inbounds double, ptr %out, i64 2
  store double %rb, ptr %ob, align 8
  br i1 %c, label %left, label %right

left:
  br label %join

right:
  br label %join

join:
  %first = phi ptr [ %a, %left ], [ %b, %right ]
  %second = phi ptr [ %b, %left ], [ %a, %right ]
  call void @free(ptr %first)
  call void @free(ptr %second)
  ret void
}

; out[1] = 2 * in[0]
define void @vector(ptr noalias nocapture readonly %in, ptr noalias nocapture %out) noinline {
entry:
  %s = call noalias ptr @malloc(i64 16)
  store i64 1, ptr %s, align 8
  %step = load i64, ptr %s, align 8
  %v = load double, ptr %in, align 8
  %x = getelementptr inbounds i8, ptr %s, i64 8
  store double %v, ptr %x, align 8
  %l = load double, ptr %x, align 8
  %r = fmul double %l, 2.000000e+00
  %o = getelementptr inbounds double, ptr %out, i64 %step
  store double %r, ptr %o, align 8
  call void @free(ptr %s)
  ret void
}

define void @caller(ptr %in, ptr %out, i1 %c, i64 %n) {
entry:
  %out2 = getelementptr inbounds double, ptr %out, i64 2
  %out4 = getelementptr inbounds double, ptr %out, i64 4
  %out8 = getelementptr inbounds double, ptr %out, i64 8
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %inext, %loop ]
  call void @plain(ptr %in, ptr %out)
  call void @sized(ptr %in, ptr %out2)
  call void @merged(ptr %in, ptr %out4, i1 %c)
  call void @foreign(ptr %in, ptr %out8, i1 %c)
  %inext = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %inext, %n
  br i1 %done, label %exit, label %loop

exit:
  ret void
}

define void @vcaller(ptr %in, ptr %out, i64 %n) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %inext, %loop ]
  call void @vector(ptr %in, ptr %out)
  %inext = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %inext, %n
  br i1 %done, label %exit, label %loop

exit:
  ret void
}

define i32 @main() {
entry:
  call void (...) @__enzyme_autodiff(ptr @caller, metadata !"enzyme_dup", ptr @in, ptr @din, metadata !"enzyme_dup", ptr @out, ptr @dout, i1 true, i64 2)
  %d0 = load double, ptr @din, align 8
  %p1 = getelementptr inbounds double, ptr @din, i64 1
  %d1 = load double, ptr %p1, align 8
  %r0 = call i32 (ptr, ...) @printf(ptr @.fmt, double %d0, double %d1)
  call void (...) @__enzyme_autodiff(ptr @vcaller, metadata !"enzyme_width", i64 2, metadata !"enzyme_dup", ptr @in, ptr @vdin1, ptr @vdin2, metadata !"enzyme_dup", ptr @out, ptr @vdout1, ptr @vdout2, i64 2)
  %e0 = load double, ptr @vdin1, align 8
  %e1 = load double, ptr @vdin2, align 8
  %r1 = call i32 (ptr, ...) @printf(ptr @.fmt, double %e0, double %e1)
  ret i32 0
}

; CHECK-LABEL: define internal {{.*}} @augmented_foreign(
; CHECK: %"a'mi" = call noalias nonnull {{.*}}ptr @malloc(i64 16)
; CHECK-NOT: @free
; CHECK: ret

; CHECK-LABEL: define internal {{.*}} @augmented_merged(
; CHECK: %"a'mi" = call noalias nonnull {{.*}}ptr @malloc(i64 16)
; CHECK: %"b'mi" = call noalias nonnull {{.*}}ptr @malloc(i64 16)
; CHECK: %[[FIRST:.+]] = select i1 %c, ptr %"a'mi", ptr %"b'mi"
; CHECK-NEXT: %[[SECOND:.+]] = select i1 %c, ptr %"b'mi", ptr %"a'mi"
; CHECK-NEXT: call void @free(ptr %[[FIRST]])
; CHECK-NEXT: call void @free(ptr %[[SECOND]])

; CHECK-LABEL: define internal {{.*}} @augmented_sized(
; CHECK: %"s'mi" = call noalias nonnull {{.*}}ptr @_Znwm(i64 16)
; CHECK: call void @_ZdlPvm(ptr %s, i64 16)
; CHECK-NEXT: call void @_ZdlPvm(ptr %"s'mi", i64 16)

; CHECK-LABEL: define internal {{.*}} @augmented_plain(
; CHECK: %"s'mi" = call noalias nonnull {{.*}}ptr @malloc(i64 16)
; CHECK: call void @free(ptr %"s'mi")
; CHECK-NEXT: ret ptr %s

; CHECK-LABEL: define internal {{.*}} @augmented_vector(
; CHECK: %"s'mi" = call noalias nonnull {{.*}}ptr @malloc(i64 16)
; CHECK: %"s'mi1" = call noalias nonnull {{.*}}ptr @malloc(i64 16)
; CHECK: call void @free(ptr %s)
; CHECK-NEXT: call void @free(ptr %"s'mi")
; CHECK-NEXT: call void @free(ptr %"s'mi1")

; EVAL: 8.0 4.0
; EVAL-NEXT: 2.0 4.0
