; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-max-tape-fields=1024 -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-max-tape-fields=1024 -enzyme-caller-free-tape=false -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s --check-prefix=CALLEEFREE
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-max-tape-fields=1024 -passes="enzyme,verify" -S | %lli - | FileCheck %s --check-prefix=EVAL
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-max-tape-fields=1024 -enzyme-caller-free-tape=false -passes="enzyme,verify" -S | %lli - | FileCheck %s --check-prefix=EVAL
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s --check-prefix=DEFAULT

; The tape of @big holds 1280 scalars, more than -enzyme-max-tape-fields, so
; it is kept in heap memory: the augmented function returns a pointer, the
; caller caches the pointer for each iteration, the reverse pass lazily loads
; fields from the tape pointer, and the caller frees the tape after the reverse
; call returns. The small tape of @small is still returned by value.
; By default every tape is returned by value.

; DEFAULT: define internal { <640 x double>, <640 x double> } @augmented_big(
; DEFAULT: define internal void @diffebig(ptr {{.*}}%x, ptr {{.*}}%"x'", { <640 x double>, <640 x double> } %tapeArg)

declare <640 x double> @llvm.sin.v640f64(<640 x double>)
declare <4 x double> @llvm.sin.v4f64(<4 x double>)

define void @big(ptr %x) {
entry:
  %p = getelementptr inbounds double, ptr %x, i64 640
  %a = load <640 x double>, ptr %x, align 8
  %b = load <640 x double>, ptr %p, align 8
  %sa = call <640 x double> @llvm.sin.v640f64(<640 x double> %a)
  %sb = call <640 x double> @llvm.sin.v640f64(<640 x double> %b)
  store <640 x double> %sa, ptr %x, align 8
  store <640 x double> %sb, ptr %p, align 8
  ret void
}

define void @small(ptr %y) {
entry:
  %v = load <4 x double>, ptr %y, align 8
  %s = call <4 x double> @llvm.sin.v4f64(<4 x double> %v)
  store <4 x double> %s, ptr %y, align 8
  ret void
}

define void @caller(ptr %x, ptr %y, i64 %n) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %inc, %loop ]
  call void @big(ptr %x)
  call void @small(ptr %y)
  %inc = add nuw nsw i64 %i, 1
  %cmp = icmp ult i64 %inc, %n
  br i1 %cmp, label %loop, label %exit

exit:
  ret void
}

define void @dcaller(ptr %x, ptr %dx, ptr %y, ptr %dy, i64 %n) {
entry:
  call void (...) @__enzyme_autodiff(ptr @caller, ptr %x, ptr %dx, ptr %y, ptr %dy, i64 %n)
  ret void
}

declare void @__enzyme_autodiff(...)

; Split mode with caller-provided tape memory, which holds the tape pointer.
define void @dsplit(ptr %x, ptr %dx) {
entry:
  %size = call i64 (...) @__enzyme_augmentsize(ptr @big, metadata !"enzyme_dup")
  %cache = alloca i8, i64 %size, align 16
  call void (...) @__enzyme_augmentfwd(ptr @big, metadata !"enzyme_allocated", i64 %size, metadata !"enzyme_tape", ptr %cache, ptr %x, ptr %dx)
  call void (...) @__enzyme_reverse(ptr @big, metadata !"enzyme_allocated", i64 %size, metadata !"enzyme_tape", ptr %cache, ptr %x, ptr %dx)
  ret void
}

declare i64 @__enzyme_augmentsize(...)
declare void @__enzyme_augmentfwd(...)
declare void @__enzyme_reverse(...)

@x = global [1280 x double] zeroinitializer, align 16
@dx = global [1280 x double] zeroinitializer, align 16
@y = global [4 x double] zeroinitializer, align 16
@dy = global [4 x double] zeroinitializer, align 16
@x2 = global [1280 x double] zeroinitializer, align 16
@dx2 = global [1280 x double] zeroinitializer, align 16
@fmt = private constant [19 x i8] c"%f %f %f %f %f %f\0A\00"

declare i32 @printf(ptr, ...)

define i32 @main() {
entry:
  br label %init

init:
  %i = phi i64 [ 0, %entry ], [ %inc, %init ]
  %px = getelementptr inbounds [1280 x double], ptr @x, i64 0, i64 %i
  store double 5.000000e-01, ptr %px
  %pdx = getelementptr inbounds [1280 x double], ptr @dx, i64 0, i64 %i
  store double 1.000000e+00, ptr %pdx
  %px2 = getelementptr inbounds [1280 x double], ptr @x2, i64 0, i64 %i
  store double 5.000000e-01, ptr %px2
  %pdx2 = getelementptr inbounds [1280 x double], ptr @dx2, i64 0, i64 %i
  store double 1.000000e+00, ptr %pdx2
  %inc = add nuw nsw i64 %i, 1
  %cmp = icmp ult i64 %inc, 1280
  br i1 %cmp, label %init, label %run

run:
  store <4 x double> <double 5.000000e-01, double 5.000000e-01, double 5.000000e-01, double 5.000000e-01>, ptr @y
  store <4 x double> <double 1.000000e+00, double 1.000000e+00, double 1.000000e+00, double 1.000000e+00>, ptr @dy
  call void @dcaller(ptr @x, ptr @dx, ptr @y, ptr @dy, i64 2)
  call void @dsplit(ptr @x2, ptr @dx2)
  %d0 = load double, ptr @dx
  %plast = getelementptr inbounds [1280 x double], ptr @dx, i64 0, i64 1279
  %dlast = load double, ptr %plast
  %dy0 = load double, ptr @dy
  %py3 = getelementptr inbounds [4 x double], ptr @dy, i64 0, i64 3
  %dy3 = load double, ptr %py3
  %s0 = load double, ptr @dx2
  %pslast = getelementptr inbounds [1280 x double], ptr @dx2, i64 0, i64 1279
  %slast = load double, ptr %pslast
  call i32 (ptr, ...) @printf(ptr @fmt, double %d0, double %dlast, double %dy0, double %dy3, double %s0, double %slast)
  ret i32 0
}

; d/dx sin(sin(x)) at x = 0.5 for @dcaller, then d/dx sin(x) for @dsplit.
; EVAL: 0.778644 0.778644 0.778644 0.778644 0.877583 0.877583

; CHECK: define void @dsplit(
; CHECK: call ptr @augmented_big(ptr %x, ptr %dx)
; CHECK: call void @diffebig(ptr %x, ptr %dx, ptr %[[stape:.+]])
; CHECK-NEXT: {{(tail )?}}call void @free(ptr nonnull %[[stape]])

; CHECK: define internal void @diffecaller(
; CHECK: %[[aug:.+]] = call ptr @augmented_big(ptr %x, ptr %"x'")
; CHECK: call {{.*}}<4 x double> @augmented_small(ptr %y, ptr %"y'")
; CHECK: store ptr %[[aug]], ptr %{{.+}}
; CHECK: invertloop:
; CHECK: %[[tape:.+]] = load ptr, ptr %{{.+}}
; CHECK-NEXT: call void @diffebig(ptr %x, ptr %"x'", ptr %[[tape]])
; CHECK-NEXT: {{(tail )?}}call void @free(ptr nonnull %[[tape]])

; CHECK: define internal <4 x double> @augmented_small(ptr {{.*}}%y, ptr {{.*}}%"y'")
; CHECK: ret <4 x double>

; CHECK: define internal ptr @augmented_big(ptr {{.*}}%x, ptr {{.*}}%"x'")
; CHECK-NEXT: entry:
; CHECK-NEXT: %[[tapemem:(malloccall|tapemem)]] = {{(tail )?}}call {{.*}}ptr @malloc(i64 {{[0-9]+}})
; CHECK: ret ptr %[[tapemem]]

; CHECK: define internal void @diffebig(ptr {{.*}}%x, ptr {{.*}}%"x'", ptr noalias {{(nocapture )?}}nofree readonly {{(captures\(none\) )?}}dereferenceable(16384) %tapeArg)
; CHECK-NEXT: entry:
; CHECK-NOT: load { <640 x double>, <640 x double> }
; CHECK-NOT: @free(
; CHECK: %[[B:.+]] = load <640 x double>, ptr %{{.+}}, align 8192
; CHECK-NEXT: {{.*}}call fast <640 x double> @llvm.cos.v640f64(<640 x double> %[[B]])
; CHECK: %[[A:.+]] = load <640 x double>, ptr %tapeArg, align 8192
; CHECK-NEXT: {{.*}}call fast <640 x double> @llvm.cos.v640f64(<640 x double> %[[A]])
; CHECK-NOT: @free(
; CHECK: ret void

; CALLEEFREE: define void @dsplit(
; CALLEEFREE: call ptr @augmented_big(ptr %x, ptr %dx)
; CALLEEFREE: call void @diffebig(ptr %x, ptr %dx, ptr %{{.+}})
; CALLEEFREE-NOT: @free(
; CALLEEFREE: ret void

; CALLEEFREE: define internal void @diffecaller(
; CALLEEFREE: invertloop:
; CALLEEFREE: %[[cftape:.+]] = load ptr, ptr %{{.+}}
; CALLEEFREE-NEXT: call void @diffebig(ptr %x, ptr %"x'", ptr %[[cftape]])
; CALLEEFREE-NOT: @free(
; CALLEEFREE: br

; CALLEEFREE: define internal void @diffebig(ptr {{.*}}%x, ptr {{.*}}%"x'", ptr noalias {{(nocapture|captures\(none\))}} dereferenceable(16384) %tapeArg)
; CALLEEFREE-NEXT: entry:
; CALLEEFREE-NEXT: %truetape = load { <640 x double>, <640 x double> }, ptr %tapeArg
; CALLEEFREE-NEXT: {{(tail )?}}call void @free(ptr nonnull %tapeArg)
