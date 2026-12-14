; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,verify,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,verify,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,verify" -S | %lli - | FileCheck %s --check-prefix=EVAL; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,verify" -S | %lli - | FileCheck %s --check-prefix=EVAL; fi

; Regression test for Enzyme.jl#4159: when an active non-inlined subcall has an
; unused primal return value (!subretused), recursivelyHandleSubfunction must
; keep the typed placeholder from eraseIfUnused in originalToNewFn[&call] for
; non-void calls rather than overwriting it with augmentcall or diffes (whose
; type may be void, a tape type, or a gradient struct).

@.fmt2 = private unnamed_addr constant [11 x i8] c"%.2f %.2f\0A\00", align 1
@.fmt1 = private unnamed_addr constant [6 x i8] c"%.2f\0A\00", align 1

declare void @abort() noreturn
declare i32 @printf(ptr, ...)
declare void @__enzyme_autodiff_void(...)
declare float @__enzyme_autodiff_f32(...)

define void @throw_err() noinline noreturn {
entry:
  call void @abort()
  unreachable
}

define float @g_f32(ptr %x) noinline {
entry:
  %a = load float, ptr %x, align 4
  %p1 = getelementptr inbounds float, ptr %x, i64 1
  %b = load float, ptr %p1, align 4
  %m = fmul float %a, %b
  ret float %m
}

define float @g_scalar(float %x) noinline {
entry:
  %m = fmul float %x, %x
  ret float %m
}

; 1. Void augmented call in earlier BB (modifyPrimal, !subretused).
define double @f_void_aug(ptr %x, ptr %s, i64 %len) {
top:
  %a = call float @g_f32(ptr %x)
  %empty = icmp eq i64 %len, 0
  br i1 %empty, label %err, label %cont

err:
  call void @throw_err()
  unreachable

cont:
  %ext = fpext float %a to double
  %sv = load double, ptr %s, align 8
  %div = fdiv double %ext, %sv
  ret double %div
}

; 2. Non-void tape augmented call in earlier BB (modifyPrimal, !subretused).
define double @f_tape_aug(ptr %x, ptr %s, i64 %len) {
top:
  %a = call float @g_f32(ptr %x)
  store float 0.000000e+00, ptr %x, align 4
  %empty = icmp eq i64 %len, 0
  br i1 %empty, label %err, label %cont

err:
  call void @throw_err()
  unreachable

cont:
  %ext = fpext float %a to double
  %sv = load double, ptr %s, align 8
  %div = fdiv double %ext, %sv
  ret double %div
}

; 3. Combined reverse call in earlier BB (replaceFunction, !subretused).
define double @f_replacefn(float %x, ptr %s) {
top:
  %a = call float @g_scalar(float %x)
  br label %cont

cont:
  %ext = fpext float %a to double
  %sv = load double, ptr %s, align 8
  %div = fdiv double %ext, %sv
  ret double %div
}

define void @test_void_aug(ptr %x, ptr %dx, ptr %s, i64 %len) {
entry:
  call void (...) @__enzyme_autodiff_void(ptr @f_void_aug, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %s, i64 %len)
  ret void
}

define void @test_tape_aug(ptr %x, ptr %dx, ptr %s, i64 %len) {
entry:
  call void (...) @__enzyme_autodiff_void(ptr @f_tape_aug, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %s, i64 %len)
  ret void
}

define float @test_replacefn(float %x, ptr %s) {
entry:
  %r = call float (...) @__enzyme_autodiff_f32(ptr @f_replacefn, float %x, metadata !"enzyme_const", ptr %s)
  ret float %r
}

define i32 @main() {
entry:
  %xf = alloca [2 x float], align 4
  %dxf = alloca [2 x float], align 4
  %sd = alloca double, align 8
  store double 2.000000e+00, ptr %sd, align 8

  %xf1 = getelementptr inbounds float, ptr %xf, i64 1
  %dxf1 = getelementptr inbounds float, ptr %dxf, i64 1

  store float 1.000000e+00, ptr %xf, align 4
  store float 2.000000e+00, ptr %xf1, align 4
  store float 0.000000e+00, ptr %dxf, align 4
  store float 0.000000e+00, ptr %dxf1, align 4
  call void @test_void_aug(ptr %xf, ptr %dxf, ptr %sd, i64 1)
  %a0 = load float, ptr %dxf, align 4
  %a1 = load float, ptr %dxf1, align 4
  %a0d = fpext float %a0 to double
  %a1d = fpext float %a1 to double
  call i32 (ptr, ...) @printf(ptr @.fmt2, double %a0d, double %a1d)

  store float 1.000000e+00, ptr %xf, align 4
  store float 2.000000e+00, ptr %xf1, align 4
  store float 0.000000e+00, ptr %dxf, align 4
  store float 0.000000e+00, ptr %dxf1, align 4
  call void @test_tape_aug(ptr %xf, ptr %dxf, ptr %sd, i64 1)
  %b0 = load float, ptr %dxf, align 4
  %b1 = load float, ptr %dxf1, align 4
  %b0d = fpext float %b0 to double
  %b1d = fpext float %b1 to double
  call i32 (ptr, ...) @printf(ptr @.fmt2, double %b0d, double %b1d)

  %r3 = call float @test_replacefn(float 3.000000e+00, ptr %sd)
  %r3d = fpext float %r3 to double
  call i32 (ptr, ...) @printf(ptr @.fmt1, double %r3d)

  ret i32 0
}

; CHECK-LABEL: define internal void @diffef_void_aug(
; CHECK:   call void @augmented_g_f32(
; CHECK:   %[[D:.+]] = fdiv fast double %differeturn, %sv
; CHECK:   %[[T:.+]] = fptrunc{{.*}} double %[[D]] to float
; CHECK:   call void @diffeg_f32({{.*}}, float %[[T]])

; CHECK-LABEL: define internal void @diffef_tape_aug(
; CHECK:   %[[TAPE:.+]] = call fast { float, float } @augmented_g_f32{{.*}}(
; CHECK:   %[[D:.+]] = fdiv fast double %differeturn, %sv
; CHECK:   %[[T:.+]] = fptrunc{{.*}} double %[[D]] to float
; CHECK:   call void @diffeg_f32{{.*}}({{.*}}, float %[[T]], { float, float } %[[TAPE]])

; CHECK-LABEL: define internal { float } @diffef_replacefn(
; CHECK-NOT: @augmented_g_scalar
; CHECK:   %[[D:.+]] = fdiv fast double %differeturn, %sv
; CHECK:   %[[T:.+]] = fptrunc{{.*}} double %[[D]] to float
; CHECK:   call fast { float } @diffeg_scalar(float %x, float %[[T]])

; EVAL: 1.00 0.50
; EVAL-NEXT: 1.00 0.50
; EVAL-NEXT: 3.00
