; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,verify,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,verify,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,verify" -S | %lli - | FileCheck %s --check-prefix=EVAL; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,verify" -S | %lli - | FileCheck %s --check-prefix=EVAL; fi

; Reverse adjoints of cast (fpext/fptrunc/bitcast/trunc/zext), select, and
; insertelement must read operand types (and names) from the original operands
; rather than getNewFromOriginal(orig_op), which may be remapped when an
; earlier basic block's subcall has an unused primal return value.

@.fmt2 = private unnamed_addr constant [11 x i8] c"%.2f %.2f\0A\00", align 1

declare void @abort() noreturn
declare i32 @printf(ptr, ...)
declare void @__enzyme_autodiff_void(...)
declare <2 x float> @__enzyme_autodiff_v2f32(...)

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

define double @g_f64(ptr %x) noinline {
entry:
  %a = load double, ptr %x, align 8
  %p1 = getelementptr inbounds double, ptr %x, i64 1
  %b = load double, ptr %p1, align 8
  %m = fmul double %a, %b
  ret double %m
}

define i64 @g_i64(ptr %x) noinline {
entry:
  %a = load float, ptr %x, align 4
  %p1 = getelementptr inbounds float, ptr %x, i64 1
  %b = load float, ptr %p1, align 4
  %m = fmul float %a, %b
  %i = bitcast float %m to i32
  %z = zext i32 %i to i64
  ret i64 %z
}

define i32 @g_i32(ptr %x) noinline {
entry:
  %a = load float, ptr %x, align 4
  %p1 = getelementptr inbounds float, ptr %x, i64 1
  %b = load float, ptr %p1, align 4
  %m = fmul float %a, %b
  %i = bitcast float %m to i32
  ret i32 %i
}

define double @f_fpext(ptr %x, ptr %s, i64 %len) {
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

define float @f_fptrunc(ptr %x, ptr %s, i64 %len) {
top:
  %a = call double @g_f64(ptr %x)
  %empty = icmp eq i64 %len, 0
  br i1 %empty, label %err, label %cont

err:
  call void @throw_err()
  unreachable

cont:
  %tr = fptrunc double %a to float
  %sv = load float, ptr %s, align 4
  %div = fdiv float %tr, %sv
  ret float %div
}

define float @f_bitcast(ptr %x, i64 %len) {
top:
  %a = call float @g_f32(ptr %x)
  %empty = icmp eq i64 %len, 0
  br i1 %empty, label %err, label %cont

err:
  call void @throw_err()
  unreachable

cont:
  %bc = bitcast float %a to i32
  %bc2 = bitcast i32 %bc to float
  ret float %bc2
}

define float @f_trunc(ptr %x, i64 %len) {
top:
  %a = call i64 @g_i64(ptr %x)
  %empty = icmp eq i64 %len, 0
  br i1 %empty, label %err, label %cont

err:
  call void @throw_err()
  unreachable

cont:
  %t = trunc i64 %a to i32
  %fl = bitcast i32 %t to float
  ret float %fl
}

define float @f_zext(ptr %x, i64 %len) {
top:
  %a = call i32 @g_i32(ptr %x)
  %empty = icmp eq i64 %len, 0
  br i1 %empty, label %err, label %cont

err:
  call void @throw_err()
  unreachable

cont:
  %z = zext i32 %a to i64
  %t = trunc i64 %z to i32
  %fl = bitcast i32 %t to float
  ret float %fl
}

define float @f_select(ptr %x, i1 %c, i64 %len) {
top:
  %a = call float @g_f32(ptr %x)
  %empty = icmp eq i64 %len, 0
  br i1 %empty, label %err, label %cont

err:
  call void @throw_err()
  unreachable

cont:
  %sel = select i1 %c, float %a, float 1.000000e+00
  ret float %sel
}

define float @f_insertelement(ptr %x, <2 x float> %v, i64 %len) {
top:
  %a = call float @g_f32(ptr %x)
  %empty = icmp eq i64 %len, 0
  br i1 %empty, label %err, label %cont

err:
  call void @throw_err()
  unreachable

cont:
  %v0 = insertelement <2 x float> %v, float %a, i32 0
  %v1 = extractelement <2 x float> %v0, i32 0
  %v2 = extractelement <2 x float> %v0, i32 1
  %sum = fadd float %v1, %v2
  ret float %sum
}

define void @test_fpext(ptr %x, ptr %dx, ptr %s, i64 %len) {
entry:
  call void (...) @__enzyme_autodiff_void(ptr @f_fpext, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %s, i64 %len)
  ret void
}

define void @test_fptrunc(ptr %x, ptr %dx, ptr %s, i64 %len) {
entry:
  call void (...) @__enzyme_autodiff_void(ptr @f_fptrunc, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %s, i64 %len)
  ret void
}

define void @test_bitcast(ptr %x, ptr %dx, i64 %len) {
entry:
  call void (...) @__enzyme_autodiff_void(ptr @f_bitcast, metadata !"enzyme_dup", ptr %x, ptr %dx, i64 %len)
  ret void
}

define void @test_trunc(ptr %x, ptr %dx, i64 %len) {
entry:
  call void (...) @__enzyme_autodiff_void(ptr @f_trunc, metadata !"enzyme_dup", ptr %x, ptr %dx, i64 %len)
  ret void
}

define void @test_zext(ptr %x, ptr %dx, i64 %len) {
entry:
  call void (...) @__enzyme_autodiff_void(ptr @f_zext, metadata !"enzyme_dup", ptr %x, ptr %dx, i64 %len)
  ret void
}

define void @test_select(ptr %x, ptr %dx, i1 %c, i64 %len) {
entry:
  call void (...) @__enzyme_autodiff_void(ptr @f_select, metadata !"enzyme_dup", ptr %x, ptr %dx, i1 %c, i64 %len)
  ret void
}

define <2 x float> @test_insertelement(ptr %x, ptr %dx, <2 x float> %v, i64 %len) {
entry:
  %r = call <2 x float> (...) @__enzyme_autodiff_v2f32(ptr @f_insertelement, metadata !"enzyme_dup", ptr %x, ptr %dx, <2 x float> %v, i64 %len)
  ret <2 x float> %r
}

define i32 @main() {
entry:
  %xf = alloca [2 x float], align 4
  %dxf = alloca [2 x float], align 4
  %xd = alloca [2 x double], align 8
  %dxd = alloca [2 x double], align 8
  %sd = alloca double, align 8
  %sf = alloca float, align 4

  store double 2.000000e+00, ptr %sd, align 8
  store float 2.000000e+00, ptr %sf, align 4

  %xf1 = getelementptr inbounds float, ptr %xf, i64 1
  %dxf1 = getelementptr inbounds float, ptr %dxf, i64 1
  store float 1.000000e+00, ptr %xf, align 4
  store float 2.000000e+00, ptr %xf1, align 4
  store float 0.000000e+00, ptr %dxf, align 4
  store float 0.000000e+00, ptr %dxf1, align 4
  call void @test_fpext(ptr %xf, ptr %dxf, ptr %sd, i64 1)
  %a0 = load float, ptr %dxf, align 4
  %a1 = load float, ptr %dxf1, align 4
  %a0d = fpext float %a0 to double
  %a1d = fpext float %a1 to double
  call i32 (ptr, ...) @printf(ptr @.fmt2, double %a0d, double %a1d)

  %xd1 = getelementptr inbounds double, ptr %xd, i64 1
  %dxd1 = getelementptr inbounds double, ptr %dxd, i64 1
  store double 1.000000e+00, ptr %xd, align 8
  store double 2.000000e+00, ptr %xd1, align 8
  store double 0.000000e+00, ptr %dxd, align 8
  store double 0.000000e+00, ptr %dxd1, align 8
  call void @test_fptrunc(ptr %xd, ptr %dxd, ptr %sf, i64 1)
  %b0 = load double, ptr %dxd, align 8
  %b1 = load double, ptr %dxd1, align 8
  call i32 (ptr, ...) @printf(ptr @.fmt2, double %b0, double %b1)

  store float 0.000000e+00, ptr %dxf, align 4
  store float 0.000000e+00, ptr %dxf1, align 4
  call void @test_bitcast(ptr %xf, ptr %dxf, i64 1)
  %e0 = load float, ptr %dxf, align 4
  %e1 = load float, ptr %dxf1, align 4
  %e0d = fpext float %e0 to double
  %e1d = fpext float %e1 to double
  call i32 (ptr, ...) @printf(ptr @.fmt2, double %e0d, double %e1d)

  store float 0.000000e+00, ptr %dxf, align 4
  store float 0.000000e+00, ptr %dxf1, align 4
  call void @test_trunc(ptr %xf, ptr %dxf, i64 1)
  %f0 = load float, ptr %dxf, align 4
  %f1 = load float, ptr %dxf1, align 4
  %f0d = fpext float %f0 to double
  %f1d = fpext float %f1 to double
  call i32 (ptr, ...) @printf(ptr @.fmt2, double %f0d, double %f1d)

  store float 0.000000e+00, ptr %dxf, align 4
  store float 0.000000e+00, ptr %dxf1, align 4
  call void @test_zext(ptr %xf, ptr %dxf, i64 1)
  %g0 = load float, ptr %dxf, align 4
  %g1 = load float, ptr %dxf1, align 4
  %g0d = fpext float %g0 to double
  %g1d = fpext float %g1 to double
  call i32 (ptr, ...) @printf(ptr @.fmt2, double %g0d, double %g1d)

  store float 0.000000e+00, ptr %dxf, align 4
  store float 0.000000e+00, ptr %dxf1, align 4
  call void @test_select(ptr %xf, ptr %dxf, i1 true, i64 1)
  %h0 = load float, ptr %dxf, align 4
  %h1 = load float, ptr %dxf1, align 4
  %h0d = fpext float %h0 to double
  %h1d = fpext float %h1 to double
  call i32 (ptr, ...) @printf(ptr @.fmt2, double %h0d, double %h1d)

  store float 0.000000e+00, ptr %dxf, align 4
  store float 0.000000e+00, ptr %dxf1, align 4
  call void @test_select(ptr %xf, ptr %dxf, i1 false, i64 1)
  %h2 = load float, ptr %dxf, align 4
  %h3 = load float, ptr %dxf1, align 4
  %h2d = fpext float %h2 to double
  %h3d = fpext float %h3 to double
  call i32 (ptr, ...) @printf(ptr @.fmt2, double %h2d, double %h3d)

  store float 0.000000e+00, ptr %dxf, align 4
  store float 0.000000e+00, ptr %dxf1, align 4
  %dv = call <2 x float> @test_insertelement(ptr %xf, ptr %dxf, <2 x float> <float 5.000000e+00, float 7.000000e+00>, i64 1)
  %i0 = load float, ptr %dxf, align 4
  %i1 = load float, ptr %dxf1, align 4
  %i0d = fpext float %i0 to double
  %i1d = fpext float %i1 to double
  call i32 (ptr, ...) @printf(ptr @.fmt2, double %i0d, double %i1d)
  %dv0 = extractelement <2 x float> %dv, i32 0
  %dv1 = extractelement <2 x float> %dv, i32 1
  %dv0d = fpext float %dv0 to double
  %dv1d = fpext float %dv1 to double
  call i32 (ptr, ...) @printf(ptr @.fmt2, double %dv0d, double %dv1d)

  ret i32 0
}

; CHECK-LABEL: define internal void @diffef_fpext(
; CHECK:   call void @augmented_g_f32(
; CHECK:   %[[D:.+]] = fdiv fast double %differeturn, %sv
; CHECK:   %[[T:.+]] = fptrunc{{.*}} double %[[D]] to float
; CHECK:   call void @diffeg_f32({{.*}}, float %[[T]])

; CHECK-LABEL: define internal void @diffef_fptrunc(
; CHECK:   call void @augmented_g_f64(
; CHECK:   %[[D:.+]] = fdiv fast float %differeturn, %sv
; CHECK:   %[[E:.+]] = fpext{{.*}} float %[[D]] to double
; CHECK:   call void @diffeg_f64({{.*}}, double %[[E]])

; CHECK-LABEL: define internal void @diffef_bitcast(
; CHECK:   call void @augmented_g_f32(
; CHECK:   call void @diffeg_f32({{.*}}, float %differeturn)

; CHECK-LABEL: define internal void @diffef_trunc(
; CHECK:   call void @augmented_g_i64(
; CHECK:   %[[Z:.+]] = zext i32 {{.*}} to i64
; CHECK:   call void @diffeg_i64({{.*}}, i64 %[[Z]])

; CHECK-LABEL: define internal void @diffef_zext(
; CHECK:   call void @augmented_g_i32(
; CHECK:   %[[BC:.+]] = bitcast float %differeturn to i32
; CHECK:   call void @diffeg_i32({{.*}}, i32 %[[BC]])

; CHECK-LABEL: define internal void @diffef_select(
; CHECK:   call void @augmented_g_f32(
; CHECK:   %[[SEL:.+]] = select fast i1 %c, float %differeturn, float 0.000000e+00
; CHECK:   call void @diffeg_f32({{.*}}, float %[[SEL]])

; CHECK-LABEL: define internal { <2 x float> } @diffef_insertelement(
; CHECK:   call void @augmented_g_f32(
; CHECK:   insertelement <2 x float> {{.*}}, float 0.000000e+00, i32 0
; CHECK:   %[[EXT:.+]] = extractelement <2 x float> {{.*}}, i32 0
; CHECK:   call void @diffeg_f32({{.*}}, float %[[EXT]])

; EVAL: 1.00 0.50
; EVAL-NEXT: 1.00 0.50
; EVAL-NEXT: 2.00 1.00
; EVAL-NEXT: 2.00 1.00
; EVAL-NEXT: 2.00 1.00
; EVAL-NEXT: 2.00 1.00
; EVAL-NEXT: 0.00 0.00
; EVAL-NEXT: 2.00 1.00
; EVAL-NEXT: 0.00 1.00
