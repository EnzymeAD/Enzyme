; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme,function(mem2reg,instsimplify,%simplifycfg)" -enzyme-preopt=false -S | FileCheck %s; fi

; OpenCL (SPIR-V) math built-ins, declared with the Itanium mangling of their
; OpenCL C signature: f = float, d = double, Dh = half.

declare double @_Z4sqrtd(double)
declare float @_Z4fabsf(float)
declare half @_Z3sinDh(half)
declare double @_Z4tanhd(double)
declare double @_Z4sinhd(double)
declare float @_Z4coshf(float)
declare half @_Z4sinhDh(half)
declare float @_Z3powff(float, float)
declare double @__enzyme_autodiff.d(...)
declare float @__enzyme_autodiff.f(...)
declare half @__enzyme_autodiff.Dh(...)
declare { float, float } @__enzyme_autodiff.s2f(...)

define double @f_sqrt_d(double %x0) {
entry:
  %r = call double @_Z4sqrtd(double %x0)
  ret double %r
}

define double @df_sqrt_d(double %x0) {
entry:
  %r = call double (...) @__enzyme_autodiff.d(ptr @f_sqrt_d, double %x0)
  ret double %r
}

define float @f_fabs_f(float %x0) {
entry:
  %r = call float @_Z4fabsf(float %x0)
  ret float %r
}

define float @df_fabs_f(float %x0) {
entry:
  %r = call float (...) @__enzyme_autodiff.f(ptr @f_fabs_f, float %x0)
  ret float %r
}

define half @f_sin_Dh(half %x0) {
entry:
  %r = call half @_Z3sinDh(half %x0)
  ret half %r
}

define half @df_sin_Dh(half %x0) {
entry:
  %r = call half (...) @__enzyme_autodiff.Dh(ptr @f_sin_Dh, half %x0)
  ret half %r
}

define double @f_tanh_d(double %x0) {
entry:
  %r = call double @_Z4tanhd(double %x0)
  ret double %r
}

define double @df_tanh_d(double %x0) {
entry:
  %r = call double (...) @__enzyme_autodiff.d(ptr @f_tanh_d, double %x0)
  ret double %r
}

define double @f_sinh_d(double %x0) {
entry:
  %r = call double @_Z4sinhd(double %x0)
  ret double %r
}

define double @df_sinh_d(double %x0) {
entry:
  %r = call double (...) @__enzyme_autodiff.d(ptr @f_sinh_d, double %x0)
  ret double %r
}

define float @f_cosh_f(float %x0) {
entry:
  %r = call float @_Z4coshf(float %x0)
  ret float %r
}

define float @df_cosh_f(float %x0) {
entry:
  %r = call float (...) @__enzyme_autodiff.f(ptr @f_cosh_f, float %x0)
  ret float %r
}

define half @f_sinh_Dh(half %x0) {
entry:
  %r = call half @_Z4sinhDh(half %x0)
  ret half %r
}

define half @df_sinh_Dh(half %x0) {
entry:
  %r = call half (...) @__enzyme_autodiff.Dh(ptr @f_sinh_Dh, half %x0)
  ret half %r
}

define float @f_pow_f(float %x0, float %x1) {
entry:
  %r = call float @_Z3powff(float %x0, float %x1)
  ret float %r
}

define { float, float } @df_pow_f(float %x0, float %x1) {
entry:
  %r = call { float, float } (...) @__enzyme_autodiff.s2f(ptr @f_pow_f, float %x0, float %x1)
  ret { float, float } %r
}

; CHECK: define internal { double } @diffef_sqrt_d(double %x0, double %differeturn)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %0 = fcmp fast ueq double %x0, 0.000000e+00
; CHECK-NEXT:   %1 = call fast double @_Z4sqrtd(double %x0)
; CHECK-NEXT:   %2 = fmul fast double 2.000000e+00, %1
; CHECK-NEXT:   %3 = fdiv fast double %differeturn, %2
; CHECK-NEXT:   %4 = select fast i1 %0, double 0.000000e+00, double %3
; CHECK-NEXT:   %5 = insertvalue { double } undef, double %4, 0
; CHECK-NEXT:   ret { double } %5
; CHECK-NEXT: }

; CHECK: define internal { float } @diffef_fabs_f(float %x0, float %differeturn)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %0 = fcmp fast olt float %x0, 0.000000e+00
; CHECK-NEXT:   %1 = select fast i1 %0, float -1.000000e+00, float 1.000000e+00
; CHECK-NEXT:   %2 = fmul fast float %differeturn, %1
; CHECK-NEXT:   %3 = insertvalue { float } undef, float %2, 0
; CHECK-NEXT:   ret { float } %3
; CHECK-NEXT: }

; CHECK: define internal { half } @diffef_sin_Dh(half %x0, half %differeturn)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %0 = call fast half @llvm.cos.f16(half %x0)
; CHECK-NEXT:   %1 = fmul fast half %differeturn, %0
; CHECK-NEXT:   %2 = insertvalue { half } undef, half %1, 0
; CHECK-NEXT:   ret { half } %2
; CHECK-NEXT: }

; CHECK: define internal { double } @diffef_tanh_d(double %x0, double %differeturn)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %0 = call fast double @_Z4tanhd(double %x0)
; CHECK-NEXT:   %1 = fmul fast double %0, %0
; CHECK-NEXT:   %2 = fsub fast double 1.000000e+00, %1
; CHECK-NEXT:   %3 = fmul fast double %differeturn, %2
; CHECK-NEXT:   %4 = insertvalue { double } undef, double %3, 0
; CHECK-NEXT:   ret { double } %4
; CHECK-NEXT: }

; CHECK: define internal { double } @diffef_sinh_d(double %x0, double %differeturn)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %0 = call fast double @_Z4coshd(double %x0)
; CHECK-NEXT:   %1 = fmul fast double %differeturn, %0
; CHECK-NEXT:   %2 = insertvalue { double } undef, double %1, 0
; CHECK-NEXT:   ret { double } %2
; CHECK-NEXT: }

; CHECK: define internal { float } @diffef_cosh_f(float %x0, float %differeturn)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %0 = call fast float @_Z4sinhf(float %x0)
; CHECK-NEXT:   %1 = fmul fast float %differeturn, %0
; CHECK-NEXT:   %2 = insertvalue { float } undef, float %1, 0
; CHECK-NEXT:   ret { float } %2
; CHECK-NEXT: }

; CHECK: define internal { half } @diffef_sinh_Dh(half %x0, half %differeturn)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %0 = call fast half @_Z4coshDh(half %x0)
; CHECK-NEXT:   %1 = fmul fast half %differeturn, %0
; CHECK-NEXT:   %2 = insertvalue { half } undef, half %1, 0
; CHECK-NEXT:   ret { half } %2
; CHECK-NEXT: }

; CHECK: define internal { float, float } @diffef_pow_f(float %x0, float %x1, float %differeturn)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %0 = fsub fast float %x1, 1.000000e+00
; CHECK-NEXT:   %1 = call fast float @_Z3powff(float %x0, float %0)
; CHECK-NEXT:   %2 = fmul fast float %x1, %1
; CHECK-NEXT:   %3 = fmul fast float %differeturn, %2
; CHECK-NEXT:   %4 = fcmp fast oeq float %x0, 0.000000e+00
; CHECK-NEXT:   %5 = call fast float @_Z3powff(float %x0, float %x1)
; CHECK-NEXT:   %6 = call fast float @llvm.log.f32(float %x0)
; CHECK-NEXT:   %7 = fmul fast float %5, %6
; CHECK-NEXT:   %8 = select fast i1 %4, float 0.000000e+00, float %7
; CHECK-NEXT:   %9 = fmul fast float %differeturn, %8
; CHECK-NEXT:   %10 = insertvalue { float, float } undef, float %3, 0
; CHECK-NEXT:   %11 = insertvalue { float, float } %10, float %9, 1
; CHECK-NEXT:   ret { float, float } %11
; CHECK-NEXT: }
