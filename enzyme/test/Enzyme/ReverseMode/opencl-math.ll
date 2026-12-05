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
; CHECK-NEXT:   %[[i0:.+]] = fcmp fast ueq double %x0, 0.000000e+00
; CHECK-NEXT:   %[[i1:.+]] = call fast double @_Z4sqrtd(double %x0)
; CHECK-NEXT:   %[[i2:.+]] = fmul fast double 2.000000e+00, %[[i1]]
; CHECK-NEXT:   %[[i3:.+]] = fdiv fast double %differeturn, %[[i2]]
; CHECK-NEXT:   %[[i4:.+]] = select fast i1 %[[i0]], double 0.000000e+00, double %[[i3]]
; CHECK-NEXT:   %[[i5:.+]] = insertvalue { double } undef, double %[[i4]], 0
; CHECK-NEXT:   ret { double } %[[i5]]
; CHECK-NEXT: }

; CHECK: define internal { float } @diffef_fabs_f(float %x0, float %differeturn)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[i0:.+]] = fcmp fast olt float %x0, 0.000000e+00
; CHECK-NEXT:   %[[i1:.+]] = select fast i1 %[[i0]], float -1.000000e+00, float 1.000000e+00
; CHECK-NEXT:   %[[i2:.+]] = fmul fast float %differeturn, %[[i1]]
; CHECK-NEXT:   %[[i3:.+]] = insertvalue { float } undef, float %[[i2]], 0
; CHECK-NEXT:   ret { float } %[[i3]]
; CHECK-NEXT: }

; CHECK: define internal { half } @diffef_sin_Dh(half %x0, half %differeturn)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[i0:.+]] = call fast half @llvm.cos.f16(half %x0)
; CHECK-NEXT:   %[[i1:.+]] = fmul fast half %differeturn, %[[i0]]
; CHECK-NEXT:   %[[i2:.+]] = insertvalue { half } undef, half %[[i1]], 0
; CHECK-NEXT:   ret { half } %[[i2]]
; CHECK-NEXT: }

; CHECK: define internal { double } @diffef_tanh_d(double %x0, double %differeturn)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[i0:.+]] = call fast double @_Z4tanhd(double %x0)
; CHECK-NEXT:   %[[i1:.+]] = fmul fast double %[[i0]], %[[i0]]
; CHECK-NEXT:   %[[i2:.+]] = fsub fast double 1.000000e+00, %[[i1]]
; CHECK-NEXT:   %[[i3:.+]] = fmul fast double %differeturn, %[[i2]]
; CHECK-NEXT:   %[[i4:.+]] = insertvalue { double } undef, double %[[i3]], 0
; CHECK-NEXT:   ret { double } %[[i4]]
; CHECK-NEXT: }

; CHECK: define internal { double } @diffef_sinh_d(double %x0, double %differeturn)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[i0:.+]] = call fast double @_Z4coshd(double %x0)
; CHECK-NEXT:   %[[i1:.+]] = fmul fast double %differeturn, %[[i0]]
; CHECK-NEXT:   %[[i2:.+]] = insertvalue { double } undef, double %[[i1]], 0
; CHECK-NEXT:   ret { double } %[[i2]]
; CHECK-NEXT: }

; CHECK: define internal { float } @diffef_cosh_f(float %x0, float %differeturn)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[i0:.+]] = call fast float @_Z4sinhf(float %x0)
; CHECK-NEXT:   %[[i1:.+]] = fmul fast float %differeturn, %[[i0]]
; CHECK-NEXT:   %[[i2:.+]] = insertvalue { float } undef, float %[[i1]], 0
; CHECK-NEXT:   ret { float } %[[i2]]
; CHECK-NEXT: }

; CHECK: define internal { half } @diffef_sinh_Dh(half %x0, half %differeturn)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[i0:.+]] = call fast half @_Z4coshDh(half %x0)
; CHECK-NEXT:   %[[i1:.+]] = fmul fast half %differeturn, %[[i0]]
; CHECK-NEXT:   %[[i2:.+]] = insertvalue { half } undef, half %[[i1]], 0
; CHECK-NEXT:   ret { half } %[[i2]]
; CHECK-NEXT: }

; CHECK: define internal { float, float } @diffef_pow_f(float %x0, float %x1, float %differeturn)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[i0:.+]] = fsub fast float %x1, 1.000000e+00
; CHECK-NEXT:   %[[i1:.+]] = call fast float @_Z3powff(float %x0, float %[[i0]])
; CHECK-NEXT:   %[[i2:.+]] = fmul fast float %x1, %[[i1]]
; CHECK-NEXT:   %[[i3:.+]] = fmul fast float %differeturn, %[[i2]]
; CHECK-NEXT:   %[[i4:.+]] = fcmp fast oeq float %x0, 0.000000e+00
; CHECK-NEXT:   %[[i5:.+]] = call fast float @_Z3powff(float %x0, float %x1)
; CHECK-NEXT:   %[[i6:.+]] = call fast float @llvm.log.f32(float %x0)
; CHECK-NEXT:   %[[i7:.+]] = fmul fast float %[[i5]], %[[i6]]
; CHECK-NEXT:   %[[i8:.+]] = select fast i1 %[[i4]], float 0.000000e+00, float %[[i7]]
; CHECK-NEXT:   %[[i9:.+]] = fmul fast float %differeturn, %[[i8]]
; CHECK-NEXT:   %[[i10:.+]] = insertvalue { float, float } undef, float %[[i3]], 0
; CHECK-NEXT:   %[[i11:.+]] = insertvalue { float, float } %[[i10]], float %[[i9]], 1
; CHECK-NEXT:   ret { float, float } %[[i11]]
; CHECK-NEXT: }
