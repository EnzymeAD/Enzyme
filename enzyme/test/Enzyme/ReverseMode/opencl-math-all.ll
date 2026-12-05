; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme,function(mem2reg,instsimplify,%simplifycfg)" -enzyme-preopt=false -S | FileCheck %s; fi

; Every OpenCL (SPIR-V) math built-in that PreserveNVVM maps to a libm name has a
; derivative: without one, Enzyme fails with "No reverse pass found".

declare double @_Z4acosd(double)
declare double @_Z5acoshd(double)
declare double @_Z4asind(double)
declare double @_Z5asinhd(double)
declare double @_Z4atand(double)
declare double @_Z5atanhd(double)
declare double @_Z4cbrtd(double)
declare double @_Z4ceild(double)
declare double @_Z3cosd(double)
declare double @_Z4coshd(double)
declare double @_Z5cospid(double)
declare double @_Z3erfd(double)
declare double @_Z4erfcd(double)
declare double @_Z3expd(double)
declare double @_Z4exp2d(double)
declare double @_Z5exp10d(double)
declare double @_Z5expm1d(double)
declare double @_Z4fabsd(double)
declare double @_Z5floord(double)
declare double @_Z3logd(double)
declare double @_Z4log2d(double)
declare double @_Z5log10d(double)
declare double @_Z5log1pd(double)
declare double @_Z4logbd(double)
declare double @_Z4rintd(double)
declare double @_Z5roundd(double)
declare double @_Z5rsqrtd(double)
declare double @_Z3sind(double)
declare double @_Z4sinhd(double)
declare double @_Z5sinpid(double)
declare double @_Z4sqrtd(double)
declare double @_Z3tand(double)
declare double @_Z4tanhd(double)
declare double @_Z5truncd(double)
declare double @_Z5atan2dd(double, double)
declare double @_Z8copysigndd(double, double)
declare double @_Z4fdimdd(double, double)
declare double @_Z4fmaxdd(double, double)
declare double @_Z4fmindd(double, double)
declare double @_Z4fmoddd(double, double)
declare double @_Z5hypotdd(double, double)
declare double @_Z3powdd(double, double)
declare double @_Z9remainderdd(double, double)
declare double @_Z3fmaddd(double, double, double)
declare double @__enzyme_autodiff.d(...)
declare { double, double, double } @__enzyme_autodiff.s3d(...)
declare { double, double } @__enzyme_autodiff.s2d(...)

define double @f_acos_d(double %x0) {
entry:
  %r = call double @_Z4acosd(double %x0)
  ret double %r
}

define double @df_acos_d(double %x0) {
entry:
  %r = call double (...) @__enzyme_autodiff.d(ptr @f_acos_d, double %x0)
  ret double %r
}

define double @f_acosh_d(double %x0) {
entry:
  %r = call double @_Z5acoshd(double %x0)
  ret double %r
}

define double @df_acosh_d(double %x0) {
entry:
  %r = call double (...) @__enzyme_autodiff.d(ptr @f_acosh_d, double %x0)
  ret double %r
}

define double @f_asin_d(double %x0) {
entry:
  %r = call double @_Z4asind(double %x0)
  ret double %r
}

define double @df_asin_d(double %x0) {
entry:
  %r = call double (...) @__enzyme_autodiff.d(ptr @f_asin_d, double %x0)
  ret double %r
}

define double @f_asinh_d(double %x0) {
entry:
  %r = call double @_Z5asinhd(double %x0)
  ret double %r
}

define double @df_asinh_d(double %x0) {
entry:
  %r = call double (...) @__enzyme_autodiff.d(ptr @f_asinh_d, double %x0)
  ret double %r
}

define double @f_atan_d(double %x0) {
entry:
  %r = call double @_Z4atand(double %x0)
  ret double %r
}

define double @df_atan_d(double %x0) {
entry:
  %r = call double (...) @__enzyme_autodiff.d(ptr @f_atan_d, double %x0)
  ret double %r
}

define double @f_atanh_d(double %x0) {
entry:
  %r = call double @_Z5atanhd(double %x0)
  ret double %r
}

define double @df_atanh_d(double %x0) {
entry:
  %r = call double (...) @__enzyme_autodiff.d(ptr @f_atanh_d, double %x0)
  ret double %r
}

define double @f_cbrt_d(double %x0) {
entry:
  %r = call double @_Z4cbrtd(double %x0)
  ret double %r
}

define double @df_cbrt_d(double %x0) {
entry:
  %r = call double (...) @__enzyme_autodiff.d(ptr @f_cbrt_d, double %x0)
  ret double %r
}

define double @f_ceil_d(double %x0) {
entry:
  %r = call double @_Z4ceild(double %x0)
  ret double %r
}

define double @df_ceil_d(double %x0) {
entry:
  %r = call double (...) @__enzyme_autodiff.d(ptr @f_ceil_d, double %x0)
  ret double %r
}

define double @f_cos_d(double %x0) {
entry:
  %r = call double @_Z3cosd(double %x0)
  ret double %r
}

define double @df_cos_d(double %x0) {
entry:
  %r = call double (...) @__enzyme_autodiff.d(ptr @f_cos_d, double %x0)
  ret double %r
}

define double @f_cosh_d(double %x0) {
entry:
  %r = call double @_Z4coshd(double %x0)
  ret double %r
}

define double @df_cosh_d(double %x0) {
entry:
  %r = call double (...) @__enzyme_autodiff.d(ptr @f_cosh_d, double %x0)
  ret double %r
}

define double @f_cospi_d(double %x0) {
entry:
  %r = call double @_Z5cospid(double %x0)
  ret double %r
}

define double @df_cospi_d(double %x0) {
entry:
  %r = call double (...) @__enzyme_autodiff.d(ptr @f_cospi_d, double %x0)
  ret double %r
}

define double @f_erf_d(double %x0) {
entry:
  %r = call double @_Z3erfd(double %x0)
  ret double %r
}

define double @df_erf_d(double %x0) {
entry:
  %r = call double (...) @__enzyme_autodiff.d(ptr @f_erf_d, double %x0)
  ret double %r
}

define double @f_erfc_d(double %x0) {
entry:
  %r = call double @_Z4erfcd(double %x0)
  ret double %r
}

define double @df_erfc_d(double %x0) {
entry:
  %r = call double (...) @__enzyme_autodiff.d(ptr @f_erfc_d, double %x0)
  ret double %r
}

define double @f_exp_d(double %x0) {
entry:
  %r = call double @_Z3expd(double %x0)
  ret double %r
}

define double @df_exp_d(double %x0) {
entry:
  %r = call double (...) @__enzyme_autodiff.d(ptr @f_exp_d, double %x0)
  ret double %r
}

define double @f_exp2_d(double %x0) {
entry:
  %r = call double @_Z4exp2d(double %x0)
  ret double %r
}

define double @df_exp2_d(double %x0) {
entry:
  %r = call double (...) @__enzyme_autodiff.d(ptr @f_exp2_d, double %x0)
  ret double %r
}

define double @f_exp10_d(double %x0) {
entry:
  %r = call double @_Z5exp10d(double %x0)
  ret double %r
}

define double @df_exp10_d(double %x0) {
entry:
  %r = call double (...) @__enzyme_autodiff.d(ptr @f_exp10_d, double %x0)
  ret double %r
}

define double @f_expm1_d(double %x0) {
entry:
  %r = call double @_Z5expm1d(double %x0)
  ret double %r
}

define double @df_expm1_d(double %x0) {
entry:
  %r = call double (...) @__enzyme_autodiff.d(ptr @f_expm1_d, double %x0)
  ret double %r
}

define double @f_fabs_d(double %x0) {
entry:
  %r = call double @_Z4fabsd(double %x0)
  ret double %r
}

define double @df_fabs_d(double %x0) {
entry:
  %r = call double (...) @__enzyme_autodiff.d(ptr @f_fabs_d, double %x0)
  ret double %r
}

define double @f_floor_d(double %x0) {
entry:
  %r = call double @_Z5floord(double %x0)
  ret double %r
}

define double @df_floor_d(double %x0) {
entry:
  %r = call double (...) @__enzyme_autodiff.d(ptr @f_floor_d, double %x0)
  ret double %r
}

define double @f_log_d(double %x0) {
entry:
  %r = call double @_Z3logd(double %x0)
  ret double %r
}

define double @df_log_d(double %x0) {
entry:
  %r = call double (...) @__enzyme_autodiff.d(ptr @f_log_d, double %x0)
  ret double %r
}

define double @f_log2_d(double %x0) {
entry:
  %r = call double @_Z4log2d(double %x0)
  ret double %r
}

define double @df_log2_d(double %x0) {
entry:
  %r = call double (...) @__enzyme_autodiff.d(ptr @f_log2_d, double %x0)
  ret double %r
}

define double @f_log10_d(double %x0) {
entry:
  %r = call double @_Z5log10d(double %x0)
  ret double %r
}

define double @df_log10_d(double %x0) {
entry:
  %r = call double (...) @__enzyme_autodiff.d(ptr @f_log10_d, double %x0)
  ret double %r
}

define double @f_log1p_d(double %x0) {
entry:
  %r = call double @_Z5log1pd(double %x0)
  ret double %r
}

define double @df_log1p_d(double %x0) {
entry:
  %r = call double (...) @__enzyme_autodiff.d(ptr @f_log1p_d, double %x0)
  ret double %r
}

define double @f_logb_d(double %x0) {
entry:
  %r = call double @_Z4logbd(double %x0)
  ret double %r
}

define double @df_logb_d(double %x0) {
entry:
  %r = call double (...) @__enzyme_autodiff.d(ptr @f_logb_d, double %x0)
  ret double %r
}

define double @f_rint_d(double %x0) {
entry:
  %r = call double @_Z4rintd(double %x0)
  ret double %r
}

define double @df_rint_d(double %x0) {
entry:
  %r = call double (...) @__enzyme_autodiff.d(ptr @f_rint_d, double %x0)
  ret double %r
}

define double @f_round_d(double %x0) {
entry:
  %r = call double @_Z5roundd(double %x0)
  ret double %r
}

define double @df_round_d(double %x0) {
entry:
  %r = call double (...) @__enzyme_autodiff.d(ptr @f_round_d, double %x0)
  ret double %r
}

define double @f_rsqrt_d(double %x0) {
entry:
  %r = call double @_Z5rsqrtd(double %x0)
  ret double %r
}

define double @df_rsqrt_d(double %x0) {
entry:
  %r = call double (...) @__enzyme_autodiff.d(ptr @f_rsqrt_d, double %x0)
  ret double %r
}

define double @f_sin_d(double %x0) {
entry:
  %r = call double @_Z3sind(double %x0)
  ret double %r
}

define double @df_sin_d(double %x0) {
entry:
  %r = call double (...) @__enzyme_autodiff.d(ptr @f_sin_d, double %x0)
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

define double @f_sinpi_d(double %x0) {
entry:
  %r = call double @_Z5sinpid(double %x0)
  ret double %r
}

define double @df_sinpi_d(double %x0) {
entry:
  %r = call double (...) @__enzyme_autodiff.d(ptr @f_sinpi_d, double %x0)
  ret double %r
}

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

define double @f_tan_d(double %x0) {
entry:
  %r = call double @_Z3tand(double %x0)
  ret double %r
}

define double @df_tan_d(double %x0) {
entry:
  %r = call double (...) @__enzyme_autodiff.d(ptr @f_tan_d, double %x0)
  ret double %r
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

define double @f_trunc_d(double %x0) {
entry:
  %r = call double @_Z5truncd(double %x0)
  ret double %r
}

define double @df_trunc_d(double %x0) {
entry:
  %r = call double (...) @__enzyme_autodiff.d(ptr @f_trunc_d, double %x0)
  ret double %r
}

define double @f_atan2_d(double %x0, double %x1) {
entry:
  %r = call double @_Z5atan2dd(double %x0, double %x1)
  ret double %r
}

define { double, double } @df_atan2_d(double %x0, double %x1) {
entry:
  %r = call { double, double } (...) @__enzyme_autodiff.s2d(ptr @f_atan2_d, double %x0, double %x1)
  ret { double, double } %r
}

define double @f_copysign_d(double %x0, double %x1) {
entry:
  %r = call double @_Z8copysigndd(double %x0, double %x1)
  ret double %r
}

define { double, double } @df_copysign_d(double %x0, double %x1) {
entry:
  %r = call { double, double } (...) @__enzyme_autodiff.s2d(ptr @f_copysign_d, double %x0, double %x1)
  ret { double, double } %r
}

define double @f_fdim_d(double %x0, double %x1) {
entry:
  %r = call double @_Z4fdimdd(double %x0, double %x1)
  ret double %r
}

define { double, double } @df_fdim_d(double %x0, double %x1) {
entry:
  %r = call { double, double } (...) @__enzyme_autodiff.s2d(ptr @f_fdim_d, double %x0, double %x1)
  ret { double, double } %r
}

define double @f_fmax_d(double %x0, double %x1) {
entry:
  %r = call double @_Z4fmaxdd(double %x0, double %x1)
  ret double %r
}

define { double, double } @df_fmax_d(double %x0, double %x1) {
entry:
  %r = call { double, double } (...) @__enzyme_autodiff.s2d(ptr @f_fmax_d, double %x0, double %x1)
  ret { double, double } %r
}

define double @f_fmin_d(double %x0, double %x1) {
entry:
  %r = call double @_Z4fmindd(double %x0, double %x1)
  ret double %r
}

define { double, double } @df_fmin_d(double %x0, double %x1) {
entry:
  %r = call { double, double } (...) @__enzyme_autodiff.s2d(ptr @f_fmin_d, double %x0, double %x1)
  ret { double, double } %r
}

define double @f_fmod_d(double %x0, double %x1) {
entry:
  %r = call double @_Z4fmoddd(double %x0, double %x1)
  ret double %r
}

define { double, double } @df_fmod_d(double %x0, double %x1) {
entry:
  %r = call { double, double } (...) @__enzyme_autodiff.s2d(ptr @f_fmod_d, double %x0, double %x1)
  ret { double, double } %r
}

define double @f_hypot_d(double %x0, double %x1) {
entry:
  %r = call double @_Z5hypotdd(double %x0, double %x1)
  ret double %r
}

define { double, double } @df_hypot_d(double %x0, double %x1) {
entry:
  %r = call { double, double } (...) @__enzyme_autodiff.s2d(ptr @f_hypot_d, double %x0, double %x1)
  ret { double, double } %r
}

define double @f_pow_d(double %x0, double %x1) {
entry:
  %r = call double @_Z3powdd(double %x0, double %x1)
  ret double %r
}

define { double, double } @df_pow_d(double %x0, double %x1) {
entry:
  %r = call { double, double } (...) @__enzyme_autodiff.s2d(ptr @f_pow_d, double %x0, double %x1)
  ret { double, double } %r
}

define double @f_remainder_d(double %x0, double %x1) {
entry:
  %r = call double @_Z9remainderdd(double %x0, double %x1)
  ret double %r
}

define { double, double } @df_remainder_d(double %x0, double %x1) {
entry:
  %r = call { double, double } (...) @__enzyme_autodiff.s2d(ptr @f_remainder_d, double %x0, double %x1)
  ret { double, double } %r
}

define double @f_fma_d(double %x0, double %x1, double %x2) {
entry:
  %r = call double @_Z3fmaddd(double %x0, double %x1, double %x2)
  ret double %r
}

define { double, double, double } @df_fma_d(double %x0, double %x1, double %x2) {
entry:
  %r = call { double, double, double } (...) @__enzyme_autodiff.s3d(ptr @f_fma_d, double %x0, double %x1, double %x2)
  ret { double, double, double } %r
}

; CHECK-DAG: define internal {{.*}} @diffef_acos_d(
; CHECK-DAG: define internal {{.*}} @diffef_acosh_d(
; CHECK-DAG: define internal {{.*}} @diffef_asin_d(
; CHECK-DAG: define internal {{.*}} @diffef_asinh_d(
; CHECK-DAG: define internal {{.*}} @diffef_atan_d(
; CHECK-DAG: define internal {{.*}} @diffef_atanh_d(
; CHECK-DAG: define internal {{.*}} @diffef_cbrt_d(
; CHECK-DAG: define internal {{.*}} @diffef_ceil_d(
; CHECK-DAG: define internal {{.*}} @diffef_cos_d(
; CHECK-DAG: define internal {{.*}} @diffef_cosh_d(
; CHECK-DAG: define internal {{.*}} @diffef_cospi_d(
; CHECK-DAG: define internal {{.*}} @diffef_erf_d(
; CHECK-DAG: define internal {{.*}} @diffef_erfc_d(
; CHECK-DAG: define internal {{.*}} @diffef_exp_d(
; CHECK-DAG: define internal {{.*}} @diffef_exp2_d(
; CHECK-DAG: define internal {{.*}} @diffef_exp10_d(
; CHECK-DAG: define internal {{.*}} @diffef_expm1_d(
; CHECK-DAG: define internal {{.*}} @diffef_fabs_d(
; CHECK-DAG: define internal {{.*}} @diffef_floor_d(
; CHECK-DAG: define internal {{.*}} @diffef_log_d(
; CHECK-DAG: define internal {{.*}} @diffef_log2_d(
; CHECK-DAG: define internal {{.*}} @diffef_log10_d(
; CHECK-DAG: define internal {{.*}} @diffef_log1p_d(
; CHECK-DAG: define internal {{.*}} @diffef_logb_d(
; CHECK-DAG: define internal {{.*}} @diffef_rint_d(
; CHECK-DAG: define internal {{.*}} @diffef_round_d(
; CHECK-DAG: define internal {{.*}} @diffef_rsqrt_d(
; CHECK-DAG: define internal {{.*}} @diffef_sin_d(
; CHECK-DAG: define internal {{.*}} @diffef_sinh_d(
; CHECK-DAG: define internal {{.*}} @diffef_sinpi_d(
; CHECK-DAG: define internal {{.*}} @diffef_sqrt_d(
; CHECK-DAG: define internal {{.*}} @diffef_tan_d(
; CHECK-DAG: define internal {{.*}} @diffef_tanh_d(
; CHECK-DAG: define internal {{.*}} @diffef_trunc_d(
; CHECK-DAG: define internal {{.*}} @diffef_atan2_d(
; CHECK-DAG: define internal {{.*}} @diffef_copysign_d(
; CHECK-DAG: define internal {{.*}} @diffef_fdim_d(
; CHECK-DAG: define internal {{.*}} @diffef_fmax_d(
; CHECK-DAG: define internal {{.*}} @diffef_fmin_d(
; CHECK-DAG: define internal {{.*}} @diffef_fmod_d(
; CHECK-DAG: define internal {{.*}} @diffef_hypot_d(
; CHECK-DAG: define internal {{.*}} @diffef_pow_d(
; CHECK-DAG: define internal {{.*}} @diffef_remainder_d(
; CHECK-DAG: define internal {{.*}} @diffef_fma_d(
