; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -enzyme-preopt=false -enzyme -mem2reg -sroa -instsimplify -simplifycfg -S | FileCheck %s; fi
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,sroa,instsimplify,%simplifycfg)" -S | FileCheck %s

declare float @xlogy_jlf(float, float)
declare double @xlog1py_jl(double, double)
declare float @xlog1py_jlf(float, float)
declare double @xexpy_jl(double, double)
declare double @xlogx_jl(double)
declare double @logistic_jl(double)
declare double @logaddexp_jl(double, double)
declare double @logsubexp_jl(double, double)
declare [2 x double] @gamma_inc_jl(double, double, i64)
declare [2 x double] @cmplx_kn(double, [2 x double]) readnone nounwind
declare [2 x double] @cmplx_sinpi([2 x double]) readnone nounwind
declare [2 x double] @cmplx_cospi([2 x double]) readnone nounwind
declare [2 x [2 x double]] @cmplx_sincospi([2 x double]) readnone nounwind

declare double @__enzyme_fwddiff_d(...)
declare float @__enzyme_fwddiff_f(...)
declare [2 x double] @__enzyme_fwddiff_d2(...)
declare [2 x [2 x double]] @__enzyme_fwddiff_d22(...)

define float @test_xlogyf(float %x, float %y) {
entry:
  %r = tail call float @xlogy_jlf(float %x, float %y)
  ret float %r
}

define float @d_xlogyf(float %x, float %dx, float %y, float %dy) {
entry:
  %r = call float (...) @__enzyme_fwddiff_f(ptr @test_xlogyf, float %x, float %dx, float %y, float %dy)
  ret float %r
}

define double @test_xlog1py(double %x, double %y) {
entry:
  %r = tail call double @xlog1py_jl(double %x, double %y)
  ret double %r
}

define double @d_xlog1py(double %x, double %dx, double %y, double %dy) {
entry:
  %r = call double (...) @__enzyme_fwddiff_d(ptr @test_xlog1py, double %x, double %dx, double %y, double %dy)
  ret double %r
}

define double @test_xexpy(double %x, double %y) {
entry:
  %r = tail call double @xexpy_jl(double %x, double %y)
  ret double %r
}

define double @d_xexpy(double %x, double %dx, double %y, double %dy) {
entry:
  %r = call double (...) @__enzyme_fwddiff_d(ptr @test_xexpy, double %x, double %dx, double %y, double %dy)
  ret double %r
}

define double @test_xlogx(double %x) {
entry:
  %r = tail call double @xlogx_jl(double %x)
  ret double %r
}

define double @d_xlogx(double %x, double %dx) {
entry:
  %r = call double (...) @__enzyme_fwddiff_d(ptr @test_xlogx, double %x, double %dx)
  ret double %r
}

define double @test_logistic(double %x) {
entry:
  %r = tail call double @logistic_jl(double %x)
  ret double %r
}

define double @d_logistic(double %x, double %dx) {
entry:
  %r = call double (...) @__enzyme_fwddiff_d(ptr @test_logistic, double %x, double %dx)
  ret double %r
}

define double @test_logaddexp(double %x, double %y) {
entry:
  %r = tail call double @logaddexp_jl(double %x, double %y)
  ret double %r
}

define double @d_logaddexp(double %x, double %dx, double %y, double %dy) {
entry:
  %r = call double (...) @__enzyme_fwddiff_d(ptr @test_logaddexp, double %x, double %dx, double %y, double %dy)
  ret double %r
}

define double @test_logsubexp(double %x, double %y) {
entry:
  %r = tail call double @logsubexp_jl(double %x, double %y)
  ret double %r
}

define double @d_logsubexp(double %x, double %dx, double %y, double %dy) {
entry:
  %r = call double (...) @__enzyme_fwddiff_d(ptr @test_logsubexp, double %x, double %dx, double %y, double %dy)
  ret double %r
}

define [2 x double] @test_gamma_inc(double %a, double %x, i64 %ind) {
entry:
  %r = tail call [2 x double] @gamma_inc_jl(double %a, double %x, i64 %ind)
  ret [2 x double] %r
}

define [2 x double] @d_gamma_inc_both(double %a, double %da, double %x, double %dx, i64 %ind) {
entry:
  %r = call [2 x double] (...) @__enzyme_fwddiff_d2(ptr @test_gamma_inc, double %a, double %da, double %x, double %dx, metadata !"enzyme_const", i64 %ind)
  ret [2 x double] %r
}

define [2 x double] @d_gamma_inc_only_x(double %a, double %x, double %dx, i64 %ind) {
entry:
  %r = call [2 x double] (...) @__enzyme_fwddiff_d2(ptr @test_gamma_inc, metadata !"enzyme_const", double %a, double %x, double %dx, metadata !"enzyme_const", i64 %ind)
  ret [2 x double] %r
}

define [2 x double] @test_kn(double %n, [2 x double] %z) {
entry:
  %r = call [2 x double] @cmplx_kn(double %n, [2 x double] %z)
  ret [2 x double] %r
}

define [2 x double] @d_kn(double %n, [2 x double] %z, [2 x double] %dz) {
entry:
  %r = call [2 x double] (...) @__enzyme_fwddiff_d2(ptr @test_kn, metadata !"enzyme_const", double %n, [2 x double] %z, [2 x double] %dz)
  ret [2 x double] %r
}

define [2 x double] @test_sinpi([2 x double] %z) {
entry:
  %r = call [2 x double] @cmplx_sinpi([2 x double] %z)
  ret [2 x double] %r
}

define [2 x double] @d_sinpi([2 x double] %z, [2 x double] %dz) {
entry:
  %r = call [2 x double] (...) @__enzyme_fwddiff_d2(ptr @test_sinpi, [2 x double] %z, [2 x double] %dz)
  ret [2 x double] %r
}

define [2 x [2 x double]] @test_sincospi([2 x double] %z) {
entry:
  %r = call [2 x [2 x double]] @cmplx_sincospi([2 x double] %z)
  ret [2 x [2 x double]] %r
}

define [2 x [2 x double]] @d_sincospi([2 x double] %z, [2 x double] %dz) {
entry:
  %r = call [2 x [2 x double]] (...) @__enzyme_fwddiff_d22(ptr @test_sincospi, [2 x double] %z, [2 x double] %dz)
  ret [2 x [2 x double]] %r
}

; CHECK: define internal float @fwddiffetest_xlogyf(float %x, float %"x'", float %y, float %"y'")
; CHECK: call fast float @llvm.log.f32(float %y)
; CHECK: select fast i1
; CHECK: ret float

; CHECK: define internal double @fwddiffetest_xlog1py(double %x, double %"x'", double %y, double %"y'")
; CHECK: call fast double @log1p(double %y)
; CHECK: fadd fast double %y, 1.000000e+00
; CHECK: select fast i1
; CHECK: ret double

; CHECK: define internal double @fwddiffetest_xexpy(double %x, double %"x'", double %y, double %"y'")
; CHECK: call fast double @llvm.exp.f64(double %y)
; CHECK: call fast double @xexpy_jl(double %x, double %y)
; CHECK: ret double

; CHECK: define internal double @fwddiffetest_xlogx(double %x, double %"x'")
; CHECK: call fast double @llvm.log.f64(double %x)
; CHECK: fadd fast double %[[L:.+]], 1.000000e+00
; CHECK: ret double

; CHECK: define internal double @fwddiffetest_logistic(double %x, double %"x'")
; CHECK: call fast double @logistic_jl(double %x)
; CHECK: fneg fast double %x
; CHECK: call fast double @logistic_jl(double
; CHECK: ret double

; CHECK: define internal double @fwddiffetest_logaddexp(double %x, double %"x'", double %y, double %"y'")
; CHECK: call fast double @logaddexp_jl(double %x, double %y)
; CHECK: call fast double @llvm.exp.f64(double
; CHECK: ret double

; CHECK: define internal double @fwddiffetest_logsubexp(double %x, double %"x'", double %y, double %"y'")
; CHECK: fcmp fast ole double %y, %x
; CHECK: call fast double @logsubexp_jl(double %x, double %y)
; CHECK: select fast i1
; CHECK: ret double

; CHECK: define internal [2 x double] @fwddiffetest_gamma_inc(double %a, double %"a'", double %x, double %"x'", i64 %ind)
; CHECK: call fast double @gamma_inc_da(double %a, double %x)
; CHECK-NOT: @gamma_inc_da
; CHECK: call fast double @gamma_inc_dx(double %a, double %x)
; CHECK-NOT: @gamma_inc_dx
; CHECK: ret [2 x double]

; CHECK: define internal [2 x double] @fwddiffetest_gamma_inc.1(double %a, double %x, double %"x'", i64 %ind)
; CHECK-NOT: @gamma_inc_da
; CHECK: call fast double @gamma_inc_dx(double %a, double %x)
; CHECK-NOT: @gamma_inc_da
; CHECK: ret [2 x double]

; CHECK: define internal [2 x double] @fwddiffetest_kn(double %n, [2 x double] %z, [2 x double] %"z'")
; CHECK: fsub fast double %n, 1.000000e+00
; CHECK: call fast [2 x double] @cmplx_kn(double
; CHECK: fadd fast double %n, 1.000000e+00
; CHECK: call fast [2 x double] @cmplx_kn(double
; CHECK: ret [2 x double]

; CHECK: define internal [2 x double] @fwddiffetest_sinpi([2 x double] %z, [2 x double] %"z'")
; CHECK: fadd fast double %[[ZRE:.+]], 5.000000e-01
; CHECK: call fast [2 x double] @cmplx_sinpi([2 x double]
; CHECK: ret [2 x double]

; CHECK: define internal [2 x [2 x double]] @fwddiffetest_sincospi([2 x double] %z, [2 x double] %"z'")
; CHECK: %[[SC:.+]] = call fast [2 x [2 x double]] @cmplx_sincospi([2 x double] %z)
; CHECK: extractvalue [2 x [2 x double]] %[[SC]], 1
; CHECK: extractvalue [2 x [2 x double]] %[[SC]], 0
; CHECK: ret [2 x [2 x double]]
