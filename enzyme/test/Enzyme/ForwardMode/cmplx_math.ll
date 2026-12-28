; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -enzyme-preopt=false -enzyme -mem2reg -instsimplify -simplifycfg -S | FileCheck %s; fi
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s

declare [2 x double] @cmplx_exp([2 x double]) readnone nounwind
declare [2 x float] @cmplx_expf([2 x float]) readnone nounwind
declare [2 x double] @cmplx_sin([2 x double]) readnone nounwind
declare [2 x float] @cmplx_sinf([2 x float]) readnone nounwind
declare [2 x [2 x double]] @cmplx_sincospi([2 x double]) readnone nounwind
declare [2 x double] @cmplx_pow([2 x double], [2 x double]) readnone nounwind
declare [2 x float] @cmplx_powf([2 x float], [2 x float]) readnone nounwind
declare [2 x double] @cmplx_pow_cr([2 x double], double) readnone nounwind
declare [2 x double] @cmplx_pow_rc(double, [2 x double]) readnone nounwind
declare [2 x double] @__enzyme_fwddiff_c64(...)
declare [2 x float] @__enzyme_fwddiff_c32(...)
declare [2 x [2 x double]] @__enzyme_fwddiff_sc(...)

define [2 x double] @test_exp([2 x double] %z) {
  %y = call [2 x double] @cmplx_exp([2 x double] %z)
  ret [2 x double] %y
}

define [2 x float] @test_expf([2 x float] %z) {
  %y = call [2 x float] @cmplx_expf([2 x float] %z)
  ret [2 x float] %y
}

define [2 x double] @test_sin([2 x double] %z) {
  %y = call [2 x double] @cmplx_sin([2 x double] %z)
  ret [2 x double] %y
}

define [2 x float] @test_sinf([2 x float] %z) {
  %y = call [2 x float] @cmplx_sinf([2 x float] %z)
  ret [2 x float] %y
}

define [2 x [2 x double]] @test_sincospi([2 x double] %z) {
  %y = call [2 x [2 x double]] @cmplx_sincospi([2 x double] %z)
  ret [2 x [2 x double]] %y
}

define [2 x double] @test_pow([2 x double] %z, [2 x double] %p) {
  %y = call [2 x double] @cmplx_pow([2 x double] %z, [2 x double] %p)
  ret [2 x double] %y
}

define [2 x float] @test_powf([2 x float] %z, [2 x float] %p) {
  %y = call [2 x float] @cmplx_powf([2 x float] %z, [2 x float] %p)
  ret [2 x float] %y
}

define [2 x double] @test_pow_cr([2 x double] %z, double %p) {
  %y = call [2 x double] @cmplx_pow_cr([2 x double] %z, double %p)
  ret [2 x double] %y
}

define [2 x double] @test_pow_rc(double %x, [2 x double] %p) {
  %y = call [2 x double] @cmplx_pow_rc(double %x, [2 x double] %p)
  ret [2 x double] %y
}

define [2 x double] @d_exp([2 x double] %z, [2 x double] %dz) {
entry:
  %0 = call [2 x double] (...) @__enzyme_fwddiff_c64(ptr @test_exp, [2 x double] %z, [2 x double] %dz)
  ret [2 x double] %0
}

define [2 x float] @d_expf([2 x float] %z, [2 x float] %dz) {
entry:
  %0 = call [2 x float] (...) @__enzyme_fwddiff_c32(ptr @test_expf, [2 x float] %z, [2 x float] %dz)
  ret [2 x float] %0
}

define [2 x double] @d_sin([2 x double] %z, [2 x double] %dz) {
entry:
  %0 = call [2 x double] (...) @__enzyme_fwddiff_c64(ptr @test_sin, [2 x double] %z, [2 x double] %dz)
  ret [2 x double] %0
}

define [2 x float] @d_sinf([2 x float] %z, [2 x float] %dz) {
entry:
  %0 = call [2 x float] (...) @__enzyme_fwddiff_c32(ptr @test_sinf, [2 x float] %z, [2 x float] %dz)
  ret [2 x float] %0
}

define [2 x [2 x double]] @d_sincospi([2 x double] %z, [2 x double] %dz) {
entry:
  %0 = call [2 x [2 x double]] (...) @__enzyme_fwddiff_sc(ptr @test_sincospi, [2 x double] %z, [2 x double] %dz)
  ret [2 x [2 x double]] %0
}

define [2 x double] @d_pow([2 x double] %z, [2 x double] %dz, [2 x double] %p, [2 x double] %dp) {
entry:
  %0 = call [2 x double] (...) @__enzyme_fwddiff_c64(ptr @test_pow, [2 x double] %z, [2 x double] %dz, [2 x double] %p, [2 x double] %dp)
  ret [2 x double] %0
}

define [2 x float] @d_powf([2 x float] %z, [2 x float] %dz, [2 x float] %p, [2 x float] %dp) {
entry:
  %0 = call [2 x float] (...) @__enzyme_fwddiff_c32(ptr @test_powf, [2 x float] %z, [2 x float] %dz, [2 x float] %p, [2 x float] %dp)
  ret [2 x float] %0
}

define [2 x double] @d_pow_cr([2 x double] %z, [2 x double] %dz, double %p, double %dp) {
entry:
  %0 = call [2 x double] (...) @__enzyme_fwddiff_c64(ptr @test_pow_cr, [2 x double] %z, [2 x double] %dz, double %p, double %dp)
  ret [2 x double] %0
}

define [2 x double] @d_pow_rc(double %x, double %dx, [2 x double] %p, [2 x double] %dp) {
entry:
  %0 = call [2 x double] (...) @__enzyme_fwddiff_c64(ptr @test_pow_rc, double %x, double %dx, [2 x double] %p, [2 x double] %dp)
  ret [2 x double] %0
}

; CHECK: define internal [2 x double] @fwddiffetest_exp([2 x double] %z, [2 x double] %"z'")
; CHECK:   call {{.*}}[2 x double] @cmplx_exp([2 x double] %z)
; CHECK:   ret [2 x double]

; CHECK: define internal [2 x float] @fwddiffetest_expf([2 x float] %z, [2 x float] %"z'")
; CHECK:   call {{.*}}[2 x float] @cmplx_expf([2 x float] %z)
; CHECK:   ret [2 x float]

; CHECK: define internal [2 x double] @fwddiffetest_sin([2 x double] %z, [2 x double] %"z'")
; CHECK:   call {{.*}}[2 x double] @cmplx_cos([2 x double] %z)
; CHECK:   ret [2 x double]

; CHECK: define internal [2 x float] @fwddiffetest_sinf([2 x float] %z, [2 x float] %"z'")
; CHECK:   call {{.*}}[2 x float] @cmplx_cosf([2 x float] %z)
; CHECK:   ret [2 x float]

; CHECK: define internal [2 x [2 x double]] @fwddiffetest_sincospi([2 x double] %z, [2 x double] %"z'")
; CHECK:   call {{.*}}[2 x [2 x double]] @cmplx_sincospi([2 x double] %z)
; CHECK:   ret [2 x [2 x double]]

; CHECK: define internal [2 x double] @fwddiffetest_pow([2 x double] %z, [2 x double] %"z'", [2 x double] %p, [2 x double] %"p'")
; CHECK:   call {{.*}}[2 x double] @cmplx_pow([2 x double] %z, [2 x double]
; CHECK:   call {{.*}}[2 x double] @cmplx_pow([2 x double] %z, [2 x double] %p)
; CHECK:   call {{.*}}[2 x double] @cmplx_log([2 x double] %z)
; CHECK:   ret [2 x double]

; CHECK: define internal [2 x float] @fwddiffetest_powf([2 x float] %z, [2 x float] %"z'", [2 x float] %p, [2 x float] %"p'")
; CHECK:   call {{.*}}[2 x float] @cmplx_powf([2 x float] %z, [2 x float]
; CHECK:   call {{.*}}[2 x float] @cmplx_powf([2 x float] %z, [2 x float] %p)
; CHECK:   call {{.*}}[2 x float] @cmplx_logf([2 x float] %z)
; CHECK:   ret [2 x float]

; CHECK: define internal [2 x double] @fwddiffetest_pow_cr([2 x double] %z, [2 x double] %"z'", double %p, double %"p'")
; CHECK:   call {{.*}}[2 x double] @cmplx_pow_cr([2 x double] %z, double
; CHECK:   call {{.*}}[2 x double] @cmplx_pow_cr([2 x double] %z, double %p)
; CHECK:   call {{.*}}[2 x double] @cmplx_log([2 x double] %z)
; CHECK:   ret [2 x double]

; CHECK: define internal [2 x double] @fwddiffetest_pow_rc(double %x, double %"x'", [2 x double] %p, [2 x double] %"p'")
; CHECK:   call {{.*}}[2 x double] @cmplx_pow_rc(double %x, [2 x double]
; CHECK:   call {{.*}}[2 x double] @cmplx_pow_rc(double %x, [2 x double] %p)
; CHECK:   call {{.*}}[2 x double] @cmplx_log([2 x double]
; CHECK:   ret [2 x double]
