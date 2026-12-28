; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -enzyme-preopt=false -enzyme -mem2reg -instsimplify -simplifycfg -S | FileCheck %s; fi
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s

declare [2 x double] @cmplx_exp([2 x double]) readnone nounwind
declare [2 x float] @cmplx_expf([2 x float]) readnone nounwind
declare [2 x double] @cmplx_sin([2 x double]) readnone nounwind
declare [2 x float] @cmplx_sinf([2 x float]) readnone nounwind
declare [2 x [2 x double]] @cmplx_sincospi([2 x double]) readnone nounwind
declare [2 x double] @cmplx_asin([2 x double]) readnone nounwind
declare [2 x double] @cmplx_pow([2 x double], [2 x double]) readnone nounwind
declare [2 x float] @cmplx_powf([2 x float], [2 x float]) readnone nounwind
declare [2 x double] @cmplx_pow_cr([2 x double], double) readnone nounwind
declare [2 x double] @cmplx_pow_rc(double, [2 x double]) readnone nounwind
declare [2 x double] @__enzyme_autodiff_c64(...)
declare [2 x float] @__enzyme_autodiff_c32(...)
declare { [2 x double], [2 x double] } @__enzyme_autodiff_pow(...)
declare { [2 x float], [2 x float] } @__enzyme_autodiff_powf(...)
declare { [2 x double], double } @__enzyme_autodiff_pow_cr(...)
declare { double, [2 x double] } @__enzyme_autodiff_pow_rc(...)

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

define double @test_sincospi([2 x double] %z) {
  %y = call [2 x [2 x double]] @cmplx_sincospi([2 x double] %z)
  %s = extractvalue [2 x [2 x double]] %y, 0, 0
  %c = extractvalue [2 x [2 x double]] %y, 1, 1
  %sum = fadd double %s, %c
  ret double %sum
}

define [2 x double] @test_asin([2 x double] %z) {
  %y = call [2 x double] @cmplx_asin([2 x double] %z)
  ret [2 x double] %y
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

define [2 x double] @d_exp([2 x double] %z) {
entry:
  %0 = call [2 x double] (...) @__enzyme_autodiff_c64(ptr @test_exp, metadata !"enzyme_active_return", [2 x double] %z)
  ret [2 x double] %0
}

define [2 x float] @d_expf([2 x float] %z) {
entry:
  %0 = call [2 x float] (...) @__enzyme_autodiff_c32(ptr @test_expf, metadata !"enzyme_active_return", [2 x float] %z)
  ret [2 x float] %0
}

define [2 x double] @d_sin([2 x double] %z) {
entry:
  %0 = call [2 x double] (...) @__enzyme_autodiff_c64(ptr @test_sin, metadata !"enzyme_active_return", [2 x double] %z)
  ret [2 x double] %0
}

define [2 x float] @d_sinf([2 x float] %z) {
entry:
  %0 = call [2 x float] (...) @__enzyme_autodiff_c32(ptr @test_sinf, metadata !"enzyme_active_return", [2 x float] %z)
  ret [2 x float] %0
}

define [2 x double] @d_sincospi([2 x double] %z) {
entry:
  %0 = call [2 x double] (...) @__enzyme_autodiff_c64(ptr @test_sincospi, [2 x double] %z)
  ret [2 x double] %0
}

define [2 x double] @d_asin([2 x double] %z) {
entry:
  %0 = call [2 x double] (...) @__enzyme_autodiff_c64(ptr @test_asin, metadata !"enzyme_active_return", [2 x double] %z)
  ret [2 x double] %0
}

define { [2 x double], [2 x double] } @d_pow([2 x double] %z, [2 x double] %p) {
entry:
  %0 = call { [2 x double], [2 x double] } (...) @__enzyme_autodiff_pow(ptr @test_pow, metadata !"enzyme_active_return", [2 x double] %z, [2 x double] %p)
  ret { [2 x double], [2 x double] } %0
}

define { [2 x float], [2 x float] } @d_powf([2 x float] %z, [2 x float] %p) {
entry:
  %0 = call { [2 x float], [2 x float] } (...) @__enzyme_autodiff_powf(ptr @test_powf, metadata !"enzyme_active_return", [2 x float] %z, [2 x float] %p)
  ret { [2 x float], [2 x float] } %0
}

define { [2 x double], double } @d_pow_cr([2 x double] %z, double %p) {
entry:
  %0 = call { [2 x double], double } (...) @__enzyme_autodiff_pow_cr(ptr @test_pow_cr, metadata !"enzyme_active_return", [2 x double] %z, double %p)
  ret { [2 x double], double } %0
}

define { double, [2 x double] } @d_pow_rc(double %x, [2 x double] %p) {
entry:
  %0 = call { double, [2 x double] } (...) @__enzyme_autodiff_pow_rc(ptr @test_pow_rc, metadata !"enzyme_active_return", double %x, [2 x double] %p)
  ret { double, [2 x double] } %0
}

; CHECK: define internal { [2 x double] } @diffetest_exp([2 x double] %z, [2 x double] %differeturn)
; CHECK:   call {{.*}}[2 x double] @cmplx_exp([2 x double] %z)
; CHECK:   fneg {{.*}}double
; CHECK:   ret { [2 x double] }

; CHECK: define internal { [2 x float] } @diffetest_expf([2 x float] %z, [2 x float] %differeturn)
; CHECK:   call {{.*}}[2 x float] @cmplx_expf([2 x float] %z)
; CHECK:   ret { [2 x float] }

; CHECK: define internal { [2 x double] } @diffetest_sin([2 x double] %z, [2 x double] %differeturn)
; CHECK:   call {{.*}}[2 x double] @cmplx_cos([2 x double] %z)
; CHECK:   ret { [2 x double] }

; CHECK: define internal { [2 x float] } @diffetest_sinf([2 x float] %z, [2 x float] %differeturn)
; CHECK:   call {{.*}}[2 x float] @cmplx_cosf([2 x float] %z)
; CHECK:   ret { [2 x float] }

; CHECK: define internal { [2 x double] } @diffetest_sincospi([2 x double] %z, double %differeturn)
; CHECK:   call {{.*}}[2 x [2 x double]] @cmplx_sincospi([2 x double] %z)
; CHECK:   ret { [2 x double] }

; CHECK: define internal { [2 x double] } @diffetest_asin([2 x double] %z, [2 x double] %differeturn)
; CHECK:   call {{.*}}[2 x double] @cmplx_sqrt([2 x double]
; CHECK:   call {{.*}}[2 x double] @cmplx_inv([2 x double]
; CHECK:   call {{.*}}[2 x double] @cmplx_sqrt([2 x double]
; CHECK:   call {{.*}}[2 x double] @cmplx_inv([2 x double]
; CHECK:   ret { [2 x double] }

; CHECK: define internal { [2 x double], [2 x double] } @diffetest_pow([2 x double] %z, [2 x double] %p, [2 x double] %differeturn)
; CHECK:   call {{.*}}[2 x double] @cmplx_pow([2 x double] %z, [2 x double]
; CHECK:   call {{.*}}[2 x double] @cmplx_pow([2 x double] %z, [2 x double] %p)
; CHECK:   call {{.*}}[2 x double] @cmplx_log([2 x double] %z)
; CHECK:   ret { [2 x double], [2 x double] }

; CHECK: define internal { [2 x float], [2 x float] } @diffetest_powf([2 x float] %z, [2 x float] %p, [2 x float] %differeturn)
; CHECK:   call {{.*}}[2 x float] @cmplx_powf([2 x float] %z, [2 x float]
; CHECK:   call {{.*}}[2 x float] @cmplx_powf([2 x float] %z, [2 x float] %p)
; CHECK:   call {{.*}}[2 x float] @cmplx_logf([2 x float] %z)
; CHECK:   ret { [2 x float], [2 x float] }

; CHECK: define internal { [2 x double], double } @diffetest_pow_cr([2 x double] %z, double %p, [2 x double] %differeturn)
; CHECK:   call {{.*}}[2 x double] @cmplx_pow_cr([2 x double] %z, double
; CHECK:   call {{.*}}[2 x double] @cmplx_pow_cr([2 x double] %z, double %p)
; CHECK:   call {{.*}}[2 x double] @cmplx_log([2 x double] %z)
; CHECK:   ret { [2 x double], double }

; CHECK: define internal { double, [2 x double] } @diffetest_pow_rc(double %x, [2 x double] %p, [2 x double] %differeturn)
; CHECK:   call {{.*}}[2 x double] @cmplx_pow_rc(double %x, [2 x double]
; CHECK:   call {{.*}}[2 x double] @cmplx_pow_rc(double %x, [2 x double] %p)
; CHECK:   call {{.*}}[2 x double] @cmplx_log([2 x double]
; CHECK:   ret { double, [2 x double] }
