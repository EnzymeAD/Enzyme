; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -enzyme-preopt=false -enzyme -mem2reg -sroa -instsimplify -simplifycfg -S | FileCheck %s; fi
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,sroa,instsimplify,%simplifycfg)" -S | FileCheck %s

declare [2 x double] @cmplx_kn(double, [2 x double]) readnone nounwind
declare [2 x double] @cmplx_sinpi([2 x double]) readnone nounwind
declare [2 x double] @cmplx_cospi([2 x double]) readnone nounwind
declare [2 x [2 x double]] @cmplx_sincospi([2 x double]) readnone nounwind

declare [2 x double] @__enzyme_autodiff(...)

define [2 x double] @test_kn(double %n, [2 x double] %z) {
entry:
  %r = call [2 x double] @cmplx_kn(double %n, [2 x double] %z)
  ret [2 x double] %r
}

define [2 x double] @d_kn(double %n, [2 x double] %z) {
entry:
  %r = call [2 x double] (...) @__enzyme_autodiff(ptr @test_kn, metadata !"enzyme_active_return", metadata !"enzyme_const", double %n, [2 x double] %z)
  ret [2 x double] %r
}

define [2 x double] @test_sinpi([2 x double] %z) {
entry:
  %r = call [2 x double] @cmplx_sinpi([2 x double] %z)
  ret [2 x double] %r
}

define [2 x double] @d_sinpi([2 x double] %z) {
entry:
  %r = call [2 x double] (...) @__enzyme_autodiff(ptr @test_sinpi, metadata !"enzyme_active_return", [2 x double] %z)
  ret [2 x double] %r
}

define [2 x double] @test_cospi([2 x double] %z) {
entry:
  %r = call [2 x double] @cmplx_cospi([2 x double] %z)
  ret [2 x double] %r
}

define [2 x double] @d_cospi([2 x double] %z) {
entry:
  %r = call [2 x double] (...) @__enzyme_autodiff(ptr @test_cospi, metadata !"enzyme_active_return", [2 x double] %z)
  ret [2 x double] %r
}

define double @test_sincospi([2 x double] %z) {
entry:
  %r = call [2 x [2 x double]] @cmplx_sincospi([2 x double] %z)
  %s = extractvalue [2 x [2 x double]] %r, 0, 0
  %c = extractvalue [2 x [2 x double]] %r, 1, 1
  %sum = fadd double %s, %c
  ret double %sum
}

define [2 x double] @d_sincospi([2 x double] %z) {
entry:
  %r = call [2 x double] (...) @__enzyme_autodiff(ptr @test_sincospi, [2 x double] %z)
  ret [2 x double] %r
}

; CHECK: define internal { [2 x double] } @diffetest_kn(double %n, [2 x double] %z, [2 x double] %differeturn)
; CHECK: %[[NM1:.+]] = fsub fast double %n, 1.000000e+00
; CHECK: %[[KM1:.+]] = call fast [2 x double] @cmplx_kn(double %[[NM1]], [2 x double] %z)
; CHECK: %[[NP1:.+]] = fadd fast double %n, 1.000000e+00
; CHECK: %[[KP1:.+]] = call fast [2 x double] @cmplx_kn(double %[[NP1]], [2 x double] %z)
; CHECK: fmul fast double -5.000000e-01
; CHECK: ret { [2 x double] }

; CHECK: define internal { [2 x double] } @diffetest_sinpi([2 x double] %z, [2 x double] %differeturn)
; CHECK: fadd fast double %[[ZRE:.+]], 5.000000e-01
; CHECK: call fast [2 x double] @cmplx_sinpi([2 x double]
; CHECK: fmul fast double 0x400921FB54442D18
; CHECK: ret { [2 x double] }

; CHECK: define internal { [2 x double] } @diffetest_cospi([2 x double] %z, [2 x double] %differeturn)
; CHECK: fadd fast double %[[CRE:.+]], 5.000000e-01
; CHECK: call fast [2 x double] @cmplx_cospi([2 x double]
; CHECK: fmul fast double 0x400921FB54442D18
; CHECK: ret { [2 x double] }

; CHECK: define internal { [2 x double] } @diffetest_sincospi([2 x double] %z, double %differeturn)
; CHECK: %[[SC:.+]] = call fast [2 x [2 x double]] @cmplx_sincospi([2 x double] %z)
; CHECK: extractvalue [2 x [2 x double]] %[[SC]], 1
; CHECK: extractvalue [2 x [2 x double]] %[[SC]], 0
; CHECK: fmul fast double 0x400921FB54442D18
; CHECK: ret { [2 x double] }
