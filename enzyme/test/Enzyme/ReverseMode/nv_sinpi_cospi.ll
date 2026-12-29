; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %loadEnzyme -enzyme-preopt=false -enzyme -mem2reg -simplifycfg -instsimplify -adce -S | FileCheck %s; fi
; RUN: %opt < %s %newLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,%simplifycfg,instsimplify,adce)" -S | FileCheck %s

declare double @__nv_sinpi(double)
declare float @__nv_sinpif(float)
declare double @__nv_cospi(double)
declare float @__nv_cospif(float)

define double @test_sinpi(double %x) {
entry:
  %r = call double @__nv_sinpi(double %x)
  ret double %r
}

define float @test_sinpif(float %x) {
entry:
  %r = call float @__nv_sinpif(float %x)
  ret float %r
}

define double @test_cospi(double %x) {
entry:
  %r = call double @__nv_cospi(double %x)
  ret double %r
}

define float @test_cospif(float %x) {
entry:
  %r = call float @__nv_cospif(float %x)
  ret float %r
}

declare double @__enzyme_autodiff(double (double)*, ...)
declare float @__enzyme_autodiff_f(float (float)*, ...)

define double @d_sinpi(double %x) {
  %r = call double (double (double)*, ...) @__enzyme_autodiff(double (double)* nonnull @test_sinpi, double %x)
  ret double %r
}

define float @d_sinpif(float %x) {
  %r = call float (float (float)*, ...) @__enzyme_autodiff_f(float (float)* nonnull @test_sinpif, float %x)
  ret float %r
}

define double @d_cospi(double %x) {
  %r = call double (double (double)*, ...) @__enzyme_autodiff(double (double)* nonnull @test_cospi, double %x)
  ret double %r
}

define float @d_cospif(float %x) {
  %r = call float (float (float)*, ...) @__enzyme_autodiff_f(float (float)* nonnull @test_cospif, float %x)
  ret float %r
}

; CHECK: define internal { double } @diffetest_sinpi(double %x, double %differeturn)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[S0:.+]] = fadd fast double %x, 5.000000e-01
; CHECK-NEXT:   %[[S1:.+]] = call fast double @__nv_sinpi(double %[[S0]])
; CHECK-NEXT:   %[[S2:.+]] = fmul fast double %[[S1]], %differeturn
; CHECK-NEXT:   %[[S3:.+]] = fmul fast double 0x400921FB54442D18, %[[S2]]
; CHECK-NEXT:   %[[S4:.+]] = insertvalue { double } undef, double %[[S3]], 0
; CHECK-NEXT:   ret { double } %[[S4]]

; CHECK: define internal { float } @diffetest_sinpif(float %x, float %differeturn)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[SF0:.+]] = fadd fast float %x, 5.000000e-01
; CHECK-NEXT:   %[[SF1:.+]] = call fast float @__nv_sinpif(float %[[SF0]])
; CHECK-NEXT:   %[[SF2:.+]] = fmul fast float %[[SF1]], %differeturn
; CHECK-NEXT:   %[[SF3:.+]] = fmul fast float 0x400921FB60000000, %[[SF2]]
; CHECK-NEXT:   %[[SF4:.+]] = insertvalue { float } undef, float %[[SF3]], 0
; CHECK-NEXT:   ret { float } %[[SF4]]

; CHECK: define internal { double } @diffetest_cospi(double %x, double %differeturn)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[C0:.+]] = fadd fast double %x, 5.000000e-01
; CHECK-NEXT:   %[[C1:.+]] = call fast double @__nv_cospi(double %[[C0]])
; CHECK-NEXT:   %[[C2:.+]] = fmul fast double %[[C1]], %differeturn
; CHECK-NEXT:   %[[C3:.+]] = fmul fast double 0x400921FB54442D18, %[[C2]]
; CHECK-NEXT:   %[[C4:.+]] = insertvalue { double } undef, double %[[C3]], 0
; CHECK-NEXT:   ret { double } %[[C4]]

; CHECK: define internal { float } @diffetest_cospif(float %x, float %differeturn)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[CF0:.+]] = fadd fast float %x, 5.000000e-01
; CHECK-NEXT:   %[[CF1:.+]] = call fast float @__nv_cospif(float %[[CF0]])
; CHECK-NEXT:   %[[CF2:.+]] = fmul fast float %[[CF1]], %differeturn
; CHECK-NEXT:   %[[CF3:.+]] = fmul fast float 0x400921FB60000000, %[[CF2]]
; CHECK-NEXT:   %[[CF4:.+]] = insertvalue { float } undef, float %[[CF3]], 0
; CHECK-NEXT:   ret { float } %[[CF4]]
