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

declare double @__enzyme_fwddiff(double (double)*, ...)
declare float @__enzyme_fwddiff_f(float (float)*, ...)

define double @d_sinpi(double %x, double %dx) {
  %r = call double (double (double)*, ...) @__enzyme_fwddiff(double (double)* nonnull @test_sinpi, double %x, double %dx)
  ret double %r
}

define float @d_sinpif(float %x, float %dx) {
  %r = call float (float (float)*, ...) @__enzyme_fwddiff_f(float (float)* nonnull @test_sinpif, float %x, float %dx)
  ret float %r
}

define double @d_cospi(double %x, double %dx) {
  %r = call double (double (double)*, ...) @__enzyme_fwddiff(double (double)* nonnull @test_cospi, double %x, double %dx)
  ret double %r
}

define float @d_cospif(float %x, float %dx) {
  %r = call float (float (float)*, ...) @__enzyme_fwddiff_f(float (float)* nonnull @test_cospif, float %x, float %dx)
  ret float %r
}

; CHECK: define internal double @fwddiffetest_sinpi(double %x, double %"x'")
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[S0:.+]] = fadd fast double %x, 5.000000e-01
; CHECK-NEXT:   %[[S1:.+]] = call fast double @__nv_sinpi(double %[[S0]])
; CHECK-NEXT:   %[[S2:.+]] = fmul fast double %[[S1]], %"x'"
; CHECK-NEXT:   %[[S3:.+]] = fmul fast double 0x400921FB54442D18, %[[S2]]
; CHECK-NEXT:   ret double %[[S3]]

; CHECK: define internal float @fwddiffetest_sinpif(float %x, float %"x'")
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[SF0:.+]] = fadd fast float %x, 5.000000e-01
; CHECK-NEXT:   %[[SF1:.+]] = call fast float @__nv_sinpif(float %[[SF0]])
; CHECK-NEXT:   %[[SF2:.+]] = fmul fast float %[[SF1]], %"x'"
; CHECK-NEXT:   %[[SF3:.+]] = fmul fast float 0x400921FB60000000, %[[SF2]]
; CHECK-NEXT:   ret float %[[SF3]]

; CHECK: define internal double @fwddiffetest_cospi(double %x, double %"x'")
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[C0:.+]] = fadd fast double %x, 5.000000e-01
; CHECK-NEXT:   %[[C1:.+]] = call fast double @__nv_cospi(double %[[C0]])
; CHECK-NEXT:   %[[C2:.+]] = fmul fast double %[[C1]], %"x'"
; CHECK-NEXT:   %[[C3:.+]] = fmul fast double 0x400921FB54442D18, %[[C2]]
; CHECK-NEXT:   ret double %[[C3]]

; CHECK: define internal float @fwddiffetest_cospif(float %x, float %"x'")
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[CF0:.+]] = fadd fast float %x, 5.000000e-01
; CHECK-NEXT:   %[[CF1:.+]] = call fast float @__nv_cospif(float %[[CF0]])
; CHECK-NEXT:   %[[CF2:.+]] = fmul fast float %[[CF1]], %"x'"
; CHECK-NEXT:   %[[CF3:.+]] = fmul fast float 0x400921FB60000000, %[[CF2]]
; CHECK-NEXT:   ret float %[[CF3]]
