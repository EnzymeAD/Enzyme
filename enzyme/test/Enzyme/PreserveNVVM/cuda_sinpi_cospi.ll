; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %loadEnzyme -preserve-nvvm -inline -enzyme -mem2reg -simplifycfg -instsimplify -adce -S | FileCheck %s; fi
; RUN: %opt < %s %newLoadEnzyme -passes="preserve-nvvm,inline,enzyme,function(mem2reg,%simplifycfg,instsimplify,adce)" -S | FileCheck %s

declare double @opaque_sinpi_body(double) #1
declare float @opaque_sinpif_body(float) #1

define double @__nv_sinpi(double %a) #0 {
  %r = call double @opaque_sinpi_body(double %a)
  ret double %r
}

define float @__nv_sinpif(float %a) #0 {
  %r = call float @opaque_sinpif_body(float %a)
  ret float %r
}

declare double @__nv_cospi(double)
declare float @__nv_cospif(float)

define double @tester_sinpi(double %x) {
entry:
  %r = call double @__nv_sinpi(double %x)
  ret double %r
}

define float @tester_sinpif(float %x) {
entry:
  %r = call float @__nv_sinpif(float %x)
  ret float %r
}

define double @tester_cospi(double %x) {
entry:
  %r = call double @__nv_cospi(double %x)
  ret double %r
}

define float @tester_cospif(float %x) {
entry:
  %r = call float @__nv_cospif(float %x)
  ret float %r
}

declare double @__enzyme_autodiff(double (double)*, ...)
declare float @__enzyme_autodiff_f(float (float)*, ...)
declare double @__enzyme_fwddiff(double (double)*, ...)
declare float @__enzyme_fwddiff_f(float (float)*, ...)

define double @d_sinpi(double %x) {
  %r = call double (double (double)*, ...) @__enzyme_autodiff(double (double)* nonnull @tester_sinpi, double %x)
  ret double %r
}

define float @d_sinpif(float %x) {
  %r = call float (float (float)*, ...) @__enzyme_autodiff_f(float (float)* nonnull @tester_sinpif, float %x)
  ret float %r
}

define double @d_cospi(double %x) {
  %r = call double (double (double)*, ...) @__enzyme_autodiff(double (double)* nonnull @tester_cospi, double %x)
  ret double %r
}

define float @d_cospif(float %x) {
  %r = call float (float (float)*, ...) @__enzyme_autodiff_f(float (float)* nonnull @tester_cospif, float %x)
  ret float %r
}

define double @fwd_sinpi(double %x, double %dx) {
  %r = call double (double (double)*, ...) @__enzyme_fwddiff(double (double)* nonnull @tester_sinpi, double %x, double %dx)
  ret double %r
}

define float @fwd_sinpif(float %x, float %dx) {
  %r = call float (float (float)*, ...) @__enzyme_fwddiff_f(float (float)* nonnull @tester_sinpif, float %x, float %dx)
  ret float %r
}

define double @fwd_cospi(double %x, double %dx) {
  %r = call double (double (double)*, ...) @__enzyme_fwddiff(double (double)* nonnull @tester_cospi, double %x, double %dx)
  ret double %r
}

define float @fwd_cospif(float %x, float %dx) {
  %r = call float (float (float)*, ...) @__enzyme_fwddiff_f(float (float)* nonnull @tester_cospif, float %x, float %dx)
  ret float %r
}

attributes #0 = { alwaysinline nounwind }
attributes #1 = { nofree nosync nounwind willreturn readnone }

; CHECK: define double @__nv_sinpi(double %a) #[[SINPIATTR:[0-9]+]]
; CHECK: define float @__nv_sinpif(float %a) #[[SINPIFATTR:[0-9]+]]
; CHECK: declare double @__nv_cospi(double) #[[COSPIATTR:[0-9]+]]
; CHECK: declare float @__nv_cospif(float) #[[COSPIFATTR:[0-9]+]]

; CHECK: define internal { double } @diffetester_sinpi(double %x, double %differeturn)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[S0:.+]] = fadd fast double %x, 5.000000e-01
; CHECK-NEXT:   %[[S1:.+]] = call fast double @__nv_sinpi(double %[[S0]])
; CHECK-NEXT:   %[[S2:.+]] = fmul fast double %[[S1]], %differeturn
; CHECK-NEXT:   %[[S3:.+]] = fmul fast double 0x400921FB54442D18, %[[S2]]
; CHECK-NEXT:   %[[S4:.+]] = insertvalue { double } undef, double %[[S3]], 0
; CHECK-NEXT:   ret { double } %[[S4]]

; CHECK: define internal { float } @diffetester_sinpif(float %x, float %differeturn)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[SF0:.+]] = fadd fast float %x, 5.000000e-01
; CHECK-NEXT:   %[[SF1:.+]] = call fast float @__nv_sinpif(float %[[SF0]])
; CHECK-NEXT:   %[[SF2:.+]] = fmul fast float %[[SF1]], %differeturn
; CHECK-NEXT:   %[[SF3:.+]] = fmul fast float 0x400921FB60000000, %[[SF2]]
; CHECK-NEXT:   %[[SF4:.+]] = insertvalue { float } undef, float %[[SF3]], 0
; CHECK-NEXT:   ret { float } %[[SF4]]

; CHECK: define internal { double } @diffetester_cospi(double %x, double %differeturn)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[C0:.+]] = fadd fast double %x, 5.000000e-01
; CHECK-NEXT:   %[[C1:.+]] = call fast double @__nv_cospi(double %[[C0]])
; CHECK-NEXT:   %[[C2:.+]] = fmul fast double %[[C1]], %differeturn
; CHECK-NEXT:   %[[C3:.+]] = fmul fast double 0x400921FB54442D18, %[[C2]]
; CHECK-NEXT:   %[[C4:.+]] = insertvalue { double } undef, double %[[C3]], 0
; CHECK-NEXT:   ret { double } %[[C4]]

; CHECK: define internal { float } @diffetester_cospif(float %x, float %differeturn)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[CF0:.+]] = fadd fast float %x, 5.000000e-01
; CHECK-NEXT:   %[[CF1:.+]] = call fast float @__nv_cospif(float %[[CF0]])
; CHECK-NEXT:   %[[CF2:.+]] = fmul fast float %[[CF1]], %differeturn
; CHECK-NEXT:   %[[CF3:.+]] = fmul fast float 0x400921FB60000000, %[[CF2]]
; CHECK-NEXT:   %[[CF4:.+]] = insertvalue { float } undef, float %[[CF3]], 0
; CHECK-NEXT:   ret { float } %[[CF4]]

; CHECK: define internal double @fwddiffetester_sinpi(double %x, double %"x'")
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[FS0:.+]] = fadd fast double %x, 5.000000e-01
; CHECK-NEXT:   %[[FS1:.+]] = call fast double @__nv_sinpi(double %[[FS0]])
; CHECK-NEXT:   %[[FS2:.+]] = fmul fast double %[[FS1]], %"x'"
; CHECK-NEXT:   %[[FS3:.+]] = fmul fast double 0x400921FB54442D18, %[[FS2]]
; CHECK-NEXT:   ret double %[[FS3]]

; CHECK: define internal float @fwddiffetester_sinpif(float %x, float %"x'")
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[FSF0:.+]] = fadd fast float %x, 5.000000e-01
; CHECK-NEXT:   %[[FSF1:.+]] = call fast float @__nv_sinpif(float %[[FSF0]])
; CHECK-NEXT:   %[[FSF2:.+]] = fmul fast float %[[FSF1]], %"x'"
; CHECK-NEXT:   %[[FSF3:.+]] = fmul fast float 0x400921FB60000000, %[[FSF2]]
; CHECK-NEXT:   ret float %[[FSF3]]

; CHECK: define internal double @fwddiffetester_cospi(double %x, double %"x'")
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[FC0:.+]] = fadd fast double %x, 5.000000e-01
; CHECK-NEXT:   %[[FC1:.+]] = call fast double @__nv_cospi(double %[[FC0]])
; CHECK-NEXT:   %[[FC2:.+]] = fmul fast double %[[FC1]], %"x'"
; CHECK-NEXT:   %[[FC3:.+]] = fmul fast double 0x400921FB54442D18, %[[FC2]]
; CHECK-NEXT:   ret double %[[FC3]]

; CHECK: define internal float @fwddiffetester_cospif(float %x, float %"x'")
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[FCF0:.+]] = fadd fast float %x, 5.000000e-01
; CHECK-NEXT:   %[[FCF1:.+]] = call fast float @__nv_cospif(float %[[FCF0]])
; CHECK-NEXT:   %[[FCF2:.+]] = fmul fast float %[[FCF1]], %"x'"
; CHECK-NEXT:   %[[FCF3:.+]] = fmul fast float 0x400921FB60000000, %[[FCF2]]
; CHECK-NEXT:   ret float %[[FCF3]]

; CHECK: attributes #[[SINPIATTR]] = { {{.*}}noinline{{.*}}"enzyme_math"="sinpi" "implements"="llvm.sinpi.f64" "implements2"="sinpi"
; CHECK: attributes #[[SINPIFATTR]] = { {{.*}}noinline{{.*}}"enzyme_math"="sinpif" "implements"="llvm.sinpi.f32" "implements2"="sinpif"
; CHECK: attributes #[[COSPIATTR]] = { {{.*}}noinline{{.*}}"enzyme_math"="cospi" "implements"="llvm.cospi.f64" "implements2"="cospi"
; CHECK: attributes #[[COSPIFATTR]] = { {{.*}}noinline{{.*}}"enzyme_math"="cospif" "implements"="llvm.cospi.f32" "implements2"="cospif"
