; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme,function(mem2reg,instsimplify,%simplifycfg)" -enzyme-preopt=false -S | FileCheck %s; fi

; OpenCL built-ins that take a pointer (frexp), or that have no libm function
; of the same name (clamp).

declare double @_Z5frexpdPi(double, ptr)
declare float @_Z5clampfff(float, float, float)
declare double @__enzyme_fwddiff.d(...)
declare float @__enzyme_fwddiff.f(...)

define float @f_clamp_f(float %x0, float %x1, float %x2) {
entry:
  %r = call float @_Z5clampfff(float %x0, float %x1, float %x2)
  ret float %r
}

define float @df_clamp_f(float %x0, float %dx0, float %x1, float %dx1, float %x2, float %dx2) {
entry:
  %r = call float (...) @__enzyme_fwddiff.f(ptr @f_clamp_f, float %x0, float %dx0, float %x1, float %dx1, float %x2, float %dx2)
  ret float %r
}

define double @f_frexp_d(double %x0, ptr %x1) {
entry:
  %r = call double @_Z5frexpdPi(double %x0, ptr %x1)
  ret double %r
}

define double @df_frexp_d(double %x0, double %dx0, ptr %x1, ptr %dx1) {
entry:
  %r = call double (...) @__enzyme_fwddiff.d(ptr @f_frexp_d, double %x0, double %dx0, ptr %x1, ptr %dx1)
  ret double %r
}

; CHECK: define internal float @fwddiffef_clamp_f(float %x0, float %"x0'", float %x1, float %"x1'", float %x2, float %"x2'")
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[i0:.+]] = fcmp fast olt float %x0, %x1
; CHECK-NEXT:   %[[i1:.+]] = fcmp fast olt float %x2, %x0
; CHECK-NEXT:   %[[i2:.+]] = select fast i1 %[[i1]], float 0.000000e+00, float %"x0'"
; CHECK-NEXT:   %[[i3:.+]] = select fast i1 %[[i0]], float 0.000000e+00, float %[[i2]]
; CHECK-NEXT:   %[[i4:.+]] = fcmp fast olt float %x0, %x1
; CHECK-NEXT:   %[[i5:.+]] = select fast i1 %[[i4]], float %"x1'", float 0.000000e+00
; CHECK-NEXT:   %[[i6:.+]] = fadd fast float %[[i3]], %[[i5]]
; CHECK-NEXT:   %[[i7:.+]] = fcmp fast olt float %x0, %x1
; CHECK-NEXT:   %[[i8:.+]] = fcmp fast olt float %x2, %x0
; CHECK-NEXT:   %[[i9:.+]] = select fast i1 %[[i8]], float %"x2'", float 0.000000e+00
; CHECK-NEXT:   %[[i10:.+]] = select fast i1 %[[i7]], float 0.000000e+00, float %[[i9]]
; CHECK-NEXT:   %[[i11:.+]] = fadd fast float %[[i6]], %[[i10]]
; CHECK-NEXT:   ret float %[[i11]]
; CHECK-NEXT: }

; CHECK: define internal double @fwddiffef_frexp_d(double %x0, double %"x0'", ptr writeonly %x1, ptr %"x1'")
; CHECK-NEXT: entry:
; CHECK-NEXT:   %r = call double @_Z5frexpdPi(double %x0, ptr %x1)
; CHECK-NEXT:   %[[i0:.+]] = bitcast double %x0 to i64
; CHECK-NEXT:   %[[i1:.+]] = and i64 9218868437227405312, %[[i0]]
; CHECK-NEXT:   %[[i2:.+]] = bitcast i64 %[[i1]] to double
; CHECK-NEXT:   %[[i3:.+]] = fmul fast double %[[i2]], 2.000000e+00
; CHECK-NEXT:   %[[i4:.+]] = fdiv fast double %"x0'", %[[i3]]
; CHECK-NEXT:   ret double %[[i4]]
; CHECK-NEXT: }
