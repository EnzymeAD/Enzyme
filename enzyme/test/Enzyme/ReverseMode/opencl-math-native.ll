; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme,function(mem2reg,instsimplify,%simplifycfg)" -enzyme-preopt=false -S | FileCheck %s; fi

; The native_ and half_ forms of the OpenCL built-ins differentiate like the
; plain ones. native_divide, half_divide, native_recip and half_recip have no
; plain form.

declare float @_Z10half_recipf(float)
declare float @_Z10native_sinf(float)
declare float @_Z13native_divideff(float, float)
declare float @_Z8half_expf(float)
declare float @__enzyme_autodiff.f(...)
declare { float, float } @__enzyme_autodiff.s2f(...)

define float @f_native_sin(float %x0) {
entry:
  %r = call float @_Z10native_sinf(float %x0)
  ret float %r
}

define float @df_native_sin(float %x0) {
entry:
  %r = call float (...) @__enzyme_autodiff.f(ptr @f_native_sin, float %x0)
  ret float %r
}

define float @f_half_exp(float %x0) {
entry:
  %r = call float @_Z8half_expf(float %x0)
  ret float %r
}

define float @df_half_exp(float %x0) {
entry:
  %r = call float (...) @__enzyme_autodiff.f(ptr @f_half_exp, float %x0)
  ret float %r
}

define float @f_native_divide(float %x0, float %x1) {
entry:
  %r = call float @_Z13native_divideff(float %x0, float %x1)
  ret float %r
}

define { float, float } @df_native_divide(float %x0, float %x1) {
entry:
  %r = call { float, float } (...) @__enzyme_autodiff.s2f(ptr @f_native_divide, float %x0, float %x1)
  ret { float, float } %r
}

define float @f_half_recip(float %x0) {
entry:
  %r = call float @_Z10half_recipf(float %x0)
  ret float %r
}

define float @df_half_recip(float %x0) {
entry:
  %r = call float (...) @__enzyme_autodiff.f(ptr @f_half_recip, float %x0)
  ret float %r
}

; CHECK: define internal { float } @diffef_native_sin(float %x0, float %differeturn)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[i0:.+]] = call fast float @llvm.cos.f32(float %x0)
; CHECK-NEXT:   %[[i1:.+]] = fmul fast float %differeturn, %[[i0]]
; CHECK-NEXT:   %[[i2:.+]] = insertvalue { float } undef, float %[[i1]], 0
; CHECK-NEXT:   ret { float } %[[i2]]
; CHECK-NEXT: }

; CHECK: define internal { float } @diffef_half_exp(float %x0, float %differeturn)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[i0:.+]] = call fast float @_Z8half_expf(float %x0)
; CHECK-NEXT:   %[[i1:.+]] = fmul fast float %differeturn, %[[i0]]
; CHECK-NEXT:   %[[i2:.+]] = insertvalue { float } undef, float %[[i1]], 0
; CHECK-NEXT:   ret { float } %[[i2]]
; CHECK-NEXT: }

; CHECK: define internal { float, float } @diffef_native_divide(float %x0, float %x1, float %differeturn)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[i0:.+]] = fdiv fast float %differeturn, %x1
; CHECK-NEXT:   %[[i1:.+]] = fmul fast float %differeturn, %x0
; CHECK-NEXT:   %[[i2:.+]] = fmul fast float %x1, %x1
; CHECK-NEXT:   %[[i3:.+]] = fdiv fast float %[[i1]], %[[i2]]
; CHECK-NEXT:   %[[i4:.+]] = fneg fast float %[[i3]]
; CHECK-NEXT:   %[[i5:.+]] = insertvalue { float, float } undef, float %[[i0]], 0
; CHECK-NEXT:   %[[i6:.+]] = insertvalue { float, float } %[[i5]], float %[[i4]], 1
; CHECK-NEXT:   ret { float, float } %[[i6]]
; CHECK-NEXT: }

; CHECK: define internal { float } @diffef_half_recip(float %x0, float %differeturn)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[i0:.+]] = fmul fast float %x0, %x0
; CHECK-NEXT:   %[[i1:.+]] = fdiv fast float %differeturn, %[[i0]]
; CHECK-NEXT:   %[[i2:.+]] = fneg fast float %[[i1]]
; CHECK-NEXT:   %[[i3:.+]] = insertvalue { float } undef, float %[[i2]], 0
; CHECK-NEXT:   ret { float } %[[i3]]
; CHECK-NEXT: }
