; RUN: if [ %llvmver -ge 16 ] && [ %llvmver -lt 19 ]; then %opt < %s %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme,function(mem2reg,instsimplify,%simplifycfg)" -enzyme-preopt=false -S | FileCheck %s --check-prefixes=CHECK,LLVM18; fi
; RUN: if [ %llvmver -ge 19 ]; then %opt < %s %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme,function(mem2reg,instsimplify,%simplifycfg)" -enzyme-preopt=false -S | FileCheck %s --check-prefixes=CHECK,LLVM19; fi

; Up to LLVM 18 the derivatives call the device companion; from LLVM 19 they
; call the llvm.sinh and llvm.cosh intrinsics.

declare double @_Z4sinhd(double)
declare float @_Z4coshf(float)
declare half @_Z4sinhDh(half)
declare double @__enzyme_fwddiff.d(...)
declare float @__enzyme_fwddiff.f(...)
declare half @__enzyme_fwddiff.Dh(...)

define double @f_sinh_d(double %x0) {
entry:
  %r = call double @_Z4sinhd(double %x0)
  ret double %r
}

define double @df_sinh_d(double %x0, double %dx0) {
entry:
  %r = call double (...) @__enzyme_fwddiff.d(ptr @f_sinh_d, double %x0, double %dx0)
  ret double %r
}

define float @f_cosh_f(float %x0) {
entry:
  %r = call float @_Z4coshf(float %x0)
  ret float %r
}

define float @df_cosh_f(float %x0, float %dx0) {
entry:
  %r = call float (...) @__enzyme_fwddiff.f(ptr @f_cosh_f, float %x0, float %dx0)
  ret float %r
}

define half @f_sinh_Dh(half %x0) {
entry:
  %r = call half @_Z4sinhDh(half %x0)
  ret half %r
}

define half @df_sinh_Dh(half %x0, half %dx0) {
entry:
  %r = call half (...) @__enzyme_fwddiff.Dh(ptr @f_sinh_Dh, half %x0, half %dx0)
  ret half %r
}

; CHECK: define internal double @fwddiffef_sinh_d(double %x0, double %"x0'")
; CHECK-NEXT: entry:
; LLVM18-NEXT:   %[[i0:.+]] = call fast double @_Z4coshd(double %x0)
; LLVM19-NEXT:   %[[i0:.+]] = call fast double @llvm.cosh.f64(double %x0)
; CHECK-NEXT:   %[[i1:.+]] = fmul fast double %"x0'", %[[i0]]
; CHECK-NEXT:   ret double %[[i1]]
; CHECK-NEXT: }

; CHECK: define internal float @fwddiffef_cosh_f(float %x0, float %"x0'")
; CHECK-NEXT: entry:
; LLVM18-NEXT:   %[[i0:.+]] = call fast float @_Z4sinhf(float %x0)
; LLVM19-NEXT:   %[[i0:.+]] = call fast float @llvm.sinh.f32(float %x0)
; CHECK-NEXT:   %[[i1:.+]] = fmul fast float %"x0'", %[[i0]]
; CHECK-NEXT:   ret float %[[i1]]
; CHECK-NEXT: }

; CHECK: define internal half @fwddiffef_sinh_Dh(half %x0, half %"x0'")
; CHECK-NEXT: entry:
; LLVM18-NEXT:   %[[i0:.+]] = call fast half @_Z4coshDh(half %x0)
; LLVM19-NEXT:   %[[i0:.+]] = call fast half @llvm.cosh.f16(half %x0)
; CHECK-NEXT:   %[[i1:.+]] = fmul fast half %"x0'", %[[i0]]
; CHECK-NEXT:   ret half %[[i1]]
; CHECK-NEXT: }
