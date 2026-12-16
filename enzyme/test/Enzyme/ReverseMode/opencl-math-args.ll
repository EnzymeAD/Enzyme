; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme,function(mem2reg,instsimplify,%simplifycfg)" -enzyme-preopt=false -S | FileCheck %s; fi

; OpenCL built-ins that take an int or a pointer (ldexp, pown, rootn, frexp;
; PU3AS4i is a pointer to int in address space 4), and built-ins without a libm
; function of the same name (mad, clamp, powr, min).

declare double @_Z4powndi(double, i32)
declare double @_Z5clampddd(double, double, double)
declare double @_Z5frexpdPU3AS4i(double, ptr)
declare float @_Z3madfff(float, float, float)
declare float @_Z4powrff(float, float)
declare float @_Z5ldexpfi(float, i32)
declare float @_Z9nextafterff(float, float)
declare half @_Z3minDhDh(half, half)
declare half @_Z5rootnDhi(half, i32)
declare double @__enzyme_autodiff.d(...)
declare float @__enzyme_autodiff.f(...)
declare half @__enzyme_autodiff.Dh(...)
declare { double, double, double } @__enzyme_autodiff.s3d(...)
declare { float, float } @__enzyme_autodiff.s2f(...)
declare { float, float, float } @__enzyme_autodiff.s3f(...)
declare { half, half } @__enzyme_autodiff.s2Dh(...)

define float @f_ldexp_f(float %x0, i32 %x1) {
entry:
  %r = call float @_Z5ldexpfi(float %x0, i32 %x1)
  ret float %r
}

define float @df_ldexp_f(float %x0, i32 %x1) {
entry:
  %r = call float (...) @__enzyme_autodiff.f(ptr @f_ldexp_f, float %x0, i32 %x1)
  ret float %r
}

define double @f_pown_d(double %x0, i32 %x1) {
entry:
  %r = call double @_Z4powndi(double %x0, i32 %x1)
  ret double %r
}

define double @df_pown_d(double %x0, i32 %x1) {
entry:
  %r = call double (...) @__enzyme_autodiff.d(ptr @f_pown_d, double %x0, i32 %x1)
  ret double %r
}

define half @f_rootn_Dh(half %x0, i32 %x1) {
entry:
  %r = call half @_Z5rootnDhi(half %x0, i32 %x1)
  ret half %r
}

define half @df_rootn_Dh(half %x0, i32 %x1) {
entry:
  %r = call half (...) @__enzyme_autodiff.Dh(ptr @f_rootn_Dh, half %x0, i32 %x1)
  ret half %r
}

define double @f_frexp_as_d(double %x0, ptr %x1) {
entry:
  %r = call double @_Z5frexpdPU3AS4i(double %x0, ptr %x1)
  ret double %r
}

define double @df_frexp_as_d(double %x0, ptr %x1, ptr %dx1) {
entry:
  %r = call double (...) @__enzyme_autodiff.d(ptr @f_frexp_as_d, double %x0, metadata !"enzyme_dup", ptr %x1, ptr %dx1)
  ret double %r
}

define float @f_mad_f(float %x0, float %x1, float %x2) {
entry:
  %r = call float @_Z3madfff(float %x0, float %x1, float %x2)
  ret float %r
}

define { float, float, float } @df_mad_f(float %x0, float %x1, float %x2) {
entry:
  %r = call { float, float, float } (...) @__enzyme_autodiff.s3f(ptr @f_mad_f, float %x0, float %x1, float %x2)
  ret { float, float, float } %r
}

define double @f_clamp_d(double %x0, double %x1, double %x2) {
entry:
  %r = call double @_Z5clampddd(double %x0, double %x1, double %x2)
  ret double %r
}

define { double, double, double } @df_clamp_d(double %x0, double %x1, double %x2) {
entry:
  %r = call { double, double, double } (...) @__enzyme_autodiff.s3d(ptr @f_clamp_d, double %x0, double %x1, double %x2)
  ret { double, double, double } %r
}

define float @f_powr_f(float %x0, float %x1) {
entry:
  %r = call float @_Z4powrff(float %x0, float %x1)
  ret float %r
}

define { float, float } @df_powr_f(float %x0, float %x1) {
entry:
  %r = call { float, float } (...) @__enzyme_autodiff.s2f(ptr @f_powr_f, float %x0, float %x1)
  ret { float, float } %r
}

define half @f_min_Dh(half %x0, half %x1) {
entry:
  %r = call half @_Z3minDhDh(half %x0, half %x1)
  ret half %r
}

define { half, half } @df_min_Dh(half %x0, half %x1) {
entry:
  %r = call { half, half } (...) @__enzyme_autodiff.s2Dh(ptr @f_min_Dh, half %x0, half %x1)
  ret { half, half } %r
}

define float @f_nextafter_f(float %x0, float %x1) {
entry:
  %r = call float @_Z9nextafterff(float %x0, float %x1)
  ret float %r
}

define { float, float } @df_nextafter_f(float %x0, float %x1) {
entry:
  %r = call { float, float } (...) @__enzyme_autodiff.s2f(ptr @f_nextafter_f, float %x0, float %x1)
  ret { float, float } %r
}

; CHECK: define internal { float } @diffef_ldexp_f(float %x0, i32 %x1, float %differeturn)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[i0:.+]] = call fast float @_Z5ldexpfi(float %differeturn, i32 %x1)
; CHECK-NEXT:   %[[i1:.+]] = insertvalue { float } undef, float %[[i0]], 0
; CHECK-NEXT:   ret { float } %[[i1]]
; CHECK-NEXT: }

; CHECK: define internal { double } @diffef_pown_d(double %x0, i32 %x1, double %differeturn)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[i0:.+]] = icmp eq i32 %x1, 0
; CHECK-NEXT:   %[[i1:.+]] = sitofp {{(fast )?}}i32 %x1 to double
; CHECK-NEXT:   %[[i2:.+]] = sub i32 %x1, 1
; CHECK-NEXT:   %[[i3:.+]] = call fast double @_Z4powndi(double %x0, i32 %[[i2]])
; CHECK-NEXT:   %[[i4:.+]] = fmul fast double %[[i1]], %[[i3]]
; CHECK-NEXT:   %[[i5:.+]] = fmul fast double %differeturn, %[[i4]]
; CHECK-NEXT:   %[[i6:.+]] = select fast i1 %[[i0]], double 0.000000e+00, double %[[i5]]
; CHECK-NEXT:   %[[i7:.+]] = insertvalue { double } undef, double %[[i6]], 0
; CHECK-NEXT:   ret { double } %[[i7]]
; CHECK-NEXT: }

; CHECK: define internal { half } @diffef_rootn_Dh(half %x0, i32 %x1, half %differeturn)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[i0:.+]] = call fast half @_Z5rootnDhi(half %x0, i32 %x1)
; CHECK-NEXT:   %[[i1:.+]] = fmul fast half %differeturn, %[[i0]]
; CHECK-NEXT:   %[[i2:.+]] = sitofp {{(fast )?}}i32 %x1 to half
; CHECK-NEXT:   %[[i3:.+]] = fmul fast half %[[i2]], %x0
; CHECK-NEXT:   %[[i4:.+]] = fdiv fast half %[[i1]], %[[i3]]
; CHECK-NEXT:   %[[i5:.+]] = insertvalue { half } undef, half %[[i4]], 0
; CHECK-NEXT:   ret { half } %[[i5]]
; CHECK-NEXT: }

; CHECK: define internal { double } @diffef_frexp_as_d(double %x0, ptr writeonly %x1, ptr %"x1'", double %differeturn)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %r = call double @_Z5frexpdPU3AS4i(double %x0, ptr %x1)
; CHECK-NEXT:   %[[i0:.+]] = bitcast double %x0 to i64
; CHECK-NEXT:   %[[i1:.+]] = and i64 9218868437227405312, %[[i0]]
; CHECK-NEXT:   %[[i2:.+]] = bitcast i64 %[[i1]] to double
; CHECK-NEXT:   %[[i3:.+]] = fmul fast double %[[i2]], 2.000000e+00
; CHECK-NEXT:   %[[i4:.+]] = fdiv fast double %differeturn, %[[i3]]
; CHECK-NEXT:   %[[i5:.+]] = insertvalue { double } undef, double %[[i4]], 0
; CHECK-NEXT:   ret { double } %[[i5]]
; CHECK-NEXT: }

; CHECK: define internal { float, float, float } @diffef_mad_f(float %x0, float %x1, float %x2, float %differeturn)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[i0:.+]] = fmul fast float %differeturn, %x1
; CHECK-NEXT:   %[[i1:.+]] = fmul fast float %differeturn, %x0
; CHECK-NEXT:   %[[i2:.+]] = insertvalue { float, float, float } undef, float %[[i0]], 0
; CHECK-NEXT:   %[[i3:.+]] = insertvalue { float, float, float } %[[i2]], float %[[i1]], 1
; CHECK-NEXT:   %[[i4:.+]] = insertvalue { float, float, float } %[[i3]], float %differeturn, 2
; CHECK-NEXT:   ret { float, float, float } %[[i4]]
; CHECK-NEXT: }

; CHECK: define internal { double, double, double } @diffef_clamp_d(double %x0, double %x1, double %x2, double %differeturn)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[i0:.+]] = fcmp fast olt double %x0, %x1
; CHECK-NEXT:   %[[i1:.+]] = fcmp fast olt double %x2, %x0
; CHECK-NEXT:   %[[i2:.+]] = select fast i1 %[[i1]], double 0.000000e+00, double %differeturn
; CHECK-NEXT:   %[[i3:.+]] = select fast i1 %[[i0]], double 0.000000e+00, double %[[i2]]
; CHECK-NEXT:   %[[i4:.+]] = fcmp fast olt double %x0, %x1
; CHECK-NEXT:   %[[i5:.+]] = select fast i1 %[[i4]], double %differeturn, double 0.000000e+00
; CHECK-NEXT:   %[[i6:.+]] = fcmp fast olt double %x0, %x1
; CHECK-NEXT:   %[[i7:.+]] = fcmp fast olt double %x2, %x0
; CHECK-NEXT:   %[[i8:.+]] = select fast i1 %[[i7]], double %differeturn, double 0.000000e+00
; CHECK-NEXT:   %[[i9:.+]] = select fast i1 %[[i6]], double 0.000000e+00, double %[[i8]]
; CHECK-NEXT:   %[[i10:.+]] = insertvalue { double, double, double } undef, double %[[i3]], 0
; CHECK-NEXT:   %[[i11:.+]] = insertvalue { double, double, double } %[[i10]], double %[[i5]], 1
; CHECK-NEXT:   %[[i12:.+]] = insertvalue { double, double, double } %[[i11]], double %[[i9]], 2
; CHECK-NEXT:   ret { double, double, double } %[[i12]]
; CHECK-NEXT: }

; CHECK: define internal { float, float } @diffef_powr_f(float %x0, float %x1, float %differeturn)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[i0:.+]] = fsub fast float %x1, 1.000000e+00
; CHECK-NEXT:   %[[i1:.+]] = call fast float @_Z4powrff(float %x0, float %[[i0]])
; CHECK-NEXT:   %[[i2:.+]] = fmul fast float %x1, %[[i1]]
; CHECK-NEXT:   %[[i3:.+]] = fmul fast float %differeturn, %[[i2]]
; CHECK-NEXT:   %[[i4:.+]] = fcmp fast oeq float %x0, 0.000000e+00
; CHECK-NEXT:   %[[i5:.+]] = call fast float @_Z4powrff(float %x0, float %x1)
; CHECK-NEXT:   %[[i6:.+]] = call fast float @llvm.log.f32(float %x0)
; CHECK-NEXT:   %[[i7:.+]] = fmul fast float %[[i5]], %[[i6]]
; CHECK-NEXT:   %[[i8:.+]] = select fast i1 %[[i4]], float 0.000000e+00, float %[[i7]]
; CHECK-NEXT:   %[[i9:.+]] = fmul fast float %differeturn, %[[i8]]
; CHECK-NEXT:   %[[i10:.+]] = insertvalue { float, float } undef, float %[[i3]], 0
; CHECK-NEXT:   %[[i11:.+]] = insertvalue { float, float } %[[i10]], float %[[i9]], 1
; CHECK-NEXT:   ret { float, float } %[[i11]]
; CHECK-NEXT: }

; CHECK: define internal { half, half } @diffef_min_Dh(half %x0, half %x1, half %differeturn)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[i0:.+]] = fcmp fast olt half %x0, %x1
; CHECK-NEXT:   %[[i1:.+]] = select fast i1 %[[i0]], half %differeturn, half 0.000000e+00
; CHECK-NEXT:   %[[i2:.+]] = fcmp fast olt half %x0, %x1
; CHECK-NEXT:   %[[i3:.+]] = select fast i1 %[[i2]], half 0.000000e+00, half %differeturn
; CHECK-NEXT:   %[[i4:.+]] = insertvalue { half, half } undef, half %[[i1]], 0
; CHECK-NEXT:   %[[i5:.+]] = insertvalue { half, half } %[[i4]], half %[[i3]], 1
; CHECK-NEXT:   ret { half, half } %[[i5]]
; CHECK-NEXT: }

; CHECK: define internal { float, float } @diffef_nextafter_f(float %x0, float %x1, float %differeturn)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[i0:.+]] = insertvalue { float, float } undef, float %differeturn, 0
; CHECK-NEXT:   %[[i1:.+]] = insertvalue { float, float } %[[i0]], float 0.000000e+00, 1
; CHECK-NEXT:   ret { float, float } %[[i1]]
; CHECK-NEXT: }
