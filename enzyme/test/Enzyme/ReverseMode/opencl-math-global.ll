; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme,function(mem2reg,instsimplify,%simplifycfg)" -enzyme-preopt=false -S | FileCheck %s; fi

; An OpenCL math built-in does not touch memory, so the shadow of a global that
; is used next to one can be local to the derivative.

@g = internal global double 0.000000e+00

declare double @_Z3sind(double)
declare double @__enzyme_autodiff(...)

define double @f(double %x) {
entry:
  store double %x, ptr @g
  %s = call double @_Z3sind(double %x)
  %gv = load double, ptr @g
  %r = fmul double %s, %gv
  ret double %r
}

define double @df(double %x) {
entry:
  %r = call double (...) @__enzyme_autodiff(ptr @f, double %x)
  ret double %r
}

; CHECK: define internal { double } @diffef(double %x, double %differeturn)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %"g'ipa" = alloca double, align 8
; CHECK-NEXT:   call void @llvm.memset.p0.i64(ptr nonnull %"g'ipa", i8 0, i64 8, i1 false)
; CHECK-NEXT:   store double %x, ptr @g, align 8
; CHECK-NEXT:   %s = call double @_Z3sind(double %x)
; CHECK-NEXT:   %gv = load double, ptr @g, align 8
; CHECK-NEXT:   %[[i0:.+]] = fmul fast double %differeturn, %gv
; CHECK-NEXT:   %[[i1:.+]] = call fast double @llvm.cos.f64(double %x)
; CHECK-NEXT:   %[[i2:.+]] = fmul fast double %[[i0]], %[[i1]]
; CHECK-NEXT:   %[[i3:.+]] = load double, ptr %"g'ipa", align 8
; CHECK-NEXT:   store double 0.000000e+00, ptr %"g'ipa", align 8
; CHECK-NEXT:   %[[i4:.+]] = fadd fast double %[[i2]], %[[i3]]
; CHECK-NEXT:   %[[i5:.+]] = insertvalue { double } undef, double %[[i4]], 0
; CHECK-NEXT:   ret { double } %[[i5]]
; CHECK-NEXT: }
