; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %loadEnzyme -enzyme-preopt=false -enzyme -mem2reg -enzyme-math-cse -instsimplify -simplifycfg -adce -S | FileCheck %s; fi
; RUN: %opt < %s %newLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,enzyme-math-cse,instsimplify,%simplifycfg,adce)" -S | FileCheck %s

; End-to-end reverse-mode AD of f(x) = my_sin(x) * my_cos(x) where
; @my_sin/@my_cos carry "enzyme_math" attributes (mirroring Julia Base.sin/cos).
; EnzymeMathCSE reuses the primal @my_sin/@my_cos calls instead of calling
; duplicate @llvm.sin.f64/@llvm.cos.f64 intrinsics in the adjoint.

declare double @my_sin(double) #0
declare double @my_cos(double) #1
declare double @__enzyme_autodiff(...)

define double @tester(double %x) {
entry:
  %s = call double @my_sin(double %x)
  %c = call double @my_cos(double %x)
  %r = fmul double %s, %c
  ret double %r
}

define double @dsquare(double %x) {
entry:
  %res = call double (...) @__enzyme_autodiff(double (double)* @tester, double %x)
  ret double %res
}

; CHECK-LABEL: define internal { double } @diffetester(double %x, double %differeturn)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %s = call double @my_sin(double %x)
; CHECK-NEXT:   %c = call double @my_cos(double %x)
; CHECK-NOT:    @llvm.sin.f64
; CHECK-NOT:    @llvm.cos.f64
; CHECK:        ret { double }

attributes #0 = { nofree noinline nosync willreturn readnone "enzyme_math"="sin" }
attributes #1 = { nofree noinline nosync willreturn readnone "enzyme_math"="cos" }
