; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme,function(mem2reg,instsimplify,%simplifycfg)" -enzyme-preopt=false -S | FileCheck %s; fi

; nextafter(x, y) moves x by one unit in the last place: its derivative is 1
; in x and 0 in y.

declare double @nextafter(double, double)
declare { double, double } @__enzyme_autodiff.s2d(...)

define double @f(double %x0, double %x1) {
entry:
  %r = call double @nextafter(double %x0, double %x1)
  ret double %r
}

define { double, double } @df(double %x0, double %x1) {
entry:
  %r = call { double, double } (...) @__enzyme_autodiff.s2d(ptr @f, double %x0, double %x1)
  ret { double, double } %r
}

; CHECK: define internal { double, double } @diffef(double %x0, double %x1, double %differeturn)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[i0:.+]] = insertvalue { double, double } undef, double %differeturn, 0
; CHECK-NEXT:   %[[i1:.+]] = insertvalue { double, double } %[[i0]], double 0.000000e+00, 1
; CHECK-NEXT:   ret { double, double } %[[i1]]
; CHECK-NEXT: }
