; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme,function(mem2reg,instsimplify,%simplifycfg)" -enzyme-preopt=false -S | FileCheck %s; fi

; sinc is not an OpenCL C built-in, so _Z4sincd is the C++ function
; sinc(double) and Enzyme differentiates its body.

@scale = global double 2.000000e+00

declare double @__enzyme_autodiff(...)

define double @_Z4sincd(double %x) {
entry:
  %s = load double, ptr @scale
  %r = fmul double %x, %s
  ret double %r
}

define double @f(double %x) {
entry:
  %a = call double @_Z4sincd(double %x)
  %r = fmul double %a, %a
  ret double %r
}

define double @df(double %x) {
entry:
  %r = call double (...) @__enzyme_autodiff(ptr @f, double %x)
  ret double %r
}

; CHECK: define internal { double } @diffef(double %x, double %differeturn)
; CHECK: call {{(fast )?}}{ double } @diffe_Z4sincd(double %x, double %{{.+}})

; CHECK: define internal { double } @diffe_Z4sincd(double %x, double %differeturn)
; CHECK: %s = load double, ptr @scale
; CHECK: fmul fast double %differeturn, %s
