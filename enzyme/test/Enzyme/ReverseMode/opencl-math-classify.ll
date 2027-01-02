; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme,function(mem2reg,instsimplify,%simplifycfg)" -enzyme-preopt=false -S | FileCheck %s; fi

; The OpenCL classification built-ins return an integer, so a call to one is
; inactive and needs no derivative.

declare i32 @_Z5isnand(double)
declare i32 @_Z5isinfd(double)
declare i32 @_Z8isfinited(double)
declare i32 @_Z8isnormald(double)
declare i32 @_Z7signbitd(double)
declare double @__enzyme_autodiff(...)

define double @f(double %x) {
entry:
  %nan = call i32 @_Z5isnand(double %x)
  %inf = call i32 @_Z5isinfd(double %x)
  %fin = call i32 @_Z8isfinited(double %x)
  %nrm = call i32 @_Z8isnormald(double %x)
  %sgn = call i32 @_Z7signbitd(double %x)
  %a = or i32 %nan, %inf
  %b = or i32 %fin, %nrm
  %c = or i32 %a, %b
  %d = or i32 %c, %sgn
  %cmp = icmp ne i32 %d, 0
  %sq = fmul double %x, %x
  %r = select i1 %cmp, double %sq, double 0.000000e+00
  ret double %r
}

define double @df(double %x) {
entry:
  %r = call double (...) @__enzyme_autodiff(ptr @f, double %x)
  ret double %r
}

; CHECK: define internal { double } @diffef(double %x, double %differeturn)
; CHECK-NOT: call {{.*}} @diffe
; CHECK: %cmp = icmp ne i32 %d, 0
; CHECK-NEXT: %[[i0:.+]] = select {{(fast )?}}i1 %cmp, double %differeturn, double 0.000000e+00
; CHECK-NEXT: %[[i1:.+]] = fmul fast double %[[i0]], %x
; CHECK-NEXT: %[[i2:.+]] = fmul fast double %[[i0]], %x
; CHECK-NEXT: %[[i3:.+]] = fadd fast double %[[i1]], %[[i2]]
; CHECK-NEXT: %[[i4:.+]] = insertvalue { double } undef, double %[[i3]], 0
; CHECK-NEXT: ret { double } %[[i4]]
