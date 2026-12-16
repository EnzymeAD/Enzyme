; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme,function(mem2reg,instsimplify,%simplifycfg)" -enzyme-preopt=false -S | FileCheck %s; fi

; The OpenCL classification and relational built-ins return an integer, so a
; call to one is inactive and needs no derivative.

declare i32 @_Z5isnand(double)
declare i32 @_Z5isinfd(double)
declare i32 @_Z8isfinited(double)
declare i32 @_Z8isnormald(double)
declare i32 @_Z7signbitd(double)
declare i32 @_Z7isequaldd(double, double)
declare i32 @_Z10isnotequaldd(double, double)
declare i32 @_Z9isgreaterdd(double, double)
declare i32 @_Z14isgreaterequaldd(double, double)
declare i32 @_Z6islessdd(double, double)
declare i32 @_Z11islessequaldd(double, double)
declare i32 @_Z13islessgreaterdd(double, double)
declare i32 @_Z9isordereddd(double, double)
declare i32 @_Z11isunordereddd(double, double)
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

define double @g(double %x, double %y) {
entry:
  %c0 = call i32 @_Z7isequaldd(double %x, double %y)
  %c1 = call i32 @_Z10isnotequaldd(double %x, double %y)
  %o1 = or i32 %c0, %c1
  %c2 = call i32 @_Z9isgreaterdd(double %x, double %y)
  %o2 = or i32 %o1, %c2
  %c3 = call i32 @_Z14isgreaterequaldd(double %x, double %y)
  %o3 = or i32 %o2, %c3
  %c4 = call i32 @_Z6islessdd(double %x, double %y)
  %o4 = or i32 %o3, %c4
  %c5 = call i32 @_Z11islessequaldd(double %x, double %y)
  %o5 = or i32 %o4, %c5
  %c6 = call i32 @_Z13islessgreaterdd(double %x, double %y)
  %o6 = or i32 %o5, %c6
  %c7 = call i32 @_Z9isordereddd(double %x, double %y)
  %o7 = or i32 %o6, %c7
  %c8 = call i32 @_Z11isunordereddd(double %x, double %y)
  %o8 = or i32 %o7, %c8
  %cmp = icmp ne i32 %o8, 0
  %sq = fmul double %x, %x
  %r = select i1 %cmp, double %sq, double 0.000000e+00
  ret double %r
}

define double @dg(double %x, double %y) {
entry:
  %r = call double (...) @__enzyme_autodiff(ptr @g, double %x, metadata !"enzyme_const", double %y)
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

; CHECK: define internal { double } @diffeg(double %x, double %y, double %differeturn)
; CHECK-NOT: call {{.*}} @diffe
; CHECK: %cmp = icmp ne i32 %o8, 0
; CHECK-NEXT: %[[j0:.+]] = select {{(fast )?}}i1 %cmp, double %differeturn, double 0.000000e+00
; CHECK-NEXT: %[[j1:.+]] = fmul fast double %[[j0]], %x
; CHECK-NEXT: %[[j2:.+]] = fmul fast double %[[j0]], %x
; CHECK-NEXT: %[[j3:.+]] = fadd fast double %[[j1]], %[[j2]]
; CHECK-NEXT: %[[j4:.+]] = insertvalue { double } undef, double %[[j3]], 0
; CHECK-NEXT: ret { double } %[[j4]]
