; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,function(sroa,instsimplify,%simplifycfg)" -enzyme-preopt=false -enzyme-max-type-offset=4 -S | FileCheck %s; fi

; The stored value is wider than -enzyme-max-type-offset: the types enzyme_truetype
; gives for its bytes past that offset must not be lost. The shadow keeps the integer
; and gets a zero for the bits of the double.

declare double @__enzyme_fwddiff(...)

define double @g(ptr %a) noinline {
entry:
  %p = getelementptr inbounds i8, ptr %a, i64 16
  %l = load double, ptr %p, align 8
  %x = load double, ptr %a, align 8
  %r = fmul double %l, %x
  ret double %r
}

define double @f(double %x) {
entry:
  %a = alloca { double, i64, double }, align 8
  store double %x, ptr %a, align 8
  %p = getelementptr inbounds i8, ptr %a, i64 8
  store [2 x i64] [i64 7, i64 4602678819172646912], ptr %p, align 8, !enzyme_truetype !0
  %r = call double @g(ptr %a)
  ret double %r
}

define double @d(double %x) {
entry:
  %r = call double (...) @__enzyme_fwddiff(ptr @f, double %x, double 1.0)
  ret double %r
}

!0 = !{!"Integer", i64 0, !"Float@double", i64 8}

; CHECK: define internal double @fwddiffef(
; CHECK: store i64 7, ptr %"p'ipg", align 8
; CHECK-NEXT: %[[q:.+]] = getelementptr inbounds i8, ptr %"p'ipg", i64 8
; CHECK-NEXT: store i64 0, ptr %[[q]], align 8
