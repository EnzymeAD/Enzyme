; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -enzyme-preopt=false -enzyme-max-type-offset=4 -S | FileCheck %s; fi

; The stored value is wider than -enzyme-max-type-offset and enzyme_truetype gives
; one type for all of it: every element is a double, also the ones past that offset,
; so the shadow of the constant is zero throughout.

declare double @__enzyme_fwddiff(...)

define double @g(ptr %a) noinline {
entry:
  %p = getelementptr inbounds i8, ptr %a, i64 24
  %l = load double, ptr %p, align 8
  %x = load double, ptr %a, align 8
  %r = fmul double %l, %x
  ret double %r
}

define double @f(double %x) {
entry:
  %a = alloca [4 x double], align 8
  store double %x, ptr %a, align 8
  %p = getelementptr inbounds i8, ptr %a, i64 8
  store [3 x i64] [i64 4602678819172646912, i64 4602678819172646912, i64 4602678819172646912], ptr %p, align 8, !enzyme_truetype !0
  %r = call double @g(ptr %a)
  ret double %r
}

define double @d(double %x) {
entry:
  %r = call double (...) @__enzyme_fwddiff(ptr @f, double %x, double 1.0)
  ret double %r
}

!0 = !{!"Float@double", i64 0}

; CHECK: define internal double @fwddiffef(
; CHECK: store [3 x i64] zeroinitializer, ptr %"p'ipg", align 8
