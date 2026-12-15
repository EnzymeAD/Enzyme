; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -enzyme-preopt=false -enzyme-max-type-offset=4 -S | FileCheck %s; fi

; The store of the bits of a double past -enzyme-max-type-offset cannot be typed by
; type analysis. enzyme_stored_type gives the type of the stored value: the
; shadow gets a zero, not the bits.

declare double @__enzyme_fwddiff(...)

define double @g(ptr %a) noinline {
entry:
  %p = getelementptr inbounds i8, ptr %a, i64 8
  %l = load double, ptr %p, align 8
  %x = load double, ptr %a, align 8
  %r = fmul double %l, %x
  ret double %r
}

define double @f(double %x) {
entry:
  %a = alloca { double, double, ptr }, align 8
  store double %x, ptr %a, align 8
  %p = getelementptr inbounds i8, ptr %a, i64 8
  store i64 4602678819172646912, ptr %p, align 8, !enzyme_stored_type !0
  %q = getelementptr inbounds i8, ptr %p, i64 8
  store ptr %a, ptr %q, align 8
  %r = call double @g(ptr %a)
  ret double %r
}

define double @d(double %x) {
entry:
  %r = call double (...) @__enzyme_fwddiff(ptr @f, double %x, double 1.0)
  ret double %r
}

!0 = !{!"Unknown", i32 -1, !1}
!1 = !{!"Float@double"}

; CHECK: define internal double @fwddiffef(
; CHECK: store double %"x'", ptr %"a'ipa", align 8
; CHECK: %"p'ipg" = getelementptr inbounds i8, ptr %"a'ipa", i64 8
; CHECK: store i64 0, ptr %"p'ipg", align 8
; CHECK-NEXT: store i64 4602678819172646912, ptr %p, align 8
