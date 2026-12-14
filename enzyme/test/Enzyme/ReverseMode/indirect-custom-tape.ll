; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s; fi

; The reverse pass of a function called through a pointer may be a custom one,
; whose tape was not allocated by Enzyme (here it is freed by the custom reverse
; pass itself). The caller of an indirect reverse pass must therefore never free
; the tape it passes.

declare ptr @malloc(i64)
declare void @free(ptr)
declare double @__enzyme_autodiff(...)

define internal { ptr, double } @augment_sq(double %x) {
entry:
  %t = call ptr @malloc(i64 8)
  store double %x, ptr %t, align 8
  %m = fmul double %x, %x
  %r0 = insertvalue { ptr, double } undef, ptr %t, 0
  %r1 = insertvalue { ptr, double } %r0, double %m, 1
  ret { ptr, double } %r1
}

define internal { double } @gradient_sq(double %x, double %differet, ptr %tape) {
entry:
  %xv = load double, ptr %tape, align 8
  call void @free(ptr %tape)
  %two = fmul double %xv, 2.000000e+00
  %d = fmul double %two, %differet
  %r = insertvalue { double } undef, double %d, 0
  ret { double } %r
}

define double @sq(double %x) noinline !enzyme_augment !0 !enzyme_gradient !1 {
entry:
  %m = fmul double %x, %x
  ret double %m
}

define double @indirect_caller(ptr %fn, double %x) noinline {
entry:
  %r = call double %fn(double %x)
  ret double %r
}

define double @f(double %x) {
entry:
  %r = call double @indirect_caller(ptr @sq, double %x)
  ret double %r
}

define double @df(double %x) {
entry:
  %d = call double (...) @__enzyme_autodiff(ptr @f, double %x)
  ret double %d
}

!0 = !{ptr @augment_sq}
!1 = !{ptr @gradient_sq}

; CHECK: @"_enzyme_reverse_sq'" = internal constant { ptr, ptr } { ptr @augment_sq, ptr @gradient_sq }

; CHECK: define internal { double } @diffeindirect_caller(ptr %fn, ptr %"fn'", double %x, double %differeturn)
; CHECK: %[[aug:.+]] = call { ptr, double } %{{.+}}(double %x)
; CHECK: %[[tape:.+]] = extractvalue { ptr, double } %[[aug]], 0
; CHECK: call { double } %{{.+}}(double %x, double %differeturn, ptr %[[tape]])
; CHECK-NOT: @free(
; CHECK: ret { double }
