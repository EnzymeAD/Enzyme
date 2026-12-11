; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,preserve-nvvm-end" -S | FileCheck %s; fi

; @g is an available_externally import that PreserveNVVM kept alive until
; differentiation: it is external now and records its original linkage in
; prev_linkage. Its derivative must keep its own (internal) linkage when the
; end pass gives @g back its available_externally linkage; otherwise the
; derivative's body is dropped at code generation and the link fails.

define double @g(double %x) #0 {
entry:
  %m = fmul double %x, %x
  ret double %m
}

define double @f(double %x) {
entry:
  %c = call double @g(double %x)
  ret double %c
}

declare double @__enzyme_autodiff(...)

define double @test(double %x) {
entry:
  %r = call double (...) @__enzyme_autodiff(ptr @f, double %x)
  ret double %r
}

attributes #0 = { noinline "prev_fixup" "prev_linkage"="1" }

; CHECK: define available_externally double @g(double %x)
; CHECK: define internal { double } @diffeg(double %x, double %differeturn) #[[ATTR:[0-9]+]]
; CHECK-NOT: attributes #[[ATTR]] = {{.*}}prev_
