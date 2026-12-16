; RUN: %opt < %s %OPnewLoadEnzyme -passes="preserve-nvvm" -S | FileCheck %s

; A function registered both as the target of a custom derivative and through
; another global is preserved as a custom derivative target, regardless of
; which registration comes first: it gets weak linkage, and it does not pick up
; the attributes of the callee it forwards to.

@__enzyme_nofree_first = global [1 x ptr] [ptr @first], align 8
@__enzyme_register_derivative_first = global [2 x ptr] [ptr @first, ptr @derivative], align 8

@__enzyme_register_derivative_second = global [2 x ptr] [ptr @second, ptr @derivative], align 8
@__enzyme_nofree_second = global [1 x ptr] [ptr @second], align 8

@__enzyme_nofree_plain = global [1 x ptr] [ptr @plain], align 8

declare double @callee(double) nounwind willreturn

define internal double @first(double %x) {
entry:
  %r = call double @callee(double %x)
  ret double %r
}

define internal double @second(double %x) {
entry:
  %r = call double @callee(double %x)
  ret double %r
}

define internal double @plain(double %x) {
entry:
  %r = call double @callee(double %x)
  ret double %r
}

define internal { double, double } @derivative(double %x, double %dx) {
entry:
  %r0 = insertvalue { double, double } undef, double %x, 0
  %r1 = insertvalue { double, double } %r0, double %dx, 1
  ret { double, double } %r1
}

; CHECK: define weak {{.*}}double @first(double %x) #[[CUSTOM:[0-9]+]]
; CHECK: define weak {{.*}}double @second(double %x) #[[CUSTOM]]
; CHECK: define {{(dso_local )?}}double @plain(double %x) #[[PLAIN:[0-9]+]]

; CHECK: attributes #[[CUSTOM]] = {
; CHECK-NOT: willreturn
; CHECK-SAME: }
; CHECK: attributes #[[PLAIN]] = { {{.*}}willreturn
