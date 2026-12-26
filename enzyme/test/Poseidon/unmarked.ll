; RUN: %opt < %s %newLoadEnzyme -passes="poseidon" -S | FileCheck %s

define double @square(double %x) {
  %y = fmul double %x, %x
  ret double %y
}

; CHECK: define double @square(double %x)
; CHECK-NEXT:   %y = fmul double %x, %x
; CHECK-NEXT:   ret double %y
