; RUN: %opt < %s %loadPoseidon -passes=verify -S | FileCheck %s

; The plugin loads into opt, and code comes through unchanged.

define double @square(double %x) {
  %y = fmul double %x, %x
  ret double %y
}

; CHECK: define double @square(double %x)
; CHECK-NEXT: %y = fmul double %x, %x
; CHECK-NEXT: ret double %y
