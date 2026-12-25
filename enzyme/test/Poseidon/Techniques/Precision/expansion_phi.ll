; RUN: %opt %newLoadEnzyme -load-pass-plugin=%poseidon_test_programs/poseidon-test-expansion-match%shlibext -passes="apply-expansion" -S %s | FileCheck %s

; A value from outside the conversion that reaches a phi over two edges of one
; block is split once in that block.
; CHECK-LABEL: define double @ex2_two_edges(
; CHECK: [[HI:%.*]] = fptrunc double %x to float
; CHECK: [[LO:%.*]] = fptrunc double {{.*}} to float
; CHECK-NEXT: switch i32 %k
; CHECK: %pair.phi.hi = phi float {{.*}}[ [[HI]], %entry ], [ [[HI]], %entry ]
; CHECK-NEXT: %pair.phi.lo = phi float {{.*}}[ [[LO]], %entry ], [ [[LO]], %entry ]
define double @ex2_two_edges(double %a, double %b, i32 %k, double %x) {
entry:
  %s = fadd double %a, %b
  switch i32 %k, label %other [
    i32 0, label %join
    i32 1, label %join
  ]

other:
  %t = fmul double %s, %b
  br label %join

join:
  %p = phi double [ %x, %entry ], [ %x, %entry ], [ %t, %other ]
  %r = fadd double %p, %s
  ret double %r
}
