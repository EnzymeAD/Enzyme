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

; A reader outside the conversion gets the FP64 value an edge brings, not the
; pair it rounds to; a start the pair holds exactly needs no FP64 phi.
; CHECK-LABEL: define double @ex2_reader(
; CHECK: [[JOIN:%.*]] = fadd double
; CHECK-NEXT: br label %join
; CHECK: %p = phi double [ %x, %entry ], [ [[JOIN]], %then ]
; CHECK: call void @read(double %p)
define double @ex2_reader(double %a, double %b, i1 %c, double %x) {
entry:
  br i1 %c, label %then, label %join

then:
  %t = fmul double %a, %b
  br label %join

join:
  %p = phi double [ %x, %entry ], [ %t, %then ]
  call void @read(double %p)
  %r = fadd double %p, %b
  ret double %r
}

; CHECK-LABEL: define double @ex2_zero_start(
; CHECK-NOT: phi double
; CHECK: call void @read(
define double @ex2_zero_start(double %a, double %b, i1 %c) {
entry:
  br i1 %c, label %then, label %join

then:
  %t = fmul double %a, %b
  br label %join

join:
  %p = phi double [ 0.0, %entry ], [ %t, %then ]
  call void @read(double %p)
  %r = fadd double %p, %b
  ret double %r
}

declare void @read(double)
