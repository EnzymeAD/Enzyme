; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme,verify,default<O2>" -S | FileCheck %s --check-prefix=OPT
; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme,verify" -S | FileCheck %s --check-prefix=RAW
; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,verify,default<O2>" -S | %lli - | FileCheck %s --check-prefix=EVAL; fi

; Regression test for branchToCorrespondingTarget caching predecessor indices
; inside a loop with a multi-branch if/elseif chain where an earlier predecessor
; (%loop) dominates later predecessors (%b1_val, %b2_val, %b3). Previously,
; storing the branch index in each predecessor emitted conflicting stores to the
; same cache slot under the same !invariant.group, causing GVN after loop
; unrolling to fold the reverse-pass load to the dominating %loop store (0.0).

declare double @__enzyme_autodiff(ptr, ...)
declare i32 @printf(ptr, ...)

@.str = private unnamed_addr constant [6 x i8] c"%.1f\0A\00", align 1

define internal double @loop_branches(double %x) {
entry:
  br label %loop

loop:
  %iv = phi i64 [ 0, %entry ], [ %iv.next, %merge ]
  %acc = phi double [ 0.0, %entry ], [ %acc.next, %merge ]
  %c0 = fcmp olt double %x, -10.0
  br i1 %c0, label %merge, label %b1

b1:
  %c1 = fcmp olt double %x, 0.0
  br i1 %c1, label %b1_val, label %b2

b1_val:
  %v1 = fmul double %x, 2.0
  br label %merge

b2:
  %c2 = fcmp olt double %x, 10.0
  br i1 %c2, label %b2_val, label %b3

b2_val:
  %v2 = fmul double %x, 3.0
  br label %merge

b3:
  %v3 = fmul double %x, 5.0
  br label %merge

merge:
  %v = phi double [ 0.0, %loop ], [ %v1, %b1_val ], [ %v2, %b2_val ], [ %v3, %b3 ]
  %acc.next = fadd double %acc, %v
  %iv.next = add nuw nsw i64 %iv, 1
  %done = icmp eq i64 %iv.next, 2
  br i1 %done, label %exit, label %loop

exit:
  ret double %acc.next
}

define double @d_loop_branches(double %x) {
entry:
  %r = call double (ptr, ...) @__enzyme_autodiff(ptr @loop_branches, double %x)
  ret double %r
}

define i32 @main() {
entry:
  %r0 = call double @d_loop_branches(double -20.0)
  %p0 = call i32 (ptr, ...) @printf(ptr @.str, double %r0)
  %r1 = call double @d_loop_branches(double -5.0)
  %p1 = call i32 (ptr, ...) @printf(ptr @.str, double %r1)
  %r2 = call double @d_loop_branches(double 1.0)
  %p2 = call i32 (ptr, ...) @printf(ptr @.str, double %r2)
  %r3 = call double @d_loop_branches(double 20.0)
  %p3 = call i32 (ptr, ...) @printf(ptr @.str, double %r3)
  ret i32 0
}

; RAW-LABEL: define internal { double } @diffeloop_branches(
; RAW: loop:
; RAW-NOT: store i8
; RAW: b1_val:
; RAW-NOT: store i8
; RAW: b2_val:
; RAW-NOT: store i8
; RAW: b3:
; RAW-NOT: store i8
; RAW: merge:
; RAW:   [[BRPHI:%[^ ]+]] = phi i8
; RAW:   [[PHIPHI:%[^ ]+]] = phi i8
; RAW:   store i8 [[PHIPHI]], ptr {{.+}}, align 1, !invariant.group
; RAW:   store i8 [[BRPHI]], ptr {{.+}}, align 1, !invariant.group

; OPT-LABEL: define double @d_loop_branches(double %x)
; OPT-DAG: 4.000000e+00
; OPT-DAG: 6.000000e+00
; OPT-DAG: 1.000000e+01

; EVAL: 0.0
; EVAL-NEXT: 4.0
; EVAL-NEXT: 6.0
; EVAL-NEXT: 10.0
