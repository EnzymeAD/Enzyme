; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,verify" -enzyme-preopt=false -S | FileCheck %s; fi

; Regression tests for SwitchInst with unreachable targets inside a loop whose
; allocation is rematerialized in reverse mode (prepRematerializedLoopEntry):
; 1. h_default: default is the only reachable target; remat must emit an
;    unconditional branch and must not unwrap the switch condition (which
;    DifferentialUseAnalysis does not preserve when <= 1 successor is reachable).
; 2. h_case1: default and the first case are unreachable while a later case is
;    reachable; remat must branch to that case instead of emitting unreachable.
; 3. h_subloop_latch: default is unreachable and two cases are reachable, with
;    the first reachable case targeting a subloop header (which has a %fiv PHI
;    in remat); promoting that case to the switch default must not duplicate its
;    edge.

declare noalias ptr @malloc(i64)
declare void @free(ptr)
declare double @__enzyme_autodiff(...)

define internal double @g(ptr noalias nocapture readonly %v, ptr noalias nocapture readonly %x) noinline {
entry:
  %v0 = load double, ptr %v, align 8
  %x0 = load double, ptr %x, align 8
  %m = fmul double %v0, %x0
  ret double %m
}

define internal double @h_default(ptr %x, i64 %n, double %a) noinline {
entry:
  %buf = call noalias ptr @malloc(i64 8)
  store i64 %n, ptr %buf, align 8
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %inc, %body ]
  %sum = phi double [ 0.0, %entry ], [ %nsum, %body ]
  %len = load i64, ptr %buf, align 8
  switch i64 %len, label %body [
    i64 0, label %trap0
    i64 1, label %trap1
  ]

trap0:
  unreachable

trap1:
  unreachable

body:
  %v = call noalias ptr @malloc(i64 8)
  store double %a, ptr %v, align 8
  %r = call double @g(ptr %v, ptr %x)
  call void @free(ptr %v)
  %nsum = fadd double %sum, %r
  %inc = add nuw nsw i64 %i, 1
  %cmp = icmp eq i64 %inc, %n
  br i1 %cmp, label %exit, label %loop

exit:
  call void @free(ptr %buf)
  ret double %nsum
}

define internal double @h_case1(ptr %x, i64 %n, double %a) noinline {
entry:
  %buf = call noalias ptr @malloc(i64 8)
  store i64 1, ptr %buf, align 8
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %inc, %body ]
  %sum = phi double [ 0.0, %entry ], [ %nsum, %body ]
  %len = load i64, ptr %buf, align 8
  switch i64 %len, label %trap_def [
    i64 0, label %trap0
    i64 1, label %body
  ]

trap_def:
  unreachable

trap0:
  unreachable

body:
  %v = call noalias ptr @malloc(i64 8)
  store double %a, ptr %v, align 8
  %r = call double @g(ptr %v, ptr %x)
  call void @free(ptr %v)
  %nsum = fadd double %sum, %r
  %inc = add nuw nsw i64 %i, 1
  %cmp = icmp eq i64 %inc, %n
  br i1 %cmp, label %exit, label %loop

exit:
  call void @free(ptr %buf)
  ret double %nsum
}

define internal double @h_subloop_latch(ptr %x, i64 %n, i64 %m, double %a) noinline {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %inc, %body ]
  %sum = phi double [ 0.0, %entry ], [ %nsum, %body ]
  br label %subloop

subloop:
  %j = phi i64 [ 0, %loop ], [ %jinc, %subloop ]
  %jinc = add nuw nsw i64 %j, 1
  %jcmp = icmp eq i64 %jinc, %m
  %jext = zext i1 %jcmp to i64
  switch i64 %jext, label %trap [
    i64 0, label %subloop
    i64 1, label %body
  ]

trap:
  unreachable

body:
  %v = call noalias ptr @malloc(i64 8)
  store double %a, ptr %v, align 8
  %r = call double @g(ptr %v, ptr %x)
  call void @free(ptr %v)
  %nsum = fadd double %sum, %r
  %inc = add nuw nsw i64 %i, 1
  %cmp = icmp eq i64 %inc, %n
  br i1 %cmp, label %exit, label %loop

exit:
  ret double %nsum
}

define double @f(ptr %x, i64 %n, i64 %m, double %a) {
entry:
  %r1 = call double @h_default(ptr %x, i64 %n, double %a)
  %r2 = call double @h_case1(ptr %x, i64 %n, double %a)
  %r3 = call double @h_subloop_latch(ptr %x, i64 %n, i64 %m, double %a)
  %s1 = fadd double %r1, %r2
  %s2 = fadd double %s1, %r3
  ret double %s2
}

define void @test(ptr %x, ptr %dx, i64 %n, i64 %m, double %a) {
entry:
  call double (...) @__enzyme_autodiff(ptr @f, metadata !"enzyme_dup", ptr %x, ptr %dx, i64 %n, i64 %m, metadata !"enzyme_const", double %a)
  ret void
}

; CHECK-LABEL: define internal void @diffeh_subloop_latch
; CHECK: remat_loop_subloop:
; CHECK-NEXT:   %fiv = phi i64 [ %[[INC:.+]], %remat_loop_subloop ], [ 0, %remat_loop_loop ]
; CHECK:        switch i64 %jext_unwrap, label %remat_loop_subloop [
; CHECK-NEXT:     i64 1, label %remat_loop_body
; CHECK-NEXT:   ]

; CHECK-LABEL: define internal void @diffeh_case1
; CHECK: remat_loop_loop:
; CHECK-NEXT:   br label %remat_loop_body

; CHECK-LABEL: define internal void @diffeh_default
; CHECK: remat_loop_loop:
; CHECK-NEXT:   br label %remat_loop_body
