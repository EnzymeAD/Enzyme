; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,verify" -enzyme-auto-sparsity=1 -S | FileCheck %s; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,verify" -enzyme-auto-sparsity=1 -S | %lli - | FileCheck %s --check-prefix=EVAL; fi

@J = internal global [3 x [3 x double]] zeroinitializer, align 16
@in = internal constant [3 x double] [double 5.0, double 2.0, double 3.0], align 16
@ctr = internal global i64 0
@.fmt_row = private unnamed_addr constant [20 x i8] c"row:%.1f %.1f %.1f\0A\00"
@.fmt_i = private unnamed_addr constant [10 x i8] c"i:%s=%ld\0A\00"
@.s_hoist_t = private unnamed_addr constant [8 x i8] c"hoist_t\00"
@.s_hoist_f = private unnamed_addr constant [8 x i8] c"hoist_f\00"
@.s_loop = private unnamed_addr constant [9 x i8] c"loopback\00"

declare i32 @printf(ptr, ...)
declare ptr @__enzyme_todense(...)

define internal void @inner_store(i64 %row, i64 %col, double %val) #0 {
  %p = getelementptr inbounds [3 x [3 x double]], ptr @J, i64 0, i64 %row, i64 %col
  %cur = load double, ptr %p, align 8
  %nxt = fadd double %cur, %val
  store double %nxt, ptr %p, align 8
  ret void
}

define internal void @acc(i64 %off, double %v) #0 {
  ret void
}

define internal double @seed_load(i64 %off, i64 %col) #1 {
  %idx = lshr exact i64 %off, 3
  %c = icmp eq i64 %idx, %col
  %r = uitofp i1 %c to double
  ret double %r
}

define internal void @nostore(double %v, i64 %off, i64 %col) #1 {
  ret void
}

define internal double @zero_load(i64 %off) #1 {
  ret double 0.0
}

define internal void @acc_store(double %v, i64 %off) #1 {
entry:
  %nz = fcmp une double %v, 0.0
  br i1 %nz, label %do, label %end
do:
  call void @acc(i64 %off, double %v)
  br label %end
end:
  ret void
}

define void @barrier() noinline {
  call void asm sideeffect "", ""()
  ret void
}

define void @sink_i(ptr %name, i64 %x) noinline {
  call i32 (ptr, ...) @printf(ptr @.fmt_i, ptr %name, i64 %x)
  ret void
}

define i1 @step() noinline {
  %v = load i64, ptr @ctr, align 8
  %n = add i64 %v, 1
  store i64 %n, ptr @ctr, align 8
  %cont = icmp slt i64 %n, 2
  ret i1 %cont
}

; 1. Forward-mode Jacobian of f = (z, -y, -x + y*z) where InstCombine on LLVM 20+
;    folds `select %c1, %z, 0.0` into a PHI after `br i1 %c1, %s1.do, %s1.exit`
;    (false branch leads directly to merge) and %z is an already-dominating load.
; CHECK-LABEL: define void @jac_fwd_false_branch(
; CHECK-DAG: call void @jac_fwd_false_branch.loop(i64 %{{.+}}, i64 2, ptr %in, i64 0, i64 %N)
; CHECK-DAG: call void @jac_fwd_false_branch.loop(i64 %{{.+}}, i64 1, ptr %in, i64 1, i64 %N)
; CHECK-DAG: call void @jac_fwd_false_branch.loop(i64 %{{.+}}, i64 0, ptr %in, i64 2, i64 %N)
; CHECK-DAG: call void @jac_fwd_false_branch.loop(i64 %{{.+}}, i64 1, ptr %in, i64 2, i64 %N)
; CHECK-DAG: call void @jac_fwd_false_branch.loop(i64 %{{.+}}, i64 2, ptr %in, i64 2, i64 %N)
define void @jac_fwd_false_branch(ptr %in, i64 %N) {
entry:
  %cmp0 = icmp eq i64 %N, 0
  br i1 %cmp0, label %exit, label %loop.preheader

loop.preheader:
  br label %loop

loop:
  %j = phi i64 [ %jnext, %s2.exit ], [ 0, %loop.preheader ]
  %td = call ptr (...) @__enzyme_todense(ptr @zero_load, ptr @nostore)
  %dv = load double, ptr %td, align 8
  %py = getelementptr inbounds i8, ptr %in, i64 8
  %y = load double, ptr %py, align 8
  %pz = getelementptr inbounds i8, ptr %in, i64 16
  %z = load double, ptr %pz, align 8
  %c0 = icmp eq i64 %j, 0
  %dx = uitofp i1 %c0 to double
  %c1 = icmp eq i64 %j, 1
  %dy = uitofp i1 %c1 to double
  %c2 = icmp eq i64 %j, 2
  br i1 %c2, label %s0.do, label %s0.exit

s0.do:
  %dz = uitofp i1 %c2 to double
  call void @inner_store(i64 0, i64 %j, double %dz)
  br label %s0.exit

s0.exit:
  br i1 %c1, label %s1.do, label %s1.exit

s1.do:
  %df1 = fneg fast double %dy
  call void @inner_store(i64 1, i64 %j, double %df1)
  br label %s1.exit

s1.exit:
  %m1 = phi double [ %z, %s1.do ], [ 0.000000e+00, %s0.exit ]
  %m2 = select fast i1 %c2, double %y, double 0.000000e+00
  %s = fadd fast double %m1, %m2
  %df2 = fsub fast double %s, %dx
  %z2 = fcmp fast oeq double %df2, 0.000000e+00
  br i1 %z2, label %s2.exit, label %s2.do

s2.do:
  call void @inner_store(i64 2, i64 %j, double %df2)
  br label %s2.exit

s2.exit:
  %jnext = add nuw i64 %j, 1
  %done = icmp eq i64 %jnext, %N
  br i1 %done, label %exit.loopexit, label %loop

exit.loopexit:
  br label %exit

exit:
  ret void
}

; 2. False branch leads directly to merge while true branch computes a pure
;    value that can be hoisted before the branch and selected on %cond.
; CHECK-LABEL: define void @test_false_branch_hoist(
; CHECK: %[[V:.+]] = add i64 %x, 1
; CHECK: br i1 %cond, label %then, label %merge
; CHECK: merge:
; CHECK-NEXT: %[[SEL:.+]] = select i1 %cond, i64 %[[V]], i64 7
; CHECK-NEXT: call void @sink_i(ptr %name, i64 %[[SEL]])
define void @test_false_branch_hoist(ptr %name, i1 %cond, i64 %x, i64 %n) {
entry:
  br label %outer

outer:
  %c = phi i64 [ 0, %entry ], [ %cnext, %outer.latch ]
  %dx = call ptr (...) @__enzyme_todense(ptr @seed_load, ptr @nostore, i64 %c)
  %dy = call ptr (...) @__enzyme_todense(ptr @zero_load, ptr @acc_store)
  br i1 %cond, label %then, label %merge

then:
  %v = add i64 %x, 1
  call void @barrier()
  br label %merge

merge:
  %p = phi i64 [ %v, %then ], [ 7, %outer ]
  call void @sink_i(ptr %name, i64 %p)
  br label %inner

inner:
  %i = phi i64 [ 0, %merge ], [ %inext, %inner ]
  %pa = getelementptr inbounds double, ptr %dx, i64 %i
  %val = load double, ptr %pa, align 8
  %q = getelementptr inbounds double, ptr %dy, i64 %i
  store double %val, ptr %q, align 8
  %inext = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %inext, %n
  br i1 %done, label %outer.latch, label %inner

outer.latch:
  %cnext = add nuw nsw i64 %c, 1
  %cdone = icmp eq i64 %cnext, %n
  br i1 %cdone, label %exit, label %outer

exit:
  ret void
}

; 3. Irreducible loop where %other has two predecessors (%outer and %merge):
;    TPhiSel must not fold %p into a select on %cond.
; CHECK-LABEL: define void @test_multi_pred_else(
; CHECK: merge:
; CHECK-NEXT: %p = phi i64 [ 10, %outer ], [ 42, %other ]
define void @test_multi_pred_else(i1 %cond, i64 %n) {
entry:
  br label %outer

outer:
  %c = phi i64 [ 0, %entry ], [ %cnext, %outer.latch ]
  %dx = call ptr (...) @__enzyme_todense(ptr @seed_load, ptr @nostore, i64 %c)
  %dy = call ptr (...) @__enzyme_todense(ptr @zero_load, ptr @acc_store)
  br i1 %cond, label %merge, label %other

other:
  br label %merge

merge:
  %p = phi i64 [ 10, %outer ], [ 42, %other ]
  %cont = call i1 @step()
  br i1 %cont, label %other, label %inner

inner:
  %i = phi i64 [ 0, %merge ], [ %inext, %inner ]
  %pa = getelementptr inbounds double, ptr %dx, i64 %i
  %val = load double, ptr %pa, align 8
  %q = getelementptr inbounds double, ptr %dy, i64 %i
  store double %val, ptr %q, align 8
  %inext = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %inext, %n
  br i1 %done, label %outer.latch, label %inner

outer.latch:
  call void @sink_i(ptr @.s_loop, i64 %p)
  %cnext = add nuw nsw i64 %c, 1
  %cdone = icmp eq i64 %cnext, %n
  br i1 %cdone, label %exit, label %outer

exit:
  ret void
}

define i32 @main() {
  call void @jac_fwd_false_branch(ptr @in, i64 3)
  %r00 = load double, ptr @J
  %r01 = load double, ptr getelementptr inbounds ([3 x [3 x double]], ptr @J, i64 0, i64 0, i64 1)
  %r02 = load double, ptr getelementptr inbounds ([3 x [3 x double]], ptr @J, i64 0, i64 0, i64 2)
  call i32 (ptr, ...) @printf(ptr @.fmt_row, double %r00, double %r01, double %r02)
  %r10 = load double, ptr getelementptr inbounds ([3 x [3 x double]], ptr @J, i64 0, i64 1, i64 0)
  %r11 = load double, ptr getelementptr inbounds ([3 x [3 x double]], ptr @J, i64 0, i64 1, i64 1)
  %r12 = load double, ptr getelementptr inbounds ([3 x [3 x double]], ptr @J, i64 0, i64 1, i64 2)
  call i32 (ptr, ...) @printf(ptr @.fmt_row, double %r10, double %r11, double %r12)
  %r20 = load double, ptr getelementptr inbounds ([3 x [3 x double]], ptr @J, i64 0, i64 2, i64 0)
  %r21 = load double, ptr getelementptr inbounds ([3 x [3 x double]], ptr @J, i64 0, i64 2, i64 1)
  %r22 = load double, ptr getelementptr inbounds ([3 x [3 x double]], ptr @J, i64 0, i64 2, i64 2)
  call i32 (ptr, ...) @printf(ptr @.fmt_row, double %r20, double %r21, double %r22)
  call void @test_false_branch_hoist(ptr @.s_hoist_t, i1 true, i64 41, i64 1)
  call void @test_false_branch_hoist(ptr @.s_hoist_f, i1 false, i64 41, i64 1)
  call void @test_multi_pred_else(i1 true, i64 1)
  ret i32 0
}

attributes #0 = { noinline "enzyme_sparse_accumulate" }
attributes #1 = { alwaysinline }

; EVAL: row:0.0 0.0 1.0
; EVAL-NEXT: row:0.0 -1.0 0.0
; EVAL-NEXT: row:-1.0 3.0 2.0
; EVAL-NEXT: i:hoist_t=42
; EVAL-NEXT: i:hoist_f=7
; EVAL-NEXT: i:loopback=42
