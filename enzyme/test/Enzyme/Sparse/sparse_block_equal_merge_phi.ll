; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,verify" -enzyme-auto-sparsity=1 -S | FileCheck %s; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,verify" -enzyme-auto-sparsity=1 -S | %lli - | FileCheck %s --check-prefix=EVAL; fi

@J = internal global [2 x double] zeroinitializer, align 16
@.fmt = private unnamed_addr constant [13 x i8] c"r=%.1f %.1f\0A\00"

declare i32 @printf(ptr, ...)
declare ptr @__enzyme_todense(...)

define internal void @inner_store(i64 %idx, double %val) #0 {
  %p = getelementptr inbounds [2 x double], ptr @J, i64 0, i64 %idx
  %cur = load double, ptr %p, align 8
  %nxt = fadd double %cur, %val
  store double %nxt, ptr %p, align 8
  ret void
}

define internal double @dummy_load(i64 %off) #1 {
  ret double 0.0
}

define internal void @dummy_store(double %v, i64 %off) #1 {
  ret void
}

; Merge block has 3 predecessors (guard, s1.do, other) with a PHI carrying the
; same value (%a) on both guard->merge and s1.do->merge. Sparsification is
; valid, and removing s1.do as a predecessor of merge keeps the PHI valid.
; CHECK-LABEL: define void @test_equal_merge_phi_3preds(
; CHECK: call void @test_equal_merge_phi_3preds.loop(
; CHECK-LABEL: define internal void @test_equal_merge_phi_3preds.loop(
; CHECK: merge:
; CHECK-NEXT: %p = phi double [ %a, %guard ], [ %b, %{{.+}} ]
define void @test_equal_merge_phi_3preds(i1 %flag, double %a, double %b, i64 %N) {
entry:
  br label %loop

loop:
  %j = phi i64 [ 0, %entry ], [ %jnext, %s2.exit ]
  %td = call ptr (...) @__enzyme_todense(ptr @dummy_load, ptr @dummy_store)
  %dv = load double, ptr %td, align 8
  br i1 %flag, label %guard, label %other

other:
  br label %merge

guard:
  %c1 = icmp eq i64 %j, 1
  br i1 %c1, label %s1.do, label %merge

s1.do:
  call void @inner_store(i64 0, double 3.0)
  br label %merge

merge:
  %p = phi double [ %a, %guard ], [ %a, %s1.do ], [ %b, %other ]
  %c2 = icmp eq i64 %j, 2
  br i1 %c2, label %s2.do, label %s2.exit

s2.do:
  call void @inner_store(i64 1, double %p)
  br label %s2.exit

s2.exit:
  %jnext = add nuw i64 %j, 1
  %done = icmp eq i64 %jnext, %N
  br i1 %done, label %exit, label %loop

exit:
  ret void
}

define i32 @main() {
  call void @test_equal_merge_phi_3preds(i1 true, double 10.0, double 20.0, i64 3)
  %v0 = load double, ptr @J
  %v1 = load double, ptr getelementptr inbounds ([2 x double], ptr @J, i64 0, i64 1)
  call i32 (ptr, ...) @printf(ptr @.fmt, double %v0, double %v1)
  store double 0.0, ptr @J
  store double 0.0, ptr getelementptr inbounds ([2 x double], ptr @J, i64 0, i64 1)
  call void @test_equal_merge_phi_3preds(i1 false, double 10.0, double 20.0, i64 3)
  %w0 = load double, ptr @J
  %w1 = load double, ptr getelementptr inbounds ([2 x double], ptr @J, i64 0, i64 1)
  call i32 (ptr, ...) @printf(ptr @.fmt, double %w0, double %w1)
  ret i32 0
}

attributes #0 = { noinline "enzyme_sparse_accumulate" }
attributes #1 = { alwaysinline }

; EVAL: r=3.0 10.0
; EVAL-NEXT: r=0.0 20.0
