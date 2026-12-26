; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,verify" -enzyme-auto-sparsity=1 -S | FileCheck %s; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,verify" -enzyme-auto-sparsity=1 -S | %lli - | FileCheck %s --check-prefix=EVAL; fi

@acc = internal global double 0.0
@.fmt = private unnamed_addr constant [8 x i8] c"v=%.1f\0A\00"

declare i32 @printf(ptr, ...)
declare ptr @__enzyme_todense(...)

define internal void @inner_store(i64 %col, double %val) #0 {
  %cur = load double, ptr @acc, align 8
  %nxt = fadd double %cur, %val
  store double %nxt, ptr @acc, align 8
  ret void
}

define internal double @dummy_load(i64 %off) #1 {
  ret double 0.0
}

define internal void @dummy_store(double %v, i64 %off) #1 {
  ret void
}

; Differentiating fabs produces `select (u < 0), (select (j == 10), -240, 0),
; (select (j == 10), 240, 0)`. Checking `df == 0` lowers to
; `((u < 0) && (j != 10)) || (!(u < 0) && (j != 10))`. Factoring
; `(a && x) || (b && x) -> (a || b) && x` lets `OrReplace` cancel `a || !a`
; to `true`, simplifying the condition directly to `j != 10`.
; CHECK-LABEL: define void @test_or_and_factor(
; CHECK: call void @test_or_and_factor.loop(i64 %{{.+}}, i64 10, double %u, i64 0, i64 %N)
; CHECK-LABEL: define internal void @test_or_and_factor.loop(
; CHECK-NOT: fcmp uge
; CHECK-NOT: = or i1
; CHECK: call void @inner_store(i64 %loop.idx, double %df)
define void @test_or_and_factor(double %u, i64 %N) {
entry:
  br label %loop

loop:
  %j = phi i64 [ 0, %entry ], [ %jnext, %s.exit ]
  %td = call ptr (...) @__enzyme_todense(ptr @dummy_load, ptr @dummy_store)
  %dv = load double, ptr %td, align 8
  %c10 = icmp eq i64 %j, 10
  %pos = select i1 %c10, double 240.0, double 0.0
  %neg = select i1 %c10, double -240.0, double 0.0
  %lt = fcmp fast olt double %u, 0.0
  %df = select fast i1 %lt, double %neg, double %pos
  %z = fcmp oeq double %df, 0.0
  br i1 %z, label %s.exit, label %s.do

s.do:
  call void @inner_store(i64 %j, double %df)
  br label %s.exit

s.exit:
  %jnext = add nuw i64 %j, 1
  %done = icmp eq i64 %jnext, %N
  br i1 %done, label %exit, label %loop

exit:
  ret void
}

define i32 @main() {
  call void @test_or_and_factor(double -1.0, i64 12)
  %v1 = load double, ptr @acc, align 8
  call i32 (ptr, ...) @printf(ptr @.fmt, double %v1)
  store double 0.0, ptr @acc, align 8
  call void @test_or_and_factor(double 1.0, i64 12)
  %v2 = load double, ptr @acc, align 8
  call i32 (ptr, ...) @printf(ptr @.fmt, double %v2)
  ret i32 0
}

attributes #0 = { noinline "enzyme_sparse_accumulate" }
attributes #1 = { alwaysinline }

; EVAL: v=-240.0
; EVAL-NEXT: v=240.0
