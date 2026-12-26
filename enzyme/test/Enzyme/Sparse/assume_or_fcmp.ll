; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,verify" -enzyme-auto-sparsity=1 -S | FileCheck %s; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,verify" -enzyme-auto-sparsity=1 -S | %lli - | FileCheck %s --check-prefix=EVAL; fi

@acc = internal global double 0.0
@.fmt = private unnamed_addr constant [8 x i8] c"v=%.1f\0A\00"

declare i32 @printf(ptr, ...)
declare ptr @__enzyme_todense(...)
declare void @llvm.assume(i1)

define internal void @inner_store(double %val) #0 {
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

; `assume((%flag != 0) || (%x == 0.0))` does NOT imply `%flag != 0`.
; Parsing assumptions with `Constraints::all()` prevents falsely assuming
; `%flag != 0` and collapsing `(%j == 0) && (%flag == 0)` to `None`.
; CHECK-LABEL: define void @test_assume_or_fcmp(
; CHECK: call void @test_assume_or_fcmp.loop(
define void @test_assume_or_fcmp(i64 %flag, double %x, i64 %N) {
entry:
  %fnz = icmp ne i64 %flag, 0
  %xz = fcmp oeq double %x, 0.0
  %ass = or i1 %fnz, %xz
  call void @llvm.assume(i1 %ass)
  br label %loop

loop:
  %j = phi i64 [ 0, %entry ], [ %jnext, %s.exit ]
  %td = call ptr (...) @__enzyme_todense(ptr @dummy_load, ptr @dummy_store)
  %dv = load double, ptr %td, align 8
  %c0 = icmp eq i64 %j, 0
  %fz = icmp eq i64 %flag, 0
  %go = and i1 %c0, %fz
  br i1 %go, label %s.do, label %s.exit

s.do:
  call void @inner_store(double 7.0)
  br label %s.exit

s.exit:
  %jnext = add nuw i64 %j, 1
  %done = icmp eq i64 %jnext, %N
  br i1 %done, label %exit, label %loop

exit:
  ret void
}

define i32 @main() {
  call void @test_assume_or_fcmp(i64 0, double 0.0, i64 3)
  %v = load double, ptr @acc, align 8
  call i32 (ptr, ...) @printf(ptr @.fmt, double %v)
  ret i32 0
}

attributes #0 = { noinline "enzyme_sparse_accumulate" }
attributes #1 = { alwaysinline }

; EVAL: v=7.0
