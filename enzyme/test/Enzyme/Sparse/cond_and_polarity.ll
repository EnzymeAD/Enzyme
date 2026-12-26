; RUN: if [ %llvmver -ge 16 ]; then not %opt < %s %OPnewLoadEnzyme -passes="enzyme,verify" -enzyme-auto-sparsity=1 -S 2>&1 | FileCheck %s; fi

declare ptr @__enzyme_todense(...)
declare void @inner_store(i64, double) #0

define internal double @dummy_load(i64 %off) #1 {
  ret double 0.0
}

define internal void @dummy_store(double %v, i64 %off) #1 {
  ret void
}

; Negative polarity `and`: `(sum == 0)` splits via Sum2ZeroSplit into
; `((%opaque == 0) && ((%y == 0) || (%j != 2))) || ...`.
; Hardcoding `All` for `and` treated `(%opaque == 0)` as always true and
; silently dropped all iterations `j != 2`.
; CHECK: in function test_and_fcmp_neg
; CHECK: not sparse solvable(nosoltn): solutions:All
define void @test_and_fcmp_neg(double %opaque, double %y, i64 %N) {
entry:
  br label %loop

loop:
  %j = phi i64 [ 0, %entry ], [ %jnext, %s.exit ]
  %td = call ptr (...) @__enzyme_todense(ptr @dummy_load, ptr @dummy_store)
  %dv = load double, ptr %td, align 8
  %c2 = icmp eq i64 %j, 2
  %m2 = select fast i1 %c2, double %y, double 0.0
  %sum = fadd fast double %opaque, %m2
  %z = fcmp fast oeq double %sum, 0.0
  br i1 %z, label %s.exit, label %s.do

s.do:
  call void @inner_store(i64 %j, double %sum)
  br label %s.exit

s.exit:
  %jnext = add nuw i64 %j, 1
  %done = icmp eq i64 %jnext, %N
  br i1 %done, label %exit, label %loop

exit:
  ret void
}

attributes #0 = { noinline "enzyme_sparse_accumulate" }
attributes #1 = { alwaysinline }
