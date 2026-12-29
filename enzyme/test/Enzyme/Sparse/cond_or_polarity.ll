; RUN: if [ %llvmver -ge 16 ]; then not %opt < %s %OPnewLoadEnzyme -passes="enzyme,verify" -enzyme-auto-sparsity=1 -S 2>&1 | FileCheck %s; fi

declare ptr @__enzyme_todense(...)
declare void @inner_store(i64, double) #0

define internal double @dummy_load(i64 %off) #1 {
  ret double 0.0
}

define internal void @dummy_store(double %v, i64 %off) #1 {
  ret void
}

; Positive polarity `or`: `(%j == 2) || (%opaque != 0)` goes to sparse block.
; Hardcoding `None` for `or` treated `(%opaque != 0)` as always false and
; silently dropped all iterations `j != 2`.
; CHECK: in function test_or_fcmp_pos
; CHECK: not sparse solvable(nosoltn): solutions:All
define void @test_or_fcmp_pos(double %opaque, i64 %N) {
entry:
  br label %loop

loop:
  %j = phi i64 [ 0, %entry ], [ %jnext, %s.exit ]
  %td = call ptr (...) @__enzyme_todense(ptr @dummy_load, ptr @dummy_store)
  %dv = load double, ptr %td, align 8
  %c2 = icmp eq i64 %j, 2
  %nz = fcmp une double %opaque, 0.0
  %go = or i1 %c2, %nz
  br i1 %go, label %s.do, label %s.exit

s.do:
  call void @inner_store(i64 %j, double %opaque)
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
