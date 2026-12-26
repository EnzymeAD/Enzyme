; RUN: if [ %llvmver -ge 16 ]; then not %opt < %s %OPnewLoadEnzyme -passes="enzyme,verify" -enzyme-auto-sparsity=1 -S 2>&1 | FileCheck %s; fi

declare ptr @__enzyme_todense(...)
declare void @inner_store(i64, double) #0
declare void @barrier()

define internal double @dummy_load(i64 %off) #1 {
  ret double 0.0
}

define internal void @dummy_store(double %v, i64 %off) #1 {
  ret void
}

; Sparse block has a second predecessor besides the guarding branch block.
; CHECK: in function test_multi_pred_sparse_block
; CHECK: Sparse block has multiple predecessors
define void @test_multi_pred_sparse_block(i64 %N) {
entry:
  br label %loop

loop:
  %j = phi i64 [ 0, %entry ], [ %jnext, %s.exit ]
  %td = call ptr (...) @__enzyme_todense(ptr @dummy_load, ptr @dummy_store)
  %dv = load double, ptr %td, align 8
  %c0 = icmp eq i64 %j, 0
  br i1 %c0, label %alt, label %guard

alt:
  call void @barrier()
  br label %s.do

guard:
  call void @barrier()
  %c1 = icmp eq i64 %j, 1
  br i1 %c1, label %s.do, label %s.exit

s.do:
  call void @inner_store(i64 0, double 1.0)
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
