; RUN: if [ %llvmver -ge 16 ]; then not %opt < %s %OPnewLoadEnzyme -passes="enzyme,verify" -enzyme-auto-sparsity=1 -S 2>&1 | FileCheck %s; fi

declare ptr @__enzyme_todense(...)
declare void @inner_store(i64, double) #0

define internal double @dummy_load(i64 %off) #1 {
  ret double 0.0
}

define internal void @dummy_store(double %v, i64 %off) #1 {
  ret void
}

; Sparse block computes a memory load (not hoistable by TPhiSel) feeding a
; distinct PHI value in the merge block. Replacing s1.do's terminator with
; `ret void` would break the PHI and silently drop the loaded value.
; CHECK: in function test_distinct_merge_phi
; CHECK: Sparse block feeds distinct PHI value in merge
define void @test_distinct_merge_phi(ptr %arr, i64 %N) {
entry:
  br label %loop

loop:
  %j = phi i64 [ 0, %entry ], [ %jnext, %s2.exit ]
  %td = call ptr (...) @__enzyme_todense(ptr @dummy_load, ptr @dummy_store)
  %dv = load double, ptr %td, align 8
  %c1 = icmp eq i64 %j, 1
  br i1 %c1, label %s1.do, label %s1.exit

s1.do:
  %v = load double, ptr %arr, align 8
  call void @inner_store(i64 0, double 1.0)
  br label %s1.exit

s1.exit:
  %p = phi double [ %v, %s1.do ], [ 0.0, %loop ]
  %c2 = icmp eq i64 %j, 1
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

attributes #0 = { noinline "enzyme_sparse_accumulate" }
attributes #1 = { alwaysinline }
