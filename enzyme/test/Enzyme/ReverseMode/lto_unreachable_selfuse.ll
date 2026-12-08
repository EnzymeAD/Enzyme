; RUN: if [ %llvmver -ge 20 ]; then %opt %loadLLDEnzymeOpt -passes="lto<O3>" %s -S -o - | FileCheck %s; fi

; Enzyme's LTO prefix runs ConstraintElimination, which folds the guard
; below (x < y, y < z => x < z), then JumpThreading, which leaves loop.new
; unreachable from the entry with its PHIs replaced by their back-edge
; values: %iv.next.3 = add %iv.next.3, 4 uses itself. Type analysis of @f
; (before Enzyme preprocesses its clone) then recursed without end in
; findLoopIndices. Unreachable blocks are deleted before Enzyme runs.
; Reduced from MITgcm obcs_ctrl (obcs_copy_uv_n_ inlined into dynamics_).

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

define void @f(ptr %p, i64 %n, i64 %s, i64 %k, double %v, i64 %x, i64 %y, i64 %z) noinline {
entry:
  %a = icmp slt i64 %x, %y
  br i1 %a, label %e2, label %exit

e2:
  %b = icmp slt i64 %y, %z
  br i1 %b, label %guard, label %exit

guard:
  %c = icmp slt i64 %x, %z
  br i1 %c, label %exit, label %loop.new

loop.new:
  %iv = phi i64 [ %iv.next.3, %loop.new ], [ %s, %guard ]
  %cnt = phi i64 [ %cnt.next, %loop.new ], [ %n, %guard ]
  %idx = mul nsw i64 %iv, 288
  %g1 = getelementptr i8, ptr %p, i64 %idx
  %g2 = getelementptr i8, ptr %g1, i64 288
  %g3 = getelementptr nusw nuw [8 x i8], ptr %g2, i64 %k
  store double %v, ptr %g3, align 8
  %iv.next.3 = add nsw i64 %iv, 4
  %cnt.next = add nsw i64 %cnt, -4
  %cmp = icmp sgt i64 %cnt, 4
  br i1 %cmp, label %loop.new, label %exit

exit:
  ret void
}

declare void @__enzyme_autodiff(...)

define void @grad(ptr %p, ptr %dp, i64 %n, i64 %s, i64 %k, double %v, i64 %x, i64 %y, i64 %z) {
  call void (...) @__enzyme_autodiff(ptr @f, ptr %p, ptr %dp, i64 %n, i64 %s, i64 %k, double %v, i64 %x, i64 %y, i64 %z)
  ret void
}

; CHECK: define void @grad(
; CHECK-NOT: __enzyme_autodiff
; CHECK: ret void
