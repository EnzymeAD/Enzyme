; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -S | FileCheck %s

; Verifies that CacheAnalysis uses exact BLAS scalar sizes and
; overwritesToMemoryReadBy so adjacent struct fields and SCEV-disjoint array
; accesses are not falsely marked overwritten.

%struct.Params = type { double, double }

declare void @dscal_(ptr, ptr, ptr, ptr)
declare void @__enzyme_autodiff(...)

; 1. Adjacent struct fields: overwriting p->beta must not force caching p->alpha.
define void @f_loop_struct(i32 %iters, i32 %n, ptr %x, ptr noalias %p) {
entry:
  %n_a = alloca i32, align 4
  %inc_a = alloca i32, align 4
  store i32 %n, ptr %n_a, align 4
  store i32 1, ptr %inc_a, align 4
  %alpha_p = getelementptr inbounds %struct.Params, ptr %p, i64 0, i32 0
  %beta_p = getelementptr inbounds %struct.Params, ptr %p, i64 0, i32 1
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %inext, %loop ]
  call void @dscal_(ptr %n_a, ptr %alpha_p, ptr %x, ptr %inc_a)
  %i_fp = sitofp i32 %i to double
  store double %i_fp, ptr %beta_p, align 8
  %inext = add nuw nsw i32 %i, 1
  %cond = icmp slt i32 %inext, %iters
  br i1 %cond, label %loop, label %exit
exit:
  ret void
}

define void @rev_loop_struct(i32 %iters, i32 %n, ptr %x, ptr %dx, ptr %p) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_loop_struct, i32 %iters, i32 %n, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %p)
  ret void
}

; 2. SCEV-disjoint array shift: writing alphas[i] never overwrites alphas[i - 1].
define void @f_loop_scev(i64 %iters, i32 %n, ptr %x, ptr noalias %alphas) {
entry:
  %n_a = alloca i32, align 4
  %inc_a = alloca i32, align 4
  store i32 %n, ptr %n_a, align 4
  store i32 1, ptr %inc_a, align 4
  br label %loop
loop:
  %i = phi i64 [ 1, %entry ], [ %inext, %loop ]
  %prev = add nuw nsw i64 %i, -1
  %al_p = getelementptr inbounds double, ptr %alphas, i64 %prev
  call void @dscal_(ptr %n_a, ptr %al_p, ptr %x, ptr %inc_a)
  %wr_p = getelementptr inbounds double, ptr %alphas, i64 %i
  store double 2.0, ptr %wr_p, align 8
  %inext = add nuw nsw i64 %i, 1
  %cond = icmp slt i64 %inext, %iters
  br i1 %cond, label %loop, label %exit
exit:
  ret void
}

define void @rev_loop_scev(i64 %iters, i32 %n, ptr %x, ptr %dx, ptr %alphas) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_loop_scev, i64 %iters, i32 %n, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %alphas)
  ret void
}

; CHECK-LABEL: define internal void @diffef_loop_struct(
; CHECK-NOT: @malloc
; CHECK-NOT: %avld.alpha
; CHECK: invertloop:
; CHECK: call void @dscal_(ptr %n_a, ptr %alpha_p, ptr %"x'", ptr %inc_a)

; CHECK-LABEL: define internal void @diffef_loop_scev(
; CHECK-NOT: @malloc
; CHECK-NOT: %avld.alpha
; CHECK: invertloop:
; CHECK: %al_p_unwrap = getelementptr inbounds double, ptr %alphas, i64 %prev_unwrap
; CHECK: call void @dscal_(ptr %n_a, ptr %al_p_unwrap, ptr %"x'", ptr %inc_a)
