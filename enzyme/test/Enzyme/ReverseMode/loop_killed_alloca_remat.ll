; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -S | FileCheck %s

; Verifies that a fixed-size entry-block alloca whose accesses all lie in a
; common loop and which is fully overwritten before every read in that loop
; gets its rematerialization scope tightened to that loop (even without
; llvm.lifetime.start), avoiding per-iteration caching.

declare void @dscal_(ptr, ptr, ptr, ptr)
declare void @use_ro(ptr nocapture readonly) nofree "enzyme_inactive"
declare void @llvm.memset.p0.i64(ptr nocapture writeonly, i8, i64, i1 immarg)
declare void @__enzyme_autodiff(...)

; 1. Loop-killed entry-block alloca passed to BLAS: rematerialized, no malloc.
define void @f_blas_remat(i32 %iters, i32 %n, ptr %x) {
entry:
  %n_a = alloca i32, align 4
  %inc_a = alloca i32, align 4
  %al_a = alloca double, align 8
  store i32 %n, ptr %n_a, align 4
  store i32 1, ptr %inc_a, align 4
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %inext, %loop ]
  %i_fp = sitofp i32 %i to double
  %al = fadd double %i_fp, 2.0
  store double %al, ptr %al_a, align 8
  call void @dscal_(ptr %n_a, ptr %al_a, ptr %x, ptr %inc_a)
  %inext = add nuw nsw i32 %i, 1
  %cond = icmp slt i32 %inext, %iters
  br i1 %cond, label %loop, label %exit
exit:
  ret void
}

define void @rev_blas_remat(i32 %iters, i32 %n, ptr %x, ptr %dx) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_blas_remat, i32 %iters, i32 %n, metadata !"enzyme_dup", ptr %x, ptr %dx)
  ret void
}

; 2. General (non-BLAS) loop-killed entry-block alloca: load is rematerialized
;    from %a in remat_loop_loop rather than cached in a loop allocation.
define void @f_load_remat(i64 %iters, ptr %x) {
entry:
  %a = alloca double, align 8
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %inext, %loop ]
  %i_fp = sitofp i64 %i to double
  %v = fadd double %i_fp, 3.0
  store double %v, ptr %a, align 8
  call void @use_ro(ptr %a)
  %ld = load double, ptr %a, align 8
  %xp = getelementptr inbounds double, ptr %x, i64 %i
  %xv = load double, ptr %xp, align 8
  %mul = fmul double %xv, %ld
  store double %mul, ptr %xp, align 8
  %inext = add nuw nsw i64 %i, 1
  %cond = icmp slt i64 %inext, %iters
  br i1 %cond, label %loop, label %exit
exit:
  ret void
}

define void @rev_load_remat(i64 %iters, ptr %x, ptr %dx) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_load_remat, i64 %iters, metadata !"enzyme_dup", ptr %x, ptr %dx)
  ret void
}

; 3. Negative case: a padded struct store does not overwrite internal padding
;    bytes, so an entry-block alloca whose padding byte is read across
;    iterations must not be treated as loop-killed.
%struct.Padded = type { i32, double }

define void @f_padded_struct(i64 %iters, ptr %x) {
entry:
  %a = alloca %struct.Padded, align 8
  %pad = getelementptr inbounds i8, ptr %a, i64 4
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %inext, %latch ]
  %is0 = icmp eq i64 %i, 0
  br i1 %is0, label %init_pad, label %use_pad
init_pad:
  store i8 7, ptr %pad, align 1
  br label %latch
use_pad:
  %i_fp = sitofp i64 %i to double
  %s0 = insertvalue %struct.Padded undef, i32 0, 0
  %s1 = insertvalue %struct.Padded %s0, double %i_fp, 1
  store %struct.Padded %s1, ptr %a, align 8
  %pb = load i8, ptr %pad, align 1
  %pbf = sitofp i8 %pb to double
  %xp = getelementptr inbounds double, ptr %x, i64 %i
  %xv = load double, ptr %xp, align 8
  %mul = fmul double %xv, %pbf
  store double %mul, ptr %xp, align 8
  br label %latch
latch:
  %inext = add nuw nsw i64 %i, 1
  %cond = icmp slt i64 %inext, %iters
  br i1 %cond, label %loop, label %exit
exit:
  ret void
}

define void @rev_padded_struct(i64 %iters, ptr %x, ptr %dx) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_padded_struct, i64 %iters, metadata !"enzyme_dup", ptr %x, ptr %dx)
  ret void
}

; 4. Active loop-killed entry-block alloca: rematerialized without malloc.
define void @f_active_remat(i64 %iters, ptr noalias %x, ptr noalias %y) {
entry:
  %a = alloca double, align 8
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %inext, %loop ]
  %xp = getelementptr inbounds double, ptr %x, i64 %i
  %xv = load double, ptr %xp, align 8
  store double %xv, ptr %a, align 8
  call void @use_ro(ptr %a)
  %v = load double, ptr %a, align 8
  %sq = fmul double %v, %v
  %yp = getelementptr inbounds double, ptr %y, i64 %i
  store double %sq, ptr %yp, align 8
  %inext = add nuw nsw i64 %i, 1
  %cond = icmp slt i64 %inext, %iters
  br i1 %cond, label %loop, label %exit
exit:
  ret void
}

define void @rev_active_remat(i64 %iters, ptr %x, ptr %dx, ptr %y, ptr %dy) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_active_remat, i64 %iters, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %y, ptr %dy)
  ret void
}

; 5. Negative case: a non-zero memset must not tighten outer into loop shadow
;    rematerialization (where replaying the primal fill byte would corrupt
;    the shadow buffer).
define void @f_active_nonzero_memset(i64 %iters, ptr noalias %x, ptr noalias %y) {
entry:
  %a = alloca [2 x double], align 8
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %inext, %loop ]
  call void @llvm.memset.p0.i64(ptr %a, i8 1, i64 16, i1 false)
  %p1 = getelementptr inbounds [2 x double], ptr %a, i64 0, i64 1
  %xp = getelementptr inbounds double, ptr %x, i64 %i
  %xv = load double, ptr %xp, align 8
  store double %xv, ptr %p1, align 8
  call void @use_ro(ptr %a)
  %v0 = load double, ptr %a, align 8
  %v1 = load double, ptr %p1, align 8
  %mul = fmul double %v0, %v1
  %yp = getelementptr inbounds double, ptr %y, i64 %i
  store double %mul, ptr %yp, align 8
  %inext = add nuw nsw i64 %i, 1
  %cond = icmp slt i64 %inext, %iters
  br i1 %cond, label %loop, label %exit
exit:
  ret void
}

define void @rev_active_nonzero_memset(i64 %iters, ptr %x, ptr %dx, ptr %y, ptr %dy) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_active_nonzero_memset, i64 %iters, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %y, ptr %dy)
  ret void
}

; CHECK-LABEL: define internal void @diffef_blas_remat(
; CHECK-NOT: @malloc
; CHECK: invertloop:
; CHECK: call void @dscal_(ptr %n_a, ptr %al_a, ptr %"x'", ptr %inc_a)
; CHECK: remat_loop_loop:
; CHECK: %al_unwrap = fadd double %i_fp_unwrap, 2.000000e+00
; CHECK: store double %al_unwrap, ptr %al_a, align 8

; CHECK-LABEL: define internal void @diffef_load_remat(
; CHECK-NOT: @malloc
; CHECK: invertloop:
; CHECK: %ld_unwrap = load double, ptr %a, align 8
; CHECK: remat_loop_loop:
; CHECK: %v_unwrap = fadd double %i_fp_unwrap, 3.000000e+00
; CHECK: store double %v_unwrap, ptr %a, align 8

; CHECK-LABEL: define internal void @diffef_padded_struct(
; CHECK: @malloc
; CHECK-NOT: remat_loop_loop:

; CHECK-LABEL: define internal void @diffef_active_remat(
; CHECK-NOT: @malloc
; CHECK: invertloop:
; CHECK: %v_unwrap = load double, ptr %a, align 8
; CHECK: remat_loop_loop:
; CHECK: store double %xv_unwrap, ptr %a, align 8

; CHECK-LABEL: define internal void @diffef_active_nonzero_memset(
; CHECK: @malloc
; CHECK-NOT: remat_loop_loop:
