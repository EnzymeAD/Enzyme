; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -enzyme -enzyme-preopt=false -S | FileCheck %s; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -S | FileCheck %s

; Cross-call and same-call BLAS array cache deduplication:
; When multiple BLAS calls need the same unchanged input array cached before it
; is overwritten, share a single allocation/copy and free it once.

declare double @cblas_dnrm2(i32, ptr, i32)
declare void @cblas_dscal(i32, double, ptr, i32)
declare double @cblas_ddot(i32, ptr, i32, ptr, i32)
declare void @cblas_daxpy(i32, double, ptr, i32, ptr, i32)
declare void @cblas_dgemm(i32, i32, i32, i32, i32, i32, double, ptr, i32, ptr, i32, double, ptr, i32)
declare double @dnrm2_(ptr, ptr, ptr)
declare void @dscal_(ptr, ptr, ptr, ptr)
declare void @__enzyme_autodiff(...)
declare ptr @__enzyme_augmentfwd(...)
declare void @__enzyme_reverse(...)

; 1) r = nrm2(x); scal(1/r, x) in combined reverse mode: one malloc, one free.
define void @f_normalize(i32 %n, ptr %x) {
entry:
  %r = call double @cblas_dnrm2(i32 %n, ptr %x, i32 1)
  %inv = fdiv double 1.0, %r
  call void @cblas_dscal(i32 %n, double %inv, ptr %x, i32 1)
  ret void
}

define void @test_normalize(i32 %n, ptr %x, ptr %dx) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_normalize, metadata !"enzyme_const", i32 %n, metadata !"enzyme_dup", ptr %x, ptr %dx)
  ret void
}

; CHECK-LABEL: define internal void @diffef_normalize(
; CHECK: call noalias nonnull ptr @malloc(
; CHECK-NOT: call noalias nonnull ptr @malloc(
; CHECK: call double @cblas_dnrm2(
; CHECK-NOT: call noalias nonnull ptr @malloc(
; CHECK: call void @cblas_dscal(
; CHECK: call void @free(
; CHECK-NOT: call void @free(
; CHECK: ret void

; 2) Split mode (augmentfwd + reverse) of normalize: one malloc in aug, one free in rev.
define ptr @test_normalize_aug(i32 %n, ptr %x, ptr %dx) {
entry:
  %t = call ptr (...) @__enzyme_augmentfwd(ptr @f_normalize, metadata !"enzyme_const", i32 %n, metadata !"enzyme_dup", ptr %x, ptr %dx)
  ret ptr %t
}

define void @test_normalize_rev(i32 %n, ptr %x, ptr %dx, ptr %tape) {
entry:
  call void (...) @__enzyme_reverse(ptr @f_normalize, metadata !"enzyme_const", i32 %n, metadata !"enzyme_dup", ptr %x, ptr %dx, ptr %tape)
  ret void
}

; CHECK-LABEL: define internal ptr @augmented_f_normalize(
; CHECK: call noalias nonnull ptr @malloc(i64 %mallocsize), !enzyme_cache_alloc
; CHECK-NOT: !enzyme_cache_alloc
; CHECK: call double @cblas_dnrm2(
; CHECK-NOT: !enzyme_cache_alloc
; CHECK: call void @cblas_dscal(
; CHECK: ret ptr

; CHECK-LABEL: define internal void @diffef_normalize.2(
; CHECK: call void @free(ptr nonnull %{{.*}}), !enzyme_cache_free
; CHECK-NOT: !enzyme_cache_free
; CHECK: ret void

; 3) Fortran by-ref with separate allocas storing the same length/inc values.
define void @f_fortran_sep_allocas(i32 %n, ptr %x) {
entry:
  %n1 = alloca i32
  %inc1 = alloca i32
  %n2 = alloca i32
  %inc2 = alloca i32
  %s = alloca double
  store i32 %n, ptr %n1
  store i32 1, ptr %inc1
  %r = call double @dnrm2_(ptr %n1, ptr %x, ptr %inc1)
  %inv = fdiv double 1.0, %r
  store i32 %n, ptr %n2
  store i32 1, ptr %inc2
  store double %inv, ptr %s
  call void @dscal_(ptr %n2, ptr %s, ptr %x, ptr %inc2)
  ret void
}

define void @test_fortran_sep_allocas(i32 %n, ptr %x, ptr %dx) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_fortran_sep_allocas, metadata !"enzyme_const", i32 %n, metadata !"enzyme_dup", ptr %x, ptr %dx)
  ret void
}

; CHECK-LABEL: define internal void @diffef_fortran_sep_allocas(
; CHECK: call noalias nonnull ptr @malloc(
; CHECK: call void @dcopy_(ptr %n1, ptr %x, ptr %inc1,
; CHECK-NOT: call noalias nonnull ptr @malloc(
; CHECK-NOT: call void @dcopy_(
; CHECK: call double @dnrm2_(
; CHECK: call void @dscal_(
; CHECK: call void @free(
; CHECK-NOT: call void @free(
; CHECK: ret void

; 4) dot(x, y) + axpy(a, x, y) followed by overwriting x: x is cached once.
define double @f_dot_axpy(i32 %n, double %a, ptr noalias %x, ptr noalias %y) {
entry:
  %d = call double @cblas_ddot(i32 %n, ptr %x, i32 1, ptr %y, i32 1)
  call void @cblas_daxpy(i32 %n, double %a, ptr %x, i32 1, ptr %y, i32 1)
  call void @cblas_dscal(i32 %n, double 2.0, ptr %x, i32 1)
  ret double %d
}

define double @test_dot_axpy(i32 %n, double %a, ptr %x, ptr %dx, ptr %y, ptr %dy) {
entry:
  %r = call double (...) @__enzyme_autodiff(ptr @f_dot_axpy,
    metadata !"enzyme_const", i32 %n,
    metadata !"enzyme_out", double %a,
    metadata !"enzyme_dup", ptr %x, ptr %dx,
    metadata !"enzyme_dup", ptr %y, ptr %dy)
  ret double %r
}

; CHECK-LABEL: define internal { double } @diffef_dot_axpy(
; CHECK: call noalias nonnull ptr @malloc(
; CHECK: call void @cblas_dcopy(i32 %n, ptr %x, i32 1,
; CHECK: call noalias nonnull ptr @malloc(
; CHECK: call void @cblas_dcopy(i32 %n, ptr %y, i32 1,
; CHECK-NOT: call noalias nonnull ptr @malloc(
; CHECK: call void @cblas_daxpy(
; CHECK-NOT: call noalias nonnull ptr @malloc(
; CHECK: call void @cblas_dscal(
; CHECK: call void @free(
; CHECK: call void @free(
; CHECK-NOT: call void @free(
; CHECK: ret { double }

; 5) Same-call reuse: dot(x, x) followed by overwriting x caches x once.
define double @f_dot_xx(i32 %n, ptr %x) {
entry:
  %d = call double @cblas_ddot(i32 %n, ptr %x, i32 1, ptr %x, i32 1)
  call void @cblas_dscal(i32 %n, double 2.0, ptr %x, i32 1)
  ret double %d
}

define void @test_dot_xx(i32 %n, ptr %x, ptr %dx) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_dot_xx, metadata !"enzyme_const", i32 %n, metadata !"enzyme_dup", ptr %x, ptr %dx)
  ret void
}

; CHECK-LABEL: define internal void @diffef_dot_xx(
; CHECK: %[[BUF:.*]] = tail call noalias nonnull ptr @malloc(
; CHECK-NOT: call noalias nonnull ptr @malloc(
; CHECK: call void @cblas_dscal(
; CHECK: call void @cblas_daxpy(i32 %n, double %{{.*}}, ptr %[[BUF]], i32 1, ptr %"x'", i32 1)
; CHECK: call void @cblas_daxpy(i32 %n, double %{{.*}}, ptr %[[BUF]], i32 1, ptr %"x'", i32 1)
; CHECK: call void @free(ptr nonnull %[[BUF]])
; CHECK-NOT: call void @free(
; CHECK: ret void

; 6) Two gemms sharing matrix A before A is overwritten: one matrix cache.
define void @f_gemm_pair(i32 %n, ptr noalias %A, ptr noalias %B, ptr noalias %D, ptr noalias %C1, ptr noalias %C2) {
entry:
  call void @cblas_dgemm(i32 102, i32 111, i32 111, i32 %n, i32 %n, i32 %n, double 1.0, ptr %A, i32 %n, ptr %B, i32 %n, double 0.0, ptr %C1, i32 %n)
  call void @cblas_dgemm(i32 102, i32 111, i32 111, i32 %n, i32 %n, i32 %n, double 1.0, ptr %A, i32 %n, ptr %D, i32 %n, double 0.0, ptr %C2, i32 %n)
  %nn = mul i32 %n, %n
  call void @cblas_dscal(i32 %nn, double 2.0, ptr %A, i32 1)
  ret void
}

define void @test_gemm_pair(i32 %n, ptr %A, ptr %dA, ptr %B, ptr %dB, ptr %D, ptr %dD, ptr %C1, ptr %dC1, ptr %C2, ptr %dC2) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_gemm_pair,
    metadata !"enzyme_const", i32 %n,
    metadata !"enzyme_dup", ptr %A, ptr %dA,
    metadata !"enzyme_dup", ptr %B, ptr %dB,
    metadata !"enzyme_dup", ptr %D, ptr %dD,
    metadata !"enzyme_dup", ptr %C1, ptr %dC1,
    metadata !"enzyme_dup", ptr %C2, ptr %dC2)
  ret void
}

; CHECK-LABEL: define internal void @diffef_gemm_pair(
; CHECK: call noalias nonnull ptr @malloc(
; CHECK-NOT: call noalias nonnull ptr @malloc(
; CHECK: call void @cblas_dgemm(
; CHECK-NOT: call noalias nonnull ptr @malloc(
; CHECK: call void @cblas_dgemm(
; CHECK: call void @free(
; CHECK-NOT: call void @free(
; CHECK: ret void

; 7) Loop normalize: single per-iteration array malloc and single per-iteration free.
define void @f_loop_normalize(i32 %n, i32 %iters, ptr %x) {
entry:
  br label %loop

loop:
  %i = phi i32 [ 0, %entry ], [ %inc, %loop ]
  %r = call double @cblas_dnrm2(i32 %n, ptr %x, i32 1)
  %inv = fdiv double 1.0, %r
  call void @cblas_dscal(i32 %n, double %inv, ptr %x, i32 1)
  %inc = add nuw nsw i32 %i, 1
  %cmp = icmp slt i32 %inc, %iters
  br i1 %cmp, label %loop, label %exit

exit:
  ret void
}

define void @test_loop_normalize(i32 %n, i32 %iters, ptr %x, ptr %dx) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_loop_normalize,
    metadata !"enzyme_const", i32 %n,
    metadata !"enzyme_const", i32 %iters,
    metadata !"enzyme_dup", ptr %x, ptr %dx)
  ret void
}

; CHECK-LABEL: define internal void @diffef_loop_normalize(
; CHECK: loop:
; CHECK: call noalias nonnull ptr @malloc(
; CHECK-NOT: call noalias nonnull ptr @malloc(
; CHECK: call double @cblas_dnrm2(
; CHECK-NOT: call noalias nonnull ptr @malloc(
; CHECK: call void @cblas_dscal(
; CHECK: invertloop:
; CHECK: call void @free(
; CHECK-NOT: call void @free(
; CHECK: br i1

; 8) Negative: intervening write to x (dscal before ddot, then overwrite x) must NOT dedup.
define double @f_neg_intervening_write(i32 %n, double %a, ptr noalias %x, ptr noalias %y) {
entry:
  call void @cblas_dscal(i32 %n, double %a, ptr %x, i32 1)
  %d = call double @cblas_ddot(i32 %n, ptr %x, i32 1, ptr %y, i32 1)
  call void @cblas_dscal(i32 %n, double 2.0, ptr %x, i32 1)
  ret double %d
}

define double @test_neg_intervening_write(i32 %n, double %a, ptr %x, ptr %dx, ptr %y, ptr %dy) {
entry:
  %r = call double (...) @__enzyme_autodiff(ptr @f_neg_intervening_write,
    metadata !"enzyme_const", i32 %n,
    metadata !"enzyme_out", double %a,
    metadata !"enzyme_dup", ptr %x, ptr %dx,
    metadata !"enzyme_dup", ptr %y, ptr %dy)
  ret double %r
}

; CHECK-LABEL: define internal { double } @diffef_neg_intervening_write(
; CHECK: call noalias nonnull ptr @malloc(
; CHECK: call void @cblas_dscal(
; CHECK: call noalias nonnull ptr @malloc(
; CHECK: call void @cblas_dscal(
; CHECK: call void @free(
; CHECK: call void @free(
; CHECK: ret { double }

; 9) Negative: different lengths must NOT dedup.
define void @f_neg_diff_len(i32 %n1, i32 %n2, ptr %x) {
entry:
  %r = call double @cblas_dnrm2(i32 %n1, ptr %x, i32 1)
  %inv = fdiv double 1.0, %r
  call void @cblas_dscal(i32 %n2, double %inv, ptr %x, i32 1)
  ret void
}

define void @test_neg_diff_len(i32 %n1, i32 %n2, ptr %x, ptr %dx) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_neg_diff_len,
    metadata !"enzyme_const", i32 %n1,
    metadata !"enzyme_const", i32 %n2,
    metadata !"enzyme_dup", ptr %x, ptr %dx)
  ret void
}

; CHECK-LABEL: define internal void @diffef_neg_diff_len(
; CHECK: call noalias nonnull ptr @malloc(
; CHECK: call double @cblas_dnrm2(
; CHECK: call noalias nonnull ptr @malloc(
; CHECK: call void @cblas_dscal(
; CHECK: call void @free(
; CHECK: call void @free(
; CHECK: ret void

; 10) Negative: different strides must NOT dedup.
define void @f_neg_diff_inc(i32 %n, ptr %x) {
entry:
  %r = call double @cblas_dnrm2(i32 %n, ptr %x, i32 1)
  %inv = fdiv double 1.0, %r
  call void @cblas_dscal(i32 %n, double %inv, ptr %x, i32 2)
  ret void
}

define void @test_neg_diff_inc(i32 %n, ptr %x, ptr %dx) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_neg_diff_inc,
    metadata !"enzyme_const", i32 %n,
    metadata !"enzyme_dup", ptr %x, ptr %dx)
  ret void
}

; CHECK-LABEL: define internal void @diffef_neg_diff_inc(
; CHECK: call noalias nonnull ptr @malloc(
; CHECK: call double @cblas_dnrm2(
; CHECK: call noalias nonnull ptr @malloc(
; CHECK: call void @cblas_dscal(
; CHECK: call void @free(
; CHECK: call void @free(
; CHECK: ret void

; 11) Negative: C1 lacks noalias so first gemm may write A; must NOT dedup.
define void @f_neg_may_alias_gemm(i32 %n, ptr %A, ptr noalias %B, ptr noalias %D, ptr %C1, ptr noalias %C2) {
entry:
  call void @cblas_dgemm(i32 102, i32 111, i32 111, i32 %n, i32 %n, i32 %n, double 1.0, ptr %A, i32 %n, ptr %B, i32 %n, double 0.0, ptr %C1, i32 %n)
  call void @cblas_dgemm(i32 102, i32 111, i32 111, i32 %n, i32 %n, i32 %n, double 1.0, ptr %A, i32 %n, ptr %D, i32 %n, double 0.0, ptr %C2, i32 %n)
  %nn = mul i32 %n, %n
  call void @cblas_dscal(i32 %nn, double 2.0, ptr %A, i32 1)
  ret void
}

define void @test_neg_may_alias_gemm(i32 %n, ptr %A, ptr %dA, ptr %B, ptr %dB, ptr %D, ptr %dD, ptr %C1, ptr %dC1, ptr %C2, ptr %dC2) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_neg_may_alias_gemm,
    metadata !"enzyme_const", i32 %n,
    metadata !"enzyme_dup", ptr %A, ptr %dA,
    metadata !"enzyme_dup", ptr %B, ptr %dB,
    metadata !"enzyme_dup", ptr %D, ptr %dD,
    metadata !"enzyme_dup", ptr %C1, ptr %dC1,
    metadata !"enzyme_dup", ptr %C2, ptr %dC2)
  ret void
}

; CHECK-LABEL: define internal void @diffef_neg_may_alias_gemm(
; CHECK: call noalias nonnull ptr @malloc(
; CHECK: call void @cblas_dgemm(
; CHECK: call noalias nonnull ptr @malloc(
; CHECK: call void @cblas_dgemm(
; CHECK: call void @free(
; CHECK: call void @free(
; CHECK: ret void
