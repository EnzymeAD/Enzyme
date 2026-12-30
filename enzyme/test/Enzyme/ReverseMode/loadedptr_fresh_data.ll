; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -enzyme-preopt=false -enzyme-julia-addr-load -S | FileCheck %s; fi

; Writing to fresh Julia array or Memory data after a call (such as an inlined
; broadcast after a matmul) cannot overwrite memory read by the callee, whether
; the fresh container is uncaptured or returned, or allocated before the call
; without reaching it. Conversely, writes to a fresh array passed to the callee,
; to a loop-carried PHI dominating the call, to an escaped array, or through a
; non-fresh pointer stored into a fresh object may overwrite callee memory and
; must still cache.

@memty = external addrspace(10) global i8
@arrty = external addrspace(10) global i8
@empty = external addrspace(10) global i8, !enzymejl_empty_memory !0

declare void @__enzyme_autodiff(...)
declare noalias nonnull ptr addrspace(10) @jl_alloc_array_1d(ptr addrspace(10), i64) nofree "enzyme_inactive"
declare noalias nonnull ptr addrspace(10) @jl_alloc_genericmemory_unchecked(ptr, i64, ptr addrspace(10)) nofree "enzyme_inactive"
declare noalias nonnull ptr addrspace(10) @julia.gc_alloc_obj(ptr, i64, ptr addrspace(10)) nofree "enzyme_inactive"
declare ptr addrspace(13) @julia.gc_loaded(ptr addrspace(10), ptr) nofree memory(none) "enzyme_inactive"

define internal double @sqdist_110(ptr %arr, double %m) {
entry:
  %data = load ptr, ptr %arr
  %np = getelementptr inbounds i8, ptr %arr, i64 8
  %n = load i64, ptr %np
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %inc, %loop ]
  %acc = phi double [ 0.0, %entry ], [ %acc.next, %loop ]
  %p = getelementptr inbounds double, ptr %data, i64 %i
  %y = load double, ptr %p
  %d = fsub double %y, %m
  %sq = fmul double %d, %d
  %acc.next = fadd double %acc, %sq
  %inc = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %inc, %n
  br i1 %done, label %exit, label %loop

exit:
  ret double %acc.next
}

define internal double @sqdist_110_ret(ptr %arr, double %m) {
entry:
  %data = load ptr, ptr %arr
  %np = getelementptr inbounds i8, ptr %arr, i64 8
  %n = load i64, ptr %np
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %inc, %loop ]
  %acc = phi double [ 0.0, %entry ], [ %acc.next, %loop ]
  %p = getelementptr inbounds double, ptr %data, i64 %i
  %y = load double, ptr %p
  %d = fsub double %y, %m
  %sq = fmul double %d, %d
  %acc.next = fadd double %acc, %sq
  %inc = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %inc, %n
  br i1 %done, label %exit, label %loop

exit:
  ret double %acc.next
}

define internal double @sqdist_112(ptr %arr, double %m) {
entry:
  %data = load ptr, ptr %arr
  %np = getelementptr inbounds i8, ptr %arr, i64 8
  %n = load i64, ptr %np
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %inc, %loop ]
  %acc = phi double [ 0.0, %entry ], [ %acc.next, %loop ]
  %p = getelementptr inbounds double, ptr %data, i64 %i
  %y = load double, ptr %p
  %d = fsub double %y, %m
  %sq = fmul double %d, %d
  %acc.next = fadd double %acc, %sq
  %inc = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %inc, %n
  br i1 %done, label %exit, label %loop

exit:
  ret double %acc.next
}

define internal double @sqdist_prealloc(ptr %arr, double %m) {
entry:
  %data = load ptr, ptr %arr
  %np = getelementptr inbounds i8, ptr %arr, i64 8
  %n = load i64, ptr %np
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %inc, %loop ]
  %acc = phi double [ 0.0, %entry ], [ %acc.next, %loop ]
  %p = getelementptr inbounds double, ptr %data, i64 %i
  %y = load double, ptr %p
  %d = fsub double %y, %m
  %sq = fmul double %d, %d
  %acc.next = fadd double %acc, %sq
  %inc = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %inc, %n
  br i1 %done, label %exit, label %loop

exit:
  ret double %acc.next
}

define internal double @sqdist_inplace(ptr addrspace(10) %arr, double %m) {
entry:
  %a11 = addrspacecast ptr addrspace(10) %arr to ptr addrspace(11)
  %data = load ptr, ptr addrspace(11) %a11
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %inc, %loop ]
  %acc = phi double [ 0.0, %entry ], [ %acc.next, %loop ]
  %p = getelementptr inbounds double, ptr %data, i64 %i
  %y = load double, ptr %p
  %d = fsub double %y, %m
  %sq = fmul double %d, %d
  %acc.next = fadd double %acc, %sq
  %inc = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %inc, 4
  br i1 %done, label %exit, label %loop

exit:
  ret double %acc.next
}

define internal double @sqdist_escaped(ptr %arr, double %m) {
entry:
  %data = load ptr, ptr %arr
  %np = getelementptr inbounds i8, ptr %arr, i64 8
  %n = load i64, ptr %np
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %inc, %loop ]
  %acc = phi double [ 0.0, %entry ], [ %acc.next, %loop ]
  %p = getelementptr inbounds double, ptr %data, i64 %i
  %y = load double, ptr %p
  %d = fsub double %y, %m
  %sq = fmul double %d, %d
  %acc.next = fadd double %acc, %sq
  %inc = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %inc, %n
  br i1 %done, label %exit, label %loop

exit:
  ret double %acc.next
}

define internal double @sqdist_nonfresh(ptr %arr, double %m) {
entry:
  %data = load ptr, ptr %arr
  %np = getelementptr inbounds i8, ptr %arr, i64 8
  %n = load i64, ptr %np
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %inc, %loop ]
  %acc = phi double [ 0.0, %entry ], [ %acc.next, %loop ]
  %p = getelementptr inbounds double, ptr %data, i64 %i
  %y = load double, ptr %p
  %d = fsub double %y, %m
  %sq = fmul double %d, %d
  %acc.next = fadd double %acc, %sq
  %inc = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %inc, %n
  br i1 %done, label %exit, label %loop

exit:
  ret double %acc.next
}

define internal double @sqdist_loop_phi(ptr %arr, double %m) {
entry:
  %data = load ptr, ptr %arr
  %np = getelementptr inbounds i8, ptr %arr, i64 8
  %n = load i64, ptr %np
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %inc, %loop ]
  %acc = phi double [ 0.0, %entry ], [ %acc.next, %loop ]
  %p = getelementptr inbounds double, ptr %data, i64 %i
  %y = load double, ptr %p
  %d = fsub double %y, %m
  %sq = fmul double %d, %d
  %acc.next = fadd double %acc, %sq
  %inc = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %inc, %n
  br i1 %done, label %exit, label %loop

exit:
  ret double %acc.next
}

; Positive 1: Julia 1.10 fresh array allocated and written after call.
define double @f_110(ptr %arr, double %m) {
entry:
  %r = call double @sqdist_110(ptr %arr, double %m)
  %z = call ptr addrspace(10) @jl_alloc_array_1d(ptr addrspace(10) @arrty, i64 4)
  %z11 = addrspacecast ptr addrspace(10) %z to ptr addrspace(11)
  %zp = load ptr addrspace(13), ptr addrspace(11) %z11, align 8
  store double 1.0, ptr addrspace(13) %zp, align 8
  ret double %r
}

; Positive 2: Julia 1.10 fresh array allocated, written, and returned after call.
define ptr addrspace(10) @f_110_ret(ptr noalias nocapture %out, ptr %arr, double %m) {
entry:
  %r = call double @sqdist_110_ret(ptr %arr, double %m)
  %z = call ptr addrspace(10) @jl_alloc_array_1d(ptr addrspace(10) @arrty, i64 4)
  %z11 = addrspacecast ptr addrspace(10) %z to ptr addrspace(11)
  %zp = load ptr addrspace(13), ptr addrspace(11) %z11, align 8
  store double 1.0, ptr addrspace(13) %zp, align 8
  store double %r, ptr %out, align 8
  ret ptr addrspace(10) %z
}

; Positive 3: Julia 1.12 fresh Memory + julia.gc_loaded + returned Array after call.
define ptr addrspace(10) @f_112(ptr noalias nocapture %out, ptr %ptls, ptr %task, ptr %arr, double %m) {
entry:
  %r = call double @sqdist_112(ptr %arr, double %m)
  %mem = call ptr addrspace(10) @jl_alloc_genericmemory_unchecked(ptr %ptls, i64 32, ptr addrspace(10) @memty)
  %mem11 = addrspacecast ptr addrspace(10) %mem to ptr addrspace(11)
  store i64 4, ptr addrspace(11) %mem11, align 8
  %dp = getelementptr inbounds i8, ptr addrspace(11) %mem11, i64 8
  %data = load ptr, ptr addrspace(11) %dp, align 8
  %a = call ptr addrspace(10) @julia.gc_alloc_obj(ptr %task, i64 24, ptr addrspace(10) @arrty)
  %a11 = addrspacecast ptr addrspace(10) %a to ptr addrspace(11)
  store ptr %data, ptr addrspace(11) %a11, align 8
  %amemp = getelementptr inbounds i8, ptr addrspace(11) %a11, i64 8
  store ptr addrspace(10) %mem, ptr addrspace(11) %amemp, align 8
  %rooted = call ptr addrspace(13) @julia.gc_loaded(ptr addrspace(10) %mem, ptr %data)
  store double 1.0, ptr addrspace(13) %rooted, align 8
  store double %r, ptr %out, align 8
  ret ptr addrspace(10) %a
}

; Positive 4: Pre-callsite fresh Memory merged with empty singleton, unreachable by call.
define double @f_prealloc(ptr %ptls, ptr %arr, double %m, i1 %emptycond) {
entry:
  br i1 %emptycond, label %merge, label %alloc

alloc:
  %mem = call ptr addrspace(10) @jl_alloc_genericmemory_unchecked(ptr %ptls, i64 32, ptr addrspace(10) @memty)
  br label %merge

merge:
  %mphi = phi ptr addrspace(10) [ @empty, %entry ], [ %mem, %alloc ]
  %m11 = addrspacecast ptr addrspace(10) %mphi to ptr addrspace(11)
  %dp = getelementptr inbounds i8, ptr addrspace(11) %m11, i64 8
  %data = load ptr, ptr addrspace(11) %dp, align 8
  %r = call double @sqdist_prealloc(ptr %arr, double %m)
  %rooted = call ptr addrspace(13) @julia.gc_loaded(ptr addrspace(10) %mphi, ptr %data)
  store double 1.0, ptr addrspace(13) %rooted, align 8
  ret double %r
}

; Negative 1: Fresh array passed to callee, then its data overwritten after call -> MUST cache.
define double @f_inplace(double %m) {
entry:
  %y = call ptr addrspace(10) @jl_alloc_array_1d(ptr addrspace(10) @arrty, i64 4)
  %r = call double @sqdist_inplace(ptr addrspace(10) %y, double %m)
  %y11 = addrspacecast ptr addrspace(10) %y to ptr addrspace(11)
  %yp = load ptr, ptr addrspace(11) %y11, align 8
  store double 0.0, ptr %yp, align 8
  ret double %r
}

; Negative 2: Fresh array escapes to caller memory -> field may be modified -> MUST cache.
define double @f_escaped(ptr %arr, ptr %escape_slot, double %m) {
entry:
  %r = call double @sqdist_escaped(ptr %arr, double %m)
  %z = call ptr addrspace(10) @jl_alloc_array_1d(ptr addrspace(10) @arrty, i64 4)
  store ptr addrspace(10) %z, ptr %escape_slot, align 8
  %z11 = addrspacecast ptr addrspace(10) %z to ptr addrspace(11)
  %zp = load ptr, ptr addrspace(11) %z11, align 8
  store double 1.0, ptr %zp, align 8
  ret double %r
}

; Negative 3: Non-fresh pointer stored into fresh object's field -> MUST cache.
define double @f_nonfresh(ptr %task, ptr %arr, ptr %other, double %m) {
entry:
  %r = call double @sqdist_nonfresh(ptr %arr, double %m)
  %a = call ptr addrspace(10) @julia.gc_alloc_obj(ptr %task, i64 24, ptr addrspace(10) @arrty)
  %a11 = addrspacecast ptr addrspace(10) %a to ptr addrspace(11)
  store ptr %other, ptr addrspace(11) %a11, align 8
  %dp = load ptr, ptr addrspace(11) %a11, align 8
  store double 1.0, ptr %dp, align 8
  ret double %r
}

; Negative 4: Loop-carried PHI of post-callsite allocation dominates call -> MUST cache.
define double @f_loop_phi(ptr %arr, double %m, i64 %iters) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %inc, %loop ]
  %sum = phi double [ 0.0, %entry ], [ %sum.next, %loop ]
  %prev = phi ptr addrspace(10) [ null, %entry ], [ %z, %loop ]
  %r = call double @sqdist_loop_phi(ptr %arr, double %m)
  %p11 = addrspacecast ptr addrspace(10) %prev to ptr addrspace(11)
  %pp = load ptr, ptr addrspace(11) %p11, align 8
  store double 1.0, ptr %pp, align 8
  %z = call ptr addrspace(10) @jl_alloc_array_1d(ptr addrspace(10) @arrty, i64 4)
  %sum.next = fadd double %sum, %r
  %inc = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %inc, %iters
  br i1 %done, label %exit, label %loop

exit:
  ret double %sum.next
}

define double @test_110(ptr %arr, double %m) {
  %d = call double (...) @__enzyme_autodiff(ptr @f_110, metadata !"enzyme_const", ptr %arr, double %m)
  ret double %d
}

define double @test_110_ret(ptr %out, ptr %dout, ptr %arr, double %m) {
  %d = call double (...) @__enzyme_autodiff(ptr @f_110_ret, metadata !"enzyme_const_return", metadata !"enzyme_dup", ptr %out, ptr %dout, metadata !"enzyme_const", ptr %arr, double %m)
  ret double %d
}

define double @test_112(ptr %out, ptr %dout, ptr %ptls, ptr %task, ptr %arr, double %m) {
  %d = call double (...) @__enzyme_autodiff(ptr @f_112, metadata !"enzyme_const_return", metadata !"enzyme_dup", ptr %out, ptr %dout, metadata !"enzyme_const", ptr %ptls, metadata !"enzyme_const", ptr %task, metadata !"enzyme_const", ptr %arr, double %m)
  ret double %d
}

define double @test_prealloc(ptr %ptls, ptr %arr, double %m, i1 %emptycond) {
  %d = call double (...) @__enzyme_autodiff(ptr @f_prealloc, metadata !"enzyme_const", ptr %ptls, metadata !"enzyme_const", ptr %arr, double %m, i1 %emptycond)
  ret double %d
}

define double @test_inplace(double %m) {
  %d = call double (...) @__enzyme_autodiff(ptr @f_inplace, double %m)
  ret double %d
}

define double @test_escaped(ptr %arr, ptr %escape_slot, double %m) {
  %d = call double (...) @__enzyme_autodiff(ptr @f_escaped, metadata !"enzyme_const", ptr %arr, metadata !"enzyme_const", ptr %escape_slot, double %m)
  ret double %d
}

define double @test_nonfresh(ptr %task, ptr %arr, ptr %other, double %m) {
  %d = call double (...) @__enzyme_autodiff(ptr @f_nonfresh, metadata !"enzyme_const", ptr %task, metadata !"enzyme_const", ptr %arr, metadata !"enzyme_const", ptr %other, double %m)
  ret double %d
}

define double @test_loop_phi(ptr %arr, double %m, i64 %iters) {
  %d = call double (...) @__enzyme_autodiff(ptr @f_loop_phi, metadata !"enzyme_const", ptr %arr, double %m, i64 %iters)
  ret double %d
}

!0 = !{}

; Positive cases: none of the augmented callees caches the loaded data.
; CHECK-LABEL: define internal void @augmented_sqdist_110(
; CHECK-NOT: malloc
; CHECK: }

; CHECK-LABEL: define internal { double } @diffesqdist_110(
; CHECK-NOT: malloc
; CHECK: %y_unwrap = load double
; CHECK: }

; CHECK-LABEL: define internal double @augmented_sqdist_110_ret(
; CHECK-NOT: malloc
; CHECK: }

; CHECK-LABEL: define internal { double } @diffesqdist_110_ret(
; CHECK-NOT: malloc
; CHECK: %y_unwrap = load double
; CHECK: }

; CHECK-LABEL: define internal double @augmented_sqdist_112(
; CHECK-NOT: malloc
; CHECK: }

; CHECK-LABEL: define internal { double } @diffesqdist_112(
; CHECK-NOT: malloc
; CHECK: %y_unwrap = load double
; CHECK: }

; CHECK-LABEL: define internal void @augmented_sqdist_prealloc(
; CHECK-NOT: malloc
; CHECK: }

; CHECK-LABEL: define internal { double } @diffesqdist_prealloc(
; CHECK-NOT: malloc
; CHECK: %y_unwrap = load double
; CHECK: }

; Negative cases: all four MUST cache the loaded data.
; CHECK-LABEL: define internal ptr @augmented_sqdist_inplace(
; CHECK: malloc
; CHECK: }

; CHECK-LABEL: define internal { i64, ptr } @augmented_sqdist_escaped(
; CHECK: malloc
; CHECK: }

; CHECK-LABEL: define internal { i64, ptr } @augmented_sqdist_nonfresh(
; CHECK: malloc
; CHECK: }

; CHECK-LABEL: define internal { i64, ptr } @augmented_sqdist_loop_phi(
; CHECK: malloc
; CHECK: }
