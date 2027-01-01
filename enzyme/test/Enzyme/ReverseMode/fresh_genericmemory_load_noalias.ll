; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-julia-addr-load -passes="enzyme" -S | FileCheck %s; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-julia-addr-load -enzyme-fresh-genericmemory-noalias=false -passes="enzyme" -S | FileCheck %s --check-prefix=DISABLED; fi

; Verify that writes to strictly uncaptured fresh Julia GenericMemory data
; buffers (including phis with !enzymejl_empty_memory singletons and
; julia.gc_loaded / gc_preserve_begin / memmove) do not force caching of loads
; from unrelated inputs, while self-overwrites and escaped or non-empty-global
; buffers still conservatively cache.

@memty = external addrspace(10) global i8
@empty = external addrspace(10) global i8, !enzymejl_empty_memory !0
@other = external addrspace(10) global i8

declare noalias nonnull ptr addrspace(10) @jl_alloc_genericmemory_unchecked(ptr addrspace(10), i64) #0
declare ptr addrspace(13) @julia.gc_loaded(ptr addrspace(10), ptr) #1
declare token @llvm.julia.gc_preserve_begin(...) #2
declare void @llvm.julia.gc_preserve_end(token) #2
declare void @llvm.memmove.p0.p0.i64(ptr nocapture writeonly, ptr nocapture readonly, i64, i1 immarg)
declare void @__enzyme_autodiff(...)

; Case 1 (Positive): Fresh GenericMemory + !enzymejl_empty_memory phi written in
; a loop while multiplying with load from unrelated %G.
; %gval MUST NOT be cached (no @malloc in diffe function).
define double @fresh_gm_noalias(ptr %G, i64 %n) {
entry:
  %isempty = icmp eq i64 %n, 0
  br i1 %isempty, label %join, label %alloc

alloc:
  %m = call noalias nonnull ptr addrspace(10) @jl_alloc_genericmemory_unchecked(ptr addrspace(10) @memty, i64 %n)
  br label %join

join:
  %mem = phi ptr addrspace(10) [ @empty, %entry ], [ %m, %alloc ]
  %mem11 = addrspacecast ptr addrspace(10) %mem to ptr addrspace(11)
  %datap = getelementptr inbounds i8, ptr addrspace(11) %mem11, i64 8
  %data = load ptr, ptr addrspace(11) %datap, align 8
  %rooted = call ptr addrspace(13) @julia.gc_loaded(ptr addrspace(10) %mem, ptr %data)
  br label %loop

loop:
  %iv = phi i64 [ 0, %join ], [ %next, %loop ]
  %acc = phi double [ 0.0, %join ], [ %acc.next, %loop ]
  %gp = getelementptr inbounds double, ptr %G, i64 %iv
  %gval = load double, ptr %gp, align 8
  %sq = fmul double %gval, %gval
  %qp = getelementptr inbounds double, ptr addrspace(13) %rooted, i64 %iv
  store double %sq, ptr addrspace(13) %qp, align 8
  %acc.next = fadd double %acc, %sq
  %next = add nuw nsw i64 %iv, 1
  %done = icmp eq i64 %next, %n
  br i1 %done, label %exit, label %loop

exit:
  ret double %acc.next
}

; Case 2 (Positive): Fresh GenericMemory initialized with offset-0 length store,
; memmove + gc_preserve_begin/end, and reading its length at offset 0.
; %gval MUST NOT be cached (no @malloc in diffe function).
define double @fresh_gm_memmove_noalias(ptr %G, ptr %src, i64 %n) {
entry:
  %m = call noalias nonnull ptr addrspace(10) @jl_alloc_genericmemory_unchecked(ptr addrspace(10) @memty, i64 %n)
  %mem11 = addrspacecast ptr addrspace(10) %m to ptr addrspace(11)
  store i64 %n, ptr addrspace(11) %mem11, align 8
  %len = load i64, ptr addrspace(11) %mem11, align 8
  %datap = getelementptr inbounds i8, ptr addrspace(11) %mem11, i64 8
  %data = load ptr, ptr addrspace(11) %datap, align 8
  %tok = call token (...) @llvm.julia.gc_preserve_begin(ptr addrspace(10) %m)
  call void @llvm.memmove.p0.p0.i64(ptr %data, ptr %src, i64 %len, i1 false)
  call void @llvm.julia.gc_preserve_end(token %tok)
  %data2 = load ptr, ptr addrspace(11) %datap, align 8
  %rooted = call ptr addrspace(13) @julia.gc_loaded(ptr addrspace(10) %m, ptr %data2)
  br label %loop

loop:
  %iv = phi i64 [ 0, %entry ], [ %next, %loop ]
  %acc = phi double [ 0.0, %entry ], [ %acc.next, %loop ]
  %gp = getelementptr inbounds double, ptr %G, i64 %iv
  %gval = load double, ptr %gp, align 8
  %sq = fmul double %gval, %gval
  %qp = getelementptr inbounds double, ptr addrspace(13) %rooted, i64 %iv
  store double %sq, ptr addrspace(13) %qp, align 8
  %acc.next = fadd double %acc, %sq
  %next = add nuw nsw i64 %iv, 1
  %done = icmp eq i64 %next, %n
  br i1 %done, label %exit, label %loop

exit:
  ret double %acc.next
}

; Case 3 (Negative - self overwrite): Load and store both access the same fresh
; GenericMemory %m at index 0 across iterations, and %qval multiplies active
; %gval, so %qval IS overwritten and MUST be cached (@malloc).
define double @fresh_gm_self_overwrite(ptr %G, ptr %src, i64 %n) {
entry:
  %m = call noalias nonnull ptr addrspace(10) @jl_alloc_genericmemory_unchecked(ptr addrspace(10) @memty, i64 %n)
  %mem11 = addrspacecast ptr addrspace(10) %m to ptr addrspace(11)
  %datap = getelementptr inbounds i8, ptr addrspace(11) %mem11, i64 8
  %data = load ptr, ptr addrspace(11) %datap, align 8
  call void @llvm.memmove.p0.p0.i64(ptr %data, ptr %src, i64 8, i1 false)
  %rooted = call ptr addrspace(13) @julia.gc_loaded(ptr addrspace(10) %m, ptr %data)
  br label %loop

loop:
  %iv = phi i64 [ 0, %entry ], [ %next, %loop ]
  %acc = phi double [ 0.0, %entry ], [ %acc.next, %loop ]
  %gp = getelementptr inbounds double, ptr %G, i64 %iv
  %gval = load double, ptr %gp, align 8
  %qval = load double, ptr addrspace(13) %rooted, align 8
  %prod = fmul double %gval, %qval
  %nextq = fadd double %qval, 1.0
  store double %nextq, ptr addrspace(13) %rooted, align 8
  %acc.next = fadd double %acc, %prod
  %next = add nuw nsw i64 %iv, 1
  %done = icmp eq i64 %next, %n
  br i1 %done, label %exit, label %loop

exit:
  ret double %acc.next
}

; Case 4 (Negative - escaped GenericMemory): Storing %data into %escape_slot
; makes %m escaped, so %gval MUST conservatively be cached (@malloc).
define double @fresh_gm_escaped(ptr %G, ptr %escape_slot, i64 %n) {
entry:
  %m = call noalias nonnull ptr addrspace(10) @jl_alloc_genericmemory_unchecked(ptr addrspace(10) @memty, i64 %n)
  %mem11 = addrspacecast ptr addrspace(10) %m to ptr addrspace(11)
  %datap = getelementptr inbounds i8, ptr addrspace(11) %mem11, i64 8
  %data = load ptr, ptr addrspace(11) %datap, align 8
  store ptr %data, ptr %escape_slot, align 8
  %rooted = call ptr addrspace(13) @julia.gc_loaded(ptr addrspace(10) %m, ptr %data)
  br label %loop

loop:
  %iv = phi i64 [ 0, %entry ], [ %next, %loop ]
  %acc = phi double [ 0.0, %entry ], [ %acc.next, %loop ]
  %gp = getelementptr inbounds double, ptr %G, i64 %iv
  %gval = load double, ptr %gp, align 8
  %sq = fmul double %gval, %gval
  %qp = getelementptr inbounds double, ptr addrspace(13) %rooted, i64 %iv
  store double %sq, ptr addrspace(13) %qp, align 8
  %acc.next = fadd double %acc, %sq
  %next = add nuw nsw i64 %iv, 1
  %done = icmp eq i64 %next, %n
  br i1 %done, label %exit, label %loop

exit:
  ret double %acc.next
}

; Case 5 (Negative - non-empty global in phi): @other lacks
; !enzymejl_empty_memory, so %gval MUST conservatively be cached (@malloc).
define double @fresh_gm_nonempty_global(ptr %G, i64 %n) {
entry:
  %isempty = icmp eq i64 %n, 0
  br i1 %isempty, label %join, label %alloc

alloc:
  %m = call noalias nonnull ptr addrspace(10) @jl_alloc_genericmemory_unchecked(ptr addrspace(10) @memty, i64 %n)
  br label %join

join:
  %mem = phi ptr addrspace(10) [ @other, %entry ], [ %m, %alloc ]
  %mem11 = addrspacecast ptr addrspace(10) %mem to ptr addrspace(11)
  %datap = getelementptr inbounds i8, ptr addrspace(11) %mem11, i64 8
  %data = load ptr, ptr addrspace(11) %datap, align 8
  %rooted = call ptr addrspace(13) @julia.gc_loaded(ptr addrspace(10) %mem, ptr %data)
  br label %loop

loop:
  %iv = phi i64 [ 0, %join ], [ %next, %loop ]
  %acc = phi double [ 0.0, %join ], [ %acc.next, %loop ]
  %gp = getelementptr inbounds double, ptr %G, i64 %iv
  %gval = load double, ptr %gp, align 8
  %sq = fmul double %gval, %gval
  %qp = getelementptr inbounds double, ptr addrspace(13) %rooted, i64 %iv
  store double %sq, ptr addrspace(13) %qp, align 8
  %acc.next = fadd double %acc, %sq
  %next = add nuw nsw i64 %iv, 1
  %done = icmp eq i64 %next, %n
  br i1 %done, label %exit, label %loop

exit:
  ret double %acc.next
}

; Case 6 (Negative - integer load at offset 8 leaks pointer): MUST cache.
define double @fresh_gm_int_escape(ptr %G, ptr %escape_slot, i64 %n) {
entry:
  %m = call noalias nonnull ptr addrspace(10) @jl_alloc_genericmemory_unchecked(ptr addrspace(10) @memty, i64 %n)
  %mem11 = addrspacecast ptr addrspace(10) %m to ptr addrspace(11)
  %datap = getelementptr inbounds i8, ptr addrspace(11) %mem11, i64 8
  %raw_int = load i64, ptr addrspace(11) %datap, align 8
  store i64 %raw_int, ptr %escape_slot, align 8
  %data = load ptr, ptr addrspace(11) %datap, align 8
  %rooted = call ptr addrspace(13) @julia.gc_loaded(ptr addrspace(10) %m, ptr %data)
  br label %loop

loop:
  %iv = phi i64 [ 0, %entry ], [ %next, %loop ]
  %acc = phi double [ 0.0, %entry ], [ %acc.next, %loop ]
  %gp = getelementptr inbounds double, ptr %G, i64 %iv
  %gval = load double, ptr %gp, align 8
  %sq = fmul double %gval, %gval
  %qp = getelementptr inbounds double, ptr addrspace(13) %rooted, i64 %iv
  store double %sq, ptr addrspace(13) %qp, align 8
  %acc.next = fadd double %acc, %sq
  %next = add nuw nsw i64 %iv, 1
  %done = icmp eq i64 %next, %n
  br i1 %done, label %exit, label %loop

exit:
  ret double %acc.next
}

; Case 7 (Negative - overwriting GenericMemory data pointer field at offset 8):
; Storing %G into the GenericMemory header's data pointer slot makes writes
; through %data alias %G, so %gval MUST be cached (@malloc).
define double @fresh_gm_header_overwrite(ptr %G, i64 %n) {
entry:
  %m = call noalias nonnull ptr addrspace(10) @jl_alloc_genericmemory_unchecked(ptr addrspace(10) @memty, i64 %n)
  %mem11 = addrspacecast ptr addrspace(10) %m to ptr addrspace(11)
  %datap = getelementptr inbounds i8, ptr addrspace(11) %mem11, i64 8
  store ptr %G, ptr addrspace(11) %datap, align 8
  %data = load ptr, ptr addrspace(11) %datap, align 8
  %rooted = call ptr addrspace(13) @julia.gc_loaded(ptr addrspace(10) %m, ptr %data)
  br label %loop

loop:
  %iv = phi i64 [ 0, %entry ], [ %next, %loop ]
  %acc = phi double [ 0.0, %entry ], [ %acc.next, %loop ]
  %gp = getelementptr inbounds double, ptr %G, i64 %iv
  %gval = load double, ptr %gp, align 8
  %sq = fmul double %gval, %gval
  %qp = getelementptr inbounds double, ptr addrspace(13) %rooted, i64 %iv
  store double %sq, ptr addrspace(13) %qp, align 8
  %acc.next = fadd double %acc, %sq
  %next = add nuw nsw i64 %iv, 1
  %done = icmp eq i64 %next, %n
  br i1 %done, label %exit, label %loop

exit:
  ret double %acc.next
}

define void @driver(ptr %G, ptr %dG, ptr %src, ptr %dsrc, ptr %escape_slot, i64 %n) {
entry:
  call void (...) @__enzyme_autodiff(ptr @fresh_gm_noalias, metadata !"enzyme_dup", ptr %G, ptr %dG, i64 %n)
  call void (...) @__enzyme_autodiff(ptr @fresh_gm_memmove_noalias, metadata !"enzyme_dup", ptr %G, ptr %dG, metadata !"enzyme_const", ptr %src, i64 %n)
  call void (...) @__enzyme_autodiff(ptr @fresh_gm_self_overwrite, metadata !"enzyme_dup", ptr %G, ptr %dG, metadata !"enzyme_const", ptr %src, i64 %n)
  call void (...) @__enzyme_autodiff(ptr @fresh_gm_escaped, metadata !"enzyme_dup", ptr %G, ptr %dG, metadata !"enzyme_const", ptr %escape_slot, i64 %n)
  call void (...) @__enzyme_autodiff(ptr @fresh_gm_nonempty_global, metadata !"enzyme_dup", ptr %G, ptr %dG, i64 %n)
  call void (...) @__enzyme_autodiff(ptr @fresh_gm_int_escape, metadata !"enzyme_dup", ptr %G, ptr %dG, metadata !"enzyme_const", ptr %escape_slot, i64 %n)
  call void (...) @__enzyme_autodiff(ptr @fresh_gm_header_overwrite, metadata !"enzyme_dup", ptr %G, ptr %dG, i64 %n)
  ret void
}

attributes #0 = { "enzyme_ReadOnlyOrThrow" "enzyme_inactive" }
attributes #1 = { nounwind memory(none) }
attributes #2 = { "enzyme_inactive" }

!0 = !{}

; CHECK-LABEL: define internal void @diffefresh_gm_noalias(
; CHECK-NOT: @malloc(
; CHECK: ret void

; CHECK-LABEL: define internal void @diffefresh_gm_memmove_noalias(
; CHECK-NOT: @malloc(
; CHECK: ret void

; CHECK-LABEL: define internal void @diffefresh_gm_self_overwrite(
; CHECK: @malloc(
; CHECK: ret void

; CHECK-LABEL: define internal void @diffefresh_gm_escaped(
; CHECK: @malloc(
; CHECK: ret void

; CHECK-LABEL: define internal void @diffefresh_gm_nonempty_global(
; CHECK: @malloc(
; CHECK: ret void

; CHECK-LABEL: define internal void @diffefresh_gm_int_escape(
; CHECK: @malloc(
; CHECK: ret void

; CHECK-LABEL: define internal void @diffefresh_gm_header_overwrite(
; CHECK: @malloc(
; CHECK: ret void

; DISABLED-LABEL: define internal void @diffefresh_gm_noalias(
; DISABLED: @malloc(
; DISABLED: ret void
