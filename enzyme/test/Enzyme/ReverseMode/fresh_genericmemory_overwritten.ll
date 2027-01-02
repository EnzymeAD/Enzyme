; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-julia-addr-load -passes="enzyme" -S | FileCheck %s; fi

; Verify that writing to the data buffer of a freshly allocated Julia
; GenericMemory (including a phi with an !enzymejl_empty_memory singleton and
; wrapping via julia.gc_loaded / julia.gc_alloc_obj) does not mark prior
; callsites' arguments or subsequent-write state as overwritten when the
; allocation could not have existed or been reachable during the callsite,
; while still conservatively caching when aliasing is possible.

@memty = external addrspace(10) global i8
@empty = external addrspace(10) global i8, !enzymejl_empty_memory !0
@other = external addrspace(10) global i8

declare noalias nonnull ptr addrspace(10) @jl_alloc_genericmemory(ptr addrspace(10), i64) #0
declare noalias nonnull ptr addrspace(10) @jl_alloc_genericmemory_unchecked(ptr addrspace(10), i64) #0
declare noalias nonnull ptr addrspace(10) @julia.gc_alloc_obj(ptr, i64, ptr addrspace(10))
declare ptr addrspace(13) @julia.gc_loaded(ptr addrspace(10), ptr) #1
declare void @llvm.memset.p13.i64(ptr addrspace(13) nocapture writeonly, i8, i64, i1 immarg)
declare void @use_readonly(ptr addrspace(10) nocapture readonly) #2
declare void @__enzyme_autodiff(...)

; Helper whose argument %p is read twice in the reverse pass: if Enzyme thinks
; %p may be overwritten after the call, @augmented_sq_* must return a cached
; double; if not overwritten, @augmented_sq_* returns void and reloads %p.
define double @sq_read_1(ptr %p) noinline {
entry:
  %v = load double, ptr %p, align 8
  %r = fmul double %v, %v
  ret double %r
}

define double @sq_read_2(ptr %p) noinline {
entry:
  %v = load double, ptr %p, align 8
  %r = fmul double %v, %v
  ret double %r
}

define double @sq_read_3(ptr %p) noinline {
entry:
  %v = load double, ptr %p, align 8
  %r = fmul double %v, %v
  ret double %r
}

define double @sq_read_4(ptr %p) noinline {
entry:
  %v = load double, ptr %p, align 8
  %r = fmul double %v, %v
  ret double %r
}

define double @sq_read_5(ptr %p) noinline {
entry:
  %v = load double, ptr %p, align 8
  %r = fmul double %v, %v
  ret double %r
}

define double @sq_read_6(ptr %p) noinline {
entry:
  %v = load double, ptr %p, align 8
  %r = fmul double %v, %v
  ret double %r
}

; Case 1 (Proof 1 - CFG unreachability): Fresh GenericMemory (or empty
; singleton) allocated after @sq_read_1, written via julia.gc_loaded and
; memset, and stored into a fresh Array box passed to a readonly call.
; Must NOT mark @sq_read_1's argument overwritten.
define double @fresh_memory_after_call(ptr %x, ptr %task, i64 %n) {
entry:
  %s = call double @sq_read_1(ptr %x)
  %isempty = icmp eq i64 %n, 0
  br i1 %isempty, label %join, label %alloc

alloc:
  %m = call ptr addrspace(10) @jl_alloc_genericmemory_unchecked(ptr addrspace(10) @memty, i64 %n)
  br label %join

join:
  %mem = phi ptr addrspace(10) [ @empty, %entry ], [ %m, %alloc ]
  %mem11 = addrspacecast ptr addrspace(10) %mem to ptr addrspace(11)
  %datap = getelementptr inbounds i8, ptr addrspace(11) %mem11, i64 8
  %data = load ptr, ptr addrspace(11) %datap, align 8
  %rooted = call ptr addrspace(13) @julia.gc_loaded(ptr addrspace(10) %mem, ptr %data)
  call void @llvm.memset.p13.i64(ptr addrspace(13) %rooted, i8 0, i64 8, i1 false)
  store double 1.0, ptr addrspace(13) %rooted, align 8
  %arr = call noalias nonnull ptr addrspace(10) @julia.gc_alloc_obj(ptr %task, i64 16, ptr addrspace(10) null)
  %arr11 = addrspacecast ptr addrspace(10) %arr to ptr addrspace(11)
  store ptr addrspace(10) %mem, ptr addrspace(11) %arr11, align 8
  call void @use_readonly(ptr addrspace(10) %arr)
  ret double %s
}

; Case 2 (Proof 2 - strict dominance inside a loop): Fresh GenericMemory
; allocated and written strictly after @sq_read_2 within a loop body.
; Must NOT mark @sq_read_2's argument overwritten.
define double @fresh_memory_in_loop(ptr %x, i64 %n) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %inc, %loop ]
  %acc = phi double [ 0.0, %entry ], [ %next, %loop ]
  %s = call double @sq_read_2(ptr %x)
  %m = call ptr addrspace(10) @jl_alloc_genericmemory(ptr addrspace(10) @memty, i64 8)
  %mem11 = addrspacecast ptr addrspace(10) %m to ptr addrspace(11)
  %datap = getelementptr inbounds i8, ptr addrspace(11) %mem11, i64 8
  %data = load ptr, ptr addrspace(11) %datap, align 8
  %rooted = call ptr addrspace(13) @julia.gc_loaded(ptr addrspace(10) %m, ptr %data)
  store double 1.0, ptr addrspace(13) %rooted, align 8
  %next = fadd double %acc, %s
  %inc = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %inc, %n
  br i1 %done, label %exit, label %loop

exit:
  ret double %next
}

; Case 3 (Proof 3 - pre-allocated strictly uncaptured GenericMemory):
; Allocated before @sq_read_3, reads length at offset 0, written after
; @sq_read_3, never escapes. Must NOT mark @sq_read_3's argument overwritten.
define double @prealloc_uncaptured_memory(ptr %x, i64 %n) {
entry:
  %m = call ptr addrspace(10) @jl_alloc_genericmemory(ptr addrspace(10) @memty, i64 %n)
  %mem11 = addrspacecast ptr addrspace(10) %m to ptr addrspace(11)
  %len = load i64, ptr addrspace(11) %mem11, align 8
  %datap = getelementptr inbounds i8, ptr addrspace(11) %mem11, i64 8
  %data = load ptr, ptr addrspace(11) %datap, align 8
  %s = call double @sq_read_3(ptr %x)
  %rooted = call ptr addrspace(13) @julia.gc_loaded(ptr addrspace(10) %m, ptr %data)
  store double 1.0, ptr addrspace(13) %rooted, align 8
  %lenf = sitofp i64 %len to double
  %res = fadd double %s, %lenf
  ret double %res
}

; Case 4 (Negative guard): Phi includes a non-empty global (@other without
; !enzymejl_empty_memory). MUST conservatively mark @sq_read_4 overwritten.
define double @non_empty_global_after_call(ptr %x, i64 %n) {
entry:
  %s = call double @sq_read_4(ptr %x)
  %isempty = icmp eq i64 %n, 0
  br i1 %isempty, label %join, label %alloc

alloc:
  %m = call ptr addrspace(10) @jl_alloc_genericmemory(ptr addrspace(10) @memty, i64 %n)
  br label %join

join:
  %mem = phi ptr addrspace(10) [ @other, %entry ], [ %m, %alloc ]
  %mem11 = addrspacecast ptr addrspace(10) %mem to ptr addrspace(11)
  %datap = getelementptr inbounds i8, ptr addrspace(11) %mem11, i64 8
  %data = load ptr, ptr addrspace(11) %datap, align 8
  store double 1.0, ptr %data, align 8
  ret double %s
}

; Case 5 (Negative guard): Loop-carried PHI writes to the PREVIOUS iteration's
; GenericMemory after @sq_read_5 (which could have been observed by @sq_read_5).
; MUST conservatively mark @sq_read_5 overwritten.
define double @loop_carried_memory(ptr %x, ptr %escape_slot, i64 %n) {
entry:
  %m0 = call ptr addrspace(10) @jl_alloc_genericmemory(ptr addrspace(10) @memty, i64 8)
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %inc, %loop ]
  %prev = phi ptr addrspace(10) [ %m0, %entry ], [ %m, %loop ]
  %acc = phi double [ 0.0, %entry ], [ %next, %loop ]
  %mem11 = addrspacecast ptr addrspace(10) %prev to ptr addrspace(11)
  %datap = getelementptr inbounds i8, ptr addrspace(11) %mem11, i64 8
  %data = load ptr, ptr addrspace(11) %datap, align 8
  store ptr %data, ptr %escape_slot, align 8
  %s = call double @sq_read_5(ptr %x)
  store double 1.0, ptr %data, align 8
  %m = call ptr addrspace(10) @jl_alloc_genericmemory(ptr addrspace(10) @memty, i64 8)
  %next = fadd double %acc, %s
  %inc = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %inc, %n
  br i1 %done, label %exit, label %loop

exit:
  ret double %next
}

; Case 6 (Negative guard): Pre-allocated GenericMemory escapes its pointer
; via an integer load at offset 8 before @sq_read_6 (could alias %x).
; MUST conservatively mark @sq_read_6 overwritten.
define double @prealloc_int_escaped_memory(ptr %x, ptr %escape_slot, i64 %n) {
entry:
  %m = call ptr addrspace(10) @jl_alloc_genericmemory(ptr addrspace(10) @memty, i64 %n)
  %mem11 = addrspacecast ptr addrspace(10) %m to ptr addrspace(11)
  %datap = getelementptr inbounds i8, ptr addrspace(11) %mem11, i64 8
  %raw_int = load i64, ptr addrspace(11) %datap, align 8
  %raw_add = add i64 %raw_int, 0
  %raw_ptr = inttoptr i64 %raw_add to ptr
  store ptr %raw_ptr, ptr %escape_slot, align 8
  %data = load ptr, ptr addrspace(11) %datap, align 8
  %s = call double @sq_read_6(ptr %x)
  store double 1.0, ptr %data, align 8
  ret double %s
}

define void @driver(ptr %x, ptr %dx, ptr %task, ptr %escape_slot, i64 %n) {
entry:
  call void (...) @__enzyme_autodiff(ptr @fresh_memory_after_call, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %task, i64 %n)
  call void (...) @__enzyme_autodiff(ptr @fresh_memory_in_loop, metadata !"enzyme_dup", ptr %x, ptr %dx, i64 %n)
  call void (...) @__enzyme_autodiff(ptr @prealloc_uncaptured_memory, metadata !"enzyme_dup", ptr %x, ptr %dx, i64 %n)
  call void (...) @__enzyme_autodiff(ptr @non_empty_global_after_call, metadata !"enzyme_dup", ptr %x, ptr %dx, i64 %n)
  call void (...) @__enzyme_autodiff(ptr @loop_carried_memory, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %escape_slot, i64 %n)
  call void (...) @__enzyme_autodiff(ptr @prealloc_int_escaped_memory, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %escape_slot, i64 %n)
  ret void
}

attributes #0 = { "enzyme_ReadOnlyOrThrow" "enzyme_inactive" }
attributes #1 = { nounwind memory(none) }
attributes #2 = { "enzyme_ReadOnlyOrThrow" "enzyme_inactive" }

!0 = !{}

; Positive cases: augmented_sq_read_{1,2,3} return void (no cached load of %p)
; and diffesq_read_{1,2,3} take only (%p, %"p'", %differeturn).
; CHECK-DAG: define internal void @augmented_sq_read_1(
; CHECK-DAG: define internal void @diffesq_read_1(ptr {{.*}}%p, ptr {{.*}}%"p'", double %differeturn)
; CHECK-DAG: define internal void @augmented_sq_read_2(
; CHECK-DAG: define internal void @diffesq_read_2(ptr {{.*}}%p, ptr {{.*}}%"p'", double %differeturn)
; CHECK-DAG: define internal void @augmented_sq_read_3(
; CHECK-DAG: define internal void @diffesq_read_3(ptr {{.*}}%p, ptr {{.*}}%"p'", double %differeturn)

; Negative cases: augmented_sq_read_{4,5,6} MUST cache %v as a double tape value.
; CHECK-DAG: define internal double @augmented_sq_read_4(
; CHECK-DAG: define internal void @diffesq_read_4(ptr {{.*}}%p, ptr {{.*}}%"p'", double %differeturn, double %v)
; CHECK-DAG: define internal double @augmented_sq_read_5(
; CHECK-DAG: define internal void @diffesq_read_5(ptr {{.*}}%p, ptr {{.*}}%"p'", double %differeturn, double %v)
; CHECK-DAG: define internal double @augmented_sq_read_6(
; CHECK-DAG: define internal void @diffesq_read_6(ptr {{.*}}%p, ptr {{.*}}%"p'", double %differeturn, double %v)
