; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,verify" -S | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,verify" -S | %lli - | FileCheck %s --check-prefix=EVAL; fi

; Tests rematerialization and backwardsOnlyShadows for allocations whose
; allocator initializes internal pointer fields (e.g. Julia arrays /
; GenericMemory / custom enzyme_allocator).
;
; @alloc_vec allocates a { ptr buf, i64 len } header with an owned data buffer.
;
; 1. @readonly_write_subbuf: a callee marked readonly nocapture on the header
;    writes through the allocator-initialized buf pointer. Parameter readonly /
;    nocapture only cover the header, not the sub-buffer, so the allocation must
;    not be rematerialized without the call.
; 2. @inline_inner_ptr_store: inline stores through the loaded addrspace-0 buf
;    pointer must be followed and replayed if the allocation is rematerialized.
; 3. @readonly_active_callee_shadow: a purely readonly active callee taking the
;    header may cache the forward shadow's buf pointer on its tape, so the
;    shadow must not be placed in backwardsOnlyShadows (where the reverse pass
;    would allocate a second shadow with a different buf pointer).
; 4. @readonly_inner_ptr_slot_shadow: likewise when an active callee takes the
;    loaded buf pointer directly and caches it via a local slot.
; 5. @readonly_returning_inner_ptr: a purely readonly nocapture callee returning
;    the buf pointer lets the caller write through it; the allocation must not
;    be rematerialized without those writes.
; 6. @readonly_inactive_callee_remat: an inactive readonly nocapture callee
;    returning a scalar (the length) still permits rematerialization.

declare noalias ptr @malloc(i64)
declare noalias ptr @calloc(i64, i64)
declare void @free(ptr)
declare double @__enzyme_autodiff(...)
declare i32 @printf(ptr, ...)

@.fmt = private unnamed_addr constant [15 x i8] c"%d: %.1f %.1f\0A\00"
@empty_hdr = internal global { ptr, i64 } zeroinitializer, align 8

define noalias nonnull ptr @alloc_vec(i64 %zero, i64 %n) #0 !enzyme_deallocator_fn !0 {
entry:
  %hdr = call noalias ptr @malloc(i64 16)
  %buf = call noalias ptr @calloc(i64 %n, i64 8)
  store ptr %buf, ptr %hdr, align 8
  %lenp = getelementptr inbounds { ptr, i64 }, ptr %hdr, i64 0, i32 1
  store i64 %n, ptr %lenp, align 8
  ret ptr %hdr
}

define void @free_vec(ptr %hdr) #1 {
entry:
  %buf = load ptr, ptr %hdr, align 8
  call void @free(ptr %buf)
  call void @free(ptr %hdr)
  ret void
}

; Reads %hdr (header is readonly nocapture), writes through %hdr->buf.
define internal void @fill_vec(ptr nocapture readonly %hdr, ptr nocapture readonly %a, i64 %n) #2 {
entry:
  %p = load ptr, ptr %hdr, align 8
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %ap = getelementptr inbounds double, ptr %a, i64 %i
  %av = load double, ptr %ap, align 8
  %v = fadd double %av, 1.000000e+00
  %rp = getelementptr inbounds double, ptr %p, i64 %i
  store double %v, ptr %rp, align 8
  %i.next = add nuw nsw i64 %i, 1
  %cmp = icmp eq i64 %i.next, %n
  br i1 %cmp, label %exit, label %loop

exit:
  ret void
}

; Purely readonly active callee reading %hdr->buf in a loop.
define internal double @read_vec(ptr nocapture readonly %hdr, ptr nocapture readonly %b, i64 %n) #3 {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %acc = phi double [ 0.000000e+00, %entry ], [ %acc.next, %loop ]
  %p = load ptr, ptr %hdr, align 8
  %rp = getelementptr inbounds double, ptr %p, i64 %i
  %v = load double, ptr %rp, align 8
  %bp = getelementptr inbounds double, ptr %b, i64 %i
  %bv = load double, ptr %bp, align 8
  %prod = fmul double %v, %bv
  %acc.next = fadd double %acc, %prod
  %i.next = add nuw nsw i64 %i, 1
  %cmp = icmp eq i64 %i.next, %n
  br i1 %cmp, label %exit, label %loop

exit:
  ret double %acc.next
}

; Active readonly nocapture callee taking inner ptr %p and caching it via a local slot.
define internal double @read_raw_ptr_slot(ptr nocapture readonly %p, ptr nocapture readonly %other, ptr nocapture readonly %b, i64 %n) #2 {
entry:
  %slots = alloca [2 x ptr], align 8
  store ptr %p, ptr %slots, align 8
  %slot1 = getelementptr inbounds [2 x ptr], ptr %slots, i64 0, i64 1
  store ptr %other, ptr %slot1, align 8
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %acc = phi double [ 0.000000e+00, %entry ], [ %acc.next, %loop ]
  %sp = getelementptr inbounds [2 x ptr], ptr %slots, i64 0, i64 %i
  %q = load ptr, ptr %sp, align 8
  %qp = getelementptr inbounds double, ptr %q, i64 %i
  %v = load double, ptr %qp, align 8
  %bp = getelementptr inbounds double, ptr %b, i64 %i
  %bv = load double, ptr %bp, align 8
  %prod = fmul double %v, %bv
  %acc.next = fadd double %acc, %prod
  store ptr %other, ptr %sp, align 8
  %i.next = add nuw nsw i64 %i, 1
  %cmp = icmp eq i64 %i.next, %n
  br i1 %cmp, label %exit, label %loop

exit:
  ret double %acc.next
}

; Purely readonly nocapture callee that returns the inner buffer pointer.
define internal ptr @get_buf(ptr nocapture readonly %hdr) #3 {
entry:
  %p = load ptr, ptr %hdr, align 8
  ret ptr %p
}

; Purely readonly inactive scalar-returning callee.
define internal i64 @get_len(ptr nocapture readonly %hdr) #3 {
entry:
  %lenp = getelementptr inbounds { ptr, i64 }, ptr %hdr, i64 0, i32 1
  %len = load i64, ptr %lenp, align 8
  ret i64 %len
}

; Case 1: readonly nocapture callee writes through sub-buffer.
define internal double @readonly_write_subbuf(ptr nocapture readonly %a, i64 %n) #2 {
entry:
  %r = call ptr @alloc_vec(i64 0, i64 %n)
  call void @fill_vec(ptr nocapture readonly %r, ptr nocapture readonly %a, i64 %n)
  %p = load ptr, ptr %r, align 8
  br label %sum

sum:
  %i = phi i64 [ 0, %entry ], [ %i.next, %sum ]
  %acc = phi double [ 0.000000e+00, %entry ], [ %acc.next, %sum ]
  %rp = getelementptr inbounds double, ptr %p, i64 %i
  %v = load double, ptr %rp, align 8
  %sq = fmul double %v, %v
  %acc.next = fadd double %acc, %sq
  %i.next = add nuw nsw i64 %i, 1
  %cmp = icmp eq i64 %i.next, %n
  br i1 %cmp, label %exit, label %sum

exit:
  ret double %acc.next
}

define double @outer1(ptr %a, i64 %n) {
  %s = call double @readonly_write_subbuf(ptr %a, i64 %n)
  %s2 = fmul double %s, %s
  ret double %s2
}

; Case 2: inline stores through loaded addrspace-0 inner buffer pointer.
define internal double @inline_inner_ptr_store(ptr nocapture readonly %a, i64 %n) #2 {
entry:
  %r = call ptr @alloc_vec(i64 0, i64 %n)
  %p = load ptr, ptr %r, align 8
  br label %fill

fill:
  %i = phi i64 [ 0, %entry ], [ %i.next, %fill ]
  %ap = getelementptr inbounds double, ptr %a, i64 %i
  %av = load double, ptr %ap, align 8
  %v = fadd double %av, 1.000000e+00
  %rp = getelementptr inbounds double, ptr %p, i64 %i
  store double %v, ptr %rp, align 8
  %i.next = add nuw nsw i64 %i, 1
  %cmp = icmp eq i64 %i.next, %n
  br i1 %cmp, label %sum_pre, label %fill

sum_pre:
  %p2 = load ptr, ptr %r, align 8
  br label %sum

sum:
  %j = phi i64 [ 0, %sum_pre ], [ %j.next, %sum ]
  %acc = phi double [ 0.000000e+00, %sum_pre ], [ %acc.next, %sum ]
  %rp2 = getelementptr inbounds double, ptr %p2, i64 %j
  %v2 = load double, ptr %rp2, align 8
  %sq = fmul double %v2, %v2
  %acc.next = fadd double %acc, %sq
  %j.next = add nuw nsw i64 %j, 1
  %cmp2 = icmp eq i64 %j.next, %n
  br i1 %cmp2, label %exit, label %sum

exit:
  ret double %acc.next
}

define double @outer2(ptr %a, i64 %n) {
  %s = call double @inline_inner_ptr_store(ptr %a, i64 %n)
  %s2 = fmul double %s, %s
  ret double %s2
}

; Case 3: purely readonly active callee taking header %r (merged with a global
; on the n == 0 path as in Julia's Memory{Float64}(undef, n), so the callee's
; header arg may be overwritten by a subsequent store and its shadow buf load
; is cached on the callee's tape).
define internal double @readonly_active_callee_shadow(ptr nocapture readonly %a, ptr nocapture %b, i64 %n) #2 {
entry:
  %empty = icmp eq i64 %n, 0
  br i1 %empty, label %after_fill, label %alloc

alloc:
  %r = call ptr @alloc_vec(i64 0, i64 %n)
  %p = load ptr, ptr %r, align 8
  br label %fill

fill:
  %i = phi i64 [ 0, %alloc ], [ %i.next, %fill ]
  %ap = getelementptr inbounds double, ptr %a, i64 %i
  %av = load double, ptr %ap, align 8
  %v = fadd double %av, 1.000000e+00
  %rp = getelementptr inbounds double, ptr %p, i64 %i
  store double %v, ptr %rp, align 8
  %i.next = add nuw nsw i64 %i, 1
  %cmp = icmp eq i64 %i.next, %n
  br i1 %cmp, label %after_fill, label %fill

after_fill:
  %hdr = phi ptr [ @empty_hdr, %entry ], [ %r, %fill ]
  %s = call double @read_vec(ptr nocapture readonly %hdr, ptr nocapture readonly %b, i64 %n)
  store double 0.000000e+00, ptr %b, align 8
  ret double %s
}

define double @outer3(ptr %a, ptr %b, i64 %n) {
  %s = call double @readonly_active_callee_shadow(ptr %a, ptr %b, i64 %n)
  %s2 = fmul double %s, %s
  ret double %s2
}

; Case 4: active readonly callee taking inner ptr %p and caching it via local slot.
define internal double @readonly_inner_ptr_slot_shadow(ptr nocapture readonly %a, ptr nocapture readonly %other, ptr nocapture %b, i64 %n) #2 {
entry:
  %r = call ptr @alloc_vec(i64 0, i64 %n)
  %p = load ptr, ptr %r, align 8
  br label %fill

fill:
  %i = phi i64 [ 0, %entry ], [ %i.next, %fill ]
  %ap = getelementptr inbounds double, ptr %a, i64 %i
  %av = load double, ptr %ap, align 8
  %v = fadd double %av, 1.000000e+00
  %rp = getelementptr inbounds double, ptr %p, i64 %i
  store double %v, ptr %rp, align 8
  %i.next = add nuw nsw i64 %i, 1
  %cmp = icmp eq i64 %i.next, %n
  br i1 %cmp, label %after_fill, label %fill

after_fill:
  %s = call double @read_raw_ptr_slot(ptr nocapture readonly %p, ptr nocapture readonly %other, ptr nocapture readonly %b, i64 %n)
  store double 0.000000e+00, ptr %b, align 8
  ret double %s
}

define double @outer4(ptr %a, ptr %other, ptr %b, i64 %n) {
  %s = call double @readonly_inner_ptr_slot_shadow(ptr %a, ptr %other, ptr %b, i64 %n)
  %s2 = fmul double %s, %s
  ret double %s2
}

; Case 5: readonly nocapture callee returning inner ptr, through which caller writes.
define internal double @readonly_returning_inner_ptr(ptr nocapture readonly %a, i64 %n) #2 {
entry:
  %r = call ptr @alloc_vec(i64 0, i64 %n)
  %q = call ptr @get_buf(ptr nocapture readonly %r)
  br label %fill

fill:
  %i = phi i64 [ 0, %entry ], [ %i.next, %fill ]
  %ap = getelementptr inbounds double, ptr %a, i64 %i
  %av = load double, ptr %ap, align 8
  %v = fadd double %av, 1.000000e+00
  %qp = getelementptr inbounds double, ptr %q, i64 %i
  store double %v, ptr %qp, align 8
  %i.next = add nuw nsw i64 %i, 1
  %cmp = icmp eq i64 %i.next, %n
  br i1 %cmp, label %sum_pre, label %fill

sum_pre:
  %p2 = load ptr, ptr %r, align 8
  br label %sum

sum:
  %j = phi i64 [ 0, %sum_pre ], [ %j.next, %sum ]
  %acc = phi double [ 0.000000e+00, %sum_pre ], [ %acc.next, %sum ]
  %rp2 = getelementptr inbounds double, ptr %p2, i64 %j
  %v2 = load double, ptr %rp2, align 8
  %sq = fmul double %v2, %v2
  %acc.next = fadd double %acc, %sq
  %j.next = add nuw nsw i64 %j, 1
  %cmp2 = icmp eq i64 %j.next, %n
  br i1 %cmp2, label %exit, label %sum

exit:
  ret double %acc.next
}

define double @outer5(ptr %a, i64 %n) {
  %s = call double @readonly_returning_inner_ptr(ptr %a, i64 %n)
  %s2 = fmul double %s, %s
  ret double %s2
}

; Case 6: inactive readonly scalar-returning callee still permits rematerialization.
define internal double @readonly_inactive_callee_remat(ptr nocapture readonly %a, i64 %n) #2 {
entry:
  %r = call ptr @alloc_vec(i64 0, i64 %n)
  %p = load ptr, ptr %r, align 8
  br label %fill

fill:
  %i = phi i64 [ 0, %entry ], [ %i.next, %fill ]
  %ap = getelementptr inbounds double, ptr %a, i64 %i
  %av = load double, ptr %ap, align 8
  %v = fadd double %av, 1.000000e+00
  %rp = getelementptr inbounds double, ptr %p, i64 %i
  store double %v, ptr %rp, align 8
  %i.next = add nuw nsw i64 %i, 1
  %cmp = icmp eq i64 %i.next, %n
  br i1 %cmp, label %sum_pre, label %fill

sum_pre:
  %len = call i64 @get_len(ptr nocapture readonly %r)
  %p2 = load ptr, ptr %r, align 8
  br label %sum

sum:
  %j = phi i64 [ 0, %sum_pre ], [ %j.next, %sum ]
  %acc = phi double [ 0.000000e+00, %sum_pre ], [ %acc.next, %sum ]
  %rp2 = getelementptr inbounds double, ptr %p2, i64 %j
  %v2 = load double, ptr %rp2, align 8
  %sq = fmul double %v2, %v2
  %acc.next = fadd double %acc, %sq
  %j.next = add nuw nsw i64 %j, 1
  %cmp2 = icmp eq i64 %j.next, %len
  br i1 %cmp2, label %exit, label %sum

exit:
  ret double %acc.next
}

define double @outer6(ptr %a, i64 %n) {
  %s = call double @readonly_inactive_callee_remat(ptr %a, i64 %n)
  %s2 = fmul double %s, %s
  ret double %s2
}

define i32 @main() {
entry:
  %a = alloca [2 x double], align 8
  %da = alloca [2 x double], align 8
  %other = alloca [2 x double], align 8
  %dother = alloca [2 x double], align 8
  %b = alloca [2 x double], align 8
  %db = alloca [2 x double], align 8
  %da1p = getelementptr inbounds double, ptr %da, i64 1

  ; Case 1: expected 104.0 156.0
  store [2 x double] [double 1.0, double 2.0], ptr %a, align 8
  store [2 x double] zeroinitializer, ptr %da, align 8
  call double (...) @__enzyme_autodiff(ptr @outer1, metadata !"enzyme_dup", ptr %a, ptr %da, metadata !"enzyme_const", i64 2)
  %d1_0 = load double, ptr %da, align 8
  %d1_1 = load double, ptr %da1p, align 8
  call i32 (ptr, ...) @printf(ptr @.fmt, i32 1, double %d1_0, double %d1_1)

  ; Case 2: expected 104.0 156.0
  store [2 x double] [double 1.0, double 2.0], ptr %a, align 8
  store [2 x double] zeroinitializer, ptr %da, align 8
  call double (...) @__enzyme_autodiff(ptr @outer2, metadata !"enzyme_dup", ptr %a, ptr %da, metadata !"enzyme_const", i64 2)
  %d2_0 = load double, ptr %da, align 8
  %d2_1 = load double, ptr %da1p, align 8
  call i32 (ptr, ...) @printf(ptr @.fmt, i32 2, double %d2_0, double %d2_1)

  ; Case 3: expected 76.0 190.0
  store [2 x double] [double 1.0, double 2.0], ptr %a, align 8
  store [2 x double] zeroinitializer, ptr %da, align 8
  store [2 x double] [double 2.0, double 5.0], ptr %b, align 8
  store [2 x double] zeroinitializer, ptr %db, align 8
  call double (...) @__enzyme_autodiff(ptr @outer3, metadata !"enzyme_dup", ptr %a, ptr %da, metadata !"enzyme_dup", ptr %b, ptr %db, metadata !"enzyme_const", i64 2)
  %d3_0 = load double, ptr %da, align 8
  %d3_1 = load double, ptr %da1p, align 8
  call i32 (ptr, ...) @printf(ptr @.fmt, i32 3, double %d3_0, double %d3_1)

  ; Case 4: expected 76.0 0.0
  store [2 x double] [double 1.0, double 2.0], ptr %a, align 8
  store [2 x double] zeroinitializer, ptr %da, align 8
  store [2 x double] [double 4.0, double 3.0], ptr %other, align 8
  store [2 x double] zeroinitializer, ptr %dother, align 8
  store [2 x double] [double 2.0, double 5.0], ptr %b, align 8
  store [2 x double] zeroinitializer, ptr %db, align 8
  call double (...) @__enzyme_autodiff(ptr @outer4, metadata !"enzyme_dup", ptr %a, ptr %da, metadata !"enzyme_dup", ptr %other, ptr %dother, metadata !"enzyme_dup", ptr %b, ptr %db, metadata !"enzyme_const", i64 2)
  %d4_0 = load double, ptr %da, align 8
  %d4_1 = load double, ptr %da1p, align 8
  call i32 (ptr, ...) @printf(ptr @.fmt, i32 4, double %d4_0, double %d4_1)

  ; Case 5: expected 104.0 156.0
  store [2 x double] [double 1.0, double 2.0], ptr %a, align 8
  store [2 x double] zeroinitializer, ptr %da, align 8
  call double (...) @__enzyme_autodiff(ptr @outer5, metadata !"enzyme_dup", ptr %a, ptr %da, metadata !"enzyme_const", i64 2)
  %d5_0 = load double, ptr %da, align 8
  %d5_1 = load double, ptr %da1p, align 8
  call i32 (ptr, ...) @printf(ptr @.fmt, i32 5, double %d5_0, double %d5_1)

  ; Case 6: expected 104.0 156.0
  store [2 x double] [double 1.0, double 2.0], ptr %a, align 8
  store [2 x double] zeroinitializer, ptr %da, align 8
  call double (...) @__enzyme_autodiff(ptr @outer6, metadata !"enzyme_dup", ptr %a, ptr %da, metadata !"enzyme_const", i64 2)
  %d6_0 = load double, ptr %da, align 8
  %d6_1 = load double, ptr %da1p, align 8
  call i32 (ptr, ...) @printf(ptr @.fmt, i32 6, double %d6_0, double %d6_1)

  ret i32 0
}

attributes #0 = { noinline "enzyme_allocator"="0" "enzyme_deallocator"="-1" }
attributes #1 = { noinline "enzyme_inactive" }
attributes #2 = { noinline }
attributes #3 = { noinline readonly }

!0 = !{ptr @free_vec}

; Case 1: neither primal nor shadow is rematerialized in reverse.
; CHECK-LABEL: define internal void @differeadonly_write_subbuf(
; CHECK-NOT: call {{.*}}ptr @alloc_vec(
; CHECK: ret void

; Case 2: rematerialized allocation replays stores through the loaded inner ptr.
; CHECK-LABEL: define internal void @diffeinline_inner_ptr_store(
; CHECK: call {{.*}}ptr @alloc_vec(
; CHECK: store double %v, ptr %rp, align 8
; CHECK: ret void

; Case 3: shadow is taped rather than reallocated in reverse.
; CHECK-LABEL: define internal void @differeadonly_active_callee_shadow(
; CHECK-NOT: call {{.*}}ptr @alloc_vec(
; CHECK: ret void

; Case 4: shadow is taped rather than reallocated in reverse.
; CHECK-LABEL: define internal void @differeadonly_inner_ptr_slot_shadow(
; CHECK-NOT: call {{.*}}ptr @alloc_vec(
; CHECK: ret void

; Case 5: neither primal nor shadow is rematerialized in reverse.
; CHECK-LABEL: define internal void @differeadonly_returning_inner_ptr(
; CHECK-NOT: call {{.*}}ptr @alloc_vec(
; CHECK: ret void

; Case 6: inactive readonly scalar-returning callee still allows rematerialization.
; CHECK-LABEL: define internal void @differeadonly_inactive_callee_remat(
; CHECK: call {{.*}}ptr @alloc_vec(
; CHECK: store double %v, ptr %rp, align 8
; CHECK: ret void

; EVAL: 1: 104.0 156.0
; EVAL-NEXT: 2: 104.0 156.0
; EVAL-NEXT: 3: 76.0 190.0
; EVAL-NEXT: 4: 76.0 0.0
; EVAL-NEXT: 5: 104.0 156.0
; EVAL-NEXT: 6: 104.0 156.0
