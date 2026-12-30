; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s; fi

declare ptr @__enzyme_augmentfwd(...)
declare void @__enzyme_reverse(...)
declare i64 @capturing_read(ptr) "enzyme_inactive"

define void @fill_sret(ptr nocapture writeonly %sret, ptr nocapture readonly %state) noinline {
  %v = load i64, ptr %state, align 8
  store i64 %v, ptr %sret, align 8
  %flagp = getelementptr inbounds { i64, i8 }, ptr %sret, i32 0, i32 1
  %b = trunc i64 %v to i8
  store i8 %b, ptr %flagp, align 1
  ret void
}

; Test 1: Loop-depth-weighted minCut.
; %stride and %offset are loaded outside the loop (depth 0), while %idx is
; computed inside the loop (depth 1). Weighting vertex capacities by loop depth
; caches (%stride, %offset) in the scalar tape instead of allocating a
; per-iteration malloc cache array for %idx.
define void @loop_invariant_cut(ptr noalias %arr, ptr noalias %meta, i64 %n) {
entry:
  %stride = load i64, ptr %meta, align 8
  %meta1 = getelementptr inbounds i64, ptr %meta, i64 1
  %offset = load i64, ptr %meta1, align 8
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %mul = mul nsw i64 %i, %stride
  %idx = add nsw i64 %mul, %offset
  %p = getelementptr inbounds double, ptr %arr, i64 %idx
  %v = load double, ptr %p, align 8
  %sq = fmul double %v, %v
  store double %sq, ptr %p, align 8
  %i.next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %i.next, %n
  br i1 %done, label %exit, label %loop

exit:
  ret void
}

; Test 2: Allocation-GEP push-through + enzyme_fromstack Available exclusion.
; %sret is an alloca written by a non-repeatable call; only a single i8 flag
; loaded through a GEP is needed for control flow in the reverse pass.
; minCut pushes past the allocation and GEP to cache only %cond (1 byte)
; and restores %sret to a stack alloca (no heap malloc for %sret).
define double @sret_gep_push(double %x, ptr %state) {
entry:
  %sret = alloca { i64, i8 }, align 8
  call void @fill_sret(ptr nocapture writeonly %sret, ptr nocapture readonly %state)
  %flagp = getelementptr inbounds { i64, i8 }, ptr %sret, i32 0, i32 1
  %flag = load i8, ptr %flagp, align 1
  %cond = icmp ne i8 %flag, 0
  br i1 %cond, label %then, label %else

then:
  %r1 = fmul double %x, %x
  ret double %r1

else:
  %r2 = fmul double %x, 3.0
  ret double %r2
}

; Test 3: An alloca passed to a potentially capturing call (without nocapture)
; must stay in Available so needsCacheWholeAllocation does not see an uncached
; allocation with a cached capturing user.
define double @capturing_call_alloca(double %x, i64 %n) {
entry:
  %a = alloca i64, align 8
  store i64 %n, ptr %a, align 8
  %k = call i64 @capturing_read(ptr %a)
  %cond = icmp ne i64 %k, 0
  br i1 %cond, label %then, label %else

then:
  %r1 = fmul double %x, %x
  ret double %r1

else:
  %r2 = fmul double %x, 3.0
  ret double %r2
}

define void @caller(ptr %arr, ptr %darr, ptr %meta, i64 %n, double %x, ptr %state) {
  %t1 = call ptr (...) @__enzyme_augmentfwd(ptr @loop_invariant_cut, metadata !"enzyme_dup", ptr %arr, ptr %darr, metadata !"enzyme_const", ptr %meta, i64 %n)
  call void (...) @__enzyme_reverse(ptr @loop_invariant_cut, metadata !"enzyme_dup", ptr %arr, ptr %darr, metadata !"enzyme_const", ptr %meta, i64 %n, ptr %t1)
  %t2 = call { ptr, double } (...) @__enzyme_augmentfwd(ptr @sret_gep_push, double %x, metadata !"enzyme_const", ptr %state)
  %tp2 = extractvalue { ptr, double } %t2, 0
  call double (...) @__enzyme_reverse(ptr @sret_gep_push, double %x, metadata !"enzyme_const", ptr %state, double 1.0, ptr %tp2)
  %t3 = call { ptr, double } (...) @__enzyme_augmentfwd(ptr @capturing_call_alloca, double %x, i64 %n)
  %tp3 = extractvalue { ptr, double } %t3, 0
  call double (...) @__enzyme_reverse(ptr @capturing_call_alloca, double %x, i64 %n, double 1.0, ptr %tp3)
  ret void
}

; CHECK-LABEL: define internal ptr @augmented_loop_invariant_cut(
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[TAPE1:.+]] = tail call noalias nonnull dereferenceable(24) dereferenceable_or_null(24) ptr @malloc(i64 24)
; CHECK-NEXT:   %stride = load i64, ptr %meta, align 8
; CHECK-NEXT:   store i64 %stride, ptr %[[TAPE1]]
; CHECK-NEXT:   %meta1 = getelementptr inbounds i64, ptr %meta, i64 1
; CHECK-NEXT:   %offset = load i64, ptr %meta1, align 8
; CHECK-NEXT:   %[[GEP_OFF:.+]] = getelementptr inbounds { i64, i64, ptr }, ptr %[[TAPE1]], i32 0, i32 1
; CHECK-NEXT:   store i64 %offset, ptr %[[GEP_OFF]]
; CHECK-NEXT:   %mallocsize = mul nuw nsw i64 %n, 8
; CHECK-NEXT:   %[[VCACHE:.+]] = tail call noalias nonnull ptr @malloc(i64 %mallocsize)
; CHECK-NOT:    call {{.*}}@malloc(
; CHECK:        br label %loop

; CHECK-LABEL: define internal void @diffeloop_invariant_cut(
; CHECK-NEXT: entry:
; CHECK-NEXT:   %truetape = load { i64, i64, ptr }, ptr %tapeArg, align 8
; CHECK-NEXT:   tail call void @free(ptr nonnull %tapeArg)
; CHECK-NEXT:   %{{.+}} = extractvalue { i64, i64, ptr } %truetape, 2
; CHECK-NEXT:   %stride = extractvalue { i64, i64, ptr } %truetape, 0
; CHECK-NEXT:   %offset = extractvalue { i64, i64, ptr } %truetape, 1
; CHECK:      invertloop:
; CHECK-NEXT:   %[[IV:.+]] = phi i64
; CHECK-NEXT:   %mul_unwrap = mul nsw i64 %[[IV]], %stride
; CHECK-NEXT:   %idx_unwrap = add nsw i64 %mul_unwrap, %offset

; CHECK-LABEL: define internal { ptr, double } @augmented_sret_gep_push(
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[RET:.+]] = alloca { ptr, double }, align 8
; CHECK-NEXT:   %[[TAPE2:.+]] = tail call noalias nonnull dereferenceable(1) dereferenceable_or_null(1) ptr @malloc(i64 1)
; CHECK-NEXT:   store ptr %[[TAPE2]], ptr %[[RET]], align 8
; CHECK-NEXT:   %[[SRET:.+]] = alloca { i64, i8 }, i64 1, align 8
; CHECK-NOT:    @malloc(
; CHECK:        call void @nofree_fill_sret(ptr nocapture writeonly %[[SRET]], ptr nocapture readonly %state)
; CHECK-NEXT:   %flagp = getelementptr inbounds { i64, i8 }, ptr %[[SRET]], i32 0, i32 1
; CHECK-NEXT:   %flag = load i8, ptr %flagp, align 1
; CHECK-NEXT:   %cond = icmp ne i8 %flag, 0
; CHECK-NEXT:   store i1 %cond, ptr %[[TAPE2]], align 1

; CHECK-LABEL: define internal { double } @diffesret_gep_push(
; CHECK-NEXT: entry:
; CHECK-NEXT:   %cond = load i1, ptr %tapeArg, align 1
; CHECK-NEXT:   tail call void @free(ptr nonnull %tapeArg)
; CHECK-NOT:    @nofree_fill_sret
; CHECK:        select i1 %cond, double

; CHECK-LABEL: define internal { double } @diffecapturing_call_alloca(
; CHECK:        select i1 %cond, double
