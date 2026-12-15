; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-julia-addr-load -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s; fi

; The shadow of a garbage collected allocation is never freed, so it is only
; kept for the reverse pass if that uses it.

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128-ni:10:11:12:13"

declare ptr @__enzyme_augmentfwd(...)
declare void @__enzyme_reverse(...)
declare void @__enzyme_fwdsplit(...)
declare void @__enzyme_autodiff(...)
declare noalias nonnull ptr addrspace(10) @julia.gc_alloc_obj(ptr, i64) #0

; %box only ever holds a pointer. Its shadow is filled in by the augmented
; forward pass, and used by neither the reverse nor the forward split pass.
define void @unused(ptr addrspace(10) %in, ptr %sink, ptr %x) {
entry:
  %box = call ptr addrspace(10) @julia.gc_alloc_obj(ptr null, i64 8)
  store ptr addrspace(10) %in, ptr addrspace(10) %box, align 8
  store ptr addrspace(10) %box, ptr %sink, align 8
  %v = load double, ptr %x, align 8
  %sq = fmul double %v, %v
  store double %sq, ptr %x, align 8
  ret void
}

; %box holds a float, whose derivative both passes find in its shadow.
define void @used(ptr %sink, ptr %x) {
entry:
  %box = call ptr addrspace(10) @julia.gc_alloc_obj(ptr null, i64 8)
  store ptr addrspace(10) %box, ptr %sink, align 8
  %v = load double, ptr %x, align 8
  %sq = fmul double %v, %v
  store double %sq, ptr addrspace(10) %box, align 8
  ret void
}

; Like @unused, in a loop: the shadows of %box are not cached for the reverse
; pass either if it follows the forward pass in the same function.
define void @unused_loop(ptr addrspace(10) %in, ptr %sink, ptr %x, i64 %n) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %inext, %loop ]
  %box = call ptr addrspace(10) @julia.gc_alloc_obj(ptr null, i64 8)
  store ptr addrspace(10) %in, ptr addrspace(10) %box, align 8
  %s = getelementptr inbounds ptr addrspace(10), ptr %sink, i64 %i
  store ptr addrspace(10) %box, ptr %s, align 8
  %inext = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %inext, %n
  br i1 %done, label %exit, label %loop

exit:
  %v = load double, ptr %x, align 8
  %sq = fmul double %v, %v
  store double %sq, ptr %x, align 8
  ret void
}

define void @caller(ptr addrspace(10) %in, ptr addrspace(10) %din, ptr %sink, ptr %dsink, ptr %x, ptr %dx, i64 %n) {
  %t1 = call ptr (...) @__enzyme_augmentfwd(ptr @unused, metadata !"enzyme_dup", ptr addrspace(10) %in, ptr addrspace(10) %din, metadata !"enzyme_dup", ptr %sink, ptr %dsink, metadata !"enzyme_dup", ptr %x, ptr %dx)
  call void (...) @__enzyme_fwdsplit(ptr @unused, metadata !"enzyme_nofree", metadata !"enzyme_dup", ptr addrspace(10) %in, ptr addrspace(10) %din, metadata !"enzyme_dup", ptr %sink, ptr %dsink, metadata !"enzyme_dup", ptr %x, ptr %dx, ptr %t1)
  call void (...) @__enzyme_reverse(ptr @unused, metadata !"enzyme_dup", ptr addrspace(10) %in, ptr addrspace(10) %din, metadata !"enzyme_dup", ptr %sink, ptr %dsink, metadata !"enzyme_dup", ptr %x, ptr %dx, ptr %t1)
  %t2 = call ptr (...) @__enzyme_augmentfwd(ptr @used, metadata !"enzyme_dup", ptr %sink, ptr %dsink, metadata !"enzyme_dup", ptr %x, ptr %dx)
  call void (...) @__enzyme_fwdsplit(ptr @used, metadata !"enzyme_nofree", metadata !"enzyme_dup", ptr %sink, ptr %dsink, metadata !"enzyme_dup", ptr %x, ptr %dx, ptr %t2)
  call void (...) @__enzyme_reverse(ptr @used, metadata !"enzyme_dup", ptr %sink, ptr %dsink, metadata !"enzyme_dup", ptr %x, ptr %dx, ptr %t2)
  call void (...) @__enzyme_autodiff(ptr @unused_loop, metadata !"enzyme_dup", ptr addrspace(10) %in, ptr addrspace(10) %din, metadata !"enzyme_dup", ptr %sink, ptr %dsink, metadata !"enzyme_dup", ptr %x, ptr %dx, i64 %n)
  ret void
}

attributes #0 = { allocsize(1) }

; The tape only holds %v.
; CHECK-LABEL: define internal ptr @augmented_unused(
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[tape:.+]] = tail call noalias nonnull dereferenceable(8) dereferenceable_or_null(8) ptr @malloc(i64 8)
; CHECK-NEXT:   %"box'mi" = call noalias nonnull ptr addrspace(10) @julia.gc_alloc_obj(ptr null, i64 8)
; CHECK:        store ptr addrspace(10) %"in'", ptr addrspace(10) %"box'mi", align 8
; CHECK:        store ptr addrspace(10) %"box'mi", ptr %"sink'", align 8
; CHECK:        %v = load double, ptr %x, align 8
; CHECK-NEXT:   store double %v, ptr %[[tape]], align 8

; CHECK-LABEL: define internal void @fwddiffeunused(
; CHECK-NEXT: entry:
; CHECK-NEXT:   %v = load double, ptr %tapeArg, align 8
; CHECK-NOT:    julia.gc_alloc_obj
; CHECK:        ret void

; CHECK-LABEL: define internal void @diffeunused(
; CHECK-NEXT: entry:
; CHECK-NEXT:   %v = load double, ptr %tapeArg, align 8
; CHECK-NEXT:   tail call void @free(ptr nonnull %tapeArg)
; CHECK-NOT:    julia.gc_alloc_obj
; CHECK:        ret void

; The tape holds the shadow of %box and %v.
; CHECK-LABEL: define internal ptr @augmented_used(
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[tape:.+]] = tail call noalias nonnull dereferenceable(16) dereferenceable_or_null(16) ptr @malloc(i64 16)
; CHECK-NEXT:   %"box'mi" = call noalias nonnull ptr addrspace(10) @julia.gc_alloc_obj(ptr null, i64 8)
; CHECK-NEXT:   store ptr addrspace(10) %"box'mi", ptr %[[tape]], align 8

; CHECK-LABEL: define internal void @fwddiffeused(
; CHECK-NEXT: entry:
; CHECK-NEXT:   %truetape = load { ptr addrspace(10), double }, ptr %tapeArg, align 8
; CHECK-NEXT:   %"box'mi" = extractvalue { ptr addrspace(10), double } %truetape, 0
; CHECK:        store double %{{.+}}, ptr addrspace(10) %"box'mi", align 8
; CHECK-NEXT:   ret void

; CHECK-LABEL: define internal void @diffeused(
; CHECK-NEXT: entry:
; CHECK-NEXT:   %truetape = load { ptr addrspace(10), double }, ptr %tapeArg, align 8
; CHECK-NEXT:   tail call void @free(ptr nonnull %tapeArg)
; CHECK-NEXT:   %"box'mi" = extractvalue { ptr addrspace(10), double } %truetape, 0
; CHECK:        %{{.+}} = load double, ptr addrspace(10) %"box'mi", align 8
; CHECK-NEXT:   store double 0.000000e+00, ptr addrspace(10) %"box'mi", align 8

; No cache of the shadows of %box for the reverse pass.
; CHECK-LABEL: define internal void @diffeunused_loop(
; CHECK-NOT:    @malloc(
; CHECK:      loop:
; CHECK:        %"box'mi" = call noalias nonnull ptr addrspace(10) @julia.gc_alloc_obj(ptr null, i64 8)
; CHECK-NOT:    @malloc(
; CHECK:      invertentry:
; CHECK-NEXT:   ret void
