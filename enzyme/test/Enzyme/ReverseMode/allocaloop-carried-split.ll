; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s; fi

; In split mode the augmented forward pass must not free %prev: the free
; of the phi also frees %y0 and the %y of earlier iterations, which the
; reverse pass frees itself.
; CHECK-LABEL: define internal ptr @augmented_carried(
; CHECK-NOT: call void @free(
; CHECK-LABEL: define internal void @diffecarried(
; CHECK: invertentry:
; CHECK:   call void @free(ptr {{.+}}), !enzyme_cache_free
; CHECK: invertloop_phimerge:
; CHECK:   call void @free(ptr {{.+}}), !enzyme_cache_free
; CHECK:   call void @free(ptr {{.+}}), !enzyme_cache_free
define void @carried(ptr %x, i64 %n) {
entry:
  %y0 = call noalias ptr @malloc(i64 8)
  %x0 = load double, ptr %x, align 8
  store double %x0, ptr %y0, align 8
  br label %loop

loop:
  %i = phi i64 [ 1, %entry ], [ %inext, %loop ]
  %prev = phi ptr [ %y0, %entry ], [ %y, %loop ]
  %acc = phi double [ 0.000000e+00, %entry ], [ %accnext, %loop ]
  %y = call noalias ptr @malloc(i64 8)
  %old = load double, ptr %prev, align 8
  %m = fmul double %old, %old
  store double %m, ptr %y, align 8
  %accnext = fadd double %acc, %m
  call void @free(ptr %prev)
  %inext = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %inext, %n
  br i1 %done, label %exit, label %loop

exit:
  call void @free(ptr %y)
  store double %accnext, ptr %x, align 8
  ret void
}

declare noalias ptr @malloc(i64)
declare void @free(ptr)
declare ptr @__enzyme_augmentfwd(...)
declare void @__enzyme_reverse(...)

define void @test_carried(ptr %x, ptr %dx, i64 %n) {
entry:
  %tape = call ptr (...) @__enzyme_augmentfwd(ptr @carried, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i64 %n)
  call void (...) @__enzyme_reverse(ptr @carried, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i64 %n, ptr %tape)
  ret void
}
