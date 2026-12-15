; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s; fi

; Each iteration frees the allocation of the previous one, which it reads back
; from %slot, so only the %y of the last iteration is freed by the free after
; the loop. Enzyme cannot tell what the free in the loop frees and drops it,
; so the reverse pass must free the %y of every iteration, like in
; allocaloop-carried-split.ll.
; CHECK-LABEL: define internal ptr @augmented_carried(
; CHECK-NOT: call void @free(
; CHECK-LABEL: define internal void @diffecarried(
; CHECK: invertloop:
; CHECK:   call void @free(ptr nonnull %{{.+}})
; CHECK:   %y_unwrap = load ptr, ptr %{{.+}}
; CHECK-NEXT:   call void @free(ptr %y_unwrap)
define void @carried(ptr %x, ptr %slot, i64 %n) {
entry:
  %y0 = call noalias ptr @malloc(i64 8)
  %x0 = load double, ptr %x, align 8
  store double %x0, ptr %y0, align 8
  store ptr %y0, ptr %slot, align 8
  br label %loop

loop:
  %i = phi i64 [ 1, %entry ], [ %inext, %loop ]
  %acc = phi double [ 0.000000e+00, %entry ], [ %accnext, %loop ]
  %y = call noalias ptr @malloc(i64 8)
  %prev = load ptr, ptr %slot, align 8
  %old = load double, ptr %prev, align 8
  %m = fmul double %old, %old
  store double %m, ptr %y, align 8
  %accnext = fadd double %acc, %m
  call void @free(ptr %prev)
  store ptr %y, ptr %slot, align 8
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

define void @test_carried(ptr %x, ptr %dx, ptr %slot, ptr %dslot, i64 %n) {
entry:
  %tape = call ptr (...) @__enzyme_augmentfwd(ptr @carried, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %slot, ptr %dslot, metadata !"enzyme_const", i64 %n)
  call void (...) @__enzyme_reverse(ptr @carried, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %slot, ptr %dslot, metadata !"enzyme_const", i64 %n, ptr %tape)
  ret void
}
