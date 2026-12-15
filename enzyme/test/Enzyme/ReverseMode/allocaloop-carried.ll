; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s; fi

; Each iteration allocates %y, and the phi %prev carries it into the next
; iteration, which reads and frees it. Every access is inside the loop, but the
; memory of one iteration is still used in the next. The shadow of %y can thus
; not be allocated anew in each iteration of the reverse loop: it is allocated
; in the forward pass and cached.
; CHECK-LABEL: define internal void @diffecarried(
; CHECK: loop:
; CHECK:   %"y'mi" = call {{.*}}ptr @malloc(i64 8)
; CHECK:   store ptr %"y'mi", ptr {{.+}}, !invariant.group
; CHECK: invertloop:
; CHECK:   [[CACHED:%.+]] = load ptr, ptr {{.+}}, !invariant.group
; CHECK:   [[DY:%.+]] = load double, ptr [[CACHED]]
; CHECK:   store double 0.000000e+00, ptr [[CACHED]]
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
declare void @__enzyme_autodiff(...)

define void @test_carried(ptr %x, ptr %dx, i64 %n) {
entry:
  call void (...) @__enzyme_autodiff(ptr @carried, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i64 %n)
  ret void
}
