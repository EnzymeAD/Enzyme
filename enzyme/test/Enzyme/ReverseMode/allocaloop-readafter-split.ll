; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s; fi

; The augmented forward pass caches the shadow of every iteration, and the
; reverse pass uses the last one after the loop.
; CHECK-LABEL: define internal ptr @augmented_read_after(
; CHECK: loop:
; CHECK:   [[SHADOW:%.+]] = tail call {{.*}}ptr @malloc(i64 8)
; CHECK:   store ptr [[SHADOW]], ptr {{.+}}, !invariant.group
; CHECK-LABEL: define internal void @differead_after(
; CHECK: loop:
; CHECK:   [[CACHED:%.+]] = load ptr, ptr {{.+}}, !invariant.group
; CHECK: exit:
; CHECK:   [[DA:%.+]] = load double, ptr [[CACHED]]
; CHECK:   [[SUM:%.+]] = fadd fast double [[DA]],
; CHECK:   store double [[SUM]], ptr [[CACHED]]
define void @read_after(ptr %x, i64 %n) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %inext, %loop ]
  %a = alloca double, align 8
  %xi = getelementptr inbounds double, ptr %x, i64 %i
  %v0 = load double, ptr %xi, align 8
  store double %v0, ptr %a, align 8
  %inext = add nuw i64 %i, 1
  %cmp = icmp eq i64 %inext, %n
  br i1 %cmp, label %exit, label %loop

exit:
  %v = load double, ptr %a, align 8
  %m = fmul double %v, %v
  store double %m, ptr %x, align 8
  ret void
}

; CHECK-LABEL: define internal ptr @augmented_nested(
; CHECK: inner:
; CHECK:   [[SHADOW:%.+]] = tail call {{.*}}ptr @malloc(i64 8)
; CHECK:   store ptr [[SHADOW]], ptr {{.+}}, !invariant.group
; CHECK-LABEL: define internal void @diffenested(
; CHECK: invertouter_latch:
; CHECK:   [[CACHED:%.+]] = load ptr, ptr {{.+}}, !invariant.group
; CHECK:   load double, ptr [[CACHED]]
define void @nested(ptr %x, i64 %n) {
entry:
  br label %outer
outer:
  %j = phi i64 [ 0, %entry ], [ %jnext, %outer_latch ]
  br label %inner
inner:
  %i = phi i64 [ 0, %outer ], [ %inext, %inner ]
  %a = alloca double, align 8
  %xi = getelementptr inbounds double, ptr %x, i64 %i
  %v0 = load double, ptr %xi, align 8
  store double %v0, ptr %a, align 8
  %inext = add nuw i64 %i, 1
  %cmp = icmp eq i64 %inext, %n
  br i1 %cmp, label %outer_latch, label %inner
outer_latch:
  %v = load double, ptr %a, align 8
  %m = fmul double %v, %v
  %xj = getelementptr inbounds double, ptr %x, i64 %j
  %old = load double, ptr %xj, align 8
  %s = fadd double %old, %m
  store double %s, ptr %a, align 8
  %v2 = load double, ptr %a, align 8
  store double %v2, ptr %xj, align 8
  %jnext = add nuw i64 %j, 1
  %cmpj = icmp eq i64 %jnext, %n
  br i1 %cmpj, label %exit, label %outer
exit:
  ret void
}

declare ptr @__enzyme_augmentfwd(...)
declare void @__enzyme_reverse(...)

define void @test_read_after(ptr %x, ptr %dx, i64 %n) {
entry:
  %tape = call ptr (...) @__enzyme_augmentfwd(ptr @read_after, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i64 %n)
  call void (...) @__enzyme_reverse(ptr @read_after, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i64 %n, ptr %tape)
  ret void
}

define void @test_nested(ptr %x, ptr %dx, i64 %n) {
entry:
  %tape = call ptr (...) @__enzyme_augmentfwd(ptr @nested, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i64 %n)
  call void (...) @__enzyme_reverse(ptr @nested, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i64 %n, ptr %tape)
  ret void
}
