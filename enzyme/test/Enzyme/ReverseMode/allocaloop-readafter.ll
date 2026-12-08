; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s; fi

; An alloca in a loop that is read after the loop: the shadow of the last
; iteration is used after the loop, so it is cached rather than recreated in
; the reverse loop.
; CHECK-LABEL: define internal void @differead_after(
; CHECK: loop:
; CHECK:   [[SHADOW:%.+]] = tail call {{.*}}ptr @malloc(i64 8)
; CHECK:   store ptr [[SHADOW]], ptr {{.+}}, !invariant.group
; CHECK: exit:
; CHECK:   [[DA:%.+]] = load double, ptr [[SHADOW]]
; CHECK:   [[SUM:%.+]] = fadd fast double [[DA]],
; CHECK:   store double [[SUM]], ptr [[SHADOW]]
; CHECK: invertloop:
; CHECK:   [[CACHED:%.+]] = load ptr, ptr {{.+}}, !invariant.group
; CHECK:   [[DV:%.+]] = load double, ptr [[CACHED]]
; CHECK:   store double 0.000000e+00, ptr [[CACHED]]
; CHECK:   fadd fast double {{.+}}, [[DV]]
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

; Also stored to after the loop.
; CHECK-LABEL: define internal void @diffestore_after(
; CHECK: loop:
; CHECK:   [[SHADOW:%.+]] = tail call {{.*}}ptr @malloc(i64 16)
; CHECK:   store ptr [[SHADOW]], ptr {{.+}}, !invariant.group
; CHECK: exit:
; CHECK:   [[SHADOW1:%.+]] = getelementptr inbounds double, ptr [[SHADOW]], i64 1
; CHECK:   load double, ptr [[SHADOW]]
; CHECK:   load double, ptr [[SHADOW1]]
; CHECK: invertloop:
; CHECK:   [[CACHED:%.+]] = load ptr, ptr {{.+}}, !invariant.group
; CHECK:   load double, ptr [[CACHED]]
define void @store_after(ptr %x, i64 %n) {
entry:
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %inext, %loop ]
  %a = alloca [2 x double], align 8
  %xi = getelementptr inbounds double, ptr %x, i64 %i
  %v0 = load double, ptr %xi, align 8
  store double %v0, ptr %a, align 8
  %inext = add nuw i64 %i, 1
  %cmp = icmp eq i64 %inext, %n
  br i1 %cmp, label %exit, label %loop
exit:
  %a1 = getelementptr inbounds double, ptr %a, i64 1
  %x1 = getelementptr inbounds double, ptr %x, i64 1
  %w = load double, ptr %x1, align 8
  store double %w, ptr %a1, align 8
  %v = load double, ptr %a, align 8
  %u = load double, ptr %a1, align 8
  %m = fmul double %v, %u
  store double %m, ptr %x, align 8
  ret void
}

; Allocated in the inner loop and used in the outer loop: the shadow of the
; last inner iteration is cached per outer iteration.
; CHECK-LABEL: define internal void @diffenested(
; CHECK: inner:
; CHECK:   [[SHADOW:%.+]] = tail call {{.*}}ptr @malloc(i64 8)
; CHECK: outer_latch:
; CHECK:   store ptr [[SHADOW]], ptr [[SLOT:%.+]], align 8, !invariant.group
; CHECK: invertinner:
; CHECK:   [[INNER:%.+]] = load ptr, ptr {{.+}}, !invariant.group
; CHECK:   load double, ptr [[INNER]]
; CHECK: invertouter_latch:
; CHECK:   [[OUTER:%.+]] = load ptr, ptr {{.+}}, !invariant.group
; CHECK:   load double, ptr [[OUTER]]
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

; Allocated in the outer loop with its lifetime starting in the inner loop:
; still rematerialized once per outer iteration.
; CHECK-LABEL: define internal void @diffelifetime_inner(
; CHECK: invertinner:
; CHECK:   load double, ptr [[SHADOW:%.+]], align 8
; CHECK: remat_enter:
; CHECK:   [[SHADOW]] = alloca i8, i64 8
; CHECK: remat_outer_outer_latch:
; CHECK:   load double, ptr [[SHADOW]]
define void @lifetime_inner(ptr %x, i64 %n) {
entry:
  br label %outer
outer:
  %j = phi i64 [ 0, %entry ], [ %jnext, %outer_latch ]
  %a = alloca double, align 8
  br label %inner
inner:
  %i = phi i64 [ 0, %outer ], [ %inext, %inner ]
  call void @llvm.lifetime.start.p0(i64 8, ptr %a)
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
  store double %s, ptr %xj, align 8
  %jnext = add nuw i64 %j, 1
  %cmpj = icmp eq i64 %jnext, %n
  br i1 %cmpj, label %exit, label %outer
exit:
  ret void
}

declare void @llvm.lifetime.start.p0(i64, ptr)
declare void @__enzyme_autodiff(...)

define void @test_read_after(ptr %x, ptr %dx, i64 %n) {
entry:
  call void (...) @__enzyme_autodiff(ptr @read_after, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i64 %n)
  ret void
}

define void @test_store_after(ptr %x, ptr %dx, i64 %n) {
entry:
  call void (...) @__enzyme_autodiff(ptr @store_after, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i64 %n)
  ret void
}

define void @test_nested(ptr %x, ptr %dx, i64 %n) {
entry:
  call void (...) @__enzyme_autodiff(ptr @nested, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i64 %n)
  ret void
}

define void @test_lifetime_inner(ptr %x, ptr %dx, i64 %n) {
entry:
  call void (...) @__enzyme_autodiff(ptr @lifetime_inner, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i64 %n)
  ret void
}
