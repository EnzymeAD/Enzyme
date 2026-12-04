; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s; fi

; The shadow of an alloca in a loop that is read after the loop is the one of
; the last iteration, so it cannot be recreated inside the reverse loop.

; CHECK-LABEL: define internal void @diffef(
; CHECK: loop:
; CHECK:   [[SHADOW:%.+]] = tail call noalias nonnull dereferenceable(8) dereferenceable_or_null(8) ptr @malloc(i64 8)
; CHECK:   store ptr [[SHADOW]], ptr
; CHECK: exit:
; CHECK:   [[DA:%.+]] = load double, ptr [[SHADOW]]
; CHECK:   [[SUM:%.+]] = fadd fast double [[DA]],
; CHECK:   store double [[SUM]], ptr [[SHADOW]]
; CHECK: invertloop:
; CHECK:   [[CACHED:%.+]] = load ptr, ptr {{.+}}, !invariant.group
; CHECK:   [[DV:%.+]] = load double, ptr [[CACHED]]
; CHECK:   store double 0.000000e+00, ptr [[CACHED]]
; CHECK:   fadd fast double {{.+}}, [[DV]]

declare void @__enzyme_autodiff(...)

define void @f(ptr %x, i64 %n) {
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

define void @test(ptr %x, ptr %dx, i64 %n) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i64 %n)
  ret void
}
