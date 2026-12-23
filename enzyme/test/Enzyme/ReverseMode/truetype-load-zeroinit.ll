; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -enzyme-preopt=false -S | FileCheck %s; fi

; An integer load annotated with !enzyme_truetype describing a float may still
; have its TypeAnalysis type widened to Anything (for instance when reading from
; a zeroinitializer global, as Julia lowers `Returns(0.0)`, or from zeroed
; memory). forceAugmentedReturns must consult TR.queryOrTrueType rather than
; TR.query so it agrees with visitLoadLike and does not leave an orphan 'il_phi
; placeholder in the block. Regression test for EnzymeAD/Enzyme.jl#4237.

@zero = private unnamed_addr constant [1 x double] zeroinitializer, align 8

declare void @__enzyme_autodiff(...)
declare ptr @__enzyme_augmentfwd(...)
declare void @__enzyme_reverse(...)
declare void @llvm.memset.p0.i64(ptr nocapture writeonly, i8, i64, i1)

define internal void @setval(ptr %a, ptr readonly %u) noinline {
entry:
  %v = load i64, ptr %u, align 8, !enzyme_truetype !0
  store i64 %v, ptr %a, align 8
  ret void
}

define double @combined(ptr %a) {
entry:
  call void @setval(ptr %a, ptr @zero)
  %x = load double, ptr %a, align 8
  %y = fmul double %x, 2.0
  ret double %y
}

define void @d_combined(ptr %a, ptr %da) {
entry:
  call void (...) @__enzyme_autodiff(ptr @combined, ptr %a, ptr %da)
  ret void
}

; Calling @setval in split mode forces Enzyme to emit an augmented primal for
; @setval (where the orphan 'il_phi appeared).
define void @split_caller(ptr %a) {
entry:
  call void @setval(ptr %a, ptr @zero)
  %x = load double, ptr %a, align 8
  %y = fmul double %x, 2.0
  store double %y, ptr %a, align 8
  ret void
}

define void @d_split(ptr %a, ptr %da) {
entry:
  %t = call ptr (...) @__enzyme_augmentfwd(ptr @split_caller, ptr %a, ptr %da)
  call void (...) @__enzyme_reverse(ptr @split_caller, ptr %a, ptr %da, ptr %t)
  ret void
}

; Active source whose pointee type includes Anything (via memset of 0): the
; integer load carries !enzyme_truetype Float@double and must propagate its
; adjoint back to %u' without creating an orphan 'il_phi.
define double @active_zeroed(ptr %a, double %x) {
entry:
  %u = alloca i64, align 8
  call void @llvm.memset.p0.i64(ptr align 8 %u, i8 0, i64 8, i1 false)
  store double %x, ptr %u, align 8
  call void @setval(ptr %a, ptr %u)
  %r = load double, ptr %a, align 8
  ret double %r
}

define double @d_active_zeroed(ptr %a, ptr %da, double %x) {
entry:
  %r = call double (...) @__enzyme_autodiff(ptr @active_zeroed, ptr %a, ptr %da, double %x)
  ret double %r
}

!0 = !{!"Float@double", i64 0}

; CHECK-LABEL: define internal void @diffesetval(
; CHECK-NEXT: entry:
; CHECK-NEXT:   %v = load i64, ptr %u, align 8
; CHECK-NEXT:   store i64 %v, ptr %a, align 8
; CHECK-NEXT:   store i64 0, ptr %"a'", align 8
; CHECK-NEXT:   ret void

; CHECK-LABEL: define internal void @augmented_setval(
; CHECK-NEXT: entry:
; CHECK-NEXT:   %v = load i64, ptr %u, align 8
; CHECK-NEXT:   store i64 %v, ptr %a, align 8
; CHECK-NEXT:   ret void

; CHECK-LABEL: define internal void @diffesetval.{{[0-9]+}}(
; CHECK-NEXT: entry:
; CHECK-NEXT:   store i64 0, ptr %"a'", align 8
; CHECK-NEXT:   ret void

; CHECK-LABEL: define internal void @diffesetval.{{[0-9]+}}(
; CHECK-SAME: ptr {{.*}}%u, ptr {{.*}}%"u'"
; CHECK-NEXT: entry:
; CHECK-NEXT:   %v = load i64, ptr %u, align 8
; CHECK-NEXT:   store i64 %v, ptr %a, align 8
; CHECK-NEXT:   %[[ld:.+]] = load i64, ptr %"a'", align 8
; CHECK-NEXT:   store i64 0, ptr %"a'", align 8
; CHECK-NEXT:   %[[bc:.+]] = bitcast i64 %[[ld]] to double
; CHECK-NEXT:   %[[prev:.+]] = load double, ptr %"u'", align 8
; CHECK-NEXT:   %[[add:.+]] = fadd fast double %[[prev]], %[[bc]]
; CHECK-NEXT:   store double %[[add]], ptr %"u'", align 8
; CHECK-NEXT:   ret void
