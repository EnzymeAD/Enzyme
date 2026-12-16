; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-activity-analysis -activity-analysis-func=test_insertallfrom_reeval_inst -o /dev/null | FileCheck %s; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-activity-analysis" -activity-analysis-func=test_insertallfrom_reeval_inst -S -o /dev/null | FileCheck %s

; When MEMSEARCH for %A evaluates %B inside %A's hypothesis, USESEARCH for %B
; fails on `store ptr %arr, ptr %g_phi` and records %B in the hypothesis's
; `ReEvaluateValueIfInactiveInst`. Merging that hypothesis back into the outer
; analyzer via `insertAllFrom` must propagate the entry into
; `ReEvaluateValueIfInactiveInst` (not `ReEvaluateValueIfInactiveValue`), so
; that when `store ptr %arr, ptr %g_phi` is later proven constant, %B is
; re-evaluated to constant.

@inactive_global = external global ptr, !enzyme_inactive !0

declare void @use_pair(ptr noalias nocapture writeonly, ptr nocapture readonly)
declare noalias ptr @malloc(i64)

define double @test_insertallfrom_reeval_inst(double %x, i1 %cond) {
entry:
  %A = alloca double, align 8
  %B = alloca double, align 8
  store double 1.0, ptr %B, align 8
  call void @use_pair(ptr noalias nocapture writeonly %A, ptr nocapture readonly %B)
  store double %x, ptr %A, align 8

  %arr = call noalias ptr @malloc(i64 8)
  store ptr %B, ptr %arr, align 8

  %g1 = load ptr, ptr @inactive_global, align 8
  %g2 = load ptr, ptr %g1, align 8
  br i1 %cond, label %then, label %merge

then:
  %g2_alt = load ptr, ptr %g1, align 8
  br label %merge

merge:
  %g_phi = phi ptr [ %g2, %entry ], [ %g2_alt, %then ]
  store ptr %arr, ptr %g_phi, align 8
  %r = load double, ptr %A, align 8
  ret double %r
}

!0 = !{}

; CHECK: double %x: icv:0
; CHECK:   %A = alloca double, align 8: icv:0 ici:1
; CHECK:   %B = alloca double, align 8: icv:1 ici:1
; CHECK:   store double 1.000000e+00, ptr %B, align 8: icv:1 ici:1
; CHECK:   %arr = call noalias ptr @malloc(i64 8): icv:1 ici:1
; CHECK:   store ptr %B, ptr %arr, align 8: icv:1 ici:1
; CHECK:   store ptr %arr, ptr %g_phi, align 8: icv:1 ici:1
; CHECK:   %r = load double, ptr %A, align 8: icv:0 ici:0
