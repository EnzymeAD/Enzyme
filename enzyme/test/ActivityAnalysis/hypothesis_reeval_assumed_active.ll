; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-activity-analysis -activity-analysis-func=const_repro -o /dev/null | FileCheck %s --check-prefix=CONST; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-activity-analysis" -activity-analysis-func=const_repro -S -o /dev/null | FileCheck %s --check-prefix=CONST
; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-activity-analysis -activity-analysis-func=const_store_first -o /dev/null | FileCheck %s --check-prefix=FIRST; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-activity-analysis" -activity-analysis-func=const_store_first -S -o /dev/null | FileCheck %s --check-prefix=FIRST
; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-activity-analysis -activity-analysis-func=active_repro -activity-analysis-duplicated-ret -o /dev/null | FileCheck %s --check-prefix=ACTIVE; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-activity-analysis" -activity-analysis-func=active_repro -activity-analysis-duplicated-ret -S -o /dev/null | FileCheck %s --check-prefix=ACTIVE

; Regression test for EnzymeAD/Enzyme.jl#4297:
; When MEMSEARCH for %M assumes %M is active in a hypothesis, analyzing a
; derived pointer %md (whose base object is %M) inside that hypothesis registers
; %M for re-evaluation if the atomic store into the inactive global is later
; proven constant. Re-evaluating %M inside its own hypothesis previously erased
; %M from Hypothesis->ActiveValues and moved it to Hypothesis->ConstantValues,
; violating `assert(Hypothesis->ActiveValues.count(Val))` when the outer
; MEMSEARCH finished.

@inactive_global = external global ptr, !enzyme_inactive !0

declare noalias ptr @malloc(i64)
declare ptr @read_obj(ptr) readonly

define ptr @const_repro(double %x, i1 %cond) {
entry:
  %M = call noalias ptr @malloc(i64 24)
  %mp = getelementptr inbounds i8, ptr %M, i64 8
  %md = getelementptr inbounds i8, ptr %M, i64 16
  store ptr %md, ptr %mp, align 8

  %arr = call noalias ptr @malloc(i64 24)
  store ptr %md, ptr %arr, align 8
  %arr_m = getelementptr inbounds i8, ptr %arr, i64 8
  store ptr %M, ptr %arr_m, align 8

  %g1 = load ptr, ptr @inactive_global, align 8
  %g2 = load ptr, ptr %g1, align 8
  br i1 %cond, label %then, label %merge

then:
  %g2_alt = load ptr, ptr %g1, align 8
  br label %merge

merge:
  %g_phi = phi ptr [ %g2, %entry ], [ %g2_alt, %then ]
  store atomic ptr %arr, ptr %g_phi release, align 8

  %v = load ptr, ptr %md, align 8
  %r = call ptr @read_obj(ptr %v)
  ret ptr %r
}

define ptr @const_store_first(double %x, i1 %cond) {
entry:
  %M = call noalias ptr @malloc(i64 24)
  %mp = getelementptr inbounds i8, ptr %M, i64 8
  %md = getelementptr inbounds i8, ptr %M, i64 16

  %arr = call noalias ptr @malloc(i64 24)
  store ptr %md, ptr %arr, align 8
  %arr_m = getelementptr inbounds i8, ptr %arr, i64 8
  store ptr %M, ptr %arr_m, align 8

  %g1 = load ptr, ptr @inactive_global, align 8
  %g2 = load ptr, ptr %g1, align 8
  br i1 %cond, label %then, label %merge

then:
  %g2_alt = load ptr, ptr %g1, align 8
  br label %merge

merge:
  %g_phi = phi ptr [ %g2, %entry ], [ %g2_alt, %then ]
  store atomic ptr %arr, ptr %g_phi release, align 8
  store ptr %md, ptr %mp, align 8

  %v = load ptr, ptr %md, align 8
  %r = call ptr @read_obj(ptr %v)
  ret ptr %r
}

define double @active_repro(double %x, i1 %cond) {
entry:
  %M = call noalias ptr @malloc(i64 24)
  %mp = getelementptr inbounds i8, ptr %M, i64 8
  %md = getelementptr inbounds i8, ptr %M, i64 16
  store ptr %md, ptr %mp, align 8
  store double %x, ptr %md, align 8

  %arr = call noalias ptr @malloc(i64 24)
  store ptr %md, ptr %arr, align 8
  %arr_m = getelementptr inbounds i8, ptr %arr, i64 8
  store ptr %M, ptr %arr_m, align 8

  %g1 = load ptr, ptr @inactive_global, align 8
  %g2 = load ptr, ptr %g1, align 8
  br i1 %cond, label %then, label %merge

then:
  %g2_alt = load ptr, ptr %g1, align 8
  br label %merge

merge:
  %g_phi = phi ptr [ %g2, %entry ], [ %g2_alt, %then ]
  store atomic ptr %arr, ptr %g_phi release, align 8

  %v = load double, ptr %md, align 8
  ret double %v
}

!0 = !{}

; CONST: double %x: icv:0
; CONST:   %M = call noalias ptr @malloc(i64 24): icv:1 ici:1
; CONST:   %md = getelementptr inbounds i8, ptr %M, i64 16: icv:1 ici:1
; CONST:   %arr = call noalias ptr @malloc(i64 24): icv:1 ici:1
; CONST:   store atomic ptr %arr, ptr %g_phi release, align 8: icv:1 ici:1
; CONST:   %v = load ptr, ptr %md, align 8: icv:1 ici:1
; CONST:   %r = call ptr @read_obj(ptr %v): icv:1 ici:1

; FIRST: double %x: icv:0
; FIRST:   %M = call noalias ptr @malloc(i64 24): icv:1 ici:1
; FIRST:   %md = getelementptr inbounds i8, ptr %M, i64 16: icv:1 ici:1
; FIRST:   %arr = call noalias ptr @malloc(i64 24): icv:1 ici:1
; FIRST:   store atomic ptr %arr, ptr %g_phi release, align 8: icv:1 ici:1
; FIRST:   %v = load ptr, ptr %md, align 8: icv:1 ici:1
; FIRST:   %r = call ptr @read_obj(ptr %v): icv:1 ici:1

; ACTIVE: double %x: icv:0
; ACTIVE:   %M = call noalias ptr @malloc(i64 24): icv:0 ici:1
; ACTIVE:   %md = getelementptr inbounds i8, ptr %M, i64 16: icv:0 ici:1
; ACTIVE:   store double %x, ptr %md, align 8: icv:1 ici:0
; ACTIVE:   %v = load double, ptr %md, align 8: icv:0 ici:0
