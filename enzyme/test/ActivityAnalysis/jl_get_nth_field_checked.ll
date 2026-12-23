; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-activity-analysis -activity-analysis-func=f_const -o /dev/null | FileCheck %s --check-prefix=CONST; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-activity-analysis" -activity-analysis-func=f_const -S -o /dev/null | FileCheck %s --check-prefix=CONST
; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-activity-analysis -activity-analysis-func=f_active -o /dev/null | FileCheck %s --check-prefix=ACTIVE; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-activity-analysis" -activity-analysis-func=f_active -S -o /dev/null | FileCheck %s --check-prefix=ACTIVE
; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-activity-analysis -activity-analysis-func=f_scoped -o /dev/null | FileCheck %s --check-prefix=SCOPED; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-activity-analysis" -activity-analysis-func=f_scoped -S -o /dev/null | FileCheck %s --check-prefix=SCOPED
; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-activity-analysis -activity-analysis-func=f_alloca_inactive -o /dev/null | FileCheck %s --check-prefix=ALLOCA_INACTIVE; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-activity-analysis" -activity-analysis-func=f_alloca_inactive -S -o /dev/null | FileCheck %s --check-prefix=ALLOCA_INACTIVE
; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-activity-analysis -activity-analysis-func=f_alloca_active -o /dev/null | FileCheck %s --check-prefix=ALLOCA_ACTIVE; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-activity-analysis" -activity-analysis-func=f_alloca_active -S -o /dev/null | FileCheck %s --check-prefix=ALLOCA_ACTIVE
; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-activity-analysis -activity-analysis-func=f_unreachable_only -o /dev/null | FileCheck %s --check-prefix=UNREACH; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-activity-analysis" -activity-analysis-func=f_unreachable_only -S -o /dev/null | FileCheck %s --check-prefix=UNREACH

; jl_get_nth_field_checked / ijl_get_nth_field_checked is semantically a field
; load from arg 0: loading from an inactive object produces an inactive value,
; even if active data is later stored into it.
define double @f_const(double %x) {
entry:
  %obj = call ptr @get_obj(), !enzyme_inactive !0
  %f = call ptr @ijl_get_nth_field_checked(ptr %obj, i64 0)
  store double %x, ptr %f, align 8
  %r = load double, ptr %f, align 8
  %sq = fmul double %r, %r
  ret double %sq
}

; With an active object, the loaded field remains active.
define double @f_active(double %x, ptr %obj) {
entry:
  %f = call ptr @ijl_get_nth_field_checked(ptr %obj, i64 0)
  store double %x, ptr %f, align 8
  %r = load double, ptr %f, align 8
  %sq = fmul double %r, %r
  ret double %sq
}

; Constant object with field load, unreachable type-error block, inactive
; consumer, and an unrelated active call in the same function.
define void @f_scoped(ptr %d, ptr %s, i1 %cond, i1 %isa_ok) {
entry:
  %obj = call ptr @get_obj(), !enzyme_inactive !0
  br i1 %cond, label %L18, label %L22

L18:
  %gf = call ptr @jl_get_nth_field_checked(ptr %obj, i64 0)
  br label %L22

L22:
  %phi = phi ptr [ %gf, %L18 ], [ null, %entry ]
  br i1 %isa_ok, label %pass, label %fail

fail:
  call void @ijl_type_error(ptr %phi)
  unreachable

pass:
  %st = call ptr @inactive_consumer(ptr %phi)
  call void @active_copy(ptr %d, ptr %s)
  ret void
}

; Local alloca whose loaded field is only passed to an inactive consumer.
define double @f_alloca_inactive(double %x) {
entry:
  %slot = alloca double, align 8
  store double %x, ptr %slot, align 8
  %f = call ptr @ijl_get_nth_field_checked(ptr %slot, i64 0)
  %st = call ptr @inactive_consumer(ptr %f)
  ret double %x
}

; Local alloca whose loaded field is read actively must remain active.
define double @f_alloca_active(double %x) {
entry:
  %slot = alloca double, align 8
  store double %x, ptr %slot, align 8
  %f = call ptr @ijl_get_nth_field_checked(ptr %slot, i64 0)
  %r = load double, ptr %f, align 8
  ret double %r
}

; A pointer whose only memory-touching use is in an unreachable (notForAnalysis)
; block is not used as a pointer for activity analysis.
define void @f_unreachable_only(ptr %d, ptr %s, i1 %ok) {
entry:
  %p = call ptr @get_obj()
  br i1 %ok, label %pass, label %fail

fail:
  call void @ijl_type_error(ptr %p)
  unreachable

pass:
  call void @active_copy(ptr %d, ptr %s)
  ret void
}

declare ptr @get_obj()
declare ptr @ijl_get_nth_field_checked(ptr, i64)
declare ptr @jl_get_nth_field_checked(ptr, i64) readonly
declare void @ijl_type_error(ptr)
declare ptr @inactive_consumer(ptr) #0
declare void @active_copy(ptr, ptr)

attributes #0 = { "enzyme_inactive" }

!0 = !{}

; CONST: double %x: icv:0
; CONST-NEXT: entry
; CONST-NEXT:   %obj = call ptr @get_obj(), !enzyme_inactive !0: icv:1 ici:1
; CONST-NEXT:   %f = call ptr @ijl_get_nth_field_checked(ptr %obj, i64 0): icv:1 ici:1

; ACTIVE: double %x: icv:0
; ACTIVE-NEXT: ptr %obj: icv:0
; ACTIVE-NEXT: entry
; ACTIVE-NEXT:   %f = call ptr @ijl_get_nth_field_checked(ptr %obj, i64 0): icv:0 ici:0

; SCOPED: ptr %d: icv:0
; SCOPED-NEXT: ptr %s: icv:0
; SCOPED-NEXT: i1 %cond: icv:1
; SCOPED-NEXT: i1 %isa_ok: icv:1
; SCOPED-NEXT: entry
; SCOPED-NEXT:   %obj = call ptr @get_obj(), !enzyme_inactive !0: icv:1 ici:1
; SCOPED-NEXT:   br i1 %cond, label %L18, label %L22: icv:1 ici:1
; SCOPED-NEXT: L18
; SCOPED-NEXT:   %gf = call ptr @jl_get_nth_field_checked(ptr %obj, i64 0): icv:1 ici:1
; SCOPED-NEXT:   br label %L22: icv:1 ici:1
; SCOPED-NEXT: L22
; SCOPED-NEXT:   %phi = phi ptr [ %gf, %L18 ], [ null, %entry ]: icv:1 ici:1

; ALLOCA_INACTIVE: double %x: icv:0
; ALLOCA_INACTIVE-NEXT: entry
; ALLOCA_INACTIVE-NEXT:   %slot = alloca double, align 8: icv:1 ici:1
; ALLOCA_INACTIVE-NEXT:   store double %x, ptr %slot, align 8: icv:1 ici:1
; ALLOCA_INACTIVE-NEXT:   %f = call ptr @ijl_get_nth_field_checked(ptr %slot, i64 0): icv:1 ici:1

; ALLOCA_ACTIVE: double %x: icv:0
; ALLOCA_ACTIVE-NEXT: entry
; ALLOCA_ACTIVE-NEXT:   %slot = alloca double, align 8: icv:0 ici:1
; ALLOCA_ACTIVE-NEXT:   store double %x, ptr %slot, align 8: icv:1 ici:0
; ALLOCA_ACTIVE-NEXT:   %f = call ptr @ijl_get_nth_field_checked(ptr %slot, i64 0): icv:0 ici:0

; UNREACH: ptr %d: icv:0
; UNREACH-NEXT: ptr %s: icv:0
; UNREACH-NEXT: i1 %ok: icv:1
; UNREACH-NEXT: entry
; UNREACH-NEXT:   %p = call ptr @get_obj(): icv:1 ici:1
