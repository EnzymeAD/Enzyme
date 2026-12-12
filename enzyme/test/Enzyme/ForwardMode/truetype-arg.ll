; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -enzyme-preopt=false -enzyme-max-type-offset=4 -S | FileCheck %s; fi

; Function-level !enzyme_arg_truetype gives the full byte layout of by-value
; arguments past -enzyme-max-type-offset:
; 1. Zeroing a constant aggregate argument zeroes only its float bytes and
;    preserves integer and pointer bytes past MaxTypeOffset (both when returned
;    and when stored to an active destination).
; 2. !enzyme_arg_truetype is remapped to the differentiated function's new
;    parameter list (including inserted shadow parameters).

declare void @__enzyme_fwddiff(...)
declare { [2 x double], i64, ptr } @__enzyme_fwddiff_ret(...)

define { [2 x double], i64, ptr } @f_ret({ [2 x double], i64, ptr } %agg) !enzyme_arg_truetype !0 {
entry:
  ret { [2 x double], i64, ptr } %agg
}

define { [2 x double], i64, ptr } @d_ret({ [2 x double], i64, ptr } %agg) {
entry:
  %r = call { [2 x double], i64, ptr } (...) @__enzyme_fwddiff_ret(ptr @f_ret, metadata !"enzyme_runtime_activity", metadata !"enzyme_const", { [2 x double], i64, ptr } %agg)
  ret { [2 x double], i64, ptr } %r
}

define void @f_store({ [2 x double], i64, ptr } %agg, ptr %out) !enzyme_arg_truetype !2 {
entry:
  store { [2 x double], i64, ptr } %agg, ptr %out, align 8
  ret void
}

define void @d_store({ [2 x double], i64, ptr } %agg, ptr %out, ptr %dout) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_store, metadata !"enzyme_runtime_activity", metadata !"enzyme_const", { [2 x double], i64, ptr } %agg, ptr %out, ptr %dout)
  ret void
}

define void @f_dup({ [2 x double], i64, ptr } %agg, ptr %out) !enzyme_arg_truetype !2 {
entry:
  store { [2 x double], i64, ptr } %agg, ptr %out, align 8
  ret void
}

define void @d_dup({ [2 x double], i64, ptr } %agg, { [2 x double], i64, ptr } %dagg, ptr %out, ptr %dout) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_dup, metadata !"enzyme_runtime_activity", { [2 x double], i64, ptr } %agg, { [2 x double], i64, ptr } %dagg, ptr %out, ptr %dout)
  ret void
}

!0 = !{!1}
!1 = !{!"Float@double", i64 0, !"Integer", i64 16, !"Pointer", i64 24}
!2 = !{!1, !3}
!3 = !{}

; CHECK-LABEL: define internal { [2 x double], i64, ptr } @fwddiffef_ret(
; CHECK-SAME: !enzyme_arg_truetype ![[RET_MD:[0-9]+]]
; CHECK: %[[alloc:.+]] = alloca { [2 x double], i64, ptr }
; CHECK: store { [2 x double], i64, ptr } %agg, ptr %[[alloc]]
; CHECK: store double 0.000000e+00, ptr %[[alloc]]
; CHECK: %[[g8:.+]] = getelementptr inbounds [32 x i8], ptr %[[alloc]], i32 0, i32 8
; CHECK: store double 0.000000e+00, ptr %[[g8]]
; CHECK-NOT: store i8 0
; CHECK: %[[res:.+]] = load { [2 x double], i64, ptr }, ptr %[[alloc]]
; CHECK: ret { [2 x double], i64, ptr } %[[res]]

; CHECK-LABEL: define internal void @fwddiffef_store(
; CHECK-SAME: !enzyme_arg_truetype ![[STORE_MD:[0-9]+]]
; CHECK: %[[alloc2:.+]] = alloca { [2 x double], i64, ptr }
; CHECK: store { [2 x double], i64, ptr } %agg, ptr %[[alloc2]]
; CHECK: store double 0.000000e+00, ptr %[[alloc2]]
; CHECK: %[[g8_2:.+]] = getelementptr inbounds [32 x i8], ptr %[[alloc2]], i32 0, i32 8
; CHECK: store double 0.000000e+00, ptr %[[g8_2]]
; CHECK-NOT: store i8 0
; CHECK: %[[res2:.+]] = load { [2 x double], i64, ptr }, ptr %[[alloc2]]
; CHECK: store { [2 x double], i64, ptr } %[[res2]], ptr %"out'", align 8
; CHECK: store { [2 x double], i64, ptr } %agg, ptr %out, align 8
; CHECK: ret void

; CHECK-LABEL: define internal void @fwddiffef_dup(
; CHECK-SAME: !enzyme_arg_truetype ![[DUP_MD:[0-9]+]]
; CHECK: store { [2 x double], i64, ptr } %"agg'", ptr %"out'", align 8
; CHECK: store { [2 x double], i64, ptr } %agg, ptr %out, align 8
; CHECK: ret void

; CHECK-DAG: ![[ARG_TT:[0-9]+]] = !{!"Float@double", i64 0, !"Integer", i64 16, !"Pointer", i64 24}
; CHECK-DAG: ![[EMPTY:[0-9]+]] = !{}
; CHECK-DAG: ![[RET_MD]] = !{![[ARG_TT]]}
; CHECK-DAG: ![[STORE_MD]] = !{![[ARG_TT]], ![[EMPTY]], ![[EMPTY]]}
; CHECK-DAG: ![[DUP_MD]] = !{![[ARG_TT]], ![[ARG_TT]], ![[EMPTY]], ![[EMPTY]]}
