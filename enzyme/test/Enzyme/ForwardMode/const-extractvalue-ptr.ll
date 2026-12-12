; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -enzyme-preopt=false -enzyme-max-type-offset=4 -S | FileCheck %s; fi

; Extracting a pointer from a constant aggregate wider than -enzyme-max-type-offset
; should handle the extracted value directly instead of reconstructing and
; zeroing the entire enclosing aggregate.

declare void @__enzyme_fwddiff(...)

define void @f_ptr({ [2 x double], ptr } %agg, ptr %out) {
entry:
  %p = extractvalue { [2 x double], ptr } %agg, 1
  store ptr %p, ptr %out, align 8
  ret void
}

define void @d_ptr({ [2 x double], ptr } %agg, ptr %out, ptr %dout) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_ptr, metadata !"enzyme_runtime_activity", metadata !"enzyme_const", { [2 x double], ptr } %agg, ptr %out, ptr %dout)
  ret void
}

; CHECK-LABEL: define internal void @fwddiffef_ptr(
; CHECK-NOT: alloca
; CHECK: %p = extractvalue { [2 x double], ptr } %agg, 1
; CHECK-NEXT: store ptr %p, ptr %"out'", align 8
; CHECK-NEXT: store ptr %p, ptr %out, align 8
; CHECK-NEXT: ret void
