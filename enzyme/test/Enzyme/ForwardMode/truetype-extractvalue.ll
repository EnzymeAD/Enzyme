; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,function(sroa,instsimplify,%simplifycfg)" -enzyme-preopt=false -enzyme-max-type-offset=4 -S | FileCheck %s; fi

; Forward mode on an extractvalue past -enzyme-max-type-offset: enzyme_truetype
; on the ExtractValueInst identifies the extracted bits as Float@double so its
; forward shadow is zeroed instead of copied from the primal.

declare void @__enzyme_fwddiff(...)

define void @f_i64({ [2 x i64], i64 } %agg, ptr %out) {
entry:
  %e = extractvalue { [2 x i64], i64 } %agg, 1, !enzyme_truetype !0
  store i64 %e, ptr %out, align 8
  ret void
}

define void @d_i64({ [2 x i64], i64 } %agg, ptr %out, ptr %dout) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_i64, metadata !"enzyme_const", { [2 x i64], i64 } %agg, ptr %out, ptr %dout)
  ret void
}

!0 = !{!"Float@double", i64 0}

; CHECK-LABEL: define internal void @fwddiffef_i64(
; CHECK: %e = extractvalue { [2 x i64], i64 } %agg, 1
; CHECK-NEXT: store i64 0, ptr %"out'", align 8
; CHECK-NEXT: store i64 %e, ptr %out, align 8
; CHECK-NEXT: ret void
