; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -enzyme-preopt=false -enzyme-max-type-offset=4 -S | FileCheck %s; fi

; Forward mode storing a constant heterogeneous aggregate whose !enzyme_truetype
; identifies a Float@double field past -enzyme-max-type-offset: visitStoreInst
; uses TR.queryOrTrueType(orig_val) so the float field at byte 8 is zeroed as a
; double rather than copied or left untyped.

declare void @__enzyme_fwddiff(...)

define void @f_store(ptr %src, ptr %dst) {
entry:
  %v = load { ptr, i64 }, ptr %src, align 8, !enzyme_truetype !0
  store { ptr, i64 } %v, ptr %dst, align 8
  ret void
}

define void @d_store(ptr %src, ptr %dst, ptr %ddst) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_store, metadata !"enzyme_runtime_activity", metadata !"enzyme_const", ptr %src, ptr %dst, ptr %ddst)
  ret void
}

!0 = !{!"Pointer", i64 0, !"Float@double", i64 8}

; CHECK-LABEL: define internal void @fwddiffef_store(
; CHECK: %[[alloc:.+]] = alloca { ptr, i64 }, align 8
; CHECK: %v = load { ptr, i64 }, ptr %src, align 8
; CHECK-NEXT: store { ptr, i64 } %v, ptr %[[alloc]], align 8
; CHECK-NEXT: %[[gep:.+]] = getelementptr inbounds [16 x i8], ptr %[[alloc]], i32 0, i32 8
; CHECK-NEXT: store double 0.000000e+00, ptr %[[gep]], align 8
; CHECK-NEXT: %[[res:.+]] = load { ptr, i64 }, ptr %[[alloc]], align 8
; CHECK-NEXT: store { ptr, i64 } %[[res]], ptr %"dst'", align 8
; CHECK-NEXT: store { ptr, i64 } %v, ptr %dst, align 8
; CHECK-NEXT: ret void
