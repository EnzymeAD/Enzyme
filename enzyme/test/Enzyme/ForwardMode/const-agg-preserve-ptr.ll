; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -enzyme-preopt=false -enzyme-max-type-offset=4 -S | FileCheck %s; fi

; Zeroing a constant aggregate wider than -enzyme-max-type-offset must preserve
; LLVM PointerType fields past MaxTypeOffset rather than overwriting them with
; zero bytes when TypeTree is Unknown at those offsets.

declare { [2 x double], ptr } @__enzyme_fwddiff(...)

define { [2 x double], ptr } @f_agg({ [2 x double], ptr } "enzyme_type"="{[0]:Float@double}" %agg) {
entry:
  ret { [2 x double], ptr } %agg
}

define { [2 x double], ptr } @d_agg({ [2 x double], ptr } %agg) {
entry:
  %r = call { [2 x double], ptr } (...) @__enzyme_fwddiff(ptr @f_agg, metadata !"enzyme_runtime_activity", metadata !"enzyme_const", { [2 x double], ptr } %agg)
  ret { [2 x double], ptr } %r
}

; CHECK-LABEL: define internal { [2 x double], ptr } @fwddiffef_agg(
; CHECK: %[[alloc:.+]] = alloca { [2 x double], ptr }
; CHECK: store { [2 x double], ptr } %agg, ptr %[[alloc]]
; CHECK: store double 0.000000e+00, ptr %[[alloc]]
; CHECK-NOT: getelementptr inbounds [24 x i8], ptr %[[alloc]], i32 0, i32 16
; CHECK: %[[res:.+]] = load { [2 x double], ptr }, ptr %[[alloc]]
; CHECK-NEXT: ret { [2 x double], ptr } %[[res]]
