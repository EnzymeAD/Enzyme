; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -enzyme-preopt=false -S | FileCheck %s; fi

; Repeatedly inverting the same constant mixed aggregate (including across
; branches and width > 1) should reuse a single scratch alloca dominating all
; uses rather than allocating and zeroing a fresh copy per use.

declare void @__enzyme_fwddiff(...)

define void @f({ double, ptr } "enzyme_type"="{[0]:Float@double, [8]:Pointer}" %agg, i1 %cond, ptr %out1, ptr %out2) {
entry:
  br i1 %cond, label %then, label %else

then:
  store { double, ptr } %agg, ptr %out1, align 8
  br label %exit

else:
  store { double, ptr } %agg, ptr %out2, align 8
  br label %exit

exit:
  ret void
}

define void @d_width2({ double, ptr } %agg, i1 %cond, ptr %out1, ptr %dout1a, ptr %dout1b, ptr %out2, ptr %dout2a, ptr %dout2b) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f, metadata !"enzyme_width", i64 2, metadata !"enzyme_runtime_activity", metadata !"enzyme_const", { double, ptr } %agg, i1 %cond, ptr %out1, ptr %dout1a, ptr %dout1b, ptr %out2, ptr %dout2a, ptr %dout2b)
  ret void
}

; CHECK-LABEL: define internal void @fwddiffe2f(
; CHECK: entry:
; CHECK-NEXT: %[[alloc:.+]] = alloca { double, ptr }
; CHECK-NOT: alloca
; CHECK: store { double, ptr } %agg, ptr %[[alloc]]
; CHECK: store double 0.000000e+00, ptr %[[alloc]]
; CHECK: %[[ld:.+]] = load { double, ptr }, ptr %[[alloc]]
; CHECK: br i1 %cond, label %then, label %else
; CHECK: then:
; CHECK: %[[p10:.+]] = extractvalue [2 x ptr] %"out1'", 0
; CHECK-NEXT: store { double, ptr } %[[ld]], ptr %[[p10]], align 8
; CHECK-NEXT: %[[p11:.+]] = extractvalue [2 x ptr] %"out1'", 1
; CHECK-NEXT: store { double, ptr } %[[ld]], ptr %[[p11]], align 8
; CHECK: else:
; CHECK: %[[p20:.+]] = extractvalue [2 x ptr] %"out2'", 0
; CHECK-NEXT: store { double, ptr } %[[ld]], ptr %[[p20]], align 8
; CHECK-NEXT: %[[p21:.+]] = extractvalue [2 x ptr] %"out2'", 1
; CHECK-NEXT: store { double, ptr } %[[ld]], ptr %[[p21]], align 8
