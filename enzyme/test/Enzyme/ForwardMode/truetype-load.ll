; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -enzyme-preopt=false -enzyme-max-type-offset=4 -S | FileCheck %s; fi

; The load of a double as an i64 past -enzyme-max-type-offset cannot be typed by type
; analysis, enzyme_truetype gives its type: with runtime activity its shadow is zero
; if the pointer is inactive.

declare double @__enzyme_fwddiff(...)

define void @f(ptr %in, ptr %out) {
entry:
  %p = getelementptr inbounds i8, ptr %in, i64 8
  %l = load i64, ptr %p, align 8, !enzyme_truetype !0
  %q = getelementptr inbounds i8, ptr %out, i64 8
  store i64 %l, ptr %q, align 8
  ret void
}

define void @d(ptr %in, ptr %din, ptr %out, ptr %dout) {
entry:
  call double (...) @__enzyme_fwddiff(ptr @f, metadata !"enzyme_runtime_activity", ptr %in, ptr %din, ptr %out, ptr %dout)
  ret void
}

!0 = !{!"Float@double", i64 0}

; CHECK: define internal void @fwddiffef(
; CHECK: %"l'ipl" = load i64, ptr %"p'ipg", align 8
; CHECK-NEXT: %[[c:.+]] = icmp ne ptr %p, %"p'ipg"
; CHECK-NEXT: %[[s:.+]] = select i1 %[[c]], i64 %"l'ipl", i64 0
; CHECK: store i64 %[[s]], ptr %"q'ipg", align 8
