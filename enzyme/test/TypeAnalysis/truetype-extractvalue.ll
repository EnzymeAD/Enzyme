; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=callee -enzyme-max-type-offset=4 -S | FileCheck %s; fi

; An extractvalue past -enzyme-max-type-offset gets its type from enzyme_truetype
; directly, without depending on the aggregate's type tree reaching that offset.

define void @callee({ double, i64 } %agg, ptr %out) {
entry:
  %e = extractvalue { double, i64 } %agg, 1, !enzyme_truetype !0
  store i64 %e, ptr %out, align 8
  ret void
}

!0 = !{!"Float@double", i64 0}

; CHECK: callee - {} |{}:{} {[-1]:Pointer}:{}
; CHECK-NEXT: { double, i64 } %agg: {[8]:Float@double}
; CHECK-NEXT: ptr %out: {[-1]:Pointer, [-1,0]:Float@double}
; CHECK-NEXT: entry
; CHECK-NEXT:   %e = extractvalue { double, i64 } %agg, 1, !enzyme_truetype !0: {[-1]:Float@double}
; CHECK-NEXT:   store i64 %e, ptr %out, align 8: {}
; CHECK-NEXT:   ret void: {}
