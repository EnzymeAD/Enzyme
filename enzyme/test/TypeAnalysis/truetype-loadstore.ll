; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=callee -S | FileCheck %s; fi

; Nothing but their enzyme_truetype types these integer accesses. It types the
; loaded value and the accessed bytes behind the pointer.

define void @callee(ptr %a) {
entry:
  %p = getelementptr inbounds i8, ptr %a, i64 16
  %l = load i64, ptr %p, align 8, !enzyme_truetype !0
  %q = getelementptr inbounds i8, ptr %a, i64 24
  store i64 %l, ptr %q, align 8
  %r = getelementptr inbounds i8, ptr %a, i64 32
  store i64 4602678819172646912, ptr %r, align 8, !enzyme_truetype !1
  ret void
}

!0 = !{!"Float@double", i64 0}
!1 = !{!"Pointer", i64 0}

; CHECK: callee - {} |{[-1]:Pointer}:{}
; CHECK-NEXT: ptr %a: {[-1]:Pointer, [-1,16]:Float@double, [-1,24]:Float@double, [-1,32]:Pointer}
; CHECK-NEXT: entry
; CHECK-NEXT:   %p = getelementptr inbounds i8, ptr %a, i64 16: {[-1]:Pointer, [-1,0]:Float@double, [-1,8]:Float@double, [-1,16]:Pointer}
; CHECK-NEXT:   %l = load i64, ptr %p, align 8, !enzyme_truetype !0: {[-1]:Float@double}
; CHECK-NEXT:   %q = getelementptr inbounds i8, ptr %a, i64 24: {[-1]:Pointer, [-1,0]:Float@double, [-1,8]:Pointer}
; CHECK-NEXT:   store i64 %l, ptr %q, align 8: {}
; CHECK-NEXT:   %r = getelementptr inbounds i8, ptr %a, i64 32: {[-1]:Pointer, [-1,0]:Pointer}
