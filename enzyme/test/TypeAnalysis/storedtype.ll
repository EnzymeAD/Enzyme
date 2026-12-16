; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=callee -S | FileCheck %s; fi

; enzyme_stored_type on a store is the type of the stored value. It types that value
; and the bytes the store writes.

define void @callee(ptr %a) {
entry:
  %v = load i64, ptr %a, align 8
  %p = getelementptr inbounds i8, ptr %a, i64 16
  store i64 %v, ptr %p, align 8, !enzyme_stored_type !0
  %q = getelementptr inbounds i8, ptr %a, i64 32
  store i64 4602678819172646912, ptr %q, align 8, !enzyme_stored_type !2
  ret void
}

!0 = !{!"Unknown", i32 -1, !1}
!1 = !{!"Float@double"}
!2 = !{!"Unknown", i32 -1, !3}
!3 = !{!"Pointer", i32 -1, !4}
!4 = !{!"Float@float"}

; CHECK: callee - {} |{[-1]:Pointer}:{}
; CHECK-NEXT: ptr %a: {[-1]:Pointer, [-1,0]:Float@double, [-1,16]:Float@double, [-1,32]:Pointer, [-1,32,-1]:Float@float}
; CHECK-NEXT: entry
; CHECK-NEXT:   %v = load i64, ptr %a, align 8: {[-1]:Float@double}
; CHECK-NEXT:   %p = getelementptr inbounds i8, ptr %a, i64 16: {[-1]:Pointer, [-1,0]:Float@double, [-1,16]:Pointer, [-1,16,-1]:Float@float}
; CHECK-NEXT:   store i64 %v, ptr %p, align 8, !enzyme_stored_type !0: {}
; CHECK-NEXT:   %q = getelementptr inbounds i8, ptr %a, i64 32: {[-1]:Pointer, [-1,0]:Pointer, [-1,0,-1]:Float@float}
; CHECK-NEXT:   store i64 4602678819172646912, ptr %q, align 8, !enzyme_stored_type !2: {}
