; RUN: if [ %llvmver -ge 19 ]; then %opt < %s %newLoadEnzyme -passes="print-type-analysis" -type-analysis-func=copy -S -o /dev/null | FileCheck %s --check-prefix=COPY; fi
; RUN: if [ %llvmver -ge 19 ]; then %opt < %s %newLoadEnzyme -passes="print-type-analysis" -type-analysis-func=ptridx -S -o /dev/null | FileCheck %s --check-prefix=PTRIDX; fi

; A GEP without inbounds whose index is select and integer arithmetic on
; constants propagates the type of its pointer operand.
define void @copy(i1 %c) {
entry:
  %a = alloca [25 x double], align 8, !enzyme_type !0
  %sel = select i1 %c, i64 1, i64 -1
  %shl = shl nsw i64 %sel, 3
  %off = add nsw i64 %shl, 48
  %g = getelementptr nuw i8, ptr %a, i64 %off
  ret void
}

; COPY: %sel = select i1 %c, i64 1, i64 -1: {[-1]:Integer}
; COPY-NEXT: %shl = shl nsw i64 %sel, 3: {[-1]:Integer}
; COPY-NEXT: %off = add nsw i64 %shl, 48: {[-1]:Integer}
; COPY-NEXT: %g = getelementptr nuw i8, ptr %a, i64 %off: {[-1]:Pointer, [-1,-1]:Float@double}

; An index which may be a pointer does not.
define double @ptridx(ptr %q, i1 %c) {
entry:
  %i = ptrtoint ptr %q to i64
  %sel = select i1 %c, i64 %i, i64 8
  %g = getelementptr nuw i8, ptr null, i64 %sel
  %v = load double, ptr %g, align 8
  ret double %v
}

; PTRIDX: %i = ptrtoint ptr %q to i64: {[-1]:Pointer}
; PTRIDX-NEXT: %sel = select i1 %c, i64 %i, i64 8: {}
; PTRIDX-NEXT: %g = getelementptr nuw i8, ptr null, i64 %sel: {[-1]:Pointer, [-1,0]:Float@double}

!0 = !{!"Unknown", i32 -1, !1}
!1 = !{!"Pointer", i32 -1, !2}
!2 = !{!"Float@double"}
