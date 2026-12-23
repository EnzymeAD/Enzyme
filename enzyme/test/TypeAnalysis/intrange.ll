; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-type-analysis -type-analysis-func=add_shl_select -o /dev/null | FileCheck %s --check-prefix=POS; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=add_shl_select -S -o /dev/null | FileCheck %s --check-prefix=POS
; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-type-analysis -type-analysis-func=deep_chain -o /dev/null | FileCheck %s --check-prefix=DEEP; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=deep_chain -S -o /dev/null | FileCheck %s --check-prefix=DEEP
; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-type-analysis -type-analysis-func=neg_range -o /dev/null | FileCheck %s --check-prefix=NEG; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=neg_range -S -o /dev/null | FileCheck %s --check-prefix=NEG
; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-type-analysis -type-analysis-func=zext_plus_one -o /dev/null | FileCheck %s --check-prefix=ZEXT; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=zext_plus_one -S -o /dev/null | FileCheck %s --check-prefix=ZEXT
; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-type-analysis -type-analysis-func=contains_zero -o /dev/null | FileCheck %s --check-prefix=ZERO; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=contains_zero -S -o /dev/null | FileCheck %s --check-prefix=ZERO
; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-type-analysis -type-analysis-func=contains_minus_one -o /dev/null | FileCheck %s --check-prefix=MINUSONE; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=contains_minus_one -S -o /dev/null | FileCheck %s --check-prefix=MINUSONE
; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-type-analysis -type-analysis-func=out_of_range -o /dev/null | FileCheck %s --check-prefix=OOR; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=out_of_range -S -o /dev/null | FileCheck %s --check-prefix=OOR
; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-type-analysis -type-analysis-func=ptr_select -o /dev/null | FileCheck %s --check-prefix=PTR; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=ptr_select -S -o /dev/null | FileCheck %s --check-prefix=PTR

declare ptr @get()

; ScalarEvolution proves %off is within [1, 4096], so it derives Integer and
; propagates through a non-inbounds GEP on a nullable pointer.
define void @add_shl_select(i1 %c) {
entry:
  %p = call ptr @get(), !enzyme_type !0
  %sel = select i1 %c, i64 1, i64 -1
  %shl = shl nsw i64 %sel, 3
  %off = add nsw i64 %shl, 48
  %g = getelementptr i8, ptr %p, i64 %off
  ret void
}

; POS: %shl = shl nsw i64 %sel, 3: {[-1]:Integer}
; POS-NEXT: %off = add nsw i64 %shl, 48: {[-1]:Integer}
; POS-NEXT: %g = getelementptr i8, ptr %p, i64 %off: {[-1]:Pointer, [-1,-1]:Float@double}

; Deep arithmetic chain (> 6 ops) whose final range lies in [1, 4096].
define void @deep_chain(i1 %c) {
entry:
  %p = call ptr @get(), !enzyme_type !0
  %sel = select i1 %c, i64 1, i64 -1
  %s1 = add nsw i64 %sel, 1
  %s2 = shl nsw i64 %s1, 1
  %s3 = add nsw i64 %s2, -2
  %s4 = mul nsw i64 %s3, 2
  %s5 = add nsw i64 %s4, 16
  %s6 = shl nsw i64 %s5, 1
  %off = add nsw i64 %s6, 32
  %g = getelementptr i8, ptr %p, i64 %off
  ret void
}

; DEEP: %off = add nsw i64 %s6, 32: {[-1]:Integer}
; DEEP-NEXT: %g = getelementptr i8, ptr %p, i64 %off: {[-1]:Pointer, [-1,-1]:Float@double}

; Negative range contained in [-4096, -2] also derives Integer.
define void @neg_range(ptr %out, i1 %c) {
entry:
  %sel = select i1 %c, i64 1, i64 -1
  %shl = shl nsw i64 %sel, 3
  %off = add nsw i64 %shl, -48
  store i64 %off, ptr %out, align 8
  ret void
}

; NEG: %shl = shl nsw i64 %sel, 3: {[-1]:Integer}
; NEG-NEXT: %off = add nsw i64 %shl, -48: {[-1]:Integer}

; Even when an operand is Anything (zext i1), a result strictly in [1, 4096]
; derives Integer rather than Anything.
define void @zext_plus_one(ptr %out, i1 %c) {
entry:
  %z = zext i1 %c to i64
  %off = add nuw i64 %z, 1
  store i64 %off, ptr %out, align 8
  ret void
}

; ZEXT: %z = zext i1 %c to i64: {[-1]:Anything}
; ZEXT-NEXT: %off = add nuw i64 %z, 1: {[-1]:Integer}

; A range that includes 0 must NOT be forced to Integer.
define void @contains_zero(ptr %out, i1 %c) {
entry:
  %sel = select i1 %c, i64 1, i64 -1
  %off = add nsw i64 %sel, 1
  store i64 %off, ptr %out, align 8
  ret void
}

; ZERO: %off = add nsw i64 %sel, 1: {}

; A range that includes -1 must NOT be forced to Integer.
define void @contains_minus_one(ptr %out, i1 %c) {
entry:
  %sel = select i1 %c, i64 1, i64 -1
  %off = add nsw i64 %sel, -2
  store i64 %off, ptr %out, align 8
  ret void
}

; MINUSONE: %off = add nsw i64 %sel, -2: {}

; A range that exceeds 4096 must NOT be forced to Integer.
define void @out_of_range(ptr %out, i1 %c) {
entry:
  %sel = select i1 %c, i64 1, i64 -1
  %off = add nsw i64 %sel, 4096
  store i64 %off, ptr %out, align 8
  ret void
}

; OOR: %off = add nsw i64 %sel, 4096: {}

; An expression that may hold a pointer has an unbounded range and must NOT be
; forced to Integer.
define void @ptr_select(ptr %out, ptr %q, i1 %c) {
entry:
  %i = ptrtoint ptr %q to i64
  %sel = select i1 %c, i64 %i, i64 8
  %off = add i64 %sel, 48
  store i64 %off, ptr %out, align 8
  ret void
}

; PTR: %i = ptrtoint ptr %q to i64: {[-1]:Pointer}
; PTR-NEXT: %sel = select i1 %c, i64 %i, i64 8: {}
; PTR-NEXT: %off = add i64 %sel, 48: {}

!0 = !{!"Unknown", i32 -1, !1}
!1 = !{!"Pointer", i32 -1, !2}
!2 = !{!"Float@double"}
