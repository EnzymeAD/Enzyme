; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-type-analysis -type-analysis-func=sel_arith -o /dev/null | FileCheck %s --check-prefix=ARITH; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=sel_arith -S -o /dev/null | FileCheck %s --check-prefix=ARITH
; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-type-analysis -type-analysis-func=sel_any -o /dev/null | FileCheck %s --check-prefix=ANY; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=sel_any -S -o /dev/null | FileCheck %s --check-prefix=ANY
; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-type-analysis -type-analysis-func=refine_ptr -o /dev/null | FileCheck %s --check-prefix=REFPTR; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=refine_ptr -S -o /dev/null | FileCheck %s --check-prefix=REFPTR
; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-type-analysis -type-analysis-func=refine_flt -o /dev/null | FileCheck %s --check-prefix=REFFLT; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=refine_flt -S -o /dev/null | FileCheck %s --check-prefix=REFFLT
; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-type-analysis -type-analysis-func=sound_unknown -o /dev/null | FileCheck %s --check-prefix=SOUND; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=sound_unknown -S -o /dev/null | FileCheck %s --check-prefix=SOUND

; A select merging Integer and Anything derives Integer when mustRemainInteger
; holds, propagating through arithmetic into downstream consumers.
define i1 @sel_arith(i1 %c) {
entry:
  %sel = select i1 %c, i64 1, i64 -1
  %shl = shl nsw i64 %sel, 3
  %off = add nsw i64 %shl, 48
  %cmp = icmp eq i64 %off, 0
  ret i1 %cmp
}

; ARITH: %sel = select i1 %c, i64 1, i64 -1: {[-1]:Integer}
; ARITH-NEXT: %shl = shl nsw i64 %sel, 3: {[-1]:Integer}
; ARITH-NEXT: %off = add nsw i64 %shl, 48: {[-1]:Integer}

; A select of two Anything arms also upgrades to Integer when mustRemainInteger
; holds (matching visitPHINode and visitBinaryOperator).
define i1 @sel_any(i1 %c) {
entry:
  %sel = select i1 %c, i64 0, i64 -1
  %cmp = icmp eq i64 %sel, 0
  ret i1 %cmp
}

; ANY: %sel = select i1 %c, i64 0, i64 -1: {[-1]:Integer}

; A select of Anything and Integer cast to a pointer fails mustRemainInteger
; and refines cleanly to Pointer without conflicting.
define double @refine_ptr(i1 %c) {
entry:
  %sel = select i1 %c, i64 0, i64 8
  %ptr = inttoptr i64 %sel to ptr
  %ld = load double, ptr %ptr, align 8
  ret double %ld
}

; REFPTR: %sel = select i1 %c, i64 0, i64 8: {[-1]:Pointer, [-1,0]:Float@double}
; REFPTR-NEXT: %ptr = inttoptr i64 %sel to ptr: {[-1]:Pointer, [-1,0]:Float@double}
; REFPTR-NEXT: %ld = load double, ptr %ptr, align 8: {[-1]:Float@double}

; A select of Anything and Integer bitcast to float fails mustRemainInteger and
; refines cleanly to Float.
define double @refine_flt(i1 %c, double %x) {
entry:
  %sel = select i1 %c, i64 0, i64 1
  %d = bitcast i64 %sel to double
  %r = fadd double %d, %x
  ret double %r
}

; REFFLT: %sel = select i1 %c, i64 0, i64 1: {[-1]:Float@double}
; REFFLT-NEXT: %d = bitcast i64 %sel to double: {[-1]:Float@double}

; A select with an unknown arm must not be forced to Integer.
define i1 @sound_unknown(ptr %p_u, i1 %c) {
entry:
  %u = load i64, ptr %p_u, align 8
  %sel = select i1 %c, i64 %u, i64 0
  %cmp = icmp eq i64 %sel, 0
  ret i1 %cmp
}

; SOUND: %sel = select i1 %c, i64 %u, i64 0: {}
