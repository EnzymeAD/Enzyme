; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-type-analysis -type-analysis-func=cmp_ptr -o /dev/null | FileCheck %s --check-prefix=PTR; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=cmp_ptr -S -o /dev/null | FileCheck %s --check-prefix=PTR
; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-type-analysis -type-analysis-func=cmp_flt -o /dev/null | FileCheck %s --check-prefix=FLT; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=cmp_flt -S -o /dev/null | FileCheck %s --check-prefix=FLT
; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-type-analysis -type-analysis-func=cmp_int -o /dev/null | FileCheck %s --check-prefix=INT; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=cmp_int -S -o /dev/null | FileCheck %s --check-prefix=INT

; Comparing an Anything-typed integer (zext i1) against a ptrtoint must not
; upgrade the zext to Integer via mustRemainInteger and conflict in visitCmpInst.
define i1 @cmp_ptr(i1 %c, ptr %p) {
entry:
  %z = zext i1 %c to i64
  %i = ptrtoint ptr %p to i64
  %eq = icmp eq i64 %z, %i
  ret i1 %eq
}

; PTR: %z = zext i1 %c to i64: {[-1]:Anything}
; PTR-NEXT: %i = ptrtoint ptr %p to i64: {[-1]:Pointer}
; PTR-NEXT: %eq = icmp eq i64 %z, %i: {[-1]:Integer}

; Same when compared against a bitcast float.
define i1 @cmp_flt(i1 %c, double %x) {
entry:
  %z = zext i1 %c to i64
  %b = bitcast double %x to i64
  %eq = icmp eq i64 %z, %b
  ret i1 %eq
}

; FLT: %z = zext i1 %c to i64: {[-1]:Anything}
; FLT-NEXT: %b = bitcast double %x to i64: {[-1]:Float@double}
; FLT-NEXT: %eq = icmp eq i64 %z, %b: {[-1]:Integer}

; Comparing against an integer argument still allows mustRemainInteger to
; upgrade the zext to Integer.
define i1 @cmp_int(i1 %c, i64 %n) {
entry:
  %z = zext i1 %c to i64
  %eq = icmp slt i64 %z, %n
  ret i1 %eq
}

; INT: %z = zext i1 %c to i64: {[-1]:Integer}
; INT-NEXT: %eq = icmp slt i64 %z, %n: {[-1]:Integer}
