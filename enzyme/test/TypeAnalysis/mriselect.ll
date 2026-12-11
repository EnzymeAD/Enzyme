; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-type-analysis -type-analysis-func=sel_inbounds -o /dev/null | FileCheck %s --check-prefix=INBOUNDS; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=sel_inbounds -S -o /dev/null | FileCheck %s --check-prefix=INBOUNDS
; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-type-analysis -type-analysis-func=sel_ptr -o /dev/null | FileCheck %s --check-prefix=PTR; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=sel_ptr -S -o /dev/null | FileCheck %s --check-prefix=PTR
; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-type-analysis -type-analysis-func=sel_cond -o /dev/null | FileCheck %s --check-prefix=COND; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=sel_cond -S -o /dev/null | FileCheck %s --check-prefix=COND

; Following SelectInst in mustRemainInteger allows zext i1 flowing through a
; select into an inbounds GEP to upgrade from Anything to Integer.
define double @sel_inbounds(ptr %p, i1 %c, i1 %c2) {
entry:
  %z = zext i1 %c to i64
  %s = select i1 %c2, i64 %z, i64 8
  %g = getelementptr inbounds double, ptr %p, i64 %s
  %v = load double, ptr %g, align 8
  ret double %v
}

; INBOUNDS: %z = zext i1 %c to i64: {[-1]:Integer}
; INBOUNDS-NEXT: %s = select i1 %c2, i64 %z, i64 8: {[-1]:Integer}

; If the select result is cast to a pointer, mustRemainInteger must return
; false so the zext stays Anything and does not conflict with Pointer.
define double @sel_ptr(i1 %c, i1 %c2) {
entry:
  %z = zext i1 %c to i64
  %s = select i1 %c2, i64 %z, i64 8
  %ptr = inttoptr i64 %s to ptr
  %v = load double, ptr %ptr, align 8
  ret double %v
}

; PTR: %z = zext i1 %c to i64: {[-1]:Anything}
; PTR-NEXT: %s = select i1 %c2, i64 %z, i64 8: {[-1]:Pointer, [-1,0]:Float@double}

; Using a value only as the condition of a select does not depend on the
; select's result type.
define <2 x double> @sel_cond(<2 x i1> %c, <2 x double> %a, <2 x double> %b) {
entry:
  %z = zext <2 x i1> %c to <2 x i32>
  %t = trunc <2 x i32> %z to <2 x i1>
  %s = select <2 x i1> %t, <2 x double> %a, <2 x double> %b
  ret <2 x double> %s
}

; COND: %z = zext <2 x i1> %c to <2 x i32>: {[-1]:Integer}
; COND: %s = select <2 x i1> %t, <2 x double> %a, <2 x double> %b: {[-1]:Float@double}
