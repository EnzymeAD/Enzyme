; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-activity-analysis -activity-analysis-func=f -o /dev/null | FileCheck %s; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-activity-analysis" -activity-analysis-func=f -S -o /dev/null | FileCheck %s

; A member of a descriptor that was not replaced by the active base address is
; inactive.

define void @f(ptr %x) {
entry:
  %desc = insertvalue { ptr, i64 } { ptr undef, i64 1 }, ptr %x, 0
  %base = extractvalue { ptr, i64 } %desc, 0
  %lb = extractvalue { ptr, i64 } %desc, 1
  %off = sub i64 1, %lb
  %g = getelementptr double, ptr %base, i64 %off
  store double 1.000000e+00, ptr %g, align 8
  ret void
}

; CHECK: ptr %x: icv:0
; CHECK-NEXT: entry
; CHECK-NEXT:   %desc = insertvalue { ptr, i64 } { ptr undef, i64 1 }, ptr %x, 0: icv:0 ici:1
; CHECK-NEXT:   %base = extractvalue { ptr, i64 } %desc, 0: icv:0 ici:1
; CHECK-NEXT:   %lb = extractvalue { ptr, i64 } %desc, 1: icv:1 ici:1
; CHECK-NEXT:   %off = sub i64 1, %lb: icv:1 ici:1
; CHECK-NEXT:   %g = getelementptr double, ptr %base, i64 %off: icv:0 ici:1
; CHECK-NEXT:   store double 1.000000e+00, ptr %g, align 8: icv:1 ici:1
; CHECK-NEXT:   ret void: icv:1 ici:1
