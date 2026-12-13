; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=callee -enzyme-max-type-offset=4 -S | FileCheck %s --check-prefix=UNIFORM; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=callee_mixed -S | FileCheck %s --check-prefix=MIXED; fi

; Function-level !enzyme_arg_truetype seeds argument types in TypeAnalysis
; (both uniform aggregates canonicalized to -1 past MaxTypeOffset and
; heterogeneous aggregates).

define void @callee([4 x i64] %vals, ptr %out) !enzyme_arg_truetype !0 {
entry:
  %e = extractvalue [4 x i64] %vals, 3
  store i64 %e, ptr %out, align 8
  ret void
}

define void @callee_mixed({ [2 x double], i64, ptr } %agg, ptr %out) !enzyme_arg_truetype !3 {
entry:
  %e = extractvalue { [2 x double], i64, ptr } %agg, 1
  store i64 %e, ptr %out, align 8
  ret void
}

!0 = !{!1, !2}
!1 = !{!"Float@double", i64 0}
!2 = !{}
!3 = !{!4, !2}
!4 = !{!"Float@double", i64 0, !"Integer", i64 16, !"Pointer", i64 24}

; UNIFORM: callee - {} |{}:{} {[-1]:Pointer}:{}
; UNIFORM-NEXT: [4 x i64] %vals: {[-1]:Float@double}
; UNIFORM-NEXT: ptr %out: {[-1]:Pointer, [-1,0]:Float@double}
; UNIFORM-NEXT: entry
; UNIFORM-NEXT:   %e = extractvalue [4 x i64] %vals, 3: {[-1]:Float@double}
; UNIFORM-NEXT:   store i64 %e, ptr %out, align 8: {}
; UNIFORM-NEXT:   ret void: {}

; MIXED: callee_mixed - {} |{}:{} {[-1]:Pointer}:{}
; MIXED-NEXT: { [2 x double], i64, ptr } %agg: {[0]:Float@double, [8]:Float@double, [16]:Integer, [17]:Integer, [18]:Integer, [19]:Integer, [20]:Integer, [21]:Integer, [22]:Integer, [23]:Integer, [24]:Pointer}
; MIXED-NEXT: ptr %out: {[-1]:Pointer, [-1,0]:Integer, [-1,1]:Integer, [-1,2]:Integer, [-1,3]:Integer, [-1,4]:Integer, [-1,5]:Integer, [-1,6]:Integer, [-1,7]:Integer}
; MIXED-NEXT: entry
; MIXED-NEXT:   %e = extractvalue { [2 x double], i64, ptr } %agg, 1: {[-1]:Integer}
; MIXED-NEXT:   store i64 %e, ptr %out, align 8: {}
; MIXED-NEXT:   ret void: {}
