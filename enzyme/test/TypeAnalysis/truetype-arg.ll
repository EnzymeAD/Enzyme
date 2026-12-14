; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=callee -enzyme-max-type-offset=4 -S | FileCheck %s --check-prefix=UNIFORM; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=callee_mixed -S | FileCheck %s --check-prefix=MIXED; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="deadargelim,cgscc(argpromotion),print-type-analysis" -type-analysis-func=callee_ipo -enzyme-max-type-offset=4 -S | FileCheck %s --check-prefix=IPO; fi

; Per-argument "enzyme_truetype_id" attributes index into function-level
; !enzyme_arg_truetype metadata, seeding argument types in TypeAnalysis and
; surviving LLVM IPO passes (deadargelim, argpromotion) without mis-indexing.

define void @callee([4 x i64] "enzyme_truetype_id"="0" %vals, ptr %out) !enzyme_arg_truetype !0 {
entry:
  %e = extractvalue [4 x i64] %vals, 3
  store i64 %e, ptr %out, align 8
  ret void
}

define void @callee_mixed({ [2 x double], i64, ptr } "enzyme_truetype_id"="0" %agg, ptr %out) !enzyme_arg_truetype !2 {
entry:
  %e = extractvalue { [2 x double], i64, ptr } %agg, 1
  store i64 %e, ptr %out, align 8
  ret void
}

define internal void @callee_ipo(i64 %dead, ptr "enzyme_truetype_id"="1" %promoted, [4 x i64] "enzyme_truetype_id"="0" %vals, ptr %out, ptr %out2) noinline !enzyme_arg_truetype !4 {
entry:
  %ld = load i64, ptr %promoted, align 8
  %e = extractvalue [4 x i64] %vals, 3
  store i64 %e, ptr %out, align 8
  store i64 %ld, ptr %out2, align 8
  ret void
}

define void @caller_ipo([4 x i64] %vals, ptr %out, ptr %out2) {
entry:
  %p = alloca i64, align 8
  store i64 42, ptr %p, align 8
  call void @callee_ipo(i64 0, ptr %p, [4 x i64] %vals, ptr %out, ptr %out2)
  ret void
}

!0 = !{!1}
!1 = !{!"Float@double", i64 0}
!2 = !{!3}
!3 = !{!"Float@double", i64 0, !"Integer", i64 16, !"Pointer", i64 24}
!4 = !{!1, !5}
!5 = !{!"Pointer", i64 0}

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

; deadargelim removes %dead and argpromotion replaces %promoted (ptr -> i64
; without "enzyme_truetype_id"), while %vals keeps "enzyme_truetype_id"="0".
; IPO: callee_ipo - {} |{[-1]:Integer}:{} {}:{} {[-1]:Pointer}:{} {[-1]:Pointer}:{}
; IPO-NEXT: i64 %promoted.0.val: {[-1]:Integer}
; IPO-NEXT: [4 x i64] %vals: {[-1]:Float@double}
; IPO-NEXT: ptr %out: {[-1]:Pointer, [-1,0]:Float@double}
; IPO-NEXT: ptr %out2: {[-1]:Pointer, [-1,0]:Integer, [-1,1]:Integer, [-1,2]:Integer, [-1,3]:Integer, [-1,4]:Integer}
