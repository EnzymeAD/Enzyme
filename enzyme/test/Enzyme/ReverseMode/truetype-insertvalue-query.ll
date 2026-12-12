; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -enzyme-preopt=false -enzyme-max-type-offset=4 -S | FileCheck %s; fi

; Reverse mode on insertvalue where the inserted value or base aggregate carries
; a heterogeneous !enzyme_truetype describing a Float@double field past
; -enzyme-max-type-offset (so TypeAnalysis truncates it): TR.queryOrTrueType
; recovers the full layout for both orig_inserted and orig_agg.

declare void @__enzyme_autodiff(...)

define double @f_ins(ptr %src, { double, { ptr, i64 } } %dst) {
entry:
  %v = load { ptr, i64 }, ptr %src, align 8, !enzyme_truetype !0
  %res = insertvalue { double, { ptr, i64 } } %dst, { ptr, i64 } %v, 1
  %e = extractvalue { double, { ptr, i64 } } %res, 1, 1, !enzyme_truetype !1
  %d = bitcast i64 %e to double
  %sq = fmul double %d, %d
  ret double %sq
}

define void @d_ins(ptr %src, ptr %dsrc, { double, { ptr, i64 } } %dst) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_ins, metadata !"enzyme_dup", ptr %src, ptr %dsrc, metadata !"enzyme_const", { double, { ptr, i64 } } %dst)
  ret void
}

define double @f_agg(ptr %src, ptr %p) {
entry:
  %a = load { ptr, i64 }, ptr %src, align 8, !enzyme_truetype !0
  %res = insertvalue { ptr, i64 } %a, ptr %p, 0
  %e = extractvalue { ptr, i64 } %res, 1, !enzyme_truetype !1
  %d = bitcast i64 %e to double
  %sq = fmul double %d, %d
  ret double %sq
}

define void @d_agg(ptr %src, ptr %dsrc, ptr %p) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_agg, metadata !"enzyme_dup", ptr %src, ptr %dsrc, metadata !"enzyme_const", ptr %p)
  ret void
}

!0 = !{!"Pointer", i64 0, !"Float@double", i64 8}
!1 = !{!"Float@double", i64 0}

; CHECK-LABEL: define internal void @diffef_ins(
; CHECK: %[[gep:.+]] = getelementptr inbounds i8, ptr %"src'", i64 8
; CHECK: %[[ld:.+]] = load double, ptr %[[gep]]
; CHECK: %[[add:.+]] = fadd fast double %[[ld]]
; CHECK: store double %[[add]], ptr %[[gep]]
; CHECK: ret void

; CHECK-LABEL: define internal void @diffef_agg(
; CHECK: %[[gep2:.+]] = getelementptr inbounds i8, ptr %"src'", i64 8
; CHECK: %[[ld2:.+]] = load double, ptr %[[gep2]]
; CHECK: %[[add2:.+]] = fadd fast double %[[ld2]]
; CHECK: store double %[[add2]], ptr %[[gep2]]
; CHECK: ret void
