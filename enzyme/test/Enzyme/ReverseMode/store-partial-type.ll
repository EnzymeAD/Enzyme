; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,function(mem2reg,sroa,instsimplify,%simplifycfg)" -enzyme-preopt=false -S | FileCheck %s; fi

; AdjointGenerator::visitCommonStore must not coalesce Unknown bytes (untyped
; fields or struct padding) into an adjacent floating-point run.

declare void @__enzyme_autodiff(...)
declare void @__enzyme_fwddiff(...)

; Leading Unknown before Float@double: only bytes 8..16 are zeroed in reverse
; mode; bytes 0..8 are mirrored as a non-float shadow and never zeroed.
define double @copy_leading_unknown(ptr %src, ptr %dst) {
entry:
  %v = load [2 x i64], ptr %src, align 8
  store [2 x i64] %v, ptr %dst, align 8
  %g = getelementptr inbounds i8, ptr %dst, i64 8
  %r = load double, ptr %g, align 8
  ret double %r
}

; Trailing Unknown after Float@double: only bytes 0..8 are zeroed in reverse
; mode; bytes 8..16 are mirrored as a non-float shadow and never zeroed.
define double @copy_trailing_unknown(ptr %src, ptr %dst) {
entry:
  %v = load [2 x i64], ptr %src, align 8
  store [2 x i64] %v, ptr %dst, align 8
  %r = load double, ptr %dst, align 8
  ret double %r
}

; Middle Unknown between two Float@double fields: bytes 0..8 and 16..24 are
; zeroed separately; bytes 8..16 are mirrored as a non-float shadow and never
; zeroed.
define double @copy_middle_unknown(ptr %src, ptr %dst) {
entry:
  %v = load [3 x i64], ptr %src, align 8
  store [3 x i64] %v, ptr %dst, align 8
  %r0 = load double, ptr %dst, align 8
  %g2 = getelementptr inbounds i8, ptr %dst, i64 16
  %r2 = load double, ptr %g2, align 8
  %s = fadd double %r0, %r2
  ret double %s
}

; Struct with interior padding ({ float, double }): bytes 4..7 are padding and
; must not be absorbed into the float run.
define double @struct_with_padding(float %a, double %b, ptr %dst) {
entry:
  %s0 = insertvalue { float, double } undef, float %a, 0
  %s1 = insertvalue { float, double } %s0, double %b, 1
  store { float, double } %s1, ptr %dst, align 8
  %r0 = load float, ptr %dst, align 8
  %r0d = fpext float %r0 to double
  %g = getelementptr inbounds i8, ptr %dst, i64 8
  %r1 = load double, ptr %g, align 8
  %sum = fadd double %r0d, %r1
  ret double %sum
}

; Struct with trailing padding ({ double, float }): bytes 12..15 are padding
; and must not be absorbed into the float run.
define double @struct_with_trailing_padding(double %a, float %b, ptr %dst) {
entry:
  %s0 = insertvalue { double, float } undef, double %a, 0
  %s1 = insertvalue { double, float } %s0, float %b, 1
  store { double, float } %s1, ptr %dst, align 8
  %r0 = load double, ptr %dst, align 8
  %g = getelementptr inbounds i8, ptr %dst, i64 8
  %r1 = load float, ptr %g, align 8
  %r1d = fpext float %r1 to double
  %sum = fadd double %r0, %r1d
  ret double %sum
}

; Forward mode storing a constant struct with padding ({ float, double }):
; padding bytes 4..7 must be skipped without a CannotDeduceType error so the
; shadow is properly zeroed.
define void @fwd_const_struct_with_padding(ptr %dst) {
entry:
  store { float, double } { float 1.000000e+00, double 2.000000e+00 }, ptr %dst, align 8
  ret void
}

define void @caller(ptr %src, ptr %dsrc, float %a, double %x, ptr %dst, ptr %ddst) {
  call void (...) @__enzyme_autodiff(ptr @copy_leading_unknown, metadata !"enzyme_dup", ptr %src, ptr %dsrc, metadata !"enzyme_dup", ptr %dst, ptr %ddst)
  call void (...) @__enzyme_autodiff(ptr @copy_trailing_unknown, metadata !"enzyme_dup", ptr %src, ptr %dsrc, metadata !"enzyme_dup", ptr %dst, ptr %ddst)
  call void (...) @__enzyme_autodiff(ptr @copy_middle_unknown, metadata !"enzyme_dup", ptr %src, ptr %dsrc, metadata !"enzyme_dup", ptr %dst, ptr %ddst)
  %r4 = call { float, double } (...) @__enzyme_autodiff(ptr @struct_with_padding, float %a, double %x, metadata !"enzyme_dup", ptr %dst, ptr %ddst)
  %r5 = call { double, float } (...) @__enzyme_autodiff(ptr @struct_with_trailing_padding, double %x, float %a, metadata !"enzyme_dup", ptr %dst, ptr %ddst)
  call void (...) @__enzyme_fwddiff(ptr @fwd_const_struct_with_padding, metadata !"enzyme_dup", ptr %dst, ptr %ddst)
  ret void
}

; CHECK-LABEL: define internal void @diffecopy_leading_unknown(
; CHECK:        %"v'ipl" = load [2 x i64], ptr %"src'", align 8
; CHECK:        store i64 %{{.+}}, ptr %"dst'", align 8
; CHECK:        store [2 x i64] %v, ptr %dst, align 8
; CHECK:        %[[ld1:.+]] = load [2 x i64], ptr %"dst'", align 8
; CHECK-NOT:    store [2 x i64] zeroinitializer, ptr %"dst'"
; CHECK-NEXT:   %[[z1:.+]] = getelementptr inbounds i8, ptr %"dst'", i64 8
; CHECK-NEXT:   store i64 0, ptr %[[z1]], align 8
; CHECK:        ret void

; CHECK-LABEL: define internal void @diffecopy_trailing_unknown(
; CHECK:        %"v'ipl" = load [2 x i64], ptr %"src'", align 8
; CHECK:        %[[m2:.+]] = getelementptr inbounds i8, ptr %"dst'", i64 8
; CHECK-NEXT:   store i64 %{{.+}}, ptr %[[m2]], align 8
; CHECK:        store [2 x i64] %v, ptr %dst, align 8
; CHECK-NOT:    store [2 x i64] zeroinitializer, ptr %"dst'"
; CHECK:        store i64 0, ptr %"dst'", align 8
; CHECK:        ret void

; CHECK-LABEL: define internal void @diffecopy_middle_unknown(
; CHECK:        %"v'ipl" = load [3 x i64], ptr %"src'", align 8
; CHECK:        %[[m3:.+]] = getelementptr inbounds i8, ptr %"dst'", i64 8
; CHECK-NEXT:   store i64 %{{.+}}, ptr %[[m3]], align 8
; CHECK:        store [3 x i64] %v, ptr %dst, align 8
; CHECK-NOT:    store [3 x i64] zeroinitializer, ptr %"dst'"
; CHECK:        store i64 0, ptr %"dst'", align 8
; CHECK:        %[[z3:.+]] = getelementptr inbounds i8, ptr %"dst'", i64 16
; CHECK-NEXT:   store i64 0, ptr %[[z3]], align 8
; CHECK:        ret void

; CHECK-LABEL: define internal { float, double } @diffestruct_with_padding(
; CHECK:        store { float, double } %s1, ptr %dst, align 8
; CHECK:        store i32 0, ptr %"dst'", align 8
; CHECK:        %[[p4:.+]] = getelementptr inbounds i8, ptr %"dst'", i64 8
; CHECK-NEXT:   store i64 0, ptr %[[p4]], align 8
; CHECK:        ret { float, double }

; CHECK-LABEL: define internal { double, float } @diffestruct_with_trailing_padding(
; CHECK:        store { double, float } %s1, ptr %dst, align 8
; CHECK:        store i64 0, ptr %"dst'", align 8
; CHECK:        %[[p5:.+]] = getelementptr inbounds i8, ptr %"dst'", i64 8
; CHECK-NEXT:   store i32 0, ptr %[[p5]], align 8
; CHECK:        ret { double, float }

; CHECK-LABEL: define internal void @fwddiffefwd_const_struct_with_padding(
; CHECK-NEXT: entry:
; CHECK-NEXT:   store { float, double } zeroinitializer, ptr %"dst'", align 8
; CHECK-NEXT:   store { float, double } { float 1.000000e+00, double 2.000000e+00 }, ptr %dst, align 8
; CHECK-NEXT:   ret void
