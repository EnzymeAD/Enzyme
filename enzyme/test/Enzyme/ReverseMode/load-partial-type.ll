; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,function(mem2reg,sroa,instcombine,instsimplify,%simplifycfg)" -enzyme-preopt=false -S | FileCheck %s; fi

; DiffeGradientUtils::addToInvertedPtrDiffe must not coalesce Unknown bytes
; (untyped fields or struct padding) into an adjacent floating-point run when
; accumulating the reverse-mode adjoint of a load.

declare void @__enzyme_autodiff(...)

; Leading Unknown before Float@double: only bytes 8..16 are fadd'd into %"src'"
; as a scalar double (never <2 x double>).
define double @leading_unknown_i64_double(ptr %src) {
entry:
  %v = load [2 x i64], ptr %src, align 8
  %e1 = extractvalue [2 x i64] %v, 1
  %d = bitcast i64 %e1 to double
  ret double %d
}

; Trailing Unknown after Float@double: only bytes 0..8 are fadd'd into %"src'"
; as a scalar double (never <2 x double>).
define double @trailing_unknown_double_i64(ptr %src) {
entry:
  %v = load [2 x i64], ptr %src, align 8
  %e0 = extractvalue [2 x i64] %v, 0
  %d = bitcast i64 %e0 to double
  ret double %d
}

; Middle Unknown between two Float@double fields: bytes 0..8 and 16..24 are
; accumulated as separate scalar doubles (never <3 x double>), leaving bytes
; 8..16 untouched.
define double @middle_unknown_double_i64_double(ptr %src) {
entry:
  %v = load [3 x i64], ptr %src, align 8
  %e0 = extractvalue [3 x i64] %v, 0
  %e2 = extractvalue [3 x i64] %v, 2
  %d0 = bitcast i64 %e0 to double
  %d2 = bitcast i64 %e2 to double
  %s = fadd double %d0, %d2
  ret double %s
}

; Partial !enzyme_type on a { ptr, double } load leaving offset 0 Unknown:
; only offset 8 is fadd'd into %"src'", never offset 0.
define double @partial_enzyme_type_ptr_double(ptr %src) {
entry:
  %v = load { ptr, double }, ptr %src, align 8, !enzyme_type !0
  %d = extractvalue { ptr, double } %v, 1
  ret double %d
}

; Struct with padding ({ float, double }): bytes 4..7 are padding and must not
; be merged into the float run as <2 x float>.
define double @struct_with_padding(ptr %src) {
entry:
  %v = load { float, double }, ptr %src, align 8
  %f = extractvalue { float, double } %v, 0
  %d = extractvalue { float, double } %v, 1
  %fd = fpext float %f to double
  %s = fadd double %fd, %d
  ret double %s
}

define void @caller(ptr %src, ptr %dsrc) {
  call void (...) @__enzyme_autodiff(ptr @leading_unknown_i64_double, metadata !"enzyme_dup", ptr %src, ptr %dsrc)
  call void (...) @__enzyme_autodiff(ptr @trailing_unknown_double_i64, metadata !"enzyme_dup", ptr %src, ptr %dsrc)
  call void (...) @__enzyme_autodiff(ptr @middle_unknown_double_i64_double, metadata !"enzyme_dup", ptr %src, ptr %dsrc)
  call void (...) @__enzyme_autodiff(ptr @partial_enzyme_type_ptr_double, metadata !"enzyme_dup", ptr %src, ptr %dsrc)
  call void (...) @__enzyme_autodiff(ptr @struct_with_padding, metadata !"enzyme_dup", ptr %src, ptr %dsrc)
  ret void
}

!0 = !{!"Unknown", i32 8, !1}
!1 = !{!"Float@double"}

; CHECK-LABEL: define internal void @diffeleading_unknown_i64_double(
; CHECK-NOT:    <2 x double>
; CHECK:        %[[g1:.+]] = getelementptr inbounds{{( nuw)?}} i8, ptr %"src'", i64 8
; CHECK-NEXT:   %[[l1:.+]] = load double, ptr %[[g1]], align 8
; CHECK-NEXT:   %[[a1:.+]] = fadd fast double %[[l1]], %differeturn
; CHECK-NEXT:   store double %[[a1]], ptr %[[g1]], align 8
; CHECK-NEXT:   ret void

; CHECK-LABEL: define internal void @diffetrailing_unknown_double_i64(
; CHECK-NOT:    <2 x double>
; CHECK:        %[[l2:.+]] = load double, ptr %"src'", align 8
; CHECK-NEXT:   %[[a2:.+]] = fadd fast double %[[l2]], %differeturn
; CHECK-NEXT:   store double %[[a2]], ptr %"src'", align 8
; CHECK-NEXT:   ret void

; CHECK-LABEL: define internal void @diffemiddle_unknown_double_i64_double(
; CHECK-NOT:    <3 x double>
; CHECK-NOT:    getelementptr inbounds{{( nuw)?}} i8, ptr %"src'", i64 8
; CHECK:        %[[l3a:.+]] = load double, ptr %"src'", align 8
; CHECK-NEXT:   %[[a3a:.+]] = fadd fast double %[[l3a]], %differeturn
; CHECK-NEXT:   store double %[[a3a]], ptr %"src'", align 8
; CHECK-NEXT:   %[[g3b:.+]] = getelementptr inbounds{{( nuw)?}} i8, ptr %"src'", i64 16
; CHECK-NEXT:   %[[l3b:.+]] = load double, ptr %[[g3b]], align 8
; CHECK-NEXT:   %[[a3b:.+]] = fadd fast double %[[l3b]], %differeturn
; CHECK-NEXT:   store double %[[a3b]], ptr %[[g3b]], align 8
; CHECK-NEXT:   ret void

; CHECK-LABEL: define internal void @diffepartial_enzyme_type_ptr_double(
; CHECK-NOT:    <2 x double>
; CHECK:        %[[g4:.+]] = getelementptr inbounds{{( nuw)?}} i8, ptr %"src'", i64 8
; CHECK-NEXT:   %[[l4:.+]] = load double, ptr %[[g4]], align 8
; CHECK-NEXT:   %[[a4:.+]] = fadd fast double %[[l4]], %differeturn
; CHECK-NEXT:   store double %[[a4]], ptr %[[g4]], align 8
; CHECK-NEXT:   ret void

; CHECK-LABEL: define internal void @diffestruct_with_padding(
; CHECK-NOT:    <2 x float>
; CHECK:        %[[l5f:.+]] = load float, ptr %"src'", align 8
; CHECK-NEXT:   %[[a5f:.+]] = fadd fast float %[[l5f]], %{{.+}}
; CHECK-NEXT:   store float %[[a5f]], ptr %"src'", align 8
; CHECK-NEXT:   %[[g5d:.+]] = getelementptr inbounds{{( nuw)?}} i8, ptr %"src'", i64 8
; CHECK-NEXT:   %[[l5d:.+]] = load double, ptr %[[g5d]], align 8
; CHECK-NEXT:   %[[a5d:.+]] = fadd fast double %[[l5d]], %differeturn
; CHECK-NEXT:   store double %[[a5d]], ptr %[[g5d]], align 8
; CHECK-NEXT:   ret void
