; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -enzyme-detect-readthrow=0 -S | FileCheck %s

declare void @cblas_dtrmv(i32, i32, i32, i32, i32, ptr, i32, ptr, i32)
declare void @cblas_dtrmm(i32, i32, i32, i32, i32, i32, i32, double, ptr, i32, ptr, i32)
declare void @cblas_dtrsm(i32, i32, i32, i32, i32, i32, i32, double, ptr, i32, ptr, i32)
declare i32 @cublasDgemv_v2(ptr, i32, i32, i32, ptr, ptr, i32, ptr, i32, ptr, ptr, i32)

declare void @__enzyme_autodiff(...)

; CblasNonUnit = 131, CblasUnit = 132, CblasLeft = 141, CblasRight = 142,
; CblasNoTrans = 111, CblasTrans = 112, CblasConjTrans = 113.
; CUBLAS_OP_N = 0, CUBLAS_OP_T = 1, CUBLAS_OP_C = 2.

define void @f_trmv_nonunit(ptr noalias %A, ptr noalias %x) {
entry:
  call void @cblas_dtrmv(i32 102, i32 121, i32 113, i32 131, i32 4, ptr %A, i32 4, ptr %x, i32 1)
  ret void
}

define void @df_trmv_nonunit(ptr %A, ptr %dA, ptr %x, ptr %dx) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_trmv_nonunit, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_dup", ptr %x, ptr %dx)
  ret void
}

define void @f_trmm_right_ow(ptr noalias %A, ptr noalias %B) {
entry:
  call void @cblas_dtrmm(i32 102, i32 142, i32 121, i32 111, i32 131, i32 5, i32 3, double 1.0, ptr %A, i32 6, ptr %B, i32 5)
  store double 0.0, ptr %A, align 8
  ret void
}

define void @df_trmm_right_ow(ptr %A, ptr %dA, ptr %B, ptr %dB) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_trmm_right_ow, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_dup", ptr %B, ptr %dB)
  ret void
}

define void @f_trsm_right_ow(ptr noalias %A, ptr noalias %B) {
entry:
  call void @cblas_dtrsm(i32 102, i32 142, i32 121, i32 111, i32 131, i32 5, i32 3, double 1.0, ptr %A, i32 6, ptr %B, i32 5)
  store double 0.0, ptr %A, align 8
  ret void
}

define void @df_trsm_right_ow(ptr %A, ptr %dA, ptr %B, ptr %dB) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_trsm_right_ow, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_dup", ptr %B, ptr %dB)
  ret void
}

define void @f_cublas_gemv_conjt(ptr %h, ptr noalias %alpha, ptr noalias %A, ptr noalias %x, ptr noalias %beta, ptr noalias %y) {
entry:
  %st = call i32 @cublasDgemv_v2(ptr %h, i32 2, i32 3, i32 4, ptr %alpha, ptr %A, i32 3, ptr %x, i32 1, ptr %beta, ptr %y, i32 1)
  ret void
}

define void @df_cublas_gemv_conjt(ptr %h, ptr %alpha, ptr %A, ptr %x, ptr %dx, ptr %beta, ptr %y, ptr %dy) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_cublas_gemv_conjt, metadata !"enzyme_const", ptr %h, metadata !"enzyme_const", ptr %alpha, metadata !"enzyme_const", ptr %A, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %beta, metadata !"enzyme_dup", ptr %y, ptr %dy)
  ret void
}

; CHECK-LABEL: define internal void @diffef_trmv_nonunit(
; CHECK: call void @cblas_daxpy(
; CblasConjTrans (113) transposes to CblasNoTrans (111).
; CHECK: call void @cblas_dtrmv(i32 102, i32 121, i32 111, i32 131, i32 4,

; CHECK-LABEL: define internal void @diffef_trmm_right_ow(
; is_diag_int(CblasNonUnit=131) = 0, so sub i32 %i, 0 (not 1).
; CHECK: sub i32 %{{.+}}, 0
; side_to_trans(CblasRight=142) = CblasTrans (112) as i32, and cached A uses ld = n = 3 (not m = 5).
; CHECK: call void @cblas_dgemv(i32 102, i32 112,
; CHECK: call void @cblas_dtrmm(i32 102, i32 142, i32 121, i32 112, i32 131, i32 5, i32 3, double 1.000000e+00, ptr %{{cache\.A|malloccall}}, i32 3,

; CHECK-LABEL: define internal void @diffef_trsm_right_ow(
; Cached A uses ld = n = 3 (not m = 5) for CblasRight.
; CHECK: call void @cblas_dtrsm(i32 102, i32 142, i32 121, i32 112, i32 131, i32 5, i32 3, double 1.000000e+00, ptr %{{cache\.A|malloccall}}, i32 3,

; CHECK-LABEL: define internal void @diffef_cublas_gemv_conjt(
; CUBLAS_OP_C (2) transposes to CUBLAS_OP_N (0), not 42.
; CHECK: call {{.*}}@cublasDgemv_v2(ptr %h, i32 0, i32 3, i32 4,
