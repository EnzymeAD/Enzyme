; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -S -enzyme-detect-readthrow=0 | FileCheck %s

; Forward-mode Hermitian and syr2k BLAS derivatives (real_fp scalars,
; imaginary-diagonal zeroing).

declare void @cblas_zherk(i32, i32, i32, i32, i32, double, ptr, i32, double, ptr, i32)
declare void @cblas_zher2k(i32, i32, i32, i32, i32, ptr, ptr, i32, ptr, i32, double, ptr, i32)
declare void @cblas_zher(i32, i32, i32, double, ptr, i32, ptr, i32)
declare void @cblas_zhemm(i32, i32, i32, i32, i32, ptr, ptr, i32, ptr, i32, ptr, ptr, i32)
declare void @cblas_dsyr2k(i32, i32, i32, i32, i32, double, ptr, i32, ptr, i32, double, ptr, i32)

declare void @__enzyme_fwddiff(...)

define void @f_zherk(i32 %layout, i32 %uplo, i32 %tr, i32 %n, i32 %k, double %al, ptr %A, i32 %lda, double %be, ptr %C, i32 %ldc) {
entry:
  call void @cblas_zherk(i32 %layout, i32 %uplo, i32 %tr, i32 %n, i32 %k, double %al, ptr %A, i32 %lda, double %be, ptr %C, i32 %ldc)
  ret void
}
define void @fwd_zherk(i32 %layout, i32 %uplo, i32 %tr, i32 %n, i32 %k, double %al, double %dal, ptr %A, ptr %dA, i32 %lda, double %be, double %dbe, ptr %C, ptr %dC, i32 %ldc) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_zherk, metadata !"enzyme_const", i32 %layout, metadata !"enzyme_const", i32 %uplo, metadata !"enzyme_const", i32 %tr, metadata !"enzyme_const", i32 %n, metadata !"enzyme_const", i32 %k, metadata !"enzyme_dup", double %al, double %dal, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", i32 %lda, metadata !"enzyme_dup", double %be, double %dbe, metadata !"enzyme_dup", ptr %C, ptr %dC, metadata !"enzyme_const", i32 %ldc)
  ret void
}

define void @f_zher(i32 %layout, i32 %uplo, i32 %n, double %al, ptr %x, i32 %incx, ptr %A, i32 %lda) {
entry:
  call void @cblas_zher(i32 %layout, i32 %uplo, i32 %n, double %al, ptr %x, i32 %incx, ptr %A, i32 %lda)
  ret void
}
define void @fwd_zher(i32 %layout, i32 %uplo, i32 %n, double %al, double %dal, ptr %x, ptr %dx, i32 %incx, ptr %A, ptr %dA, i32 %lda) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_zher, metadata !"enzyme_const", i32 %layout, metadata !"enzyme_const", i32 %uplo, metadata !"enzyme_const", i32 %n, metadata !"enzyme_dup", double %al, double %dal, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i32 %incx, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", i32 %lda)
  ret void
}

define void @f_dsyr2k(i32 %layout, i32 %uplo, i32 %tr, i32 %n, i32 %k, double %al, ptr %A, i32 %lda, ptr %B, i32 %ldb, double %be, ptr %C, i32 %ldc) {
entry:
  call void @cblas_dsyr2k(i32 %layout, i32 %uplo, i32 %tr, i32 %n, i32 %k, double %al, ptr %A, i32 %lda, ptr %B, i32 %ldb, double %be, ptr %C, i32 %ldc)
  ret void
}
define void @fwd_dsyr2k(i32 %layout, i32 %uplo, i32 %tr, i32 %n, i32 %k, double %al, double %dal, ptr %A, ptr %dA, i32 %lda, ptr %B, ptr %dB, i32 %ldb, double %be, double %dbe, ptr %C, ptr %dC, i32 %ldc) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_dsyr2k, metadata !"enzyme_const", i32 %layout, metadata !"enzyme_const", i32 %uplo, metadata !"enzyme_const", i32 %tr, metadata !"enzyme_const", i32 %n, metadata !"enzyme_const", i32 %k, metadata !"enzyme_dup", double %al, double %dal, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", i32 %lda, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", i32 %ldb, metadata !"enzyme_dup", double %be, double %dbe, metadata !"enzyme_dup", ptr %C, ptr %dC, metadata !"enzyme_const", i32 %ldc)
  ret void
}

; CHECK-LABEL: define internal void @fwddiffef_zherk(
; CHECK: call void @cblas_zher2k(i32 %layout, i32 %uplo, i32 %tr, i32 %n, i32 %k, ptr %byref.to.complex{{[^,]*}}, ptr %A, i32 %lda, ptr %"A'", i32 %lda, double %be, ptr %"C'", i32 %ldc)
; CHECK: call void @cblas_zherk(i32 %layout, i32 %uplo, i32 %tr, i32 %n, i32 %k, double %"al'", ptr %A, i32 %lda, double 1.000000e+00, ptr %"C'", i32 %ldc)
; CHECK: call void @cblas_zaxpy(
; CHECK: store double 0.000000e+00,
; CHECK: call void @cblas_zherk(i32 %layout, i32 %uplo, i32 %tr, i32 %n, i32 %k, double %al, ptr %A, i32 %lda, double %be, ptr %C, i32 %ldc)

; CHECK-LABEL: define internal void @fwddiffef_zher(
; CHECK: call void @cblas_zher2(i32 %layout, i32 %uplo, i32 %n, ptr %byref.to.complex{{[^,]*}}, ptr %x, i32 %incx, ptr %"x'", i32 %incx, ptr %"A'", i32 %lda)
; CHECK: call void @cblas_zher(i32 %layout, i32 %uplo, i32 %n, double %"al'", ptr %x, i32 %incx, ptr %"A'", i32 %lda)
; CHECK: store double 0.000000e+00,
; CHECK: call void @cblas_zher(i32 %layout, i32 %uplo, i32 %n, double %al, ptr %x, i32 %incx, ptr %A, i32 %lda)

; CHECK-LABEL: define internal void @fwddiffef_dsyr2k(
; CHECK: call void @cblas_dsyr2k(i32 %layout, i32 %uplo, i32 %tr, i32 %n, i32 %k, double %al, ptr %"A'", i32 %lda, ptr %B, i32 %ldb, double %be, ptr %"C'", i32 %ldc)
; CHECK: call void @cblas_dsyr2k(i32 %layout, i32 %uplo, i32 %tr, i32 %n, i32 %k, double %al, ptr %A, i32 %lda, ptr %"B'", i32 %ldb, double 1.000000e+00, ptr %"C'", i32 %ldc)
; CHECK: call void @cblas_dsyr2k(i32 %layout, i32 %uplo, i32 %tr, i32 %n, i32 %k, double %"al'", ptr %A, i32 %lda, ptr %B, i32 %ldb, double 1.000000e+00, ptr %"C'", i32 %ldc)
; CHECK: call void @cblas_daxpy(
; CHECK: call void @cblas_dsyr2k(i32 %layout, i32 %uplo, i32 %tr, i32 %n, i32 %k, double %al, ptr %A, i32 %lda, ptr %B, i32 %ldb, double %be, ptr %C, i32 %ldc)
