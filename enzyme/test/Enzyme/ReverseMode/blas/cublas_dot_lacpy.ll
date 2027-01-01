; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -S | FileCheck %s

; Verifies:
; 1. cublasDlacpy reverse with both A and B active uses callLacpyRev (cuBLAS
;    geam/axpy on device, no host pointer dereference).
; 2. Fortran-style cublas_ddot and cublas_dnrm2 (without _v2 return pointer)
;    differentiate and attribute cleanly without out-of-range parameter access.

declare i32 @cublasDlacpy(ptr, i32, i32, i32, ptr, i32, ptr, i32)
declare double @cublas_ddot(ptr, ptr, ptr, ptr, ptr, ptr)
declare double @cublas_dnrm2(ptr, ptr, ptr, ptr)
declare void @__enzyme_autodiff(...)

define i32 @f_lacpy(ptr %h, i32 %u, i32 %m, i32 %n, ptr %A, i32 %lda, ptr %B, i32 %ldb) {
entry:
  %r = call i32 @cublasDlacpy(ptr %h, i32 %u, i32 %m, i32 %n, ptr %A, i32 %lda, ptr %B, i32 %ldb)
  ret i32 %r
}

define void @active_lacpy(ptr %h, i32 %u, i32 %m, i32 %n, ptr %A, ptr %dA, i32 %lda, ptr %B, ptr %dB, i32 %ldb) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_lacpy, metadata !"enzyme_const", ptr %h, i32 %u, i32 %m, i32 %n, metadata !"enzyme_dup", ptr %A, ptr %dA, i32 %lda, metadata !"enzyme_dup", ptr %B, ptr %dB, i32 %ldb)
  ret void
}

define double @f_cublas_ddot(ptr %h, ptr %n, ptr %x, ptr %incx, ptr %y, ptr %incy) {
entry:
  %r = call double @cublas_ddot(ptr %h, ptr %n, ptr %x, ptr %incx, ptr %y, ptr %incy)
  ret double %r
}

define void @active_cublas_ddot(ptr %h, ptr %n, ptr %x, ptr %dx, ptr %incx, ptr %y, ptr %dy, ptr %incy) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_cublas_ddot, metadata !"enzyme_const", ptr %h, metadata !"enzyme_const", ptr %n, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %incx, metadata !"enzyme_dup", ptr %y, ptr %dy, metadata !"enzyme_const", ptr %incy)
  ret void
}

define double @f_cublas_dnrm2(ptr %h, ptr %n, ptr %x, ptr %incx) {
entry:
  %r = call double @cublas_dnrm2(ptr %h, ptr %n, ptr %x, ptr %incx)
  ret double %r
}

define void @active_cublas_dnrm2(ptr %h, ptr %n, ptr %x, ptr %dx, ptr %incx) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_cublas_dnrm2, metadata !"enzyme_const", ptr %h, metadata !"enzyme_const", ptr %n, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %incx)
  ret void
}

; CHECK-LABEL: define internal void @diffef_lacpy(
; CHECK-NOT: @__enzyme_dmemcpy
; CHECK: call i32 @cublasDlacpy(
; CHECK: call void @cublasDgeam(ptr %h, i32 0, i32 0, i32 %m, i32 %n,
; CHECK: call void @cublasDgeam(ptr %h, i32 0, i32 0, i32 %m, i32 %n,
; CHECK: call void @cublasDaxpy(ptr %h,
; CHECK: call void @cublasDgeam(ptr %h, i32 0, i32 0,
; CHECK: ret void

; CHECK: ; Function Attrs: {{.*(inaccessiblemem_or_argmemonly.*mustprogress nofree norecurse nounwind willreturn|mustprogress nofree norecurse nounwind willreturn.*memory\(argmem: readwrite, inaccessiblemem: readwrite\))}}
; CHECK-NEXT: define internal void @__enzyme_lacpy_rev_cublasD_p0_i32_i32_i32_p0_i32_p0_i32(ptr %{{[0-9]+}}, i32 %{{[0-9]+}}, i32 %{{[0-9]+}}, i32 %{{[0-9]+}}, ptr noalias {{(nocapture|captures\(none\))}} %{{[0-9]+}}, i32 %{{[0-9]+}}, ptr noalias {{(nocapture|captures\(none\))}} %{{[0-9]+}}, i32 %{{[0-9]+}})

; CHECK-LABEL: define internal void @diffef_cublas_ddot(
; CHECK: call void @cublas_daxpy(ptr %h, ptr %n,
; CHECK: call void @cublas_daxpy(ptr %h, ptr %n,
; CHECK: ret void

; CHECK-LABEL: define internal void @diffef_cublas_dnrm2(
; CHECK: %r = call double @cublas_dnrm2(ptr %h, ptr %n, ptr %x, ptr %incx)
; CHECK: invertentry:
; CHECK-NOT: @cublas_dnrm2(
; CHECK: call void @cublas_daxpy(ptr %h, ptr %n,
; CHECK: ret void
