; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -S | FileCheck %s

declare i32 @cublasDsyrk_v2(ptr, i32, i32, i32, i32, ptr, ptr, i32, ptr, ptr, i32)
declare i32 @cublasZsyrk_v2(ptr, i32, i32, i32, i32, ptr, ptr, i32, ptr, ptr, i32)
declare i32 @cublasDlacpy(ptr, i32, i32, i32, ptr, i32, ptr, i32)
declare void @cublas_dgemm(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, i32, i32)
declare void @cublas_dsyrk(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, i32, i32)
declare void @__enzyme_fwddiff(...)

define i32 @f_syrk(ptr %h, i32 %u, i32 %t, i32 %n, i32 %k, ptr %al, ptr %A, i32 %lda, ptr %be, ptr %C, i32 %ldc) {
entry:
  %r = call i32 @cublasDsyrk_v2(ptr %h, i32 %u, i32 %t, i32 %n, i32 %k, ptr %al, ptr %A, i32 %lda, ptr %be, ptr %C, i32 %ldc)
  ret i32 %r
}

define void @syrk_beta_c(ptr %h, i32 %u, i32 %t, i32 %n, i32 %k, ptr %al, ptr %A, i32 %lda, ptr %be, ptr %dbe, ptr %C, ptr %dC, i32 %ldc) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_syrk, metadata !"enzyme_const", ptr %h, i32 %u, i32 %t, i32 %n, i32 %k, metadata !"enzyme_const", ptr %al, metadata !"enzyme_const", ptr %A, i32 %lda, metadata !"enzyme_dup", ptr %be, ptr %dbe, metadata !"enzyme_dup", ptr %C, ptr %dC, i32 %ldc)
  ret void
}

define void @syrk_c_only(ptr %h, i32 %u, i32 %t, i32 %n, i32 %k, ptr %al, ptr %A, i32 %lda, ptr %be, ptr %C, ptr %dC, i32 %ldc) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_syrk, metadata !"enzyme_const", ptr %h, i32 %u, i32 %t, i32 %n, i32 %k, metadata !"enzyme_const", ptr %al, metadata !"enzyme_const", ptr %A, i32 %lda, metadata !"enzyme_const", ptr %be, metadata !"enzyme_dup", ptr %C, ptr %dC, i32 %ldc)
  ret void
}

define i32 @f_zsyrk(ptr %h, i32 %u, i32 %t, i32 %n, i32 %k, ptr %al, ptr %A, i32 %lda, ptr %be, ptr %C, i32 %ldc) {
entry:
  %r = call i32 @cublasZsyrk_v2(ptr %h, i32 %u, i32 %t, i32 %n, i32 %k, ptr %al, ptr %A, i32 %lda, ptr %be, ptr %C, i32 %ldc)
  ret i32 %r
}

define void @zsyrk_beta_c(ptr %h, i32 %u, i32 %t, i32 %n, i32 %k, ptr %al, ptr %A, i32 %lda, ptr %be, ptr %dbe, ptr %C, ptr %dC, i32 %ldc) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_zsyrk, metadata !"enzyme_const", ptr %h, i32 %u, i32 %t, i32 %n, i32 %k, metadata !"enzyme_const", ptr %al, metadata !"enzyme_const", ptr %A, i32 %lda, metadata !"enzyme_dup", ptr %be, ptr %dbe, metadata !"enzyme_dup", ptr %C, ptr %dC, i32 %ldc)
  ret void
}

define i32 @f_lacpy(ptr %h, i32 %u, i32 %m, i32 %n, ptr %A, i32 %lda, ptr %B, i32 %ldb) {
entry:
  %r = call i32 @cublasDlacpy(ptr %h, i32 %u, i32 %m, i32 %n, ptr %A, i32 %lda, ptr %B, i32 %ldb)
  ret i32 %r
}

define void @lacpy_b_only(ptr %h, i32 %u, i32 %m, i32 %n, ptr %A, i32 %lda, ptr %B, ptr %dB, i32 %ldb) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_lacpy, metadata !"enzyme_const", ptr %h, i32 %u, i32 %m, i32 %n, metadata !"enzyme_const", ptr %A, i32 %lda, metadata !"enzyme_dup", ptr %B, ptr %dB, i32 %ldb)
  ret void
}

define void @f_cublas_f_gemm(ptr %h, ptr %ta, ptr %tb, ptr %m, ptr %n, ptr %k, ptr %al, ptr %A, ptr %lda, ptr %B, ptr %ldb, ptr %be, ptr %C, ptr %ldc) {
entry:
  call void @cublas_dgemm(ptr %h, ptr %ta, ptr %tb, ptr %m, ptr %n, ptr %k, ptr %al, ptr %A, ptr %lda, ptr %B, ptr %ldb, ptr %be, ptr %C, ptr %ldc, i32 1, i32 1)
  ret void
}

define void @cublas_f_gemm_c(ptr %h, ptr %ta, ptr %tb, ptr %m, ptr %n, ptr %k, ptr %al, ptr %A, ptr %lda, ptr %B, ptr %ldb, ptr %be, ptr %C, ptr %dC, ptr %ldc) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_cublas_f_gemm, metadata !"enzyme_const", ptr %h, metadata !"enzyme_const", ptr %ta, metadata !"enzyme_const", ptr %tb, metadata !"enzyme_const", ptr %m, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %k, metadata !"enzyme_const", ptr %al, metadata !"enzyme_const", ptr %A, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %B, metadata !"enzyme_const", ptr %ldb, metadata !"enzyme_const", ptr %be, metadata !"enzyme_dup", ptr %C, ptr %dC, metadata !"enzyme_const", ptr %ldc)
  ret void
}

define void @f_cublas_f_syrk(ptr %h, ptr %u, ptr %t, ptr %n, ptr %k, ptr %al, ptr %A, ptr %lda, ptr %be, ptr %C, ptr %ldc) {
entry:
  call void @cublas_dsyrk(ptr %h, ptr %u, ptr %t, ptr %n, ptr %k, ptr %al, ptr %A, ptr %lda, ptr %be, ptr %C, ptr %ldc, i32 1, i32 1)
  ret void
}

define void @cublas_f_syrk_c(ptr %h, ptr %u, ptr %t, ptr %n, ptr %k, ptr %al, ptr %A, ptr %lda, ptr %be, ptr %C, ptr %dC, ptr %ldc) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_cublas_f_syrk, metadata !"enzyme_const", ptr %h, metadata !"enzyme_const", ptr %u, metadata !"enzyme_const", ptr %t, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %k, metadata !"enzyme_const", ptr %al, metadata !"enzyme_const", ptr %A, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %be, metadata !"enzyme_dup", ptr %C, ptr %dC, metadata !"enzyme_const", ptr %ldc)
  ret void
}

; CHECK-LABEL: define void @syrk_beta_c(
; CHECK: call void @[[SYRK_BC:fwddiffef_syrk[^ (]*]](
; CHECK-LABEL: define void @syrk_c_only(
; CHECK: call void @[[SYRK_C:fwddiffef_syrk[^ (]*]](
; CHECK-LABEL: define void @zsyrk_beta_c(
; CHECK: call void @[[ZSYRK_BC:fwddiffef_zsyrk[^ (]*]](
; CHECK-LABEL: define void @lacpy_b_only(
; CHECK: call void @[[LACPY_B:fwddiffef_lacpy[^ (]*]](
; CHECK-LABEL: define void @cublas_f_gemm_c(
; CHECK: call void @[[FGEMM_C:fwddiffef_cublas_f_gemm[^ (]*]](
; CHECK-LABEL: define void @cublas_f_syrk_c(
; CHECK: call void @[[FSYRK_C:fwddiffef_cublas_f_syrk[^ (]*]](

; syrk active beta + C: fused cublasDgeam per column (no scal, no axpy, no host memset).
; CHECK: define internal void @[[SYRK_BC]](
; CHECK-NOT: llvm.memset
; CHECK-NOT: cublasDscal
; CHECK-NOT: cublasDaxpy
; CHECK: call void @cublasDgeam(ptr %h, i32 0, i32 0, i32 %len.i, i32 1, ptr %"be'", ptr %{{.+}}, i32 %len.i, ptr %be, ptr %{{.+}}, i32 %len.i, ptr %{{.+}}, i32 %len.i)
; CHECK: call i32 @cublasDsyrk_v2(
; CHECK-NEXT: ret void

; syrk active C only: cublasDgeam with alpha=0 per column (NaN-safe for beta=0, no host memset).
; CHECK: define internal void @[[SYRK_C]](
; CHECK-NOT: llvm.memset
; CHECK-NOT: cublasDscal
; CHECK: call void @cublasDgeam(ptr %h, i32 0, i32 0, i32 %len.i, i32 1, ptr %byref.fp.zero.i, ptr %{{.+}}, i32 %len.i, ptr %be, ptr %{{.+}}, i32 %len.i, ptr %{{.+}}, i32 %len.i)
; CHECK: call i32 @cublasDsyrk_v2(
; CHECK-NEXT: ret void

; complex zsyrk active beta + C: fused cublasZgeam per column.
; CHECK: define internal void @[[ZSYRK_BC]](
; CHECK-NOT: llvm.memset
; CHECK-NOT: cublasZscal
; CHECK-NOT: cublasZaxpy
; CHECK: call void @cublasZgeam(ptr %h, i32 0, i32 0, i32 %len.i, i32 1, ptr %"be'", ptr %{{.+}}, i32 %len.i, ptr %be, ptr %{{.+}}, i32 %len.i, ptr %{{.+}}, i32 %len.i)
; CHECK: call i32 @cublasZsyrk_v2(
; CHECK-NEXT: ret void

; cublasDlacpy with constant A and active B: MatZero clears via cublasDgeam (full or triangular), never host memset.
; CHECK: define internal void @[[LACPY_B]](
; CHECK-NOT: llvm.memset
; CHECK: zero.full.i:
; CHECK-NEXT: call void @cublasDgeam(ptr %h, i32 0, i32 0, i32 %m, i32 %n, ptr %byref.fp.zero.i, ptr %"B'", i32 %ldb, ptr %byref.fp.zero.i, ptr %"B'", i32 %ldb, ptr %"B'", i32 %ldb)
; CHECK: zero.i:
; CHECK: call void @cublasDgeam(ptr %h, i32 0, i32 0, i32 %len.i, i32 1, ptr %byref.fp.zero.i, ptr %{{.+}}, i32 %len.i, ptr %byref.fp.zero.i, ptr %{{.+}}, i32 %len.i, ptr %{{.+}}, i32 %len.i)
; CHECK: call i32 @cublasDlacpy(
; CHECK-NEXT: ret void

; Fortran cublas_dgemm: uses cublas_dgeam on device, never host memset.
; CHECK: define internal void @[[FGEMM_C]](
; CHECK-NOT: llvm.memset
; CHECK: call void @cublas_dgeam(ptr %h, ptr %byref.trans.N.i, ptr %byref.trans.N.i, ptr %m, ptr %n, ptr %byref.fp.zero.i, ptr %"C'", ptr %ldc, ptr %be, ptr %"C'", ptr %ldc, ptr %"C'", ptr %ldc, i32 1, i32 1)
; CHECK: call void @cublas_dgemm(
; CHECK-NEXT: ret void

; Fortran cublas_dsyrk: uses cublas_dgeam per column on device, never host memset.
; CHECK: define internal void @[[FSYRK_C]](
; CHECK-NOT: llvm.memset
; CHECK: call void @cublas_dgeam(ptr %h, ptr %byref.trans.N.i, ptr %byref.trans.N.i, ptr %byref.len.i, ptr %byref.one.i, ptr %byref.fp.zero.i, ptr %{{.+}}, ptr %byref.len.i, ptr %be, ptr %{{.+}}, ptr %byref.len.i, ptr %{{.+}}, ptr %byref.len.i, i32 1, i32 1)
; CHECK: call void @cublas_dsyrk(
; CHECK-NEXT: ret void
