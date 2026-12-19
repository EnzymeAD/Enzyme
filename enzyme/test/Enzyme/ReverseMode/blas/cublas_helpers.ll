; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -S | FileCheck %s

declare i32 @cublasDsymm_v2(ptr, i32, i32, i32, i32, ptr, ptr, i32, ptr, i32, ptr, ptr, i32)
declare i32 @cublasDsyrk_v2(ptr, i32, i32, i32, i32, ptr, ptr, i32, ptr, ptr, i32)
declare i32 @cublasDlacpy(ptr, i32, i32, i32, ptr, i32, ptr, i32)
declare void @cublas_dgemm(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, i32, i32)
declare void @cublas_dgemv(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, i32)
declare void @__enzyme_autodiff(...)

define i32 @f_symm(ptr %h, i32 %s, i32 %u, i32 %m, i32 %n, ptr %al, ptr %A, i32 %lda, ptr %B, i32 %ldb, ptr %be, ptr %C, i32 %ldc) {
entry:
  %r = call i32 @cublasDsymm_v2(ptr %h, i32 %s, i32 %u, i32 %m, i32 %n, ptr %al, ptr %A, i32 %lda, ptr %B, i32 %ldb, ptr %be, ptr %C, i32 %ldc)
  ret i32 %r
}

define void @symm_c(ptr %h, i32 %s, i32 %u, i32 %m, i32 %n, ptr %al, ptr %A, i32 %lda, ptr %B, i32 %ldb, ptr %be, ptr %C, ptr %dC, i32 %ldc) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_symm, metadata !"enzyme_const", ptr %h, i32 %s, i32 %u, i32 %m, i32 %n, metadata !"enzyme_const", ptr %al, metadata !"enzyme_const", ptr %A, i32 %lda, metadata !"enzyme_const", ptr %B, i32 %ldb, metadata !"enzyme_const", ptr %be, metadata !"enzyme_dup", ptr %C, ptr %dC, i32 %ldc)
  ret void
}

define i32 @f_syrk(ptr %h, i32 %u, i32 %t, i32 %n, i32 %k, ptr %al, ptr %A, i32 %lda, ptr %be, ptr %C, i32 %ldc) {
entry:
  %r = call i32 @cublasDsyrk_v2(ptr %h, i32 %u, i32 %t, i32 %n, i32 %k, ptr %al, ptr %A, i32 %lda, ptr %be, ptr %C, i32 %ldc)
  ret i32 %r
}

define void @syrk_c(ptr %h, i32 %u, i32 %t, i32 %n, i32 %k, ptr %al, ptr %A, i32 %lda, ptr %be, ptr %C, ptr %dC, i32 %ldc) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_syrk, metadata !"enzyme_const", ptr %h, i32 %u, i32 %t, i32 %n, i32 %k, metadata !"enzyme_const", ptr %al, metadata !"enzyme_const", ptr %A, i32 %lda, metadata !"enzyme_const", ptr %be, metadata !"enzyme_dup", ptr %C, ptr %dC, i32 %ldc)
  ret void
}

define void @syrk_ac(ptr %h, i32 %u, i32 %t, i32 %n, i32 %k, ptr %al, ptr %A, ptr %dA, i32 %lda, ptr %be, ptr %C, ptr %dC, i32 %ldc) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_syrk, metadata !"enzyme_const", ptr %h, i32 %u, i32 %t, i32 %n, i32 %k, metadata !"enzyme_const", ptr %al, metadata !"enzyme_dup", ptr %A, ptr %dA, i32 %lda, metadata !"enzyme_const", ptr %be, metadata !"enzyme_dup", ptr %C, ptr %dC, i32 %ldc)
  ret void
}

define i32 @f_lacpy(ptr %h, i32 %u, i32 %m, i32 %n, ptr %A, i32 %lda, ptr %B, i32 %ldb) {
entry:
  %r = call i32 @cublasDlacpy(ptr %h, i32 %u, i32 %m, i32 %n, ptr %A, i32 %lda, ptr %B, i32 %ldb)
  ret i32 %r
}

define void @lacpy_b(ptr %h, i32 %u, i32 %m, i32 %n, ptr %A, i32 %lda, ptr %B, ptr %dB, i32 %ldb) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_lacpy, metadata !"enzyme_const", ptr %h, i32 %u, i32 %m, i32 %n, metadata !"enzyme_const", ptr %A, i32 %lda, metadata !"enzyme_dup", ptr %B, ptr %dB, i32 %ldb)
  ret void
}

define void @f_cublas_f_gemm(ptr %h, ptr %ta, ptr %tb, ptr %m, ptr %n, ptr %k, ptr %al, ptr %A, ptr %lda, ptr %B, ptr %ldb, ptr %be, ptr %C, ptr %ldc) {
entry:
  call void @cublas_dgemm(ptr %h, ptr %ta, ptr %tb, ptr %m, ptr %n, ptr %k, ptr %al, ptr %A, ptr %lda, ptr %B, ptr %ldb, ptr %be, ptr %C, ptr %ldc, i32 1, i32 1)
  ret void
}

define void @cublas_f_gemm_c(ptr %h, ptr %ta, ptr %tb, ptr %m, ptr %n, ptr %k, ptr %al, ptr %A, ptr %lda, ptr %B, ptr %ldb, ptr %be, ptr %C, ptr %dC, ptr %ldc) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_cublas_f_gemm, metadata !"enzyme_const", ptr %h, metadata !"enzyme_const", ptr %ta, metadata !"enzyme_const", ptr %tb, metadata !"enzyme_const", ptr %m, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %k, metadata !"enzyme_const", ptr %al, metadata !"enzyme_const", ptr %A, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %B, metadata !"enzyme_const", ptr %ldb, metadata !"enzyme_const", ptr %be, metadata !"enzyme_dup", ptr %C, ptr %dC, metadata !"enzyme_const", ptr %ldc)
  ret void
}

define void @f_cublas_f_gemv(ptr %h, ptr %t, ptr %m, ptr %n, ptr %al, ptr %A, ptr %lda, ptr %x, ptr %incx, ptr %be, ptr %y, ptr %incy) {
entry:
  call void @cublas_dgemv(ptr %h, ptr %t, ptr %m, ptr %n, ptr %al, ptr %A, ptr %lda, ptr %x, ptr %incx, ptr %be, ptr %y, ptr %incy, i32 1)
  ret void
}

define void @cublas_f_gemv_y(ptr %h, ptr %t, ptr %m, ptr %n, ptr %al, ptr %A, ptr %lda, ptr %x, ptr %incx, ptr %be, ptr %y, ptr %dy, ptr %incy) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_cublas_f_gemv, metadata !"enzyme_const", ptr %h, metadata !"enzyme_const", ptr %t, metadata !"enzyme_const", ptr %m, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %al, metadata !"enzyme_const", ptr %A, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %x, metadata !"enzyme_const", ptr %incx, metadata !"enzyme_const", ptr %be, metadata !"enzyme_dup", ptr %y, ptr %dy, metadata !"enzyme_const", ptr %incy)
  ret void
}

; CHECK-LABEL: define internal void @diffef_symm(
; CHECK-NOT: llvm.memset
; CHECK: call void @cublasDgeam(ptr %h, i32 0, i32 0, i32 %m, i32 %n, ptr %byref.fp.zero.i, ptr %"C'", i32 %ldc, ptr %be, ptr %"C'", i32 %ldc, ptr %"C'", i32 %ldc)
; CHECK: ret void

; CHECK-LABEL: define internal void @diffef_syrk(
; CHECK-NOT: llvm.memset
; CHECK-NOT: cublasDscal
; CHECK: call void @cublasDgeam(ptr %h, i32 0, i32 0, i32 %len.i, i32 1, ptr %byref.fp.zero.i, ptr %{{.+}}, i32 %len.i, ptr %be, ptr %{{.+}}, i32 %len.i, ptr %{{.+}}, i32 %len.i)
; CHECK: ret void

; CHECK-LABEL: define internal void @diffef_syrk.1(
; CHECK-NOT: llvm.memset
; CHECK: %[[syrk_side:.+]] = select i1 %{{.+}}, i32 0, i32 1
; CHECK-NEXT: %[[syrk_m:.+]] = select i1 %{{.+}}, i32 %n, i32 %k
; CHECK-NEXT: %[[syrk_n:.+]] = select i1 %{{.+}}, i32 %k, i32 %n
; CHECK-NEXT: %[[syrk_dinc:.+]] = add i32 %ldc, 1
; CHECK: call void @cublasDscal_v2(ptr %h, i32 %n, ptr %byref.fp.two.i, ptr %"C'", i32 %[[syrk_dinc]])
; CHECK-NEXT: call i32 @cublasDsymm_v2(ptr %h, i32 %[[syrk_side]], i32 %u, i32 %[[syrk_m]], i32 %[[syrk_n]], ptr %al, ptr %"C'", i32 %ldc, ptr %A, i32 %lda, ptr %byref.fp.one.i, ptr %"A'", i32 %lda)
; CHECK-NEXT: call void @cublasDscal_v2(ptr %h, i32 %n, ptr %byref.fp.half.i, ptr %"C'", i32 %[[syrk_dinc]])
; CHECK: ret void

; CHECK-LABEL: define internal void @diffef_lacpy(
; CHECK-NOT: llvm.memset
; CHECK: zero.full.i:
; CHECK-NEXT: call void @cublasDgeam(ptr %h, i32 0, i32 0, i32 %m, i32 %n, ptr %byref.fp.zero.i, ptr %"B'", i32 %ldb, ptr %byref.fp.zero.i, ptr %"B'", i32 %ldb, ptr %"B'", i32 %ldb)
; CHECK: zero.i:
; CHECK: call void @cublasDgeam(ptr %h, i32 0, i32 0, i32 %len.i, i32 1, ptr %byref.fp.zero.i, ptr %{{.+}}, i32 %len.i, ptr %byref.fp.zero.i, ptr %{{.+}}, i32 %len.i, ptr %{{.+}}, i32 %len.i)
; CHECK: ret void

; CHECK-LABEL: define internal void @diffef_cublas_f_gemm(
; CHECK-NOT: llvm.memset
; CHECK: call void @cublas_dgeam(ptr %h, ptr %byref.trans.N.i, ptr %byref.trans.N.i, ptr %m, ptr %n, ptr %byref.fp.zero.i, ptr %"C'", ptr %ldc, ptr %be, ptr %"C'", ptr %ldc, ptr %"C'", ptr %ldc, i32 1, i32 1)
; CHECK: ret void

; CHECK-LABEL: define internal void @diffef_cublas_f_gemv(
; CHECK-NOT: llvm.memset
; CHECK: call void @cublas_dscal(ptr %h, ptr %{{.+}}, ptr %be, ptr %"y'", ptr %byref.abs.inc.i)
; CHECK: ret void
