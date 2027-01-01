; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -S | FileCheck %s
; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -enzyme-lapack-copy=1 -S | FileCheck %s

; Verifies that cuBLAS argument caches (vector, packed matrix, and dense matrix,
; under both C and Fortran cuBLAS ABIs) are allocated with cudaMalloc, copied on
; the device via cublas?copy / cublas?geam (never host loops, llvm.memcpy, or
; nonexistent cublas?lacpy), and freed with cudaFree.

declare i32 @cublasDscal_v2(ptr, i32, ptr, ptr, i32)
declare i32 @cublasDspmv_v2(ptr, i32, i32, ptr, ptr, ptr, i32, ptr, ptr, i32)
declare i32 @cublasDgemv_v2(ptr, i32, i32, i32, ptr, ptr, i32, ptr, i32, ptr, ptr, i32)
declare void @cublas_dgemv(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, i32)
declare void @__enzyme_autodiff(...)

define void @f_scal(ptr %h, i32 %n, ptr %al, ptr %x, i32 %incx) {
entry:
  %r = call i32 @cublasDscal_v2(ptr %h, i32 %n, ptr %al, ptr %x, i32 %incx)
  ret void
}
define void @rev_scal(ptr %h, i32 %n, ptr %al, ptr %dal, ptr %x, ptr %dx, i32 %incx) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_scal, metadata !"enzyme_const", ptr %h, i32 %n, metadata !"enzyme_dup", ptr %al, ptr %dal, metadata !"enzyme_dup", ptr %x, ptr %dx, i32 %incx)
  ret void
}

define void @f_spmv_ow(ptr %h, i32 %u, i32 %n, ptr %al, ptr %ap, ptr %x, i32 %incx, ptr %be, ptr %y, i32 %incy) {
entry:
  %r = call i32 @cublasDspmv_v2(ptr %h, i32 %u, i32 %n, ptr %al, ptr %ap, ptr %x, i32 %incx, ptr %be, ptr %y, i32 %incy)
  store double 0.0, ptr %ap, align 8
  ret void
}
define void @rev_spmv_ow(ptr %h, i32 %u, i32 %n, ptr %al, ptr %ap, ptr %x, ptr %dx, i32 %incx, ptr %be, ptr %y, ptr %dy, i32 %incy) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_spmv_ow, metadata !"enzyme_const", ptr %h, i32 %u, i32 %n, metadata !"enzyme_const", ptr %al, metadata !"enzyme_const", ptr %ap, metadata !"enzyme_dup", ptr %x, ptr %dx, i32 %incx, metadata !"enzyme_const", ptr %be, metadata !"enzyme_dup", ptr %y, ptr %dy, i32 %incy)
  ret void
}

define void @f_gemv_ow(ptr %h, i32 %t, i32 %m, i32 %n, ptr %al, ptr %A, i32 %lda, ptr %x, i32 %incx, ptr %be, ptr %y, i32 %incy) {
entry:
  %r = call i32 @cublasDgemv_v2(ptr %h, i32 %t, i32 %m, i32 %n, ptr %al, ptr %A, i32 %lda, ptr %x, i32 %incx, ptr %be, ptr %y, i32 %incy)
  store double 0.0, ptr %A, align 8
  ret void
}
define void @rev_gemv_ow(ptr %h, i32 %t, i32 %m, i32 %n, ptr %al, ptr %A, i32 %lda, ptr %x, ptr %dx, i32 %incx, ptr %be, ptr %y, ptr %dy, i32 %incy) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_gemv_ow, metadata !"enzyme_const", ptr %h, i32 %t, i32 %m, i32 %n, metadata !"enzyme_const", ptr %al, metadata !"enzyme_const", ptr %A, i32 %lda, metadata !"enzyme_dup", ptr %x, ptr %dx, i32 %incx, metadata !"enzyme_const", ptr %be, metadata !"enzyme_dup", ptr %y, ptr %dy, i32 %incy)
  ret void
}

define void @f_fortran_gemv_ow(ptr %h, ptr %t, ptr %m, ptr %n, ptr %al, ptr %A, ptr %lda, ptr %x, ptr %incx, ptr %be, ptr %y, ptr %incy) {
entry:
  call void @cublas_dgemv(ptr %h, ptr %t, ptr %m, ptr %n, ptr %al, ptr %A, ptr %lda, ptr %x, ptr %incx, ptr %be, ptr %y, ptr %incy, i32 1)
  store double 0.0, ptr %A, align 8
  store double 0.0, ptr %x, align 8
  ret void
}
define void @rev_fortran_gemv_ow(ptr %h, ptr %t, ptr %m, ptr %n, ptr %al, ptr %A, ptr %dA, ptr %lda, ptr %x, ptr %dx, ptr %incx, ptr %be, ptr %y, ptr %dy, ptr %incy) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_fortran_gemv_ow, metadata !"enzyme_const", ptr %h, metadata !"enzyme_const", ptr %t, metadata !"enzyme_const", ptr %m, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %al, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %incx, metadata !"enzyme_const", ptr %be, metadata !"enzyme_dup", ptr %y, ptr %dy, metadata !"enzyme_const", ptr %incy)
  ret void
}

; CHECK-LABEL: define internal void @diffef_scal(
; CHECK-NOT: @malloc
; CHECK: call i32 @cudaMalloc(ptr %[[SCAL_SLOT:.+]], i64 %{{.+}})
; CHECK-NEXT: %[[SCAL_CACHE:.+]] = load ptr, ptr %[[SCAL_SLOT]]
; CHECK: call i32 @cublasDcopy_v2(ptr %h, i32 %n, ptr %x, i32 %incx, ptr %[[SCAL_CACHE]], i32 1)
; CHECK: call i32 @cudaFree(ptr %[[SCAL_CACHE]])
; CHECK-NOT: @free
; CHECK: ret void

; CHECK-LABEL: define internal noalias ptr @__enzyme_cudaMalloc_64(
; CHECK: call i32 @cudaMalloc(ptr %slot, i64 %{{.+}})
; CHECK-NEXT: %ptr = load ptr, ptr %slot
; CHECK-NEXT: ret ptr %ptr

; CHECK-LABEL: define internal void @diffef_spmv_ow(
; CHECK-NOT: @malloc
; CHECK-NOT: llvm.memcpy
; CHECK: call i32 @cudaMalloc(ptr %[[SPMV_SLOT:.+]], i64 %{{.+}})
; CHECK-NEXT: %[[SPMV_CACHE:.+]] = load ptr, ptr %[[SPMV_SLOT]]
; CHECK: call i32 @cublasDcopy_v2(ptr %h, i32 %{{.+}}, ptr %ap, i32 1, ptr %[[SPMV_CACHE]], i32 1)
; CHECK: call i32 @cudaFree(ptr %[[SPMV_CACHE]])
; CHECK-NOT: @free
; CHECK: ret void

; CHECK-LABEL: define internal void @diffef_gemv_ow(
; CHECK-NOT: @malloc
; CHECK-NOT: @cublasDlacpy
; CHECK-NOT: @__enzyme_memcpy
; CHECK: call i32 @cudaMalloc(ptr %[[GEMV_SLOT:.+]], i64 %{{.+}})
; CHECK-NEXT: %[[GEMV_CACHE:.+]] = load ptr, ptr %[[GEMV_SLOT]]
; CHECK: call void @cublasDgeam(ptr %h, i32 0, i32 0, i32 %m, i32 %n, ptr %byref.cache.one, ptr %A, i32 %lda, ptr %byref.cache.zero, ptr %[[GEMV_CACHE]], i32 %m, ptr %[[GEMV_CACHE]], i32 %m)
; CHECK: call i32 @cudaFree(ptr %[[GEMV_CACHE]])
; CHECK-NOT: @free
; CHECK: ret void

; CHECK-LABEL: define internal void @diffef_fortran_gemv_ow(
; CHECK-NOT: @malloc
; CHECK-NOT: @cublas_dlacpy
; CHECK-NOT: @__enzyme_memcpy
; CHECK: call i32 @cudaMalloc(ptr %[[FGEMV_A_SLOT:.+]], i64 %{{.+}})
; CHECK-NEXT: %[[FGEMV_A:.+]] = load ptr, ptr %[[FGEMV_A_SLOT]]
; CHECK: call void @cublas_dgeam(ptr %h, ptr %byref.trans.N.i, ptr %byref.trans.N.i, ptr %m, ptr %n, ptr %byref.cache.one, ptr %A, ptr %lda, ptr %byref.cache.zero, ptr %[[FGEMV_A]], ptr %m, ptr %[[FGEMV_A]], ptr %m, i32 1, i32 1)
; CHECK: call i32 @cudaMalloc(ptr %[[FGEMV_X_SLOT:.+]], i64 %{{.+}})
; CHECK-NEXT: %[[FGEMV_X:.+]] = load ptr, ptr %[[FGEMV_X_SLOT]]
; CHECK: call void @cublas_dcopy(ptr %h, ptr %{{.+}}, ptr %x, ptr %incx, ptr %[[FGEMV_X]], ptr %{{.+}})
; CHECK: call i32 @cudaFree(ptr %[[FGEMV_A]])
; CHECK: call i32 @cudaFree(ptr %[[FGEMV_X]])
; CHECK-NOT: @free
; CHECK: ret void
