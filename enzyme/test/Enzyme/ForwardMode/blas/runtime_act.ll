; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -enzyme-detect-readthrow=0 -S | FileCheck %s

declare double @__enzyme_fwddiff(...)
declare double @cblas_ddot(i32, ptr, i32, ptr, i32)
declare double @cblas_dnrm2(i32, ptr, i32)
declare void @cblas_dgemm(i32, i32, i32, i32, i32, i32, double, ptr, i32, ptr, i32, double, ptr, i32)
declare void @dtrsm_64_(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, i64, i64, i64, i64)
declare void @dlacpy_64_(ptr, ptr, ptr, ptr, ptr, ptr, ptr, i64)
declare i32 @cublasDtrmm_v2(ptr, i32, i32, i32, i32, i32, i32, ptr, ptr, i32, ptr, i32, ptr, i32)

define double @f_dot(i32 %n, ptr %x, ptr %y) {
  %r = call double @cblas_ddot(i32 %n, ptr %x, i32 1, ptr %y, i32 1)
  ret double %r
}

define [2 x double] @df_dot_batch(i32 %n, ptr %x, ptr %dx0, ptr %dx1, ptr %y, ptr %dy0, ptr %dy1) {
  %r = call [2 x double] (...) @__enzyme_fwddiff(ptr @f_dot, metadata !"enzyme_runtime_activity", metadata !"enzyme_width", i64 2, i32 %n, metadata !"enzyme_dup", ptr %x, ptr %dx0, ptr %dx1, metadata !"enzyme_dup", ptr %y, ptr %dy0, ptr %dy1)
  ret [2 x double] %r
}

define double @f_nrm2(i32 %n, ptr %x) {
  %r = call double @cblas_dnrm2(i32 %n, ptr %x, i32 1)
  ret double %r
}

define double @df_nrm2(i32 %n, ptr %x, ptr %dx) {
  %r = call double (...) @__enzyme_fwddiff(ptr @f_nrm2, metadata !"enzyme_runtime_activity", i32 %n, metadata !"enzyme_dup", ptr %x, ptr %dx)
  ret double %r
}

define void @f_gemm(i32 %m, i32 %n, i32 %k, double %al, ptr %A, ptr %B, double %be, ptr %C) {
  call void @cblas_dgemm(i32 102, i32 111, i32 111, i32 %m, i32 %n, i32 %k, double %al, ptr %A, i32 %m, ptr %B, i32 %k, double %be, ptr %C, i32 %m)
  ret void
}

define void @df_gemm(i32 %m, i32 %n, i32 %k, double %al, ptr %A, ptr %dA, ptr %B, ptr %dB, double %be, ptr %C, ptr %dC) {
  call void (...) @__enzyme_fwddiff(ptr @f_gemm, metadata !"enzyme_runtime_activity", i32 %m, i32 %n, i32 %k, metadata !"enzyme_const", double %al, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", double %be, metadata !"enzyme_dup", ptr %C, ptr %dC)
  ret void
}

define void @f_trsm(ptr %s, ptr %u, ptr %t, ptr %d, ptr %m, ptr %n, ptr %al, ptr %A, ptr %lda, ptr %B, ptr %ldb) {
  call void @dtrsm_64_(ptr %s, ptr %u, ptr %t, ptr %d, ptr %m, ptr %n, ptr %al, ptr %A, ptr %lda, ptr %B, ptr %ldb, i64 1, i64 1, i64 1, i64 1)
  ret void
}

define void @df_trsm(ptr %s, ptr %u, ptr %t, ptr %d, ptr %m, ptr %n, ptr %al, ptr %dal, ptr %A, ptr %dA, ptr %lda, ptr %B, ptr %dB, ptr %ldb) {
  call void (...) @__enzyme_fwddiff(ptr @f_trsm, metadata !"enzyme_runtime_activity", metadata !"enzyme_const", ptr %s, metadata !"enzyme_const", ptr %u, metadata !"enzyme_const", ptr %t, metadata !"enzyme_const", ptr %d, metadata !"enzyme_const", ptr %m, metadata !"enzyme_const", ptr %n, metadata !"enzyme_dup", ptr %al, ptr %dal, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", ptr %ldb)
  ret void
}

define void @f_lacpy(ptr %u, ptr %m, ptr %n, ptr %A, ptr %lda, ptr %B, ptr %ldb) {
  call void @dlacpy_64_(ptr %u, ptr %m, ptr %n, ptr %A, ptr %lda, ptr %B, ptr %ldb, i64 1)
  ret void
}

define void @df_lacpy(ptr %u, ptr %m, ptr %n, ptr %A, ptr %dA, ptr %lda, ptr %B, ptr %dB, ptr %ldb) {
  call void (...) @__enzyme_fwddiff(ptr @f_lacpy, metadata !"enzyme_runtime_activity", metadata !"enzyme_const", ptr %u, metadata !"enzyme_const", ptr %m, metadata !"enzyme_const", ptr %n, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", ptr %ldb)
  ret void
}

define void @f_cublas_trmm(ptr %h, i32 %s, i32 %u, i32 %t, i32 %d, i32 %m, i32 %n, ptr %al, ptr %A, i32 %lda, ptr %B, i32 %ldb, ptr %C, i32 %ldc) {
  %r = call i32 @cublasDtrmm_v2(ptr %h, i32 %s, i32 %u, i32 %t, i32 %d, i32 %m, i32 %n, ptr %al, ptr %A, i32 %lda, ptr %B, i32 %ldb, ptr %C, i32 %ldc)
  ret void
}

define void @df_cublas_trmm(ptr %h, i32 %s, i32 %u, i32 %t, i32 %d, i32 %m, i32 %n, ptr %al, ptr %dal, ptr %A, ptr %dA, i32 %lda, ptr %B, ptr %dB, i32 %ldb, ptr %C, ptr %dC, i32 %ldc) {
  call void (...) @__enzyme_fwddiff(ptr @f_cublas_trmm, metadata !"enzyme_runtime_activity", metadata !"enzyme_const", ptr %h, i32 %s, i32 %u, i32 %t, i32 %d, i32 %m, i32 %n, metadata !"enzyme_dup", ptr %al, ptr %dal, metadata !"enzyme_dup", ptr %A, ptr %dA, i32 %lda, metadata !"enzyme_dup", ptr %B, ptr %dB, i32 %ldb, metadata !"enzyme_dup", ptr %C, ptr %dC, i32 %ldc)
  ret void
}

; Batched ddot checks each lane's pointer independently (not OR'd across lanes).
; CHECK-LABEL: define internal [2 x double] @fwddiffe2f_dot(
; CHECK-DAG: %[[LX0:rt\.active\.x[^ ]*]] = icmp ne ptr %{{.+}}, %x
; CHECK-DAG: %[[LY0:rt\.active\.y[^ ]*]] = icmp ne ptr %{{.+}}, %y
; CHECK-DAG: %[[LX1:rt\.active\.x[^ ]*]] = icmp ne ptr %{{.+}}, %x
; CHECK-DAG: %[[LY1:rt\.active\.y[^ ]*]] = icmp ne ptr %{{.+}}, %y
; CHECK-NOT: rt.tmp.inactive
; CHECK: ret [2 x double]

; dnrm2 gates both the numerator dot and denominator nrm2 on rt.active.x.
; CHECK-LABEL: define internal double @fwddiffef_nrm2(
; CHECK: %rt.active.x = icmp ne ptr %"x'", %x
; CHECK: br i1 %rt.active.x,
; CHECK: call {{.*}}double @cblas_ddot(
; CHECK: br i1 %rt.active.x,
; CHECK: call {{.*}}double @cblas_dnrm2(
; CHECK: fdiv
; CHECK: select {{.*}}i1 %rt.active.x, double %{{.+}}, double 0.000000e+00
; CHECK: ret double

; cblas_dgemm uses dynamic FirstUse (select on beta vs 1.0) and guards the MatAxpby
; helper that scales dC by beta if neither A nor B is active.
; CHECK-LABEL: define internal void @fwddiffef_gemm(
; CHECK: call void @cblas_dgemm(
; CHECK: select {{.*}}i1 %{{.+}}, double %be, double 1.000000e+00
; CHECK: call void @cblas_dgemm(
; CHECK: call void @__enzyme_mat_axpby_cblas_d_i32_i32_i32_f64_p0_i32(i32 102, i32 %m, i32 %n, double %be, ptr %"C'", i32 %m)
; CHECK: call void @cblas_dgemm(i32 102, i32 111, i32 111, i32 %m, i32 %n, i32 %k, double %al, ptr %A, i32 %m, ptr %B, i32 %k, double %be, ptr %C, i32 %m)
; CHECK: ret void

; dtrsm_64_ combines pre-primal MatAxpby, AfterPrimal TriMatMulAdd, and dynamic
; alpha-zero guard around the post-primal trsm solve.
; CHECK-LABEL: define internal void @fwddiffef_trsm(
; CHECK-DAG: %rt.active.B = icmp ne ptr %"B'", %B
; CHECK-DAG: %rt.active.alpha = icmp ne ptr %"al'", %al
; CHECK: call void @__enzyme_mat_axpby_
; CHECK: call void @dtrsm_64_(ptr %s, ptr %u, ptr %t, ptr %d, ptr %m, ptr %n, ptr %al, ptr %A, ptr %lda, ptr %B, ptr %ldb, i64 1, i64 1, i64 1, i64 1)
; CHECK: call void @__enzyme_tri_matmul_add_
; CHECK: fcmp oeq double %{{.+}}, 0.000000e+00
; CHECK: select i1 %{{.+}}, ptr %al, ptr %byref.constant.fp.1.0
; CHECK: call void @dtrsm_64_(
; CHECK: ret void

; dlacpy_64_ copies dA -> dB when both are active, and zeroes dB via dlascl_64_
; when A is runtime-inactive and B is active.
; CHECK-LABEL: define internal void @fwddiffef_lacpy(
; CHECK-DAG: %rt.active.A = icmp ne ptr %"A'", %A
; CHECK-DAG: %rt.active.B = icmp ne ptr %"B'", %B
; CHECK: call void @dlacpy_64_(ptr %u, ptr %m, ptr %n, ptr %"A'", ptr %lda, ptr %"B'", ptr %ldb, i64 1)
; CHECK: call void @dlascl_64_(ptr %u, ptr %byref.constant.int.0, ptr %byref.constant.int.0{{[^,]*}}, ptr %byref.constant.fp.1.0, ptr %byref.constant.fp.0.0, ptr %m, ptr %n, ptr %"B'", ptr %ldb, ptr %{{.+}}, i64 1)
; CHECK: call void @dlacpy_64_(ptr %u, ptr %m, ptr %n, ptr %A, ptr %lda, ptr %B, ptr %ldb, i64 1)
; CHECK: ret void

; cublasDtrmm_v2 compares host pointers directly without dereferencing alpha/A/B/C.
; CHECK-LABEL: define internal void @fwddiffef_cublas_trmm(
; CHECK-DAG: %rt.active.alpha = icmp ne ptr %"al'", %al
; CHECK-DAG: %rt.active.B = icmp ne ptr %"B'", %B
; CHECK-DAG: %rt.active.C = icmp ne ptr %"C'", %C
; CHECK: call void @__enzyme_mat_axpby_cublasD_v2
; CHECK: call void @cublasDtrmm_v2(
; CHECK: call void @__enzyme_tri_matmul_add_cublasD_v2
; CHECK: ret void
