; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -enzyme-detect-readthrow=0 -S | FileCheck %s

declare void @dtrsm_64_(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, i64, i64, i64, i64)
declare void @ztrsm_64_(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, i64, i64, i64, i64)
declare void @cblas_dtrmm(i32, i32, i32, i32, i32, i32, i32, double, ptr, i32, ptr, i32)
declare void @__enzyme_fwddiff(...)

define void @f_dtrsm(ptr %side, ptr %uplo, ptr %trans, ptr %diag, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %lda, ptr %B, ptr %ldb) {
entry:
  call void @dtrsm_64_(ptr %side, ptr %uplo, ptr %trans, ptr %diag, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %lda, ptr %B, ptr %ldb, i64 1, i64 1, i64 1, i64 1)
  ret void
}

define void @dtrsm_scale(ptr %side, ptr %uplo, ptr %trans, ptr %diag, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %dA, ptr %lda, ptr %B, ptr %dB, ptr %ldb) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_dtrsm, metadata !"enzyme_const", ptr %side, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %trans, metadata !"enzyme_const", ptr %diag, metadata !"enzyme_const", ptr %m, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %alpha, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", ptr %ldb)
  ret void
}

define void @f_ztrsm(ptr %side, ptr %uplo, ptr %trans, ptr %diag, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %lda, ptr %B, ptr %ldb) {
entry:
  call void @ztrsm_64_(ptr %side, ptr %uplo, ptr %trans, ptr %diag, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %lda, ptr %B, ptr %ldb, i64 1, i64 1, i64 1, i64 1)
  ret void
}

define void @ztrsm_scale(ptr %side, ptr %uplo, ptr %trans, ptr %diag, ptr %m, ptr %n, ptr %alpha, ptr %dalpha, ptr %A, ptr %lda, ptr %B, ptr %dB, ptr %ldb) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_ztrsm, metadata !"enzyme_const", ptr %side, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %trans, metadata !"enzyme_const", ptr %diag, metadata !"enzyme_const", ptr %m, metadata !"enzyme_const", ptr %n, metadata !"enzyme_dup", ptr %alpha, ptr %dalpha, metadata !"enzyme_const", ptr %A, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", ptr %ldb)
  ret void
}

define void @f_cblas_trmm(i32 %layout, i32 %side, i32 %uplo, i32 %trans, i32 %diag, i32 %m, i32 %n, double %alpha, ptr %A, i32 %lda, ptr %B, i32 %ldb) {
entry:
  call void @cblas_dtrmm(i32 %layout, i32 %side, i32 %uplo, i32 %trans, i32 %diag, i32 %m, i32 %n, double %alpha, ptr %A, i32 %lda, ptr %B, i32 %ldb)
  ret void
}

define void @cblas_trmm_axpby(i32 %layout, i32 %side, i32 %uplo, i32 %trans, i32 %diag, i32 %m, i32 %n, double %alpha, double %dalpha, ptr %A, i32 %lda, ptr %B, ptr %dB, i32 %ldb) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_cblas_trmm, metadata !"enzyme_const", i32 %layout, metadata !"enzyme_const", i32 %side, metadata !"enzyme_const", i32 %uplo, metadata !"enzyme_const", i32 %trans, metadata !"enzyme_const", i32 %diag, metadata !"enzyme_const", i32 %m, metadata !"enzyme_const", i32 %n, metadata !"enzyme_dup", double %alpha, double %dalpha, metadata !"enzyme_const", ptr %A, metadata !"enzyme_const", i32 %lda, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", i32 %ldb)
  ret void
}

; CHECK-LABEL: define internal void @fwddiffef_dtrsm(
; CHECK: fcmp oeq double %{{.+}}, 0.000000e+00
; CHECK: call void @llvm.memset.p0.i64(ptr %{{.+}}, i8 0,
; CHECK: fcmp oeq double %{{.+}}, 1.000000e+00
; CHECK: call void @dscal_64_(

; CHECK-LABEL: define internal void @fwddiffef_ztrsm(
; CHECK: fcmp oeq double %{{.+}}, 0.000000e+00
; CHECK: fcmp oeq double %{{.+}}, 0.000000e+00
; CHECK-DAG: fcmp oeq double %{{.+}}, 1.000000e+00
; CHECK-DAG: fcmp oeq double %{{.+}}, 0.000000e+00
; CHECK: call void @llvm.memset.p0.i64(ptr %{{.+}}, i8 0,
; CHECK: call void @zaxpy_64_(
; CHECK: call void @zscal_64_(
; CHECK: call void @zaxpy_64_(

; CHECK-LABEL: define internal void @fwddiffef_cblas_trmm(
; CHECK: fcmp oeq double %alpha, 0.000000e+00
; CHECK: fcmp oeq double %alpha, 1.000000e+00
; CHECK: beta.gen.i:
; CHECK-NEXT: fcmp oeq double %"alpha'", 0.000000e+00
; CHECK: call void @llvm.memset.p0.i64(ptr %{{.+}}, i8 0,
; CHECK: gen.scal.i:
; CHECK: call void @cblas_dscal(
; CHECK-NOT: call void @cblas_daxpy(
; CHECK: loop.i:
; CHECK: call void @cblas_dscal(
; CHECK: call void @cblas_daxpy(
