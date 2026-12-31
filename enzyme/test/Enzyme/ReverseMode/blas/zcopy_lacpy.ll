; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -S -enzyme-detect-readthrow=0 | FileCheck %s

; Complex reverse-mode support for copy and lacpy (Fortran + CBLAS), verifying
; CBLAS complex constant pointer passing and scalar-element (8-byte) alignment
; for <2 x double> loads/stores.

declare void @zcopy_(ptr, ptr, ptr, ptr, ptr)
declare void @cblas_zcopy(i32, ptr, i32, ptr, i32)
declare void @zlacpy_(ptr, ptr, ptr, ptr, ptr, ptr, ptr, i64)
declare void @cblas_zlacpy(i32, i32, i32, i32, ptr, i32, ptr, i32)
declare void @__enzyme_autodiff(...)

define void @f_zcopy(ptr %n, ptr %x, ptr %incx, ptr %y, ptr %incy) {
entry:
  call void @zcopy_(ptr %n, ptr %x, ptr %incx, ptr %y, ptr %incy)
  ret void
}

define void @rev_zcopy(ptr %n, ptr %x, ptr %dx, ptr %incx, ptr %y, ptr %dy, ptr %incy) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_zcopy, metadata !"enzyme_const", ptr %n, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %incx, metadata !"enzyme_dup", ptr %y, ptr %dy, metadata !"enzyme_const", ptr %incy)
  ret void
}

define void @f_cblas_zcopy(i32 %n, ptr %x, i32 %incx, ptr %y, i32 %incy) {
entry:
  call void @cblas_zcopy(i32 %n, ptr %x, i32 %incx, ptr %y, i32 %incy)
  ret void
}

define void @rev_cblas_zcopy(i32 %n, ptr %x, ptr %dx, i32 %incx, ptr %y, ptr %dy, i32 %incy) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_cblas_zcopy, metadata !"enzyme_const", i32 %n, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i32 %incx, metadata !"enzyme_dup", ptr %y, ptr %dy, metadata !"enzyme_const", i32 %incy)
  ret void
}

define void @f_zlacpy(ptr %uplo, ptr %m, ptr %n, ptr %A, ptr %lda, ptr %B, ptr %ldb) {
entry:
  call void @zlacpy_(ptr %uplo, ptr %m, ptr %n, ptr %A, ptr %lda, ptr %B, ptr %ldb, i64 1)
  ret void
}

define void @rev_zlacpy(ptr %uplo, ptr %m, ptr %n, ptr %A, ptr %dA, ptr %lda, ptr %B, ptr %dB, ptr %ldb) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_zlacpy, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %m, metadata !"enzyme_const", ptr %n, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", ptr %ldb)
  ret void
}

define void @f_cblas_zlacpy(i32 %layout, i32 %uplo, i32 %m, i32 %n, ptr %A, i32 %lda, ptr %B, i32 %ldb) {
entry:
  call void @cblas_zlacpy(i32 %layout, i32 %uplo, i32 %m, i32 %n, ptr %A, i32 %lda, ptr %B, i32 %ldb)
  ret void
}

define void @rev_cblas_zlacpy(i32 %layout, i32 %uplo, i32 %m, i32 %n, ptr %A, ptr %dA, i32 %lda, ptr %B, ptr %dB, i32 %ldb) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_cblas_zlacpy, metadata !"enzyme_const", i32 %layout, metadata !"enzyme_const", i32 %uplo, metadata !"enzyme_const", i32 %m, metadata !"enzyme_const", i32 %n, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", i32 %lda, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_const", i32 %ldb)
  ret void
}

; CHECK-LABEL: define internal void @diffef_zcopy(ptr %n, ptr %x, ptr %"x'", ptr %incx, ptr %y, ptr %"y'", ptr %incy)
; CHECK:       invertentry:
; CHECK-NEXT:    store i32 1, ptr %byref.int.one, align 4
; CHECK-NEXT:    store <2 x double> <double 1.000000e+00, double 0.000000e+00>, ptr %byref.constant.fp.1.0, align 16
; CHECK-NEXT:    call void @zaxpy_(ptr %n, ptr %byref.constant.fp.1.0, ptr %"y'", ptr %incy, ptr %"x'", ptr %incx)
; CHECK-NEXT:    store <2 x double> zeroinitializer, ptr %byref.constant.fp.0.0, align 16
; CHECK:       zero.memset.i:
; CHECK-NEXT:    %[[ZEXT_N:.+]] = zext i32 %[[N_VAL:.+]] to i64
; CHECK-NEXT:    %[[BYTES:.+]] = mul i64 %[[ZEXT_N]], 16
; CHECK-NEXT:    call void @llvm.memset.p0.i64(ptr %"y'", i8 0, i64 %[[BYTES]], i1 false)
; CHECK:       zero.i:
; CHECK:         store <2 x double> zeroinitializer, ptr %[[STRIDED_Y:.+]], align 8

; CHECK-LABEL: define internal void @diffef_cblas_zcopy(i32 %n, ptr %x, ptr %"x'", i32 %incx, ptr %y, ptr %"y'", i32 %incy)
; CHECK:       invertentry:
; CHECK-NEXT:    store <2 x double> <double 1.000000e+00, double 0.000000e+00>, ptr %byref.constant.fp.1.0, align 16
; CHECK-NEXT:    call void @cblas_zaxpy(i32 %n, ptr %byref.constant.fp.1.0, ptr %"y'", i32 %incy, ptr %"x'", i32 %incx)
; CHECK-NEXT:    store <2 x double> zeroinitializer, ptr %byref.constant.fp.0.0, align 16
; CHECK:       beta.gen.i:
; CHECK-NEXT:    call void @cblas_zscal(i32 %n, ptr %byref.constant.fp.0.0, ptr %"y'", i32 %abs.inc.i)

; CHECK-LABEL: define internal void @diffef_zlacpy(ptr %uplo, ptr %m, ptr %n, ptr %A, ptr %"A'", ptr %lda, ptr %B, ptr %"B'", ptr %ldb)
; CHECK:       lacpy.rev.i.i:
; CHECK-NEXT:    %lacpy.rev.i.j.i = phi i32 [ 0, %lacpy.rev.j.body.i ], [ %lacpy.rev.i.next.i, %lacpy.rev.i.i ]
; CHECK-NEXT:    %[[DST:.+]] = getelementptr inbounds <2 x double>, ptr %[[DA_COL:.+]], i32 %lacpy.rev.i.j.i
; CHECK-NEXT:    %[[SRC:.+]] = getelementptr inbounds <2 x double>, ptr %[[DB_COL:.+]], i32 %lacpy.rev.i.j.i
; CHECK-NEXT:    %[[SRC_VAL:.+]] = load <2 x double>, ptr %[[SRC]], align 8
; CHECK-NEXT:    %[[DST_VAL:.+]] = load <2 x double>, ptr %[[DST]], align 8
; CHECK-NEXT:    %[[SUM:.+]] = fadd <2 x double> %[[DST_VAL]], %[[SRC_VAL]]
; CHECK-NEXT:    store <2 x double> %[[SUM]], ptr %[[DST]], align 8
; CHECK-NEXT:    store <2 x double> zeroinitializer, ptr %[[SRC]], align 8

; CHECK-LABEL: define internal void @diffef_cblas_zlacpy(i32 %layout, i32 %uplo, i32 %m, i32 %n, ptr %A, ptr %"A'", i32 %lda, ptr %B, ptr %"B'", i32 %ldb)
; CHECK:       lacpy.rev.i.i:
; CHECK-NEXT:    %lacpy.rev.i.j.i = phi i32 [ 0, %lacpy.rev.j.body.i ], [ %lacpy.rev.i.next.i, %lacpy.rev.i.i ]
; CHECK-NEXT:    %[[CDST:.+]] = getelementptr inbounds <2 x double>, ptr %[[CDA_COL:.+]], i32 %lacpy.rev.i.j.i
; CHECK-NEXT:    %[[CSRC:.+]] = getelementptr inbounds <2 x double>, ptr %[[CDB_COL:.+]], i32 %lacpy.rev.i.j.i
; CHECK-NEXT:    %[[CSRC_VAL:.+]] = load <2 x double>, ptr %[[CSRC]], align 8
; CHECK-NEXT:    %[[CDST_VAL:.+]] = load <2 x double>, ptr %[[CDST]], align 8
; CHECK-NEXT:    %[[CSUM:.+]] = fadd <2 x double> %[[CDST_VAL]], %[[CSRC_VAL]]
; CHECK-NEXT:    store <2 x double> %[[CSUM]], ptr %[[CDST]], align 8
; CHECK-NEXT:    store <2 x double> zeroinitializer, ptr %[[CSRC]], align 8
