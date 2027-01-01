; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -S -enzyme-detect-readthrow=0 | FileCheck %s

; Reverse-mode complex Level-1 BLAS derivatives across Fortran, CBLAS, and
; cuBLAS: scal, rscal (zdscal), axpy, axpby, dotc/dotu (value + CBLAS _sub),
; and nrm2 (dznrm2), plus Fortran sret cdotc_ guard.

declare void @zscal_(ptr, ptr, ptr, ptr)
declare void @zdscal_(ptr, ptr, ptr, ptr)
declare void @zaxpy_(ptr, ptr, ptr, ptr, ptr, ptr)
declare void @zaxpby_(ptr, ptr, ptr, ptr, ptr, ptr, ptr)
declare { double, double } @zdotc_(ptr, ptr, ptr, ptr, ptr)
declare { double, double } @zdotu_(ptr, ptr, ptr, ptr, ptr)
declare void @cdotc_(ptr, ptr, ptr, ptr, ptr, ptr)
declare double @dznrm2_(ptr, ptr, ptr)

declare void @cblas_zdscal(i32, double, ptr, i32)
declare void @cblas_zdotc_sub(i32, ptr, i32, ptr, i32, ptr)
declare void @cblas_zdotu_sub(i32, ptr, i32, ptr, i32, ptr)
declare double @cblas_dznrm2(i32, ptr, i32)

declare void @cublasZdscal_v2(ptr, i32, ptr, ptr, i32)
declare void @cublasZdotc_v2(ptr, i32, ptr, i32, ptr, i32, ptr)
declare void @cublasZdotu_v2(ptr, i32, ptr, i32, ptr, i32, ptr)
declare void @cublasDznrm2_v2(ptr, i32, ptr, i32, ptr)

declare void @__enzyme_autodiff(...)

; Fortran sret cdotc_ returns void with an extra output pointer; verify it is
; not mis-attributed as taking (n, x, incx, y, incy).
define void @use_sret_cdotc(ptr %out, ptr %n, ptr %x, ptr %incx, ptr %y, ptr %incy) {
entry:
  call void @cdotc_(ptr %out, ptr %n, ptr %x, ptr %incx, ptr %y, ptr %incy)
  ret void
}

define void @f_zscal(ptr %n, ptr %alpha, ptr %x, ptr %incx) {
entry:
  call void @zscal_(ptr %n, ptr %alpha, ptr %x, ptr %incx)
  ret void
}

define void @rev_zscal(ptr %n, ptr %alpha, ptr %dalpha, ptr %x, ptr %dx, ptr %incx) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_zscal, metadata !"enzyme_const", ptr %n, metadata !"enzyme_dup", ptr %alpha, ptr %dalpha, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %incx)
  ret void
}

define void @f_zdscal(ptr %n, ptr %alpha, ptr %x, ptr %incx) {
entry:
  call void @zdscal_(ptr %n, ptr %alpha, ptr %x, ptr %incx)
  ret void
}

define void @rev_zdscal(ptr %n, ptr %alpha, ptr %dalpha, ptr %x, ptr %dx, ptr %incx) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_zdscal, metadata !"enzyme_const", ptr %n, metadata !"enzyme_dup", ptr %alpha, ptr %dalpha, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %incx)
  ret void
}

define void @f_cblas_zdscal(i32 %n, double %alpha, ptr %x, i32 %incx) {
entry:
  call void @cblas_zdscal(i32 %n, double %alpha, ptr %x, i32 %incx)
  ret void
}

define double @rev_cblas_zdscal(i32 %n, double %alpha, ptr %x, ptr %dx, i32 %incx) {
entry:
  %r = call double (...) @__enzyme_autodiff(ptr @f_cblas_zdscal, metadata !"enzyme_const", i32 %n, metadata !"enzyme_out", double %alpha, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i32 %incx)
  ret double %r
}

define void @f_zaxpy(ptr %n, ptr %alpha, ptr %x, ptr %incx, ptr %y, ptr %incy) {
entry:
  call void @zaxpy_(ptr %n, ptr %alpha, ptr %x, ptr %incx, ptr %y, ptr %incy)
  ret void
}

define void @rev_zaxpy(ptr %n, ptr %alpha, ptr %dalpha, ptr %x, ptr %dx, ptr %incx, ptr %y, ptr %dy, ptr %incy) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_zaxpy, metadata !"enzyme_const", ptr %n, metadata !"enzyme_dup", ptr %alpha, ptr %dalpha, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %incx, metadata !"enzyme_dup", ptr %y, ptr %dy, metadata !"enzyme_const", ptr %incy)
  ret void
}

define void @f_zaxpby(ptr %n, ptr %alpha, ptr %x, ptr %incx, ptr %beta, ptr %y, ptr %incy) {
entry:
  call void @zaxpby_(ptr %n, ptr %alpha, ptr %x, ptr %incx, ptr %beta, ptr %y, ptr %incy)
  ret void
}

define void @rev_zaxpby(ptr %n, ptr %alpha, ptr %dalpha, ptr %x, ptr %dx, ptr %incx, ptr %beta, ptr %dbeta, ptr %y, ptr %dy, ptr %incy) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_zaxpby, metadata !"enzyme_const", ptr %n, metadata !"enzyme_dup", ptr %alpha, ptr %dalpha, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %incx, metadata !"enzyme_dup", ptr %beta, ptr %dbeta, metadata !"enzyme_dup", ptr %y, ptr %dy, metadata !"enzyme_const", ptr %incy)
  ret void
}

define double @f_zdotc(ptr %n, ptr %x, ptr %incx, ptr %y, ptr %incy, double %wr, double %wi) {
entry:
  %r = call { double, double } @zdotc_(ptr %n, ptr %x, ptr %incx, ptr %y, ptr %incy)
  %re = extractvalue { double, double } %r, 0
  %im = extractvalue { double, double } %r, 1
  %a = fmul double %re, %wr
  %b = fmul double %im, %wi
  %s = fadd double %a, %b
  ret double %s
}

define void @rev_zdotc(ptr %n, ptr %x, ptr %dx, ptr %incx, ptr %y, ptr %dy, ptr %incy, double %wr, double %wi) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_zdotc, metadata !"enzyme_const", ptr %n, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %incx, metadata !"enzyme_dup", ptr %y, ptr %dy, metadata !"enzyme_const", ptr %incy, metadata !"enzyme_const", double %wr, metadata !"enzyme_const", double %wi)
  ret void
}

define double @f_zdotu(ptr %n, ptr %x, ptr %incx, ptr %y, ptr %incy, double %wr, double %wi) {
entry:
  %r = call { double, double } @zdotu_(ptr %n, ptr %x, ptr %incx, ptr %y, ptr %incy)
  %re = extractvalue { double, double } %r, 0
  %im = extractvalue { double, double } %r, 1
  %a = fmul double %re, %wr
  %b = fmul double %im, %wi
  %s = fadd double %a, %b
  ret double %s
}

define void @rev_zdotu(ptr %n, ptr %x, ptr %dx, ptr %incx, ptr %y, ptr %dy, ptr %incy, double %wr, double %wi) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_zdotu, metadata !"enzyme_const", ptr %n, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %incx, metadata !"enzyme_dup", ptr %y, ptr %dy, metadata !"enzyme_const", ptr %incy, metadata !"enzyme_const", double %wr, metadata !"enzyme_const", double %wi)
  ret void
}

define void @f_cblas_zdotc_sub(i32 %n, ptr %x, i32 %incx, ptr %y, i32 %incy, ptr %res) {
entry:
  call void @cblas_zdotc_sub(i32 %n, ptr %x, i32 %incx, ptr %y, i32 %incy, ptr %res)
  ret void
}

define void @rev_cblas_zdotc_sub(i32 %n, ptr %x, ptr %dx, i32 %incx, ptr %y, ptr %dy, i32 %incy, ptr %res, ptr %dres) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_cblas_zdotc_sub, metadata !"enzyme_const", i32 %n, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i32 %incx, metadata !"enzyme_dup", ptr %y, ptr %dy, metadata !"enzyme_const", i32 %incy, metadata !"enzyme_dup", ptr %res, ptr %dres)
  ret void
}

define void @f_cblas_zdotu_sub(i32 %n, ptr %x, i32 %incx, ptr %y, i32 %incy, ptr %res) {
entry:
  call void @cblas_zdotu_sub(i32 %n, ptr %x, i32 %incx, ptr %y, i32 %incy, ptr %res)
  ret void
}

define void @rev_cblas_zdotu_sub(i32 %n, ptr %x, ptr %dx, i32 %incx, ptr %y, ptr %dy, i32 %incy, ptr %res, ptr %dres) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_cblas_zdotu_sub, metadata !"enzyme_const", i32 %n, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i32 %incx, metadata !"enzyme_dup", ptr %y, ptr %dy, metadata !"enzyme_const", i32 %incy, metadata !"enzyme_dup", ptr %res, ptr %dres)
  ret void
}

define double @f_dznrm2(ptr %n, ptr %x, ptr %incx) {
entry:
  %r = call double @dznrm2_(ptr %n, ptr %x, ptr %incx)
  ret double %r
}

define void @rev_dznrm2(ptr %n, ptr %x, ptr %dx, ptr %incx) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_dznrm2, metadata !"enzyme_const", ptr %n, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %incx)
  ret void
}

define double @f_cblas_dznrm2(i32 %n, ptr %x, i32 %incx) {
entry:
  %r = call double @cblas_dznrm2(i32 %n, ptr %x, i32 %incx)
  ret double %r
}

define void @rev_cblas_dznrm2(i32 %n, ptr %x, ptr %dx, i32 %incx) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_cblas_dznrm2, metadata !"enzyme_const", i32 %n, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i32 %incx)
  ret void
}

define void @f_cublas_zdscal(ptr %h, i32 %n, ptr %alpha, ptr %x, i32 %incx) {
entry:
  call void @cublasZdscal_v2(ptr %h, i32 %n, ptr %alpha, ptr %x, i32 %incx)
  ret void
}

define void @rev_cublas_zdscal(ptr %h, i32 %n, ptr %alpha, ptr %dalpha, ptr %x, ptr %dx, i32 %incx) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_cublas_zdscal, metadata !"enzyme_const", ptr %h, metadata !"enzyme_const", i32 %n, metadata !"enzyme_dup", ptr %alpha, ptr %dalpha, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i32 %incx)
  ret void
}

define void @f_cublas_zdotc(ptr %h, i32 %n, ptr %x, i32 %incx, ptr %y, i32 %incy, ptr %res) {
entry:
  call void @cublasZdotc_v2(ptr %h, i32 %n, ptr %x, i32 %incx, ptr %y, i32 %incy, ptr %res)
  ret void
}

define void @rev_cublas_zdotc(ptr %h, i32 %n, ptr %x, ptr %dx, i32 %incx, ptr %y, ptr %dy, i32 %incy, ptr %res, ptr %dres) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_cublas_zdotc, metadata !"enzyme_const", ptr %h, metadata !"enzyme_const", i32 %n, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i32 %incx, metadata !"enzyme_dup", ptr %y, ptr %dy, metadata !"enzyme_const", i32 %incy, metadata !"enzyme_dup", ptr %res, ptr %dres)
  ret void
}

define void @f_cublas_zdotu(ptr %h, i32 %n, ptr %x, i32 %incx, ptr %y, i32 %incy, ptr %res) {
entry:
  call void @cublasZdotu_v2(ptr %h, i32 %n, ptr %x, i32 %incx, ptr %y, i32 %incy, ptr %res)
  ret void
}

define void @rev_cublas_zdotu(ptr %h, i32 %n, ptr %x, ptr %dx, i32 %incx, ptr %y, ptr %dy, i32 %incy, ptr %res, ptr %dres) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_cublas_zdotu, metadata !"enzyme_const", ptr %h, metadata !"enzyme_const", i32 %n, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i32 %incx, metadata !"enzyme_dup", ptr %y, ptr %dy, metadata !"enzyme_const", i32 %incy, metadata !"enzyme_dup", ptr %res, ptr %dres)
  ret void
}

define void @f_zdotc_store(ptr %n, ptr %x, ptr %incx, ptr %y, ptr %incy, ptr %out) {
entry:
  %r = call { double, double } @zdotc_(ptr %n, ptr %x, ptr %incx, ptr %y, ptr %incy)
  store { double, double } %r, ptr %out, align 8
  ret void
}

define void @rev_zdotc_store(ptr %n, ptr %x, ptr %dx, ptr %incx, ptr %y, ptr %dy, ptr %incy, ptr %out, ptr %dout) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_zdotc_store, metadata !"enzyme_const", ptr %n, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %incx, metadata !"enzyme_dup", ptr %y, ptr %dy, metadata !"enzyme_const", ptr %incy, metadata !"enzyme_dup", ptr %out, ptr %dout)
  ret void
}

define void @f_cublas_dznrm2(ptr %h, i32 %n, ptr %x, i32 %incx, ptr %res) {
entry:
  call void @cublasDznrm2_v2(ptr %h, i32 %n, ptr %x, i32 %incx, ptr %res)
  ret void
}

define void @rev_cublas_dznrm2(ptr %h, i32 %n, ptr %x, ptr %dx, i32 %incx, ptr %res, ptr %dres) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_cublas_dznrm2, metadata !"enzyme_const", ptr %h, metadata !"enzyme_const", i32 %n, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i32 %incx, metadata !"enzyme_dup", ptr %res, ptr %dres)
  ret void
}

; Verify Fortran sret complex dot receives NO function attributes (must NOT be
; marked readonly, which would let DCE delete the call!).
; CHECK: declare void @cdotc_(ptr, ptr, ptr, ptr, ptr, ptr){{$}}
; CHECK: declare void @cblas_zdscal(i32 "enzyme_inactive", double, ptr {{(nocapture|captures\(none\))}}, i32 "enzyme_inactive")
; CHECK: declare void @cblas_zdotc_sub(i32 "enzyme_inactive", ptr {{(nocapture readonly|readonly captures\(none\))}}, i32 "enzyme_inactive", ptr {{(nocapture readonly|readonly captures\(none\))}}, i32 "enzyme_inactive", ptr {{(nocapture writeonly|writeonly captures\(none\))}})
; CHECK: declare void @cblas_zdotu_sub(i32 "enzyme_inactive", ptr {{(nocapture readonly|readonly captures\(none\))}}, i32 "enzyme_inactive", ptr {{(nocapture readonly|readonly captures\(none\))}}, i32 "enzyme_inactive", ptr {{(nocapture writeonly|writeonly captures\(none\))}})

; CHECK-LABEL: define internal void @diffef_zscal(ptr %n, ptr %alpha, ptr %"alpha'", ptr %x, ptr %"x'", ptr %incx)
; CHECK:         call void @zcopy_(ptr %n, ptr %x, ptr %incx, ptr %{{(malloccall|cache\.x)}}, ptr %byref.)
; CHECK:         call void @zscal_(ptr %n, ptr %alpha, ptr %x, ptr %incx)
; CHECK:       invertentry:
; CHECK:         store <2 x double> %[[DALPHA:.+]], ptr %"alpha'", align 8
; CHECK:         %conj.negim = fneg fast double %conj.im
; CHECK-NEXT:    %conj = insertelement <2 x double> %[[AL_VAL:.+]], double %conj.negim, i64 1
; CHECK-NEXT:    store <2 x double> %conj, ptr %byref.conj, align 16
; CHECK-NEXT:    call void @zscal_(ptr %n, ptr %byref.conj, ptr %"x'", ptr %incx)

; CHECK-LABEL: define internal void @diffef_zdscal(ptr %n, ptr %alpha, ptr %"alpha'", ptr %x, ptr %"x'", ptr %incx)
; CHECK:         call void @zcopy_(ptr %n, ptr %x, ptr %incx, ptr %{{(malloccall|cache\.x)}}, ptr %byref.)
; CHECK:         call void @zdscal_(ptr %n, ptr %alpha, ptr %x, ptr %incx)
; CHECK:       invertentry:
; CHECK:         store double %[[RDALPHA:.+]], ptr %"alpha'", align 8
; CHECK-NEXT:    call void @zdscal_(ptr %n, ptr %alpha, ptr %"x'", ptr %incx)

; CHECK-LABEL: define internal { double } @diffef_cblas_zdscal(i32 %n, double %alpha, ptr %x, ptr %"x'", i32 %incx)
; CHECK:         call void @cblas_zcopy(i32 %n, ptr %x, i32 %incx, ptr %{{(malloccall|cache\.x)}}, i32 1)
; CHECK:         call void @cblas_zdscal(i32 %n, double %alpha, ptr %x, i32 %incx)
; CHECK:       invertentry:
; CHECK:         call void @cblas_zdscal(i32 %n, double %alpha, ptr %"x'", i32 %incx)

; CHECK-LABEL: define internal void @diffef_zaxpy(ptr %n, ptr %alpha, ptr %"alpha'", ptr %x, ptr %"x'", ptr %incx, ptr %y, ptr %"y'", ptr %incy)
; CHECK:       invertentry:
; CHECK:         store <2 x double> %[[AXPY_DA:.+]], ptr %"alpha'", align 8
; CHECK:         %conj.negim = fneg fast double %conj.im
; CHECK-NEXT:    %conj = insertelement <2 x double> %[[AXPY_AL:.+]], double %conj.negim, i64 1
; CHECK-NEXT:    store <2 x double> %conj, ptr %byref.conj, align 16
; CHECK-NEXT:    call void @zaxpy_(ptr %n, ptr %byref.conj, ptr %"y'", ptr %incy, ptr %"x'", ptr %incx)

; CHECK-LABEL: define internal void @diffef_zaxpby(ptr %n, ptr %alpha, ptr %"alpha'", ptr %x, ptr %"x'", ptr %incx, ptr %beta, ptr %"beta'", ptr %y, ptr %"y'", ptr %incy)
; CHECK:       invertentry:
; CHECK:         call void @zaxpy_(ptr %n, ptr %byref.conj, ptr %"y'", ptr %incy, ptr %"x'", ptr %incx)
; CHECK:         store <2 x double> %[[AXPBY_DB:.+]], ptr %"beta'", align 8
; CHECK:         call void @zscal_(ptr{{( readonly)?}} %n, ptr{{( readonly)?}} %byref.conj{{[0-9]*}}, ptr %"y'", ptr %byref.abs.inc.i)

; CHECK-LABEL: define internal void @diffef_zdotc(ptr %n, ptr %x, ptr %"x'", ptr %incx, ptr %y, ptr %"y'", ptr %incy, double %wr, double %wi, double %differeturn)
; CHECK:       invertentry:
; CHECK:         %conj.negim = fneg fast double %conj.im
; CHECK-NEXT:    %conj = insertelement <2 x double> %[[DOTC_DR:.+]], double %conj.negim, i64 1
; CHECK-NEXT:    store <2 x double> %conj, ptr %byref.conj, align 16
; CHECK-NEXT:    call void @zaxpy_(ptr %n, ptr %byref.conj, ptr %y, ptr %incy, ptr %"x'", ptr %incx)
; CHECK-NEXT:    call void @zaxpy_(ptr %n, ptr %ret, ptr %x, ptr %incx, ptr %"y'", ptr %incy)

; CHECK-LABEL: define internal void @diffef_zdotu(ptr %n, ptr %x, ptr %"x'", ptr %incx, ptr %y, ptr %"y'", ptr %incy, double %wr, double %wi, double %differeturn)
; CHECK:       invertentry:
; CHECK:         store <2 x double> %[[DOTU_SUM1:.+]], ptr %[[DOTU_DX:.+]], align 8
; CHECK:         store <2 x double> %[[DOTU_SUM2:.+]], ptr %[[DOTU_DY:.+]], align 8

; CHECK-LABEL: define internal void @diffef_cblas_zdotc_sub(i32 %n, ptr %x, ptr %"x'", i32 %incx, ptr %y, ptr %"y'", i32 %incy, ptr %res, ptr %"res'")
; CHECK:       invertentry:
; CHECK:         %conj.negim = fneg fast double %conj.im
; CHECK-NEXT:    %conj = insertelement <2 x double> %[[CSUB_DR:.+]], double %conj.negim, i64 1
; CHECK-NEXT:    store <2 x double> %conj, ptr %byref.conj, align 16
; CHECK-NEXT:    call void @cblas_zaxpy(i32 %n, ptr %byref.conj, ptr %y, i32 %incy, ptr %"x'", i32 %incx)
; CHECK-NEXT:    call void @cblas_zaxpy(i32 %n, ptr %"res'", ptr %x, i32 %incx, ptr %"y'", i32 %incy)
; CHECK:         store <2 x double> zeroinitializer, ptr %"res'", align 8

; CHECK-LABEL: define internal void @diffef_cblas_zdotu_sub(i32 %n, ptr %x, ptr %"x'", i32 %incx, ptr %y, ptr %"y'", i32 %incy, ptr %res, ptr %"res'")
; CHECK:       invertentry:
; CHECK:         store <2 x double> zeroinitializer, ptr %"res'", align 8

; CHECK-LABEL: define internal void @diffef_dznrm2(ptr %n, ptr %x, ptr %"x'", ptr %incx, double %differeturn)
; CHECK:         %r = call double @dznrm2_(ptr %n, ptr %x, ptr %incx)
; CHECK:       invertentry:
; CHECK-NOT:     @dznrm2_(
; CHECK:         store double %r, ptr %byref.primal.ret, align 8
; CHECK:         %[[DIV:.+]] = fdiv fast double %[[DR:.+]], %[[NRM_L:.+]]
; CHECK-NEXT:    %[[ISZ:.+]] = fcmp fast oeq double %[[NRM_L]], 0.000000e+00
; CHECK-NEXT:    %[[SAFE:.+]] = select fast i1 %[[ISZ]], double 0.000000e+00, double %[[DIV]]
; CHECK:         %to.complex = insertelement <2 x double> zeroinitializer, double %[[SAFE_L:.+]], i64 0
; CHECK-NEXT:    store <2 x double> %to.complex, ptr %byref.to.complex, align 16
; CHECK-NEXT:    call void @zaxpy_(ptr %n, ptr %byref.to.complex, ptr %x, ptr %incx, ptr %"x'", ptr %incx)

; CHECK-LABEL: define internal void @diffef_cblas_dznrm2(i32 %n, ptr %x, ptr %"x'", i32 %incx, double %differeturn)
; CHECK:         %r = call double @cblas_dznrm2(i32 %n, ptr %x, i32 %incx)
; CHECK:       invertentry:
; CHECK:         %[[CDIV:.+]] = fdiv fast double %[[CDR:.+]], %r
; CHECK-NEXT:    %[[CISZ:.+]] = fcmp fast oeq double %r, 0.000000e+00
; CHECK-NEXT:    %[[CSAFE:.+]] = select fast i1 %[[CISZ]], double 0.000000e+00, double %[[CDIV]]
; CHECK-NEXT:    %to.complex = insertelement <2 x double> zeroinitializer, double %[[CSAFE]], i64 0
; CHECK-NEXT:    store <2 x double> %to.complex, ptr %byref.to.complex, align 16
; CHECK-NEXT:    call void @cblas_zaxpy(i32 %n, ptr %byref.to.complex, ptr %x, i32 %incx, ptr %"x'", i32 %incx)

; CHECK-LABEL: define internal void @diffef_cublas_zdscal(ptr %h, i32 %n, ptr %alpha, ptr %"alpha'", ptr %x, ptr %"x'", i32 %incx)
; CHECK:       invertentry:
; CHECK:         call void @cublasDdot_v2(ptr %h,
; CHECK:         store double %[[NEW_DA:.+]], ptr %"alpha'", align 8
; CHECK:         call void @cublasZdscal_v2(ptr %h, i32 %n, ptr %alpha, ptr %"x'", i32 %incx)

; CHECK-LABEL: define internal void @diffef_cublas_zdotc(ptr %h, i32 %n, ptr %x, ptr %"x'", i32 %incx, ptr %y, ptr %"y'", i32 %incy, ptr %res, ptr %"res'")
; CHECK:       invertentry:
; CHECK:         call void @cublasZaxpy_v2(ptr %h, i32 %n, ptr %byref.conj, ptr %y, i32 %incy, ptr %"x'", i32 %incx)
; CHECK-NEXT:    call void @cublasZaxpy_v2(ptr %h, i32 %n, ptr %"res'", ptr %x, i32 %incx, ptr %"y'", i32 %incy)
; CHECK-NEXT:    call void @cudaMemset(ptr %"res'", i32 0, i64 16)

; CHECK-LABEL: define internal void @diffef_cublas_zdotu(ptr %h, i32 %n, ptr %x, ptr %"x'", i32 %incx, ptr %y, ptr %"y'", i32 %incy, ptr %res, ptr %"res'")
; CHECK:       invertentry:
; CHECK:         call void @cublasZcopy_v2(ptr %h, i32 %n, ptr{{( readonly)?}} %y, i32 %incy, ptr %conj.x.i, i32 1)
; CHECK:         call void @cublasDscal_v2(ptr %h, i32 %n, ptr %byref.caxpy.neg1.i, ptr %caxpy.im.i, i32 2)
; CHECK:         call void @cublasZaxpy_v2(ptr %h, i32 %n, ptr{{( readonly)?}} %"res'", ptr %conj.x.i, i32 1, ptr %"x'", i32 %incx)
; CHECK:         call void @cudaMemset(ptr %"res'", i32 0, i64 16)

; CHECK-LABEL: define internal void @diffef_zdotc_store(ptr %n, ptr %x, ptr %"x'", ptr %incx, ptr %y, ptr %"y'", ptr %incy, ptr %out, ptr %"out'")
; CHECK:       invertentry:
; CHECK:         call void @zaxpy_(ptr %byref.n, ptr %byref.conj, ptr %{{(malloccall2|cache\.y)}}, ptr %byref.int.one, ptr %"x'", ptr %byref.incx)
; CHECK-NEXT:    call void @zaxpy_(ptr %byref.n, ptr %ret, ptr %{{(malloccall|cache\.x)}}, ptr %byref.int.one, ptr %"y'", ptr %byref.incy)

; CHECK-LABEL: define internal void @diffef_cublas_dznrm2(ptr %h, i32 %n, ptr %x, ptr %"x'", i32 %incx, ptr %res, ptr %"res'")
; CHECK:       invertentry:
; CHECK:         call void @cublasDznrm2_v2(ptr %h, i32 %n, ptr %x, i32 %incx, ptr %[[TMP:.+]])
; CHECK:         call void @cublasZaxpy_v2(ptr %h, i32 %n, ptr %byref.to.complex, ptr %x, i32 %incx, ptr %"x'", i32 %incx)
; CHECK-NEXT:    call void @cudaMemset(ptr %"res'", i32 0, i64 8)
