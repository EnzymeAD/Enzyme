; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -S -enzyme-detect-readthrow=0 | FileCheck %s

; Forward-mode complex Level-1 BLAS derivatives across Fortran, CBLAS, and
; cuBLAS: rscal (zdscal), dotc/dotu (value + CBLAS _sub + runtime activity),
; and nrm2 (dznrm2).

declare void @zdscal_(ptr, ptr, ptr, ptr)
declare { double, double } @zdotc_(ptr, ptr, ptr, ptr, ptr)
declare { double, double } @zdotu_(ptr, ptr, ptr, ptr, ptr)
declare double @dznrm2_(ptr, ptr, ptr)

declare void @cblas_zdscal(i32, double, ptr, i32)
declare void @cblas_zdotc_sub(i32, ptr, i32, ptr, i32, ptr)
declare void @cblas_zdotu_sub(i32, ptr, i32, ptr, i32, ptr)
declare double @cblas_dznrm2(i32, ptr, i32)

declare i32 @cublasZdscal_v2(ptr, i32, ptr, ptr, i32)
declare i32 @cublasZdotc_v2(ptr, i32, ptr, i32, ptr, i32, ptr)
declare i32 @cublasDznrm2_v2(ptr, i32, ptr, i32, ptr)

declare void @__enzyme_fwddiff(...)

define void @f_zdscal(ptr %n, ptr %alpha, ptr %x, ptr %incx) {
entry:
  call void @zdscal_(ptr %n, ptr %alpha, ptr %x, ptr %incx)
  ret void
}

define void @fwd_zdscal(ptr %n, ptr %alpha, ptr %dalpha, ptr %x, ptr %dx, ptr %incx) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_zdscal, metadata !"enzyme_const", ptr %n, metadata !"enzyme_dup", ptr %alpha, ptr %dalpha, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %incx)
  ret void
}

define void @f_cblas_zdscal(i32 %n, double %alpha, ptr %x, i32 %incx) {
entry:
  call void @cblas_zdscal(i32 %n, double %alpha, ptr %x, i32 %incx)
  ret void
}

define void @fwd_cblas_zdscal(i32 %n, double %alpha, double %dalpha, ptr %x, ptr %dx, i32 %incx) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_cblas_zdscal, metadata !"enzyme_const", i32 %n, metadata !"enzyme_dup", double %alpha, double %dalpha, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i32 %incx)
  ret void
}

define { double, double } @f_zdotc(ptr %n, ptr %x, ptr %incx, ptr %y, ptr %incy) {
entry:
  %r = call { double, double } @zdotc_(ptr %n, ptr %x, ptr %incx, ptr %y, ptr %incy)
  ret { double, double } %r
}

define { double, double } @fwd_zdotc(ptr %n, ptr %x, ptr %dx, ptr %incx, ptr %y, ptr %dy, ptr %incy) {
entry:
  %r = call { double, double } (...) @__enzyme_fwddiff(ptr @f_zdotc, metadata !"enzyme_const", ptr %n, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %incx, metadata !"enzyme_dup", ptr %y, ptr %dy, metadata !"enzyme_const", ptr %incy)
  ret { double, double } %r
}

define { double, double } @f_zdotu(ptr %n, ptr %x, ptr %incx, ptr %y, ptr %incy) {
entry:
  %r = call { double, double } @zdotu_(ptr %n, ptr %x, ptr %incx, ptr %y, ptr %incy)
  ret { double, double } %r
}

define { double, double } @fwd_zdotu(ptr %n, ptr %x, ptr %dx, ptr %incx, ptr %y, ptr %dy, ptr %incy) {
entry:
  %r = call { double, double } (...) @__enzyme_fwddiff(ptr @f_zdotu, metadata !"enzyme_const", ptr %n, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %incx, metadata !"enzyme_dup", ptr %y, ptr %dy, metadata !"enzyme_const", ptr %incy)
  ret { double, double } %r
}

define void @f_cblas_zdotc_sub(i32 %n, ptr %x, i32 %incx, ptr %y, i32 %incy, ptr %res) {
entry:
  call void @cblas_zdotc_sub(i32 %n, ptr %x, i32 %incx, ptr %y, i32 %incy, ptr %res)
  ret void
}

define void @fwd_cblas_zdotc_sub(i32 %n, ptr %x, ptr %dx, i32 %incx, ptr %y, ptr %dy, i32 %incy, ptr %res, ptr %dres) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_cblas_zdotc_sub, metadata !"enzyme_const", i32 %n, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i32 %incx, metadata !"enzyme_dup", ptr %y, ptr %dy, metadata !"enzyme_const", i32 %incy, metadata !"enzyme_dup", ptr %res, ptr %dres)
  ret void
}

define void @fwd_cblas_zdotc_sub_rt(i32 %n, ptr %x, ptr %dx, i32 %incx, ptr %y, ptr %dy, i32 %incy, ptr %res, ptr %dres) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_cblas_zdotc_sub, metadata !"enzyme_runtime_activity", metadata !"enzyme_const", i32 %n, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i32 %incx, metadata !"enzyme_dup", ptr %y, ptr %dy, metadata !"enzyme_const", i32 %incy, metadata !"enzyme_dup", ptr %res, ptr %dres)
  ret void
}

define double @f_dznrm2(ptr %n, ptr %x, ptr %incx) {
entry:
  %r = call double @dznrm2_(ptr %n, ptr %x, ptr %incx)
  ret double %r
}

define double @fwd_dznrm2(ptr %n, ptr %x, ptr %dx, ptr %incx) {
entry:
  %r = call double (...) @__enzyme_fwddiff(ptr @f_dznrm2, metadata !"enzyme_const", ptr %n, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %incx)
  ret double %r
}

define double @f_cblas_dznrm2(i32 %n, ptr %x, i32 %incx) {
entry:
  %r = call double @cblas_dznrm2(i32 %n, ptr %x, i32 %incx)
  ret double %r
}

define double @fwd_cblas_dznrm2(i32 %n, ptr %x, ptr %dx, i32 %incx) {
entry:
  %r = call double (...) @__enzyme_fwddiff(ptr @f_cblas_dznrm2, metadata !"enzyme_const", i32 %n, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i32 %incx)
  ret double %r
}

define void @f_cublas_zdscal(ptr %h, i32 %n, ptr %alpha, ptr %x, i32 %incx) {
entry:
  %st = call i32 @cublasZdscal_v2(ptr %h, i32 %n, ptr %alpha, ptr %x, i32 %incx)
  ret void
}

define void @fwd_cublas_zdscal(ptr %h, i32 %n, ptr %alpha, ptr %dalpha, ptr %x, ptr %dx, i32 %incx) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_cublas_zdscal, metadata !"enzyme_const", ptr %h, metadata !"enzyme_const", i32 %n, metadata !"enzyme_dup", ptr %alpha, ptr %dalpha, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i32 %incx)
  ret void
}

define void @f_cublas_zdotc(ptr %h, i32 %n, ptr %x, i32 %incx, ptr %y, i32 %incy, ptr %res) {
entry:
  %st = call i32 @cublasZdotc_v2(ptr %h, i32 %n, ptr %x, i32 %incx, ptr %y, i32 %incy, ptr %res)
  ret void
}

define void @fwd_cublas_zdotc(ptr %h, i32 %n, ptr %x, ptr %dx, i32 %incx, ptr %y, ptr %dy, i32 %incy, ptr %res, ptr %dres) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_cublas_zdotc, metadata !"enzyme_const", ptr %h, metadata !"enzyme_const", i32 %n, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i32 %incx, metadata !"enzyme_dup", ptr %y, ptr %dy, metadata !"enzyme_const", i32 %incy, metadata !"enzyme_dup", ptr %res, ptr %dres)
  ret void
}

define void @fwd_cublas_zdotc_rt(ptr %h, i32 %n, ptr %x, ptr %dx, i32 %incx, ptr %y, ptr %dy, i32 %incy, ptr %res, ptr %dres) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_cublas_zdotc, metadata !"enzyme_runtime_activity", metadata !"enzyme_const", ptr %h, metadata !"enzyme_const", i32 %n, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i32 %incx, metadata !"enzyme_dup", ptr %y, ptr %dy, metadata !"enzyme_const", i32 %incy, metadata !"enzyme_dup", ptr %res, ptr %dres)
  ret void
}

define void @f_cublas_dznrm2(ptr %h, i32 %n, ptr %x, i32 %incx, ptr %res) {
entry:
  %st = call i32 @cublasDznrm2_v2(ptr %h, i32 %n, ptr %x, i32 %incx, ptr %res)
  ret void
}

define void @fwd_cublas_dznrm2(ptr %h, i32 %n, ptr %x, ptr %dx, i32 %incx, ptr %res, ptr %dres) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_cublas_dznrm2, metadata !"enzyme_const", ptr %h, metadata !"enzyme_const", i32 %n, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i32 %incx, metadata !"enzyme_dup", ptr %res, ptr %dres)
  ret void
}

; CHECK-LABEL: define internal void @fwddiffef_zdscal(ptr %n, ptr %alpha, ptr %"alpha'", ptr %x, ptr %"x'", ptr %incx)
; CHECK:         call void @zdscal_(ptr %n, ptr %alpha, ptr %"x'", ptr %incx)
; CHECK:         %to.complex = insertelement <2 x double> zeroinitializer, double %[[DA_VAL:.+]], i64 0
; CHECK-NEXT:    store <2 x double> %to.complex, ptr %byref.to.complex, align 16
; CHECK-NEXT:    call void @zaxpy_(ptr %n, ptr %byref.to.complex, ptr %x, ptr %incx, ptr %"x'", ptr %incx)
; CHECK-NEXT:    call void @zdscal_(ptr %n, ptr %alpha, ptr %x, ptr %incx)

; CHECK-LABEL: define internal void @fwddiffef_cblas_zdscal(i32 %n, double %alpha, double %"alpha'", ptr %x, ptr %"x'", i32 %incx)
; CHECK:         call void @cblas_zdscal(i32 %n, double %alpha, ptr %"x'", i32 %incx)
; CHECK-NEXT:    %to.complex = insertelement <2 x double> zeroinitializer, double %"alpha'", i64 0
; CHECK-NEXT:    store <2 x double> %to.complex, ptr %byref.to.complex, align 16
; CHECK-NEXT:    call void @cblas_zaxpy(i32 %n, ptr %byref.to.complex, ptr %x, i32 %incx, ptr %"x'", i32 %incx)
; CHECK-NEXT:    call void @cblas_zdscal(i32 %n, double %alpha, ptr %x, i32 %incx)

; CHECK-LABEL: define internal { double, double } @fwddiffef_zdotc(ptr %n, ptr %x, ptr %"x'", ptr %incx, ptr %y, ptr %"y'", ptr %incy)
; CHECK:         ret { double, double } %[[DOTC_RET:.+]]

; CHECK-LABEL: define internal { double, double } @fwddiffef_zdotu(ptr %n, ptr %x, ptr %"x'", ptr %incx, ptr %y, ptr %"y'", ptr %incy)
; CHECK:         ret { double, double } %[[DOTU_RET:.+]]

; CHECK-LABEL: define internal void @fwddiffef_cblas_zdotc_sub(i32 %n, ptr %x, ptr %"x'", i32 %incx, ptr %y, ptr %"y'", i32 %incy, ptr %res, ptr %"res'")
; CHECK:         %[[D1:.+]] = call fast <2 x double> @__enzyme_dotc_cblas_z_i32_p0_i32_p0_i32_v2_f64(i32 %n, ptr{{( readonly)?}} %"x'", i32 %incx, ptr{{( readonly)?}} %y, i32 %incy)
; CHECK-NEXT:    store <2 x double> %[[D1]], ptr %"res'", align 8
; CHECK:         %[[D2:.+]] = call fast <2 x double> @__enzyme_dotc_cblas_z_i32_p0_i32_p0_i32_v2_f64(i32 %n, ptr{{( readonly)?}} %x, i32 %incx, ptr{{( readonly)?}} %"y'", i32 %incy)
; CHECK:         store <2 x double> %[[DSUM:.+]], ptr %"res'", align 8
; CHECK:         call void @cblas_zdotc_sub(i32 %n, ptr %x, i32 %incx, ptr %y, i32 %incy, ptr %res)

; CHECK-LABEL: define internal void @fwddiffef_cblas_zdotc_sub.1(i32 %n, ptr %x, ptr %"x'", i32 %incx, ptr %y, ptr %"y'", i32 %incy, ptr %res, ptr %"res'")
; CHECK:         %rt.active.x = icmp ne ptr %"x'", %x
; CHECK-NEXT:    %rt.active.y = icmp ne ptr %"y'", %y
; CHECK-NEXT:    %rt.active.res = icmp ne ptr %"res'", %res
; CHECK:         call void @__enzyme_dotc_sub_add_cblas_z_i32_p0_i32_p0_i32_i32_p0(i32 %n, ptr{{( readonly)?}} %"x'", i32 %incx, ptr{{( readonly)?}} %y, i32 %incy, i32 0, ptr %"res'")
; CHECK:         call void @__enzyme_dotc_sub_add_cblas_z_i32_p0_i32_p0_i32_i32_p0(i32 %n, ptr{{( readonly)?}} %x, i32 %incx, ptr{{( readonly)?}} %"y'", i32 %incy, i32 %[[ACCUM:.+]], ptr %"res'")
; CHECK:         call void @__enzyme_scalar_zero_cblas_z_p0(ptr %"res'")
; CHECK:         call void @cblas_zdotc_sub(i32 %n, ptr %x, i32 %incx, ptr %y, i32 %incy, ptr %res)

; CHECK-LABEL: define internal double @fwddiffef_dznrm2(ptr %n, ptr %x, ptr %"x'", ptr %incx)
; CHECK:         %[[FNRM:.+]] = call fast double @dznrm2_(ptr %n, ptr %x, ptr %incx)
; CHECK:         %[[FDIV:.+]] = fdiv fast double %res.i, %[[FNRM_L:.+]]
; CHECK-NEXT:    %[[FISZ:.+]] = fcmp fast oeq double %[[FNRM_L]], 0.000000e+00
; CHECK-NEXT:    %[[FSAFE:.+]] = select fast i1 %[[FISZ]], double 0.000000e+00, double %[[FDIV]]
; CHECK-NEXT:    ret double %[[FSAFE]]

; CHECK-LABEL: define internal double @fwddiffef_cblas_dznrm2(i32 %n, ptr %x, ptr %"x'", i32 %incx)
; CHECK:         %[[CFNRM:.+]] = call fast double @cblas_dznrm2(i32 %n, ptr %x, i32 %incx)
; CHECK-NEXT:    %[[CFDIV:.+]] = fdiv fast double %res.i, %[[CFNRM]]
; CHECK-NEXT:    %[[CFISZ:.+]] = fcmp fast oeq double %[[CFNRM]], 0.000000e+00
; CHECK-NEXT:    %[[CFSAFE:.+]] = select fast i1 %[[CFISZ]], double 0.000000e+00, double %[[CFDIV]]
; CHECK-NEXT:    ret double %[[CFSAFE]]

; CHECK-LABEL: define internal void @fwddiffef_cublas_zdscal(ptr %h, i32 %n, ptr %alpha, ptr %"alpha'", ptr %x, ptr %"x'", i32 %incx)
; CHECK:         call void @cublasZdscal_v2(ptr %h, i32 %n, ptr %alpha, ptr %"x'", i32 %incx)
; CHECK:         %to.complex = insertelement <2 x double> zeroinitializer, double %[[CDA:.+]], i64 0
; CHECK-NEXT:    store <2 x double> %to.complex, ptr %byref.to.complex, align 16
; CHECK-NEXT:    call void @cublasZaxpy_v2(ptr %h, i32 %n, ptr %byref.to.complex, ptr %x, i32 %incx, ptr %"x'", i32 %incx)
; CHECK-NEXT:    %st = call i32 @cublasZdscal_v2(ptr %h, i32 %n, ptr %alpha, ptr %x, i32 %incx)

; CHECK-LABEL: define internal void @fwddiffef_cublas_zdotc(ptr %h, i32 %n, ptr %x, ptr %"x'", i32 %incx, ptr %y, ptr %"y'", i32 %incy, ptr %res, ptr %"res'")
; CHECK:         call i32 @cublasZdotc_v2(ptr %h, i32 %n, ptr{{( readonly)?}} %"x'", i32 %incx, ptr{{( readonly)?}} %y, i32 %incy, ptr %dot.res.i)
; CHECK:         call i32 @cublasZdotc_v2(ptr %h, i32 %n, ptr{{( readonly)?}} %x, i32 %incx, ptr{{( readonly)?}} %"y'", i32 %incy, ptr %dot.res.i1)
; CHECK:         %[[CUDOT_SUM:.+]] = fadd fast <2 x double> %dot.val.i, %dot.val.i2
; CHECK-NEXT:    store <2 x double> %[[CUDOT_SUM]], ptr %"res'", align 8
; CHECK-NEXT:    %st = call i32 @cublasZdotc_v2(ptr %h, i32 %n, ptr %x, i32 %incx, ptr %y, i32 %incy, ptr %res)

; CHECK-LABEL: define internal void @fwddiffef_cublas_zdotc.2(ptr %h, i32 %n, ptr %x, ptr %"x'", i32 %incx, ptr %y, ptr %"y'", i32 %incy, ptr %res, ptr %"res'")
; CHECK:         %rt.active.res = icmp ne ptr %"res'", %res
; CHECK-NEXT:    %rt.active.x = icmp ne ptr %"x'", %x
; CHECK-NEXT:    %rt.active.y = icmp ne ptr %"y'", %y
; CHECK:         call fast <2 x double> @__enzyme_dotc_cublasZ_v2_p0_i32_p0_i32_p0_i32_v2_f64(ptr %h, i32 %n, ptr{{( readonly)?}} %"x'", i32 %incx, ptr{{( readonly)?}} %y, i32 %incy)
; CHECK:         call fast <2 x double> @__enzyme_dotc_cublasZ_v2_p0_i32_p0_i32_p0_i32_v2_f64(ptr %h, i32 %n, ptr{{( readonly)?}} %x, i32 %incx, ptr{{( readonly)?}} %"y'", i32 %incy)
; CHECK:         br i1 %rt.active.res, label %store.i, label %__enzyme_if_store_v2_f64_p0_a8.exit
; CHECK:       store.i:
; CHECK-NEXT:    store <2 x double> %[[CURT_SUM:.+]], ptr %"res'", align 8
; CHECK:         %st = call i32 @cublasZdotc_v2(ptr %h, i32 %n, ptr %x, i32 %incx, ptr %y, i32 %incy, ptr %res)

; CHECK-LABEL: define internal void @fwddiffef_cublas_dznrm2(ptr %h, i32 %n, ptr %x, ptr %"x'", i32 %incx, ptr %res, ptr %"res'")
; CHECK:         call void @cublasDdot_v2(ptr %h, i32 %{{.+}}, ptr{{( readonly)?}} %x, i32 1, ptr{{( readonly)?}} %"x'", i32 1, ptr %rdot.res.i)
; CHECK:         call void @cublasDznrm2_v2(ptr %h, i32 %n, ptr %x, i32 %incx, ptr %[[CUNRM_TMP:.+]])
; CHECK:         %[[CUNRM_DIV:.+]] = fdiv fast double %res.i, %[[CUNRM_L:.+]]
; CHECK-NEXT:    %[[CUNRM_ISZ:.+]] = fcmp fast oeq double %[[CUNRM_L]], 0.000000e+00
; CHECK-NEXT:    %[[CUNRM_SAFE:.+]] = select fast i1 %[[CUNRM_ISZ]], double 0.000000e+00, double %[[CUNRM_DIV]]
; CHECK-NEXT:    store double %[[CUNRM_SAFE]], ptr %"res'", align 8
; CHECK-NEXT:    %st = call i32 @cublasDznrm2_v2(ptr %h, i32 %n, ptr %x, i32 %incx, ptr %res)
