; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -S -enzyme-detect-readthrow=0 | FileCheck %s

; CBLAS complex routines pass alpha and beta by const void* pointer rather than
; by value. Verify that cblas_zgemm forward mode attributes alpha/beta as
; readonly nocapture, materializes {1.0, 0.0} by reference for the second gemm,
; and compares shadow vs primal pointers under runtime activity.

declare void @cblas_zgemm(i32, i32, i32, i32, i32, i32, ptr, ptr, i32, ptr, i32, ptr, ptr, i32)
declare void @__enzyme_fwddiff(...)

@enzyme_runtime_activity = external global i32

define void @f(ptr %alpha, ptr %A, ptr %B, ptr %beta, ptr %C) {
entry:
  call void @cblas_zgemm(i32 102, i32 111, i32 111, i32 4, i32 4, i32 4, ptr %alpha, ptr %A, i32 4, ptr %B, i32 4, ptr %beta, ptr %C, i32 4)
  ret void
}

define void @active(ptr %alpha, ptr %dalpha, ptr %A, ptr %dA, ptr %B, ptr %dB, ptr %beta, ptr %dbeta, ptr %C, ptr %dC) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f, metadata !"enzyme_dup", ptr %alpha, ptr %dalpha, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_dup", ptr %beta, ptr %dbeta, metadata !"enzyme_dup", ptr %C, ptr %dC)
  ret void
}

define void @active_rt(ptr %alpha, ptr %dalpha, ptr %A, ptr %dA, ptr %B, ptr %dB, ptr %beta, ptr %dbeta, ptr %C, ptr %dC) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f, metadata !"enzyme_runtime_activity", metadata !"enzyme_dup", ptr %alpha, ptr %dalpha, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_dup", ptr %B, ptr %dB, metadata !"enzyme_dup", ptr %beta, ptr %dbeta, metadata !"enzyme_dup", ptr %C, ptr %dC)
  ret void
}

; CHECK: declare void @cblas_zgemm(i32, i32 "enzyme_inactive", i32 "enzyme_inactive", i32 "enzyme_inactive", i32 "enzyme_inactive", i32 "enzyme_inactive", ptr {{(nocapture|captures\(none\))}} readonly, ptr {{(nocapture|captures\(none\))}} readonly, i32 "enzyme_inactive", ptr {{(nocapture|captures\(none\))}} readonly, i32 "enzyme_inactive", ptr {{(nocapture|captures\(none\))}} readonly, ptr {{(nocapture|captures\(none\))}}, i32 "enzyme_inactive")

; CHECK-LABEL: define internal void @fwddiffef(ptr %alpha, ptr %"alpha'", ptr %A, ptr %"A'", ptr %B, ptr %"B'", ptr %beta, ptr %"beta'", ptr %C, ptr %"C'")
; CHECK-NEXT: entry:
; CHECK-NEXT:   %byref.constant.fp.1 = alloca <2 x double>, align 16
; CHECK-NEXT:   %byref.constant.fp.11 = alloca <2 x double>, align 16
; CHECK-NEXT:   %byref.constant.fp.12 = alloca <2 x double>, align 16
; CHECK-NEXT:   store <2 x double> <double 1.000000e+00, double 0.000000e+00>, ptr %byref.constant.fp.1, align 16
; CHECK-NEXT:   call void @cblas_zgemm(i32 102, i32 111, i32 111, i32 4, i32 4, i32 4, ptr %alpha, ptr %A, i32 4, ptr %"B'", i32 4, ptr %beta, ptr %"C'", i32 4)
; CHECK-NEXT:   store <2 x double> <double 1.000000e+00, double 0.000000e+00>, ptr %byref.constant.fp.11, align 16
; CHECK-NEXT:   call void @cblas_zgemm(i32 102, i32 111, i32 111, i32 4, i32 4, i32 4, ptr %alpha, ptr %"A'", i32 4, ptr %B, i32 4, ptr %byref.constant.fp.11, ptr %"C'", i32 4)
; CHECK-NEXT:   store <2 x double> <double 1.000000e+00, double 0.000000e+00>, ptr %byref.constant.fp.12, align 16
; CHECK-NEXT:   call void @cblas_zgemm(i32 102, i32 111, i32 111, i32 4, i32 4, i32 4, ptr %"alpha'", ptr %A, i32 4, ptr %B, i32 4, ptr %byref.constant.fp.12, ptr %"C'", i32 4)
; CHECK:        %[[DBETA_VAL:.+]] = load <2 x double>, ptr %"beta'", align 8
; CHECK:        call void @cblas_zaxpy(i32 16, ptr %"beta'", ptr %[[C_PTR:.+]], i32 1, ptr %[[DC_PTR:.+]], i32 1)
; CHECK:        call void @cblas_zgemm(i32 102, i32 111, i32 111, i32 4, i32 4, i32 4, ptr %alpha, ptr %A, i32 4, ptr %B, i32 4, ptr %beta, ptr %C, i32 4)
; CHECK-NEXT:   ret void

; CHECK-LABEL: define internal void @fwddiffef.1(ptr %alpha, ptr %"alpha'", ptr %A, ptr %"A'", ptr %B, ptr %"B'", ptr %beta, ptr %"beta'", ptr %C, ptr %"C'")
; CHECK-NEXT: entry:
; CHECK-NEXT:   %byref.constant.fp.1 = alloca <2 x double>, align 16
; CHECK-NEXT:   %byref.constant.fp.11 = alloca <2 x double>, align 16
; CHECK-NEXT:   %byref.constant.fp.12 = alloca <2 x double>, align 16
; CHECK-NEXT:   %rt.active.alpha = icmp ne ptr %"alpha'", %alpha
; CHECK-NEXT:   %rt.active.A = icmp ne ptr %"A'", %A
; CHECK-NEXT:   %rt.active.B = icmp ne ptr %"B'", %B
; CHECK-NEXT:   %rt.active.beta = icmp ne ptr %"beta'", %beta
; CHECK-NEXT:   %rt.active.C = icmp ne ptr %"C'", %C
; CHECK:        call void @cblas_zgemm(i32 102, i32 111, i32 111, i32 4, i32 4, i32 4, ptr %alpha, ptr %A, i32 4, ptr %"B'", i32 4, ptr %beta, ptr %"C'", i32 4)
; CHECK:        call void @cblas_zgemm(i32 102, i32 111, i32 111, i32 4, i32 4, i32 4, ptr %alpha, ptr %"A'", i32 4, ptr %B, i32 4, ptr %[[BETA1:.+]], ptr %"C'", i32 4)
; CHECK:        call void @cblas_zgemm(i32 102, i32 111, i32 111, i32 4, i32 4, i32 4, ptr %"alpha'", ptr %A, i32 4, ptr %B, i32 4, ptr %[[BETA2:.+]], ptr %"C'", i32 4)
; CHECK:        call void @cblas_zgemm(i32 102, i32 111, i32 111, i32 4, i32 4, i32 4, ptr %alpha, ptr %A, i32 4, ptr %B, i32 4, ptr %beta, ptr %C, i32 4)
; CHECK-NEXT:   ret void
