; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -enzyme -enzyme-preopt=false -S | FileCheck %s; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -S | FileCheck %s

; The forward derivative of nrm2 is dot(x, dx) / nrm2(x). Where the call is
; kept, it divides by the norm the call returned instead of computing the
; norm a second time; where only the derivative is wanted, the norm is
; computed once, for the derivative.

declare double @cblas_dnrm2(i32, ptr, i32)
declare double @llvm.sin.f64(double)

declare double @__enzyme_fwddiff(...)
declare [2 x double] @__enzyme_fwddiff2(...)

define double @f_sin(i32 %n, ptr %x) {
entry:
  %r = call double @cblas_dnrm2(i32 %n, ptr %x, i32 1)
  %s = call double @llvm.sin.f64(double %r)
  ret double %s
}

define double @f_nrm2(i32 %n, ptr %x) {
entry:
  %r = call double @cblas_dnrm2(i32 %n, ptr %x, i32 1)
  ret double %r
}

define double @fwd_sin(i32 %n, ptr %x, ptr %dx) {
entry:
  %r = call double (...) @__enzyme_fwddiff(ptr @f_sin, metadata !"enzyme_const", i32 %n, metadata !"enzyme_dup", ptr %x, ptr %dx)
  ret double %r
}

define [2 x double] @fwd_width2(i32 %n, ptr %x, ptr %dx0, ptr %dx1) {
entry:
  %r = call [2 x double] (...) @__enzyme_fwddiff2(ptr @f_sin, metadata !"enzyme_width", i64 2, metadata !"enzyme_const", i32 %n, metadata !"enzyme_dup", ptr %x, ptr %dx0, ptr %dx1)
  ret [2 x double] %r
}

; only the derivative of the norm is returned
define double @fwd_nrm2(i32 %n, ptr %x, ptr %dx) {
entry:
  %r = call double (...) @__enzyme_fwddiff(ptr @f_nrm2, metadata !"enzyme_const", i32 %n, metadata !"enzyme_dup", ptr %x, ptr %dx)
  ret double %r
}

; CHECK-LABEL: define internal double @fwddiffef_sin(i32 %n, ptr nocapture readonly %x, ptr nocapture %"x'")
; CHECK-NEXT: entry:
; CHECK-NEXT: %r = call double @cblas_dnrm2(i32 %n, ptr %x, i32 1)
; CHECK-NEXT: %[[DOT:.+]] = call fast double @cblas_ddot(i32 %n, ptr nocapture readonly %x, i32 1, ptr nocapture readonly %"x'", i32 1)
; CHECK-NEXT: %[[DIV:.+]] = fdiv fast double %[[DOT]], %r
; CHECK-NEXT: %[[ISZERO:.+]] = fcmp fast oeq double %r, 0.000000e+00
; CHECK-NEXT: %[[DR:.+]] = select fast i1 %[[ISZERO]], double 0.000000e+00, double %[[DIV]]
; CHECK-NEXT: %[[COS:.+]] = call fast double @llvm.cos.f64(double %r)
; CHECK-NEXT: %[[RES:.+]] = fmul fast double %[[DR]], %[[COS]]
; CHECK-NEXT: ret double %[[RES]]

; CHECK-LABEL: define internal [2 x double] @fwddiffe2f_sin(i32 %n, ptr nocapture readonly %x, [2 x ptr] %"x'")
; CHECK-NEXT: entry:
; CHECK-NEXT: %r = call double @cblas_dnrm2(i32 %n, ptr %x, i32 1)
; CHECK-NEXT: %[[DX0:.+]] = extractvalue [2 x ptr] %"x'", 0
; CHECK-NEXT: %[[DOT0:.+]] = call fast double @cblas_ddot(i32 %n, ptr nocapture readonly %x, i32 1, ptr nocapture readonly %[[DX0]], i32 1)
; CHECK-NEXT: %[[DIV0:.+]] = fdiv fast double %[[DOT0]], %r
; CHECK-NEXT: %[[ISZERO0:.+]] = fcmp fast oeq double %r, 0.000000e+00
; CHECK-NEXT: %[[DR0:.+]] = select fast i1 %[[ISZERO0]], double 0.000000e+00, double %[[DIV0]]
; CHECK-NEXT: %[[DX1:.+]] = extractvalue [2 x ptr] %"x'", 1
; CHECK-NEXT: %[[DOT1:.+]] = call fast double @cblas_ddot(i32 %n, ptr nocapture readonly %x, i32 1, ptr nocapture readonly %[[DX1]], i32 1)
; CHECK-NEXT: %[[DIV1:.+]] = fdiv fast double %[[DOT1]], %r
; CHECK-NEXT: %[[ISZERO1:.+]] = fcmp fast oeq double %r, 0.000000e+00
; CHECK-NEXT: %[[DR1:.+]] = select fast i1 %[[ISZERO1]], double 0.000000e+00, double %[[DIV1]]
; CHECK-NEXT: %[[COS:.+]] = call fast double @llvm.cos.f64(double %r)
; CHECK-NOT: @cblas_dnrm2(
; CHECK: ret [2 x double]

; CHECK-LABEL: define internal double @fwddiffef_nrm2(i32 %n, ptr nocapture readonly %x, ptr nocapture %"x'")
; CHECK-NEXT: entry:
; CHECK-NEXT: %[[DOT:.+]] = call fast double @cblas_ddot(i32 %n, ptr nocapture readonly %x, i32 1, ptr nocapture readonly %"x'", i32 1)
; CHECK-NEXT: %[[NRM:.+]] = call fast double @cblas_dnrm2(i32 %n, ptr %x, i32 1)
; CHECK-NEXT: %[[DIV:.+]] = fdiv fast double %[[DOT]], %[[NRM]]
; CHECK-NEXT: %[[ISZERO:.+]] = fcmp fast oeq double %[[NRM]], 0.000000e+00
; CHECK-NEXT: %[[RES:.+]] = select fast i1 %[[ISZERO]], double 0.000000e+00, double %[[DIV]]
; CHECK-NEXT: ret double %[[RES]]
