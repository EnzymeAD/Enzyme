; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -enzyme -enzyme-preopt=false -S | FileCheck %s; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -S | FileCheck %s

; The forward derivative of nrm2 is dot(x, dx) / nrm2(x). In split forward
; mode it divides by the norm the call returned, which is read from the tape,
; instead of computing the norm a second time.

declare double @cblas_dnrm2(i32, ptr, i32)
declare double @llvm.sin.f64(double)

declare { ptr, double } @__enzyme_augmentfwd(...)
declare double @__enzyme_fwdsplit(...)

define double @f_sin(i32 %n, ptr %x) {
entry:
  %r = call double @cblas_dnrm2(i32 %n, ptr %x, i32 1)
  %s = call double @llvm.sin.f64(double %r)
  ret double %s
}

define double @fwd_split(i32 %n, ptr %x, ptr %dx) {
entry:
  %aug = call { ptr, double } (...) @__enzyme_augmentfwd(ptr @f_sin, metadata !"enzyme_const", i32 %n, metadata !"enzyme_dup", ptr %x, ptr %dx)
  %tape = extractvalue { ptr, double } %aug, 0
  %r = call double (...) @__enzyme_fwdsplit(ptr @f_sin, metadata !"enzyme_const", i32 %n, metadata !"enzyme_dup", ptr %x, ptr %dx, ptr %tape)
  ret double %r
}

; CHECK-LABEL: define internal { ptr, double } @augmented_f_sin(i32 %n, ptr nocapture readonly %x, ptr nocapture %"x'")
; CHECK: %r = call double @cblas_dnrm2(i32 %n, ptr %x, i32 1)
; CHECK-NEXT: %[[TSLOT:.+]] = getelementptr inbounds { ptr, double }, ptr %{{.+}}, i32 0, i32 1
; CHECK-NEXT: store double %r, ptr %[[TSLOT]], align 8

; CHECK-LABEL: define internal double @fwddiffef_sin{{(\.[0-9]+)?}}(i32 %n, ptr nocapture readonly %x, ptr nocapture %"x'", ptr %tapeArg)
; CHECK-NEXT: entry:
; CHECK-NEXT: %truetape = load { ptr, double }, ptr %tapeArg, align 8
; CHECK-NEXT: tail call void @free(ptr nonnull %tapeArg)
; CHECK-NEXT: %[[XCOPY:.+]] = extractvalue { ptr, double } %truetape, 0
; CHECK-NEXT: %r = extractvalue { ptr, double } %truetape, 1
; CHECK-NEXT: %[[DOT:.+]] = call fast double @cblas_ddot(i32 %n, ptr nocapture readonly %[[XCOPY]], i32 1, ptr nocapture readonly %"x'", i32 1)
; CHECK-NEXT: %[[DIV:.+]] = fdiv fast double %[[DOT]], %r
; CHECK-NEXT: %[[ISZERO:.+]] = fcmp fast oeq double %r, 0.000000e+00
; CHECK-NEXT: %[[DR:.+]] = select fast i1 %[[ISZERO]], double 0.000000e+00, double %[[DIV]]
; CHECK-NEXT: tail call void @free(ptr nonnull %[[XCOPY]])
; CHECK-NEXT: %[[COS:.+]] = call fast double @llvm.cos.f64(double %r)
; CHECK-NEXT: %[[RES:.+]] = fmul fast double %[[DR]], %[[COS]]
; CHECK-NEXT: ret double %[[RES]]
