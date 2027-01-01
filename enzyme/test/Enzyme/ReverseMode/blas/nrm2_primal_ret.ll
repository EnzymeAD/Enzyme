; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -enzyme -enzyme-preopt=false -S | FileCheck %s; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -S | FileCheck %s

; The reverse rule of nrm2 scales x by dret / nrm2(x). It reads the norm the
; call returned, which is kept for the reverse pass (on the tape when the
; reverse pass is a separate function or the call is in a loop), instead of
; computing the norm a second time.

declare double @cblas_dnrm2(i32, ptr, i32)
declare void @cblas_dscal(i32, double, ptr, i32)
declare double @llvm.sin.f64(double)

declare void @__enzyme_autodiff(...)
declare { ptr, double } @__enzyme_augmentfwd(...)
declare void @__enzyme_reverse(...)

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

; x is overwritten after its norm was taken
define void @f_normalize(i32 %n, ptr %x) {
entry:
  %r = call double @cblas_dnrm2(i32 %n, ptr %x, i32 1)
  %inv = fdiv double 1.000000e+00, %r
  call void @cblas_dscal(i32 %n, double %inv, ptr %x, i32 1)
  ret void
}

define double @f_loop(i32 %n, ptr %x, i32 %iters) {
entry:
  br label %loop

loop:
  %i = phi i32 [ 0, %entry ], [ %inext, %loop ]
  %acc = phi double [ 0.000000e+00, %entry ], [ %accnext, %loop ]
  %r = call double @cblas_dnrm2(i32 %n, ptr %x, i32 1)
  %accnext = fadd double %acc, %r
  call void @cblas_dscal(i32 %n, double 5.000000e-01, ptr %x, i32 1)
  %inext = add nuw nsw i32 %i, 1
  %done = icmp eq i32 %inext, %iters
  br i1 %done, label %exit, label %loop

exit:
  ret double %accnext
}

define void @rev_sin(i32 %n, ptr %x, ptr %dx) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_sin, metadata !"enzyme_const", i32 %n, metadata !"enzyme_dup", ptr %x, ptr %dx)
  ret void
}

define void @rev_width2(i32 %n, ptr %x, ptr %dx0, ptr %dx1) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_nrm2, metadata !"enzyme_width", i64 2, metadata !"enzyme_const", i32 %n, metadata !"enzyme_dup", ptr %x, ptr %dx0, ptr %dx1)
  ret void
}

define void @rev_normalize(i32 %n, ptr %x, ptr %dx) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_normalize, metadata !"enzyme_const", i32 %n, metadata !"enzyme_dup", ptr %x, ptr %dx)
  ret void
}

define void @rev_loop(i32 %n, ptr %x, ptr %dx, i32 %iters) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_loop, metadata !"enzyme_const", i32 %n, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i32 %iters)
  ret void
}

define void @rev_split(i32 %n, ptr %x, ptr %dx) {
entry:
  %aug = call { ptr, double } (...) @__enzyme_augmentfwd(ptr @f_sin, metadata !"enzyme_const", i32 %n, metadata !"enzyme_dup", ptr %x, ptr %dx)
  %tape = extractvalue { ptr, double } %aug, 0
  call void (...) @__enzyme_reverse(ptr @f_sin, metadata !"enzyme_const", i32 %n, metadata !"enzyme_dup", ptr %x, ptr %dx, double 1.000000e+00, ptr %tape)
  ret void
}

; CHECK-LABEL: define internal void @diffef_sin(i32 %n, ptr nocapture readonly %x, ptr nocapture %"x'", double %differeturn)
; CHECK: %r = call double @cblas_dnrm2(i32 %n, ptr %x, i32 1)
; CHECK-NOT: @cblas_dnrm2(
; CHECK: store double %{{.+}}, ptr %"r'de", align 8
; CHECK-NEXT: %[[DR:.+]] = load double, ptr %"r'de", align 8
; CHECK-NEXT: %[[DIV:.+]] = fdiv fast double %[[DR]], %r
; CHECK-NEXT: %[[ISZERO:.+]] = fcmp fast oeq double %r, 0.000000e+00
; CHECK-NEXT: %[[ALPHA:.+]] = select fast i1 %[[ISZERO]], double 0.000000e+00, double %[[DIV]]
; CHECK-NEXT: call void @cblas_daxpy(i32 %n, double %[[ALPHA]], ptr %x, i32 1, ptr %"x'", i32 1)
; CHECK-NOT: @cblas_dnrm2(
; CHECK: ret void

; CHECK-LABEL: define internal void @diffe2f_nrm2(i32 %n, ptr nocapture readonly %x, [2 x ptr] %"x'", [2 x double] %differeturn)
; CHECK: %r = call double @cblas_dnrm2(i32 %n, ptr %x, i32 1)
; CHECK-NOT: @cblas_dnrm2(
; CHECK: %[[DX0:.+]] = extractvalue [2 x ptr] %"x'", 0
; CHECK-NEXT: %[[DR0:.+]] = extractvalue [2 x double] %{{.+}}, 0
; CHECK-NEXT: %[[DIV0:.+]] = fdiv fast double %[[DR0]], %r
; CHECK-NEXT: %[[ISZERO0:.+]] = fcmp fast oeq double %r, 0.000000e+00
; CHECK-NEXT: %[[ALPHA0:.+]] = select fast i1 %[[ISZERO0]], double 0.000000e+00, double %[[DIV0]]
; CHECK-NEXT: call void @cblas_daxpy(i32 %n, double %[[ALPHA0]], ptr %x, i32 1, ptr %[[DX0]], i32 1)
; CHECK-NEXT: %[[DX1:.+]] = extractvalue [2 x ptr] %"x'", 1
; CHECK-NEXT: %[[DR1:.+]] = extractvalue [2 x double] %{{.+}}, 1
; CHECK-NEXT: %[[DIV1:.+]] = fdiv fast double %[[DR1]], %r
; CHECK-NEXT: %[[ISZERO1:.+]] = fcmp fast oeq double %r, 0.000000e+00
; CHECK-NEXT: %[[ALPHA1:.+]] = select fast i1 %[[ISZERO1]], double 0.000000e+00, double %[[DIV1]]
; CHECK-NEXT: call void @cblas_daxpy(i32 %n, double %[[ALPHA1]], ptr %x, i32 1, ptr %[[DX1]], i32 1)
; CHECK-NOT: @cblas_dnrm2(
; CHECK: ret void

; The x that nrm2 read is copied before scal overwrites it.
; CHECK-LABEL: define internal void @diffef_normalize(i32 %n, ptr nocapture %x, ptr nocapture %"x'")
; CHECK: call void @cblas_dcopy(i32 %n, ptr %x, i32 1, ptr %[[XCOPY:.+]], i32 1)
; CHECK-NEXT: %r = call double @cblas_dnrm2(i32 %n, ptr %x, i32 1)
; CHECK-NOT: @cblas_dnrm2(
; CHECK: store double %{{.+}}, ptr %"r'de", align 8
; CHECK-NEXT: %[[DR:.+]] = load double, ptr %"r'de", align 8
; CHECK-NEXT: %[[DIV:.+]] = fdiv fast double %[[DR]], %r
; CHECK-NEXT: %[[ISZERO:.+]] = fcmp fast oeq double %r, 0.000000e+00
; CHECK-NEXT: %[[ALPHA:.+]] = select fast i1 %[[ISZERO]], double 0.000000e+00, double %[[DIV]]
; CHECK-NEXT: call void @cblas_daxpy(i32 %n, double %[[ALPHA]], ptr %[[XCOPY]], i32 1, ptr %"x'", i32 1)
; CHECK-NOT: @cblas_dnrm2(
; CHECK: ret void

; In a loop the norm of each iteration is kept on the tape.
; CHECK-LABEL: define internal void @diffef_loop(i32 %n, ptr nocapture %x, ptr nocapture %"x'", i32 %iters, double %differeturn)
; CHECK: loop:
; CHECK: %r = call double @cblas_dnrm2(i32 %n, ptr %x, i32 1)
; CHECK-NEXT: %[[RCACHE:.+]] = load ptr, ptr %r_cache, align 8
; CHECK-NEXT: %[[RSLOT:.+]] = getelementptr inbounds double, ptr %[[RCACHE]], i64 %iv
; CHECK-NEXT: store double %r, ptr %[[RSLOT]], align 8
; CHECK-NOT: @cblas_dnrm2(
; CHECK: invertloop:
; CHECK-NOT: @cblas_dnrm2(
; CHECK: %[[RCACHE2:.+]] = load ptr, ptr %r_cache, align 8
; CHECK-NEXT: %[[RSLOT2:.+]] = getelementptr inbounds double, ptr %[[RCACHE2]], i64 %{{.+}}
; CHECK-NEXT: %[[R:.+]] = load double, ptr %[[RSLOT2]], align 8
; CHECK-NEXT: %[[DIV:.+]] = fdiv fast double %{{.+}}, %[[R]]
; CHECK-NEXT: %[[ISZERO:.+]] = fcmp fast oeq double %[[R]], 0.000000e+00
; CHECK-NEXT: %[[ALPHA:.+]] = select fast i1 %[[ISZERO]], double 0.000000e+00, double %[[DIV]]
; CHECK-NEXT: call void @cblas_daxpy(i32 %n, double %[[ALPHA]], ptr %{{.+}}, i32 1, ptr %"x'", i32 1)
; CHECK-NOT: @cblas_dnrm2(

; With the reverse pass in a function of its own, the norm goes through the
; tape.
; CHECK-LABEL: define internal { ptr, double } @augmented_f_sin(i32 %n, ptr nocapture readonly %x, ptr nocapture %"x'")
; CHECK: %r = call double @cblas_dnrm2(i32 %n, ptr %x, i32 1)
; CHECK-NEXT: %[[TSLOT:.+]] = getelementptr inbounds { ptr, double }, ptr %{{.+}}, i32 0, i32 1
; CHECK-NEXT: store double %r, ptr %[[TSLOT]], align 8

; CHECK-LABEL: define internal void @diffef_sin.{{[0-9]+}}(i32 %n, ptr nocapture readonly %x, ptr nocapture %"x'", double %differeturn, ptr noalias nocapture dereferenceable(16) %tapeArg)
; CHECK-NOT: @cblas_dnrm2(
; CHECK: %[[XCOPY:.+]] = extractvalue { ptr, double } %truetape, 0
; CHECK-NEXT: %r = extractvalue { ptr, double } %truetape, 1
; CHECK-NOT: @cblas_dnrm2(
; CHECK: store double %{{.+}}, ptr %"r'de", align 8
; CHECK-NEXT: %[[DR:.+]] = load double, ptr %"r'de", align 8
; CHECK-NEXT: %[[DIV:.+]] = fdiv fast double %[[DR]], %r
; CHECK-NEXT: %[[ISZERO:.+]] = fcmp fast oeq double %r, 0.000000e+00
; CHECK-NEXT: %[[ALPHA:.+]] = select fast i1 %[[ISZERO]], double 0.000000e+00, double %[[DIV]]
; CHECK-NEXT: call void @cblas_daxpy(i32 %n, double %[[ALPHA]], ptr %[[XCOPY]], i32 1, ptr %"x'", i32 1)
; CHECK-NOT: @cblas_dnrm2(
; CHECK: ret void
