; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %loadEnzyme -enzyme -S | FileCheck %s; fi
; RUN: %opt < %s %newLoadEnzyme -passes="enzyme" -enzyme-preopt=false -S | FileCheck %s

target datalayout = "e-m:e-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

declare dso_local double @__enzyme_fwddiff(...)

declare double @cblas_ddot(i32, double*, i32, double*, i32)

define double @active(i32 %len, double* noalias %m, double* %dm, i32 %incm, double* noalias %n, double* %dn, i32 %incn) {
entry:
  %r = call double (...) @__enzyme_fwddiff(double (i32, double*, i32, double*, i32)* @f, metadata !"enzyme_runtime_activity", i32 %len, double* noalias %m, double* %dm, i32 %incm, double* noalias %n, double* %dn, i32 %incn)
  ret double %r
}

define double @inactiveFirst(i32 %len, double* noalias %m, i32 %incm, double* noalias %n, double* %dn, i32 %incn) {
entry:
  %r = call double (...) @__enzyme_fwddiff(double (i32, double*, i32, double*, i32)* @f, metadata !"enzyme_runtime_activity", i32 %len, metadata !"enzyme_const", double* noalias %m, i32 %incm, double* noalias %n, double* %dn, i32 %incn)
  ret double %r
}

define double @inactiveSecond(i32 %len, double* noalias %m, double* noalias %dm, i32 %incm, double* noalias %n, i32 %incn) {
entry:
  %r = call double (...) @__enzyme_fwddiff(double (i32, double*, i32, double*, i32)* @f, metadata !"enzyme_runtime_activity", i32 %len, double* noalias %m, double* noalias %dm, i32 %incm, metadata !"enzyme_const", double* noalias %n, i32 %incn)
  ret double %r
}

define double @f(i32 %len, double* noalias %m, i32 %incm, double* noalias %n, i32 %incn) {
entry:
  %call = call double @cblas_ddot(i32 %len, double* %m, i32 %incm, double* %n, i32 %incn)
  ret double %call
}

define double @inactive(i32 %len, double* noalias %m, double* %dm, i32 %incm, double* noalias %n, double* %dn, i32 %incn) {
entry:
  %r = call double (...) @__enzyme_fwddiff(double (i32, double*, i32, double*, i32)* @f2, metadata !"enzyme_runtime_activity", i32 %len, double* noalias %m, double* %dm, i32 %incm, double* noalias %n, double* %dn, i32 %incn)
  ret double %r
}

define double @f2(i32 %len, double* noalias %m, i32 %incm, double* noalias %n, i32 %incn) {
entry:
  %call = call double @cblas_ddot(i32 %len, double* %m, i32 %incm, double* %n, i32 %incn)
  ret double 1.0
}

; CHECK: define double @active
; CHECK-NEXT: entry
; CHECK-NEXT: call fast double @[[active:.+]](

; CHECK: define double @inactiveFirst
; CHECK-NEXT: entry
; CHECK-NEXT: call fast double @[[inactiveFirst:.+]](

; CHECK: define double @inactiveSecond
; CHECK-NEXT: entry
; CHECK-NEXT: call fast double @[[inactiveSecond:.+]](

; CHECK: define double @inactive
; CHECK-NEXT: entry
; CHECK-NEXT: call fast double @[[inactive:.+]](

; CHECK: define internal double @[[active]](i32 %len, double* noalias nocapture readonly %m, double* nocapture %"m'", i32 %incm, double* noalias nocapture readonly %n, double* nocapture %"n'", i32 %incn)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %rt.active.x = icmp ne double* %"m'", %m
; CHECK-NEXT:   %rt.active.y = icmp ne double* %"n'", %n
; CHECK-NEXT:   br i1 %rt.active.x, label %[[RUNX:.+]], label %[[EXITX:.+]]
; CHECK: [[RUNX]]:
; CHECK-NEXT:   %[[DX:.+]] = call fast double @cblas_ddot(i32 %len, double* nocapture readonly %"m'", i32 %incm, double* nocapture readonly %n, i32 %incn)
; CHECK-NEXT:   br label %[[EXITX]]
; CHECK: [[EXITX]]:
; CHECK-NEXT:   %[[RX:.+]] = phi double [ %[[DX]], %[[RUNX]] ], [ 0.000000e+00, %entry ]
; CHECK-NEXT:   br i1 %rt.active.y, label %[[RUNY:.+]], label %[[EXITY:.+]]
; CHECK: [[RUNY]]:
; CHECK-NEXT:   %[[DY:.+]] = call fast double @cblas_ddot(i32 %len, double* nocapture readonly %m, i32 %incm, double* nocapture readonly %"n'", i32 %incn)
; CHECK-NEXT:   br label %[[EXITY]]
; CHECK: [[EXITY]]:
; CHECK-NEXT:   %[[RY:.+]] = phi double [ %[[DY]], %[[RUNY]] ], [ 0.000000e+00, %[[EXITX]] ]
; CHECK-NEXT:   %[[SUM:.+]] = fadd fast double %[[RX]], %[[RY]]
; CHECK-NEXT:   ret double %[[SUM]]
; CHECK-NEXT: }

; CHECK: define internal double @[[inactiveFirst]](i32 %len, double* noalias nocapture readonly %m, i32 %incm, double* noalias nocapture readonly %n, double* nocapture %"n'", i32 %incn)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %rt.active.y = icmp ne double* %"n'", %n
; CHECK-NEXT:   br i1 %rt.active.y, label %[[RUN1:.+]], label %[[EXIT1:.+]]
; CHECK: [[RUN1]]:
; CHECK-NEXT:   %[[D1:.+]] = call fast double @cblas_ddot(i32 %len, double* nocapture readonly %m, i32 %incm, double* nocapture readonly %"n'", i32 %incn)
; CHECK-NEXT:   br label %[[EXIT1]]
; CHECK: [[EXIT1]]:
; CHECK-NEXT:   %[[R1:.+]] = phi double [ %[[D1]], %[[RUN1]] ], [ 0.000000e+00, %entry ]
; CHECK-NEXT:   ret double %[[R1]]
; CHECK-NEXT: }

; CHECK: define internal double @[[inactiveSecond]](i32 %len, double* noalias nocapture readonly %m, double* nocapture %"m'", i32 %incm, double* noalias nocapture readonly %n, i32 %incn)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %rt.active.x = icmp ne double* %"m'", %m
; CHECK-NEXT:   br i1 %rt.active.x, label %[[RUN2:.+]], label %[[EXIT2:.+]]
; CHECK: [[RUN2]]:
; CHECK-NEXT:   %[[D2:.+]] = call fast double @cblas_ddot(i32 %len, double* nocapture readonly %"m'", i32 %incm, double* nocapture readonly %n, i32 %incn)
; CHECK-NEXT:   br label %[[EXIT2]]
; CHECK: [[EXIT2]]:
; CHECK-NEXT:   %[[R2:.+]] = phi double [ %[[D2]], %[[RUN2]] ], [ 0.000000e+00, %entry ]
; CHECK-NEXT:   ret double %[[R2]]
; CHECK-NEXT: }

; CHECK: define internal double @[[inactive]](i32 %len, double* noalias nocapture readonly %m, double* nocapture %"m'", i32 %incm, double* noalias nocapture readonly %n, double* nocapture %"n'", i32 %incn)
; CHECK-NEXT: entry:
; CHECK-NEXT:   ret double 0.000000e+00
; CHECK-NEXT: }
