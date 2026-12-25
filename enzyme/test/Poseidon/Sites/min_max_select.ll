; RUN: %opt < %s %loadPoseidon -passes=poseidon -poseidon-profile-generate -S | FileCheck %s

; A select that picks the larger or the smaller operand is maxnum or minnum only
; where neither a NaN nor the sign of a zero tells them apart: the select
; returns its false value for both. A bound that is a nonzero number needs no
; flag; a zero bound needs nsz, and any other false value nnan and nsz.

; CHECK-LABEL: define double @preprocess_unflagged(
; CHECK-NOT: call {{.*}}@llvm.{{max|min}}num
; CHECK: select i1
; CHECK-LABEL: define double @preprocess_negative_part(
; CHECK-NOT: call {{.*}}@llvm.{{max|min}}num
; CHECK: select i1
; CHECK-LABEL: define double @preprocess_no_nans_only(
; CHECK-NOT: call {{.*}}@llvm.{{max|min}}num
; CHECK: select nnan i1
; CHECK-LABEL: define double @preprocess_bound(
; CHECK: call double @llvm.maxnum.f64(double %{{.*}}, double 5.000000e-01)
; CHECK-LABEL: define double @preprocess_zero_bound(
; CHECK: call {{.*}}double @llvm.maxnum.f64(double %{{.*}}, double 0.000000e+00)

define double @unflagged(double %x, double %y) {
  %m = fmul double %x, %y
  %c = fcmp ogt double %m, %y
  %r = select i1 %c, double %m, double %y
  ret double %r
}
define double @negative_part(double %x, double %y) {
  %m = fmul double %x, %y
  %c = fcmp olt double %m, 0.0
  %r = select i1 %c, double 0.0, double %m
  ret double %r
}
define double @no_nans_only(double %x, double %y) {
  %m = fmul double %x, %y
  %c = fcmp olt double %m, %y
  %r = select nnan i1 %c, double %m, double %y
  ret double %r
}
define double @bound(double %x, double %y) {
  %m = fmul double %x, %y
  %c = fcmp ogt double %m, 5.000000e-01
  %r = select i1 %c, double %m, double 5.000000e-01
  ret double %r
}
define double @zero_bound(double %x, double %y) {
  %m = fmul double %x, %y
  %c = fcmp ogt double %m, 0.0
  %r = select nsz i1 %c, double %m, double 0.0
  ret double %r
}
define void @calls(double %x, double %y) {
  %1 = call double (...) @__poseidon_fp_optimize(ptr @unflagged, double %x, double %y)
  %2 = call double (...) @__poseidon_fp_optimize(ptr @negative_part, double %x, double %y)
  %3 = call double (...) @__poseidon_fp_optimize(ptr @no_nans_only, double %x, double %y)
  %4 = call double (...) @__poseidon_fp_optimize(ptr @bound, double %x, double %y)
  %5 = call double (...) @__poseidon_fp_optimize(ptr @zero_bound, double %x, double %y)
  ret void
}
declare double @__poseidon_fp_optimize(...)
