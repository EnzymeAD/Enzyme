; REQUIRES: enzyme
; RUN: %opt < %s %loadPoseidonEnzyme -passes="poseidon,enzyme,poseidon-finalize,function(mem2reg,instsimplify,simplifycfg)" -poseidon-profile-generate -S | FileCheck %s

; The profile records the value and the gradient of a rounding function as of
; any other operation, though no gradient passes through it: its derivative is
; zero wherever it is defined.

; CHECK-LABEL: define internal {{.*}} @diffepreprocess_fraction(
; CHECK: call double @llvm.floor.f64(double %x)
; CHECK: call void @__poseidon_log_value(ptr @poseidon.site.preprocess_fraction, i64 0, double
; CHECK: call void @__poseidon_log_value(ptr @poseidon.site.preprocess_fraction, i64 1, double
; CHECK: call {{.*}}@fixgradient___poseidon_probe_preprocess_fraction_1(
; CHECK: call {{.*}}@fixgradient___poseidon_probe_preprocess_fraction_0(
; CHECK: ret {

define double @fraction(double %x) {
  %f = call double @llvm.floor.f64(double %x)
  %r = fsub double %x, %f
  ret double %r
}
define double @call(double %x) {
  %r = call double (...) @__poseidon_fp_optimize(ptr @fraction, double %x)
  ret double %r
}
declare double @llvm.floor.f64(double)
declare double @__poseidon_fp_optimize(...)
