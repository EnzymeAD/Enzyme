; The ranges a core gives Herbie are the profiled ones at any scale; a one-point
; range, which Herbie cannot sample, is widened by a part of its value, so that
; it keeps its sign. Profile: host profiler, x = i * 1e-12 for i in 1..3,
; y = 6.67e-11 and z = 0.
; RUN: rm -rf %t
; RUN: env FAKE_HERBIE_DIR=%S/Inputs/precondition %opt < %s %newLoadEnzyme -passes="poseidon,poseidon-finalize" -poseidon-profile-use=%S/Inputs/precondition -poseidon-herbie-binary=%S/../../Inputs/fake-herbie.sh -poseidon-cost-model=%cost_models/cm_cpu_native.csv -poseidon-cache=%t -poseidon-print -disable-output 2>&1 | FileCheck %s

; CHECK: Herbie input:
; CHECK-NEXT: (FPCore ({{.*}}) {{.*}} :pre (and
; CHECK-SAME: (<= -1.00000000000000004e-10 v2 1.00000000000000004e-10)
; CHECK-SAME: (<= 9.99999999999999980e-13 v0 3.00000000000000014e-12)
; CHECK-SAME: (<= 6.66999332999999968e-11 v1 6.67000667000000027e-11))

define double @tester(double %x, double %y, double %z) #0 {
entry:
  %a = fmul double %x, %y
  %r = fadd double %z, %a
  ret double %r
}

define double @site(double %x, double %y, double %z) #0 {
entry:
  %0 = tail call double (ptr, ...) @__poseidon_fp_optimize(ptr nonnull @tester, double %x, double %y, double %z)
  ret double %0
}

declare double @__poseidon_fp_optimize(ptr, ...)
attributes #0 = { "target-cpu"="x86-64" }
