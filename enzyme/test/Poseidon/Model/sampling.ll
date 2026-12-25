; DEFINE: %{opt} = %opt %newLoadEnzyme -passes="poseidon,poseidon-finalize" -disable-output \
; DEFINE:   -poseidon-enable-algebraic=false -poseidon-cost-model=%cost_models/cm_cpu_native.csv -poseidon-print
; The points the accuracy model samples. Profiles: host profiler.
; RUN: rm -rf %t && split-file %s %t

; The exp is split off, so %e is an input the samples compute: almost no point
; with x near y gives it a value of its profiled range, and the points drawn
; without that condition fill the samples. Profile: x = i/64, y = 2 - i/64.
; RUN: %{opt} %t/computed.ll -poseidon-profile-use=%S/Inputs/computed_input -poseidon-subgraph-split-calls=exp -poseidon-num-samples=64 -poseidon-tau=1e-4 -poseidon-cache=%t/computed 2>&1 | FileCheck --check-prefix=COMPUTED %s
; COMPUTED: [poseidon] cancellation-aware sampling active
; COMPUTED-NEXT: [poseidon] joint sampling: 2 leaves, 64 of {{[0-9]+}} draws inside the profiled input box

;--- computed.ll
define double @tester(double %x, double %y) #0 {
entry:
  %m = fmul double %y, 1.1
  %s = fadd double %x, %m
  %e = call double @exp(double %s)
  %d = fsub double %x, %y
  %dd = fmul double %d, %d
  %r = call double @llvm.sqrt.f64(double %dd)
  %p = fmul double %r, %e
  %q = fadd double %e, %p
  ret double %q
}

define double @site(double %x, double %y) #0 {
entry:
  %0 = tail call double (ptr, ...) @__poseidon_fp_optimize(ptr nonnull @tester, double %x, double %y)
  ret double %0
}

declare double @exp(double)
declare double @llvm.sqrt.f64(double)
declare double @__poseidon_fp_optimize(ptr, ...)
attributes #0 = { "target-cpu"="x86-64" }
