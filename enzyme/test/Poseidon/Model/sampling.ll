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

; (x - y) / (x^2 - y^2) with x in [2^-60, 2^-59]. The separations sampled are
; relative to the range of x and y, so that x^2 - y^2 loses its digits in FP32
; when the profile has it near zero (y = x - 2^(-60 - i), i <= 45), and no pair
; is drawn close when it is only small (i <= 8).
; RUN: %{opt} %t/small.ll -poseidon-profile-use=%S/Inputs/small_values/near -poseidon-tau=1e-3 -poseidon-cache=%t/near 2>&1 | FileCheck --check-prefix=NEAR %s
; RUN: %{opt} %t/small.ll -poseidon-profile-use=%S/Inputs/small_values/far -poseidon-tau=1e-3 -poseidon-cache=%t/far 2>&1 | FileCheck --check-prefix=FAR --implicit-check-not=cancellation-aware %s
; NEAR: [poseidon] cancellation-aware sampling active
; NEAR: selected cost=0.000000e+00
; FAR: [poseidon] Applying solution for precision change All FP64(0%) + FP32(100%)

; FP32 inputs are sampled at values of FP32, at which (x - y)/2 + (y - x)/4 is
; exact. Profile: x = 1.5 + i/256, y = 1 + i/128 for i in 1..64.
; RUN: %{opt} %t/floats.ll -poseidon-profile-use=%S/Inputs/fp32_inputs -poseidon-tau=1e-9 -poseidon-cache=%t/floats 2>&1 | FileCheck --check-prefix=FLOATS %s
; FLOATS: Initial AccuracyCost: 0.000000e+00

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

;--- small.ll
define double @tester(double %x, double %y) #0 {
entry:
  %xx = fmul double %x, %x
  %yy = fmul double %y, %y
  %den = fsub double %xx, %yy
  %num = fsub double %x, %y
  %r = fdiv double %num, %den
  ret double %r
}

define double @site(double %x, double %y) #0 {
entry:
  %0 = tail call double (ptr, ...) @__poseidon_fp_optimize(ptr nonnull @tester, double %x, double %y)
  ret double %0
}

declare double @__poseidon_fp_optimize(ptr, ...)
attributes #0 = { "target-cpu"="x86-64" }

;--- floats.ll
define float @tester(float %x, float %y) #0 {
entry:
  %d = fsub float %x, %y
  %a = fmul float %d, 5.000000e-01
  %e = fsub float %y, %x
  %b = fmul float %e, 2.500000e-01
  %r = fadd float %a, %b
  ret float %r
}

define float @site(float %x, float %y) #0 {
entry:
  %0 = tail call float (ptr, ...) @__poseidon_fp_optimize(ptr nonnull @tester, float %x, float %y)
  ret float %0
}

declare float @__poseidon_fp_optimize(ptr, ...)
attributes #0 = { "target-cpu"="x86-64" }
