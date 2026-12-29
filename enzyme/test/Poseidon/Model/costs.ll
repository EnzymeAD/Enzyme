; RUN: %opt < %s %OPnewLoadEnzyme -passes="poseidon" -poseidon-kernels="." -poseidon-cost-model=%S/Inputs/costs.csv -poseidon-print -disable-output 2>&1 | FileCheck %s

; CHECK-LABEL: Poseidon: subgraphs of doubles
; CHECK:         outputs: double %d
; CHECK-NEXT:    cost: 136.5{{$}}
define ptx_kernel void @doubles(double %x, ptr %p) {
  %a = fadd double %x, 1.000000e+00
  %b = fmul double %a, %x
  %c = call double @sin(double %b)
  %d = call double @llvm.sqrt.f64(double %c)
  store double %d, ptr %p
  ret void
}

; CHECK-LABEL: Poseidon: subgraphs of floats
; CHECK:         outputs: float %f
; CHECK-NEXT:    cost: 48{{$}}
define ptx_kernel void @floats(float %x, ptr %p) {
  %a = fadd float %x, 1.000000e+00
  %b = call float @sinf(float %a)
  %c = call float @__nv_sinf(float %b)
  %d = call float @erff(float %c)
  %e = call float @__ocml_exp_f32(float %d)
  %f = call float @math_erf(float %e)
  store float %f, ptr %p
  ret void
}

declare double @sin(double)
declare float @sinf(float)
declare float @__nv_sinf(float)
declare float @erff(float)
declare float @__ocml_exp_f32(float)
declare float @math_erf(float) "enzyme_math"="erf"
