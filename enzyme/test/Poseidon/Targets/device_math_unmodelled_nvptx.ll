; DEFINE: %{opt} = %opt %s %newLoadEnzyme -passes="poseidon,poseidon-finalize" \
; DEFINE:   -poseidon-kernels=.* -poseidon-profile-use=%S/Inputs/device_math_unmodelled -poseidon-early-prune \
; DEFINE:   -poseidon-enable-algebraic=false -poseidon-enable-precision=true \
; DEFINE:   -poseidon-precision-tier-step=100 -poseidon-precision-three-tier=false \
; DEFINE:   -poseidon-cost-model=%cost_models/cm_sm_120_synthetic.csv -S
; RUN: rm -rf %t && mkdir %t
; RUN: %{opt} -poseidon-cache=%t/f32 -poseidon-pin=P0_0 | FileCheck %s

; A libdevice function Poseidon has no operator for is no operation of a
; subgraph: it stays an FP64 call between the FP32 operations around it.
; Hand-written IR and profile.

; CHECK-LABEL: define internal void @preprocess_calls_poseidon_body(
; CHECK: fadd float
; CHECK: call double @__nv_rsqrt(double
; CHECK: fmul float

target datalayout = "e-p6:32:32-i64:64-i128:128-i256:256-v16:16-v32:32-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

define dso_local ptx_kernel void @calls(ptr noalias %a, ptr noalias %o) #0 {
  %x = load double, ptr %a, align 8
  %m = fmul double %x, %x
  %s = fadd double %m, %x
  %r = call double @__nv_rsqrt(double %s)
  %u = fmul double %r, %x
  %v = fadd double %u, %s
  store double %v, ptr %o, align 8
  ret void
}
declare double @__nv_rsqrt(double) #2
attributes #0 = { convergent mustprogress noinline norecurse nounwind "target-cpu"="sm_120" "target-features"="+ptx88" }
attributes #2 = { mustprogress nofree norecurse nosync nounwind willreturn memory(none) }
