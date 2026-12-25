; DEFINE: %{opt} = %opt %s %newLoadEnzyme -passes="poseidon,poseidon-finalize" \
; DEFINE:   -poseidon-kernels=.* -poseidon-profile-use=%S/Inputs/folded_cast -poseidon-early-prune \
; DEFINE:   -poseidon-enable-algebraic=false -poseidon-enable-precision=true \
; DEFINE:   -poseidon-precision-tier-step=100 -poseidon-precision-three-tier=false \
; DEFINE:   -poseidon-cost-model=%cost_models/cm_sm_120_synthetic.csv -S
; RUN: rm -rf %t && mkdir %t
; RUN: %{opt} -poseidon-cache=%t/f32 -poseidon-pin=index_weight:P0_0 | FileCheck %s

; The cast of the FP32 candidate's input folds into the conversion of an integer,
; which no subgraph holds: it costs nothing beyond the one the program makes.
; Hand-written IR and profile.

; CHECK-LABEL: define internal void @preprocess_index_weight_poseidon_body(
; CHECK: [[N:%.*]] = sitofp i32 %n to float
; CHECK: fmul float [[N]], %{{.*}}

target datalayout = "e-p6:32:32-i64:64-i128:128-i256:256-v16:16-v32:32-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

define dso_local ptx_kernel void @index_weight(ptr noalias %a, i32 %n, ptr noalias %o) #0 {
  %x = load double, ptr %a, align 8
  %d = sitofp i32 %n to double
  %m = fmul double %x, %d
  %s = fadd double %m, %x
  store double %s, ptr %o, align 8
  ret void
}

attributes #0 = { convergent mustprogress noinline norecurse nounwind "target-cpu"="sm_120" "target-features"="+ptx88" }
