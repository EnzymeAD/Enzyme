; DEFINE: %{opt} = %opt %s %loadPoseidon -passes="poseidon,poseidon-finalize" \
; DEFINE:   -poseidon-profile-use=%S/Inputs/folded_cast -poseidon-early-prune \
; DEFINE:   -poseidon-enable-algebraic=false -poseidon-enable-precision=true \
; DEFINE:   -poseidon-precision-tier-step=100 -poseidon-precision-three-tier=false \
; DEFINE:   -poseidon-cost-model=%cost_models/cm_sm_120_synthetic.csv -S
; RUN: rm -rf %t && mkdir %t
; RUN: %{opt} -poseidon-cache=%t/f32 -poseidon-pin=index_weight:P0_0,nearest:P0_0 | FileCheck %s

; A cast of the FP32 candidate folds into the operation next to it, which no
; subgraph holds and which must be priced all the same: the conversion of an
; integer, free as the one the program makes is, and nearbyint, by rint's row.
; Hand-written IR and profiles.

; CHECK-LABEL: define internal void @preprocess_index_weight_poseidon_body(
; CHECK: [[N:%.*]] = sitofp i32 %n to float
; CHECK: fmul float [[N]], %{{.*}}
; CHECK-LABEL: define internal void @preprocess_nearest_poseidon_body(
; CHECK: [[S:%.*]] = fadd float
; CHECK: call float @llvm.nearbyint.f32(float [[S]])

target datalayout = "e-p6:32:32-i64:64-i128:128-i256:256-v16:16-v32:32-n16:32:64"
target triple = "nvptx64-nvidia-cuda"
@.str = private unnamed_addr constant [9 x i8] c"poseidon\00", section "llvm.metadata"
@.str1 = private unnamed_addr constant [27 x i8] c"Model/folded_cast_nvptx.ll\00", section "llvm.metadata"
@llvm.global.annotations = appending global [2 x { ptr, ptr, ptr, i32, ptr }] [{ ptr, ptr, ptr, i32, ptr } { ptr @index_weight, ptr @.str, ptr @.str1, i32 1, ptr null }, { ptr, ptr, ptr, i32, ptr } { ptr @nearest, ptr @.str, ptr @.str1, i32 2, ptr null }], section "llvm.metadata"

define dso_local ptx_kernel void @index_weight(ptr noalias %a, i32 %n, ptr noalias %o) #0 {
  %x = load double, ptr %a, align 8
  %d = sitofp i32 %n to double
  %m = fmul double %x, %d
  %s = fadd double %m, %x
  store double %s, ptr %o, align 8
  ret void
}

define dso_local ptx_kernel void @nearest(ptr noalias %a, ptr noalias %o) #0 {
  %x = load double, ptr %a, align 8
  %m = fmul double %x, %x
  %s = fadd double %m, %x
  %n = call double @llvm.nearbyint.f64(double %s)
  %u = fmul double %n, %x
  %v = fadd double %u, %s
  store double %v, ptr %o, align 8
  ret void
}
declare double @llvm.nearbyint.f64(double)
attributes #0 = { convergent mustprogress noinline norecurse nounwind "target-cpu"="sm_120" "target-features"="+ptx88" }
