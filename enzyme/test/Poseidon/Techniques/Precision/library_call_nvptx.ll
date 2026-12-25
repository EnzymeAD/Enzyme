; RUN: rm -rf %t && split-file %s %t
; RUN: %opt %loadEnzyme -passes="poseidon,poseidon-finalize" -poseidon-kernels=.* %t/kernels.ll -poseidon-profile-use=%t/prof -poseidon-cache=%t/cache -poseidon-enable-algebraic=false -poseidon-precision-tier-step=100 -poseidon-precision-three-tier=false -poseidon-pin=P0_0 -poseidon-cost-model=%cost_models/cm_sm_120_synthetic.csv -S | FileCheck %s

; The FP32 form of a library call keeps an integer argument.
; CHECK-LABEL: define internal void @preprocess_powi_poseidon_body(
; CHECK: [[X:%.*]] = fptrunc double {{.*}} to float
; CHECK-NEXT: [[P:%.*]] = tail call float @__nv_powif(float [[X]], i32 5)
; CHECK-NEXT: fmul float [[P]], [[X]]

;--- prof/powi.fpprofile
MaxBlockDims = 16 1 1
MaxGridDims = 1 1 1
LaunchCount = 1
CanonicalHash = d5ef3ddb2de6c775
0
	MinRes = 0.5
	MaxRes = 8.0
	SumSens = 20.0
	SumGrad = 16.0
	SumAbsGrad = 16.0
	Exec = 16
	NumOperands = 2
	Operand[0] = [0.5, 8.0, 1.0]
	Operand[1] = [5.0, 5.0, 5.0]
1
	MinRes = 0.5
	MaxRes = 8.0
	SumSens = 20.0
	SumGrad = 16.0
	SumAbsGrad = 16.0
	Exec = 16
	NumOperands = 2
	Operand[0] = [0.5, 8.0, 1.0]
	Operand[1] = [5.0, 5.0, 5.0]

;--- kernels.ll
target datalayout = "e-p6:32:32-i64:64-i128:128-i256:256-v16:16-v32:32-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

define ptx_kernel void @powi(ptr noalias %x, ptr noalias %out) #0 {
  %v = load double, ptr %x, align 8
  %s = call double @__nv_powi(double %v, i32 5)
  %m = fmul double %s, %v
  store double %m, ptr %out, align 8
  ret void
}

declare double @__nv_powi(double, i32)

define float @__nv_powif(float %x, i32 %n) {
  ret float %x
}

attributes #0 = { "target-cpu"="sm_120" }
