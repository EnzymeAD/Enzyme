; DEFINE: %{opt} = %opt %loadEnzyme -passes="poseidon,poseidon-finalize" %t/kernels.ll \
; DEFINE:   -poseidon-profile-use=%t/prof -poseidon-enable-algebraic=false \
; DEFINE:   -poseidon-precision-tier-step=100 -poseidon-precision-three-tier=false \
; DEFINE:   -poseidon-cost-model=%cost_models/cm_sm_120_synthetic.csv -S
; RUN: rm -rf %t && split-file %s %t
; RUN: %{opt} -poseidon-kernels=powi -poseidon-cache=%t/powi -poseidon-pin=P0_0 | FileCheck %s
; RUN: %{opt} -poseidon-kernels=sinf -poseidon-cache=%t/sinf -poseidon-tau=1e-3 -poseidon-print -o /dev/null 2>&1 | FileCheck --check-prefix=SINF %s

; The FP32 form of a library call keeps an integer argument.
; CHECK-LABEL: define internal void @preprocess_powi_poseidon_body(
; CHECK: [[X:%.*]] = fptrunc double {{.*}} to float
; CHECK-NEXT: [[P:%.*]] = tail call float @__nv_powif(float [[X]], i32 5)
; CHECK-NEXT: fmul float [[P]], [[X]]

; An expansion has no routine for a sine, and leaves one in FP32 code as it is:
; the candidate that changes nothing else gains no accuracy, and the one that
; also changes the product and the sum does.
; SINF: accuracy delta
; SINF: {{^}}-{{.*}}All FP64(0%) + Expansion2(100%)
; SINF-NEXT: {{^}}0.000000e+00{{[[:space:]]+}}0.000000e+00{{[[:space:]]+}}Funcs FP64(0%) + Expansion2(100%)
; SINF: no rewrite applied for preprocess_sinf_poseidon_body

;--- prof/powi.fpprofile
MaxBlockDims = 16 1 1
MaxGridDims = 1 1 1
LaunchCount = 1
CanonicalHash = e2ec71936fba5e8c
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

;--- prof/sinf.fpprofile
MaxBlockDims = 16 1 1
MaxGridDims = 1 1 1
LaunchCount = 1
CanonicalHash = d8fc378bc638d97e
0
	MinRes = 0.4
	MaxRes = 1.0
	SumSens = 20.0
	SumGrad = 16.0
	SumAbsGrad = 16.0
	Exec = 16
	NumOperands = 1
	Operand[0] = [0.5, 1.5, 1.0]
1
	MinRes = 0.2
	MaxRes = 1.5
	SumSens = 20.0
	SumGrad = 16.0
	SumAbsGrad = 16.0
	Exec = 16
	NumOperands = 2
	Operand[0] = [0.4, 1.0, 1.0]
	Operand[1] = [0.5, 1.5, 1.0]
2
	MinRes = 0.7
	MaxRes = 3.0
	SumSens = 20.0
	SumGrad = 16.0
	SumAbsGrad = 16.0
	Exec = 16
	NumOperands = 2
	Operand[0] = [0.2, 1.5, 1.0]
	Operand[1] = [0.5, 1.5, 1.0]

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

define ptx_kernel void @sinf(ptr noalias %x, ptr noalias %out) #0 {
  %v = load float, ptr %x, align 4
  %s = call float @__nv_sinf(float %v)
  %m = fmul float %s, %v
  %a = fadd float %m, %v
  store float %a, ptr %out, align 4
  ret void
}

declare float @__nv_sinf(float)
declare double @__nv_powi(double, i32)

define float @__nv_powif(float %x, i32 %n) {
  ret float %x
}

attributes #0 = { "target-cpu"="sm_120" }
