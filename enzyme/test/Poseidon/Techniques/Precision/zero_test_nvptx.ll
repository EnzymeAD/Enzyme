; DEFINE: %{opt} = %opt %t/kernel.ll %newLoadEnzyme -passes="poseidon,poseidon-finalize" \
; DEFINE:   -poseidon-kernels=.* -poseidon-profile-use=%t/prof -poseidon-early-prune \
; DEFINE:   -poseidon-enable-algebraic=false -poseidon-enable-precision=true \
; DEFINE:   -poseidon-precision-tier-step=100 -poseidon-precision-three-tier=false \
; DEFINE:   -poseidon-cost-model=%cost_models/cm_sm_120_synthetic.csv -S
; RUN: rm -rf %t && split-file %s %t
; RUN: %{opt} -poseidon-cache=%t/f32 -poseidon-pin=P0_0 | FileCheck %s
; RUN: %{opt} -poseidon-cache=%t/ds -poseidon-pin=P0_1 | FileCheck %s

; Where %m is 1e-60, it rounds to zero for a division in FP32 or in a pair of
; FP32 components, so the guard of the division tests the rounded value: in FP32,
; or, as later LLVMs fold that, in FP64 against 2^-150, up to which a value
; rounds to zero. The bits of %m are read in FP64, so the comparison with 1.5
; stays as written, and so does the guard's for the flag that is stored of it.
; Hand-written IR and profile.

; CHECK-LABEL: define internal void @preprocess_guarded_poseidon_body(
; CHECK: [[GUARD:%.+]] = fcmp ogt {{float %.+, 0.000000e\+00|double %m, f?0x3690000000000000}}
; CHECK: [[STORED:%.+]] = fcmp ogt double %m, 0.000000e+00
; CHECK: fcmp ogt double %m, 1.500000e+00
; CHECK: zext i1 [[STORED]] to i32
; CHECK-DAG: {{br|select}} i1 [[GUARD]]
; CHECK-DAG: fdiv float

;--- kernel.ll
target datalayout = "e-p6:32:32-i64:64-i128:128-i256:256-v16:16-v32:32-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

define ptx_kernel void @guarded(ptr noalias %a, ptr noalias %b, ptr noalias %o, ptr noalias %p, ptr noalias %c) #0 {
entry:
  %x = load double, ptr %a, align 8
  %m = load double, ptr %b, align 8
  %nonzero = fcmp ogt double %m, 0.0
  %above = fcmp ogt double %m, 1.5
  %flag = zext i1 %above to i32
  store i32 %flag, ptr %p, align 4
  %guard = zext i1 %nonzero to i32
  %p1 = getelementptr inbounds nuw i8, ptr %p, i64 4
  store i32 %guard, ptr %p1, align 4
  %bits = bitcast double %m to i64
  store i64 %bits, ptr %c, align 8
  br i1 %nonzero, label %divide, label %join
divide:
  %q = fdiv double %x, %m
  %s = fmul double %q, %x
  %t = fadd double %s, %q
  br label %join
join:
  %r = phi double [ %t, %divide ], [ 1.0, %entry ]
  store double %r, ptr %o, align 8
  ret void
}
attributes #0 = { "target-cpu"="sm_120" "target-features"="+ptx88" }

;--- prof/guarded.fpprofile
MaxBlockDims = 4 1 1
MaxGridDims = 1 1 1
LaunchCount = 1
CanonicalHash = 6e0f3a3946e37b9e
0
	MinRes = 0.5
	MaxRes = 2.0
	SumSens = 16.0
	SumGrad = 16.0
	SumAbsGrad = 16.0
	Exec = 4
	NumOperands = 2
	Operand[0] = [0.5, 2.0, 0.5]
	Operand[1] = [0.5, 2.0, 0.5]
1
	MinRes = 0.5
	MaxRes = 2.0
	SumSens = 16.0
	SumGrad = 16.0
	SumAbsGrad = 16.0
	Exec = 4
	NumOperands = 2
	Operand[0] = [0.5, 2.0, 0.5]
	Operand[1] = [0.5, 2.0, 0.5]
2
	MinRes = 0.5
	MaxRes = 2.0
	SumSens = 16.0
	SumGrad = 16.0
	SumAbsGrad = 16.0
	Exec = 4
	NumOperands = 2
	Operand[0] = [0.5, 2.0, 0.5]
	Operand[1] = [0.5, 2.0, 0.5]
