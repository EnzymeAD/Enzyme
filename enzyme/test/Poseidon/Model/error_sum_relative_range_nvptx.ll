; RUN: rm -rf %t && split-file %s %t
; RUN: %opt %t/kernel.ll %newLoadEnzyme -passes="poseidon,poseidon-finalize" \
; RUN:   -poseidon-kernels=.* -poseidon-enable-algebraic=false -poseidon-precision-expansions=true \
; RUN:   -poseidon-precision-expansion-components=3 -poseidon-precision-tier-step=100 -poseidon-precision-three-tier=false \
; RUN:   -poseidon-cost-model=%cost_models/cm_sm_120_synthetic.csv -poseidon-profile-use=%t/prof -poseidon-early-prune \
; RUN:   -poseidon-error-sum=relative -poseidon-tau=1e-12 -poseidon-print -poseidon-cache=%t/c -S -o /dev/null 2>&1 | FileCheck %s

; Three FP32 components hold the significand of an FP64 value, but not 1e-60:
; the conversion of %x loses all of it, at the SumSqSens of the product. The
; third component of %m, 1e-30, is near 1e-44, below the normal range, so that
; %m loses up to the least normal value, at its SumSqGrad.

; CHECK: relative accuracy cost of 'All FP64(0%) + Expansion3(100%)': own 8.843437e-15, first order 6.400000e+01,

;--- prof/k.fpprofile
MaxBlockDims = 64 1 1
MaxGridDims = 1 1 1
LaunchCount = 1
CanonicalHash = 7b38096b6cd3eb3d
0
	MinRes = 1.0e-30
	MaxRes = 1.0e-30
	SumSens = 64.0
	SumGrad = 6.4e31
	SumAbsGrad = 6.4e31
	SumSqGrad = 6.4e61
	SumSqSens = 64.0
	Exec = 64
	NumOperands = 2
	Operand[0] = [1.0e-60, 1.0e-60, 1.0e-60]
	Operand[1] = [1.0e30, 1.0e30, 1.0e30]
1
	MinRes = 2.0e-30
	MaxRes = 2.0e-30
	SumSens = 64.0
	SumGrad = 6.4e31
	SumAbsGrad = 6.4e31
	SumSqGrad = 6.4e61
	SumSqSens = 64.0
	Exec = 64
	NumOperands = 2
	Operand[0] = [1.0e-30, 1.0e-30, 1.0e-30]
	Operand[1] = [1.0e-30, 1.0e-30, 1.0e-30]
;--- kernel.ll
target triple = "nvptx64-nvidia-cuda"
define ptx_kernel void @k(ptr noalias readonly %in, ptr noalias %o) #0 {
  %tid = tail call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %i = zext nneg i32 %tid to i64
  %px = getelementptr inbounds [3 x double], ptr %in, i64 %i
  %py = getelementptr inbounds i8, ptr %px, i64 8
  %pz = getelementptr inbounds i8, ptr %px, i64 16
  %x = load double, ptr %px, align 8
  %y = load double, ptr %py, align 8
  %z = load double, ptr %pz, align 8
  %m = fmul double %x, %y
  %n = fadd double %m, %z
  %po = getelementptr inbounds double, ptr %o, i64 %i
  store double %n, ptr %po, align 8
  ret void
}
declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()
attributes #0 = { "target-cpu"="sm_120" }
