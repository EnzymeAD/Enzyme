; RUN: rm -rf %t && split-file %s %t
; RUN: %opt %t/kernel.ll %newLoadEnzyme -passes="poseidon,poseidon-finalize" \
; RUN:   -poseidon-kernels=.* -poseidon-profile-use=%t/prof -poseidon-early-prune -poseidon-enable-algebraic=false \
; RUN:   -poseidon-precision-expansions=false -poseidon-precision-three-tier=false \
; RUN:   -poseidon-precision-tier-step=100 -poseidon-cost-model=%cost_models/cm_sm_120_synthetic.csv \
; RUN:   -poseidon-tau=1 -poseidon-cache=%t/c -S -o - | FileCheck %s

; With both operations in FP32, a comparison whose result is stored keeps it:
; %above and %below, of the program's own FP32 value, round their constant to
; the side that no FP32 value lies on, and %wide and %near stay in FP64, though
; the changes round both operands of %near.

; CHECK-LABEL: define internal void @preprocess_k_poseidon_body(
; CHECK: %above = fcmp ogt float %y, {{f0x3DCCCCCC|0x3FB9999980000000}}
; CHECK: %below = fcmp olt float %y, {{1.000000e-01|0x3FB99999A0000000}}
; CHECK: %wide = fcmp olt double %c, %yd
; CHECK: %near = fcmp olt double %a, %b
; CHECK: fmul float

;--- prof/k.fpprofile
MaxBlockDims = 256 1 1
MaxGridDims = 4 1 1
LaunchCount = 1
CanonicalHash = 6d9d1ff99f24ce49
0
	MinRes = 1.0
	MaxRes = 8.0
	SumSens = 1024.0
	SumGrad = 512.0
	SumAbsGrad = 512.0
	Exec = 512
	NumOperands = 2
	Operand[0] = [1.0, 2.0, 1.0]
	Operand[1] = [1.0, 2.0, 1.0]
1
	MinRes = 1.0
	MaxRes = 8.0
	SumSens = 1024.0
	SumGrad = 512.0
	SumAbsGrad = 512.0
	Exec = 512
	NumOperands = 2
	Operand[0] = [1.0, 2.0, 1.0]
	Operand[1] = [1.0, 2.0, 1.0]
;--- kernel.ll
target datalayout = "e-p6:32:32-i64:64-i128:128-i256:256-v16:16-v32:32-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

define ptx_kernel void @k(ptr noundef readonly captures(none) %in, ptr noundef writeonly captures(none) %out, ptr noundef writeonly captures(none) %n) #0 {
  %tid = tail call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %i = zext nneg i32 %tid to i64
  %pa = getelementptr inbounds nuw [32 x i8], ptr %in, i64 %i
  %pb = getelementptr inbounds nuw i8, ptr %pa, i64 8
  %pc = getelementptr inbounds nuw i8, ptr %pa, i64 16
  %py = getelementptr inbounds nuw i8, ptr %pa, i64 24
  %a = load double, ptr %pa, align 8
  %b = load double, ptr %pb, align 8
  %c = load double, ptr %pc, align 8
  %y = load float, ptr %py, align 4
  %yd = fpext float %y to double
  %above = fcmp ogt double %yd, 1.000000e-01
  %below = fcmp olt double %yd, 1.000000e-01
  %wide = fcmp olt double %c, %yd
  %near = fcmp olt double %a, %b
  %bits = insertelement <4 x i1> poison, i1 %above, i64 0
  %bits1 = insertelement <4 x i1> %bits, i1 %below, i64 1
  %bits2 = insertelement <4 x i1> %bits1, i1 %wide, i64 2
  %bits3 = insertelement <4 x i1> %bits2, i1 %near, i64 3
  %pn = getelementptr inbounds nuw [4 x i8], ptr %n, i64 %i
  store <4 x i1> %bits3, ptr %pn, align 4
  %cf = fptrunc double %c to float
  %pf = getelementptr inbounds nuw i8, ptr %pn, i64 65536
  store float %cf, ptr %pf, align 4
  %x0 = fmul double %a, %b
  %x1 = fmul double %x0, %b
  %po = getelementptr inbounds nuw [8 x i8], ptr %out, i64 %i
  store double %x1, ptr %po, align 8
  ret void
}

declare noundef range(i32 0, 1024) i32 @llvm.nvvm.read.ptx.sreg.tid.x()
attributes #0 = { mustprogress nofree noinline norecurse nosync nounwind willreturn "target-cpu"="sm_120" "target-features"="+ptx88,+sm_120" }
