; RUN: rm -rf %t && split-file %s %t
; RUN: cp -r %t/prof %t/small && sed -i s/LEAST/1.0e-30/g %t/small/k.fpprofile && sed -i s/LEAST/1.0/g %t/prof/k.fpprofile
; DEFINE: %{opt} = %opt %t/kernel.ll %newLoadEnzyme -passes="poseidon,poseidon-finalize" \
; DEFINE:   -poseidon-early-prune -poseidon-enable-algebraic=false \
; DEFINE:   -poseidon-precision-expansions=false -poseidon-precision-three-tier=false \
; DEFINE:   -poseidon-cost-model=%cost_models/cm_sm_120_synthetic.csv -poseidon-error-sum=relative \
; DEFINE:   -poseidon-tau=1e-9 -S
; RUN: %{opt} -poseidon-kernels=.* -poseidon-profile-use=%t/prof -poseidon-cache=%t/c | FileCheck %s
; RUN: %{opt} -poseidon-kernels=.* -poseidon-profile-use=%t/small -poseidon-cache=%t/d | FileCheck --check-prefix=SMALL %s

; %scale carries the site's sensitivity and stays in FP64, the quotient and the
; products after it can be FP32. Where the profile saw divisors of 1e-30, a
; larger problem can have some that FP32 rounds to zero: the division that reads
; %d, which is %scale or 1, then stays in FP64 with it.

; CHECK-LABEL: define internal void @preprocess_k_poseidon_body(
; CHECK: fmul double
; CHECK: fdiv float

; SMALL-LABEL: define internal void @preprocess_k_poseidon_body(
; SMALL: %scale = fmul double
; SMALL-NOT: fdiv float
; SMALL: fdiv double %{{.*}}, %d
; SMALL-NOT: fdiv
; SMALL: fmul float
; SMALL: ret void

;--- prof/k.fpprofile
MaxBlockDims = 256 1 1
MaxGridDims = 4 1 1
LaunchCount = 1
CanonicalHash = 3e0211b226bf83df
0
	MinRes = 1.0
	MaxRes = 2.0
	SumSens = 1024.0
	SumGrad = 1024.0
	SumAbsGrad = 1024.0
	SumSqGrad = 1024.0
	SumSqSens = 1024.0
	SumSqSensSubnormal = 0.0
	Exec = 1024
	NumOperands = 2
	Operand[0] = [1.0, 2.0, 1.0]
	Operand[1] = [1.0, 2.0, 1.0]
1
	MinRes = 1.0
	MaxRes = 2.0
	SumSens = 1.024
	SumGrad = 1.024
	SumAbsGrad = 1.024
	SumSqGrad = 0.001024
	SumSqSens = 0.001024
	SumSqSensSubnormal = 0.0
	Exec = 1024
	NumOperands = 2
	Operand[0] = [1.0, 2.0, 1.0]
	Operand[1] = [LEAST, 2.0, LEAST]
2
	MinRes = 1.0
	MaxRes = 2.0
	SumSens = 1.024
	SumGrad = 1.024
	SumAbsGrad = 1.024
	SumSqGrad = 0.001024
	SumSqSens = 0.001024
	SumSqSensSubnormal = 0.0
	Exec = 1024
	NumOperands = 2
	Operand[0] = [1.0, 2.0, 1.0]
	Operand[1] = [1.0, 2.0, 1.0]
3
	MinRes = 1.0
	MaxRes = 2.0
	SumSens = 1.024
	SumGrad = 1.024
	SumAbsGrad = 1.024
	SumSqGrad = 0.001024
	SumSqSens = 0.001024
	SumSqSensSubnormal = 0.0
	Exec = 1024
	NumOperands = 2
	Operand[0] = [1.0, 2.0, 1.0]
	Operand[1] = [1.0, 2.0, 1.0]
4
	MinRes = 1.0
	MaxRes = 2.0
	SumSens = 1.024
	SumGrad = 1.024
	SumAbsGrad = 1.024
	SumSqGrad = 0.001024
	SumSqSens = 0.001024
	SumSqSensSubnormal = 0.0
	Exec = 1024
	NumOperands = 2
	Operand[0] = [1.0, 2.0, 1.0]
	Operand[1] = [1.0, 2.0, 1.0]
5
	MinRes = 1.0
	MaxRes = 2.0
	SumSens = 1.024
	SumGrad = 1.024
	SumAbsGrad = 1.024
	SumSqGrad = 0.001024
	SumSqSens = 0.001024
	SumSqSensSubnormal = 0.0
	Exec = 1024
	NumOperands = 2
	Operand[0] = [1.0, 2.0, 1.0]
	Operand[1] = [1.0, 2.0, 1.0]
6
	MinRes = 1.0
	MaxRes = 2.0
	SumSens = 1.024
	SumGrad = 1.024
	SumAbsGrad = 1.024
	SumSqGrad = 0.001024
	SumSqSens = 0.001024
	SumSqSensSubnormal = 0.0
	Exec = 1024
	NumOperands = 2
	Operand[0] = [1.0, 2.0, 1.0]
	Operand[1] = [1.0, 2.0, 1.0]
7
	MinRes = 1.0
	MaxRes = 2.0
	SumSens = 1.024
	SumGrad = 1.024
	SumAbsGrad = 1.024
	SumSqGrad = 0.001024
	SumSqSens = 0.001024
	SumSqSensSubnormal = 0.0
	Exec = 1024
	NumOperands = 2
	Operand[0] = [1.0, 2.0, 1.0]
	Operand[1] = [1.0, 2.0, 1.0]
8
	MinRes = 1.0
	MaxRes = 2.0
	SumSens = 1.024
	SumGrad = 1.024
	SumAbsGrad = 1.024
	SumSqGrad = 0.001024
	SumSqSens = 0.001024
	SumSqSensSubnormal = 0.0
	Exec = 1024
	NumOperands = 2
	Operand[0] = [1.0, 2.0, 1.0]
	Operand[1] = [1.0, 2.0, 1.0]
9
	MinRes = 1.0
	MaxRes = 2.0
	SumSens = 1024.0
	SumGrad = 1024.0
	SumAbsGrad = 1024.0
	SumSqGrad = 1024.0
	SumSqSens = 1024.0
	SumSqSensSubnormal = 0.0
	Exec = 1024
	NumOperands = 2
	Operand[0] = [1.0, 2.0, 1.0]
	Operand[1] = [1.0, 2.0, 1.0]
;--- kernel.ll
target datalayout = "e-p6:32:32-i64:64-i128:128-i256:256-v16:16-v32:32-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

define ptx_kernel void @k(ptr noundef readonly captures(none) %in, ptr noundef writeonly captures(none) %out) #0 {
entry:
  %tid = tail call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %i = zext nneg i32 %tid to i64
  %pa = getelementptr inbounds nuw [24 x i8], ptr %in, i64 %i
  %pm = getelementptr inbounds nuw i8, ptr %pa, i64 8
  %pb = getelementptr inbounds nuw i8, ptr %pa, i64 16
  %po = getelementptr inbounds nuw [8 x i8], ptr %out, i64 %i
  %a = load double, ptr %pa, align 8
  %m = load double, ptr %pm, align 8
  %b = load double, ptr %pb, align 8
  %positive = fcmp ogt double %m, 0.0
  br i1 %positive, label %scaled, label %join

scaled:
  %scale = fmul double %m, %b
  br label %join

join:
  %d = phi double [ %scale, %scaled ], [ 1.0, %entry ]
  %q0 = fdiv double %a, %d
  %q1 = fmul double %q0, %a
  %q2 = fmul double %q1, %a
  %q3 = fmul double %q2, %a
  %q4 = fmul double %q3, %a
  %q5 = fmul double %q4, %a
  %q6 = fmul double %q5, %a
  %q7 = fmul double %q6, %a
  %r = fadd double %q7, %d
  store double %r, ptr %po, align 8
  ret void
}

declare noundef range(i32 0, 1024) i32 @llvm.nvvm.read.ptx.sreg.tid.x()
attributes #0 = { mustprogress nofree noinline norecurse nosync nounwind willreturn "target-cpu"="sm_120" "target-features"="+ptx88,+sm_120" }
