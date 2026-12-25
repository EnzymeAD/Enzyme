; RUN: rm -rf %t && split-file %s %t
; RUN: cp -r %t/prof %t/big && sed -i 's/^\tMaxRes = L2/\tMaxRes = 2.0/' %t/prof/k.fpprofile
; RUN: sed -E '/^f(pext_float_to_double|ptrunc_double_to_float),/s/,[^,]*$/,512/' %cost_models/cm_sm_120_synthetic.csv > %t/cm.csv
; DEFINE: %{opt} = %opt %t/kernel.ll %newLoadEnzyme -passes="poseidon,poseidon-finalize" \
; DEFINE:   -poseidon-kernels=.* -poseidon-early-prune -poseidon-enable-algebraic=false \
; DEFINE:   -poseidon-precision-expansions=false -poseidon-precision-three-tier=false \
; DEFINE:   -poseidon-cost-model=%t/cm.csv -poseidon-error-sum=relative -poseidon-tau=1e-9 \
; DEFINE:   -poseidon-print -S
; RUN: %{opt} -poseidon-cache=%t/c -poseidon-profile-use=%t/prof 2>&1 | FileCheck %s
; RUN: %{opt} -poseidon-cache=%t/c -poseidon-profile-use=%t/prof 2>&1 | FileCheck %s
; RUN: %{opt} -poseidon-cache=%t/d -poseidon-profile-use=%t/prof -poseidon-precision-site-formats=0 2>&1 | FileCheck --check-prefix=TIERS %s
; RUN: %{opt} -poseidon-cache=%t/e -poseidon-profile-use=%t/prof "-poseidon-pin=k:P0=Site FP64(4) + FP32(6) at 1-6" 2>&1 \
; RUN:   | FileCheck --check-prefix=PINNED %s
; RUN: sed -i -e 's/^\tMaxRes = L2/\tMaxRes = 1.0e+39/' -e '/^3$/,/^4$/s/\(Sum.*\) = .*/\1 = 1.0e-15/' %t/big/k.fpprofile
; RUN: %{opt} -poseidon-cache=%t/f -poseidon-profile-use=%t/big 2>&1 | FileCheck --check-prefix=BIG %s

; A conversion costs what an FP64 operation does. The six products of the chain
; %l are worth the two conversions of its inputs and the one of its result; %m
; is not worth its three, but the least sensitive, so that every split by
; sensitivity that has %l in FP32 has %m too. The products %h and the sums carry
; the site's sensitivity, too much of it for FP32 at this target.

; CHECK: [poseidon] site formats: 6 operation(s) in FP32
; CHECK: [poseidon] strategy of 1 step(s), proposed: the units' prices sum to -2.988281e-01, the whole site costs -2.988281e-01
; CHECK: selected cost=-2.988281e-01
; CHECK: [poseidon] pin: k:P0=Site FP64(4) + FP32(6) at 1-6
; CHECK: define internal void @preprocess_k_poseidon_body(
; CHECK-COUNT-2: fptrunc double
; CHECK-NOT: fptrunc double
; CHECK: ret void

; The pin names the operations, which the tiers have no candidate for.

; PINNED: Selecting k:P0=Site FP64(4) + FP32(6) at 1-6
; PINNED: define internal void @preprocess_k_poseidon_body(
; PINNED-COUNT-2: fptrunc double
; PINNED-COUNT-6: fmul float
; PINNED-NOT: float
; PINNED: fpext float
; PINNED: ret void

; FP32 does not hold the third product of the chain, little as the result
; depends on it, and the products on either
; side of it are not worth their conversions.

; BIG: site formats: 0 operation(s) in FP32
; BIG: define internal void @preprocess_k_poseidon_body(
; BIG-NOT: float
; BIG: ret void

; TIERS-NOT: site formats
; TIERS: selected cost=-9.863281e-02
; TIERS: [poseidon] pin: k:P0=All FP64(30%) + FP32(70%)

;--- prof/k.fpprofile
MaxBlockDims = 256 1 1
MaxGridDims = 4 1 1
LaunchCount = 1
CanonicalHash = 12404ec751e08b0d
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
	Operand[1] = [1.0, 2.0, 1.0]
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
	MaxRes = L2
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
	SumSens = 0.1024
	SumGrad = 0.1024
	SumAbsGrad = 0.1024
	SumSqGrad = 1.024e-05
	SumSqSens = 1.024e-05
	SumSqSensSubnormal = 0.0
	Exec = 1024
	NumOperands = 2
	Operand[0] = [1.0, 2.0, 1.0]
	Operand[1] = [1.0, 2.0, 1.0]
8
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
  %tid = tail call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %i = zext nneg i32 %tid to i64
  %pa = getelementptr inbounds nuw [48 x i8], ptr %in, i64 %i
  %pb = getelementptr inbounds nuw i8, ptr %pa, i64 8
  %pc = getelementptr inbounds nuw i8, ptr %pa, i64 16
  %pd = getelementptr inbounds nuw i8, ptr %pa, i64 24
  %pe = getelementptr inbounds nuw i8, ptr %pa, i64 32
  %pf = getelementptr inbounds nuw i8, ptr %pa, i64 40
  %a = load double, ptr %pa, align 8
  %b = load double, ptr %pb, align 8
  %c = load double, ptr %pc, align 8
  %d = load double, ptr %pd, align 8
  %e = load double, ptr %pe, align 8
  %f = load double, ptr %pf, align 8
  %h = fmul double %a, %b
  %l0 = fmul double %c, %d
  %l1 = fmul double %l0, %d
  %l2 = fmul double %l1, %d
  %l3 = fmul double %l2, %d
  %l4 = fmul double %l3, %d
  %l5 = fmul double %l4, %d
  %m = fmul double %e, %f
  %s = fadd double %h, %l5
  %r = fadd double %s, %m
  %po = getelementptr inbounds nuw [8 x i8], ptr %out, i64 %i
  store double %r, ptr %po, align 8
  ret void
}

declare noundef range(i32 0, 1024) i32 @llvm.nvvm.read.ptx.sreg.tid.x()
attributes #0 = { mustprogress nofree noinline norecurse nosync nounwind willreturn "target-cpu"="sm_120" "target-features"="+ptx88,+sm_120" }
