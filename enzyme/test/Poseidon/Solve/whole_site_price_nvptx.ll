; RUN: rm -rf %t && split-file %s %t
; RUN: sed -E '/^f(pext_float_to_double|ptrunc_double_to_float),/s/,[^,]*$/,512/' %cost_models/cm_sm_120_synthetic.csv > %t/cm.csv
; DEFINE: %{opt} = %opt %t/kernel.ll %newLoadEnzyme -passes="poseidon,poseidon-finalize" \
; DEFINE:   -poseidon-kernels=.* -poseidon-profile-use=%t/prof -poseidon-early-prune -poseidon-enable-algebraic=false \
; DEFINE:   -poseidon-precision-expansions=false -poseidon-precision-three-tier=false \
; DEFINE:   -poseidon-precision-tier-step=100 -poseidon-cost-model=%t/cm.csv -poseidon-tau=1e-3 \
; DEFINE:   -poseidon-print -S
; RUN: %{opt} -poseidon-cache=%t/c 2>&1 | FileCheck --check-prefixes=SOLVED,WHOLE %s
; RUN: %{opt} -poseidon-cache=%t/c 2>&1 | FileCheck --check-prefixes=CACHED,WHOLE %s
; RUN: %{opt} -poseidon-cache=%t/c -poseidon-whole-site-prices=0 2>&1 | FileCheck --check-prefix=SUM %s
; RUN: %{opt} -poseidon-cache=%t/c -poseidon-explain=%t/ex -o %t/whole.ll
; RUN: %poseidon_explain %t/ex | FileCheck --check-prefix=REPORT %s
; RUN: %{opt} -poseidon-cache=%t/c "-poseidon-pin=k:P0=All FP64(0%) + FP32(100%),k:P1=All FP64(0%) + FP32(100%)" -o %t/pinned.ll
; RUN: cmp %t/whole.ll %t/pinned.ll
; RUN: grep "^stream" %cost_models/cm_sm_120_synthetic_stream.csv >> %t/cm.csv
; RUN: sed -i 's/^LaunchCount.*/&\nTraffic = 0 8 2048 0 16384 0/' %t/prof/k.fpprofile
; RUN: %{opt} -poseidon-cache=%t/t 2>&1 | FileCheck --check-prefix=TRAFFIC %s

; A conversion costs what an FP64 operation does. The solver's sum leaves %w,
; one operation that would convert its two inputs and its output, in FP64. In
; FP32 with the operations before it, it converts the stored value only, which
; the price of the whole site sees, also when the DP table comes from the cache.
; The change is a share of what the simplified site spends as written, where both
; sides of the branch run.

; SOLVED: Solving the DP for preprocess_k_poseidon_body.
; CACHED: Loaded DP tables from cache.
; WHOLE: [poseidon] strategy of 1 step(s): the units' prices sum to -3.988281e-01, the whole site costs -4.268973e-01
; WHOLE: [poseidon] strategy of 2 step(s), uniform: the units' prices sum to 1.562500e-03, the whole site costs -5.694754e-01
; WHOLE: selected cost=-5.694754e-01
; WHOLE: [poseidon] pin: k:P0=All FP64(0%) + FP32(100%),k:P1=All FP64(0%) + FP32(100%)
; WHOLE: define internal void @preprocess_k_poseidon_body(
; WHOLE-COUNT-2: fptrunc double
; WHOLE-NOT: {{fptrunc|fmul|fmuladd.f64\(}} double
; WHOLE: ret void

; The report counts the site and the changes on one scale, and names a pin where
; no budget selects the point. The arithmetic beside the memory traffic falls by
; the same share.

; REPORT: with Poseidon: {{.*}} cost 0.430525 (-57%); applied P0_0, P1_0
; REPORT: * 0.430525 {{.*}} -poseidon-pin='k:P0=All FP64(0%) + FP32(100%),k:P1=All FP64(0%) + FP32(100%)'
; REPORT: 1 {{.*}} (as written) {{.*}} -poseidon-cost-budget=0
; TRAFFIC: arithmetic 2.621440e+06 -> 1.128594e+06, memory

; SUM-NOT: whole site
; SUM: selected cost=-3.988281e-01
; SUM: [poseidon] pin: k:P0=All FP64(0%) + FP32(100%){{$}}

;--- prof/k.fpprofile
MaxBlockDims = 256 1 1
MaxGridDims = 4 1 1
LaunchCount = 1
CanonicalHash = 68cb494db6637e98
0
	MinRes = 1.0
	MaxRes = 8.0
	SumSens = 2048.0
	SumGrad = 1024.0
	SumAbsGrad = 1024.0
	Exec = 1024
	NumOperands = 3
	Operand[0] = [1.0, 2.0, 1.0]
	Operand[1] = [1.0, 2.0, 1.0]
	Operand[2] = [1.0, 2.0, 1.0]
1
	MinRes = 1.0
	MaxRes = 8.0
	SumSens = 2048.0
	SumGrad = 1024.0
	SumAbsGrad = 1024.0
	Exec = 1024
	NumOperands = 2
	Operand[0] = [1.0, 2.0, 1.0]
	Operand[1] = [1.0, 2.0, 1.0]
2
	MinRes = 1.0
	MaxRes = 8.0
	SumSens = 1024.0
	SumGrad = 512.0
	SumAbsGrad = 512.0
	Exec = 512
	NumOperands = 3
	Operand[0] = [1.0, 2.0, 1.0]
	Operand[1] = [1.0, 2.0, 1.0]
	Operand[2] = [1.0, 2.0, 1.0]
3
	MinRes = 1.0
	MaxRes = 8.0
	SumSens = 1024.0
	SumGrad = 512.0
	SumAbsGrad = 512.0
	Exec = 512
	NumOperands = 2
	Operand[0] = [1.0, 2.0, 1.0]
	Operand[1] = [1.0, 2.0, 1.0]
4
	MinRes = 1.0
	MaxRes = 8.0
	SumSens = 1024.0
	SumGrad = 512.0
	SumAbsGrad = 512.0
	Exec = 512
	NumOperands = 3
	Operand[0] = [1.0, 2.0, 1.0]
	Operand[1] = [1.0, 2.0, 1.0]
	Operand[2] = [1.0, 2.0, 1.0]
5
	MinRes = 1.0
	MaxRes = 8.0
	SumSens = 1024.0
	SumGrad = 512.0
	SumAbsGrad = 512.0
	Exec = 512
	NumOperands = 2
	Operand[0] = [1.0, 2.0, 1.0]
	Operand[1] = [1.0, 2.0, 1.0]
6
	MinRes = 1.0
	MaxRes = 8.0
	SumSens = 2048.0
	SumGrad = 1024.0
	SumAbsGrad = 1024.0
	Exec = 1024
	NumOperands = 3
	Operand[0] = [1.0, 2.0, 1.0]
	Operand[1] = [1.0, 2.0, 1.0]
	Operand[2] = [1.0, 2.0, 1.0]
;--- kernel.ll
target datalayout = "e-p6:32:32-i64:64-i128:128-i256:256-v16:16-v32:32-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

define ptx_kernel void @k(ptr noundef readonly captures(none) %in, ptr noundef writeonly captures(none) %out) #0 {
  %tid = tail call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %i = zext nneg i32 %tid to i64
  %pa = getelementptr inbounds nuw [16 x i8], ptr %in, i64 %i
  %pb = getelementptr inbounds nuw i8, ptr %pa, i64 8
  %a = load double, ptr %pa, align 8
  %b = load double, ptr %pb, align 8
  %t0 = tail call double @llvm.fmuladd.f64(double %a, double %b, double %a)
  %t = fmul double %t0, %b
  %odd = trunc i32 %tid to i1
  br i1 %odd, label %then, label %else

then:
  %u0 = tail call double @llvm.fmuladd.f64(double %t, double %t, double %b)
  %u = fmul double %u0, %a
  store i32 1, ptr %out, align 4
  br label %join

else:
  %v0 = tail call double @llvm.fmuladd.f64(double %t, double %b, double %a)
  %v = fmul double %v0, %t
  store i32 2, ptr %out, align 4
  br label %join

join:
  %p = phi double [ %u, %then ], [ %v, %else ]
  %w = tail call double @llvm.fmuladd.f64(double %p, double %p, double %b)
  %po = getelementptr inbounds nuw [8 x i8], ptr %out, i64 %i
  store double %w, ptr %po, align 8
  ret void
}

declare double @llvm.fmuladd.f64(double, double, double)
declare noundef range(i32 0, 1024) i32 @llvm.nvvm.read.ptx.sreg.tid.x()
attributes #0 = { mustprogress nofree norecurse nosync nounwind willreturn "target-cpu"="sm_120" "target-features"="+ptx88,+sm_120" }
