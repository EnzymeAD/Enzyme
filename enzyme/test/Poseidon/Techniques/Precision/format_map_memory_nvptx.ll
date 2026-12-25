; RUN: rm -rf %t && split-file %s %t
; RUN: %opt %t/kernel.ll %newLoadEnzyme -passes="poseidon,poseidon-finalize" \
; RUN:   -poseidon-kernels=.* -poseidon-profile-use=%t/prof -poseidon-early-prune -poseidon-enable-algebraic=false \
; RUN:   -poseidon-precision-expansions=false -poseidon-precision-three-tier=false \
; RUN:   -poseidon-precision-tier-step=100 -poseidon-cost-model=%cost_models/cm_sm_120_synthetic.csv \
; RUN:   -poseidon-tau=1 -poseidon-cache=%t/c -S -o - | FileCheck %s

; The profiling run never executed %rare. Its division stays FP64, and has no
; say in the format of the array %f, which holds the FP32 values that the
; executed code stores in it and reads from it. LLVM learns that %rare does not
; run from the weight of its branch and the entry count of the kernel.

; CHECK: define ptx_kernel void @k({{.*}} !prof [[ENTRY:![0-9]+]]
; CHECK-LABEL: define internal void @preprocess_k_poseidon_body(
; CHECK: %f = alloca [4 x double]
; CHECK-NOT: store double
; CHECK: store float
; CHECK-NOT: store double
; CHECK: br i1 {{.*}}, label %rare, label %join, !prof [[NEVER:![0-9]+]]
; CHECK: rare:
; CHECK: [[Z:%.*]] = load float, ptr
; CHECK: [[ZD:%.*]] = fpext float [[Z]] to double
; CHECK: [[Q:%.*]] = fdiv double [[ZD]], %c
; CHECK: [[QF:%.*]] = fptrunc double [[Q]] to float
; CHECK: store float [[QF]], ptr
; CHECK: join:
; CHECK: [[V:%.*]] = load float, ptr
; CHECK-NOT: fpext
; CHECK: call float @llvm.fmuladd.f32(float [[V]],
; CHECK-DAG: [[NEVER]] = !{!"branch_weights", i32 0, i32 1}
; CHECK-DAG: [[ENTRY]] = !{!"function_entry_count", i64 512}

;--- prof/k.fpprofile
MaxBlockDims = 256 1 1
MaxGridDims = 2 1 1
LaunchCount = 1
CanonicalHash = ed2e1072e7765bb5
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
	NumOperands = 3
	Operand[0] = [1.0, 2.0, 1.0]
	Operand[1] = [1.0, 2.0, 1.0]
	Operand[2] = [1.0, 2.0, 1.0]
4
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

define ptx_kernel void @k(ptr noundef readonly captures(none) %in, ptr noundef writeonly captures(none) %out, i32 noundef %mode) #0 {
  %f = alloca [4 x double], align 8
  %tid = tail call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %i = zext nneg i32 %tid to i64
  %pa = getelementptr inbounds nuw [24 x i8], ptr %in, i64 %i
  %pb = getelementptr inbounds nuw i8, ptr %pa, i64 8
  %pc = getelementptr inbounds nuw i8, ptr %pa, i64 16
  %a = load double, ptr %pa, align 8
  %b = load double, ptr %pb, align 8
  %c = load double, ptr %pc, align 8
  %f1 = getelementptr inbounds nuw i8, ptr %f, i64 8
  %x = fmul double %a, %b
  store double %x, ptr %f, align 8
  %y = tail call double @llvm.fmuladd.f64(double %a, double %c, double %x)
  store double %y, ptr %f1, align 8
  %odd = and i64 %i, 1
  %half = lshr i64 %i, 1
  %other = and i64 %half, 1
  %rarely = icmp eq i32 %mode, 7
  br i1 %rarely, label %rare, label %join

rare:
  %pz = getelementptr inbounds nuw double, ptr %f, i64 %odd
  %z = load double, ptr %pz, align 8
  %q = fdiv double %z, %c
  %pq = getelementptr inbounds nuw double, ptr %f, i64 %other
  store double %q, ptr %pq, align 8
  br label %join

join:
  %pv = getelementptr inbounds nuw double, ptr %f, i64 %odd
  %v = load double, ptr %pv, align 8
  %w0 = tail call double @llvm.fmuladd.f64(double %v, double %v, double %v)
  %w = fmul double %w0, %v
  %po = getelementptr inbounds nuw double, ptr %out, i64 %i
  store double %w, ptr %po, align 8
  ret void
}

declare double @llvm.fmuladd.f64(double, double, double)
declare noundef range(i32 0, 1024) i32 @llvm.nvvm.read.ptx.sreg.tid.x()
attributes #0 = { mustprogress nofree noinline norecurse nosync nounwind willreturn "target-cpu"="sm_120" "target-features"="+ptx88,+sm_120" }
