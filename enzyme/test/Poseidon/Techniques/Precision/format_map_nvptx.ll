; RUN: rm -rf %t && split-file %s %t
; RUN: %opt %t/kernel.ll %newLoadEnzyme -passes="poseidon,poseidon-finalize" \
; RUN:   -poseidon-kernels=.* -poseidon-profile-use=%t/prof -poseidon-early-prune -poseidon-enable-algebraic=false \
; RUN:   -poseidon-precision-expansions=false -poseidon-precision-three-tier=false \
; RUN:   -poseidon-precision-tier-step=100 -poseidon-cost-model=%cost_models/cm_sm_120_synthetic.csv \
; RUN:   -poseidon-tau=1 -poseidon-cache=%t/c -S -o - | FileCheck %s

; With every operation in FP32:
;   %gt compares %a and %c, which only conversions to FP32 read besides, in
;   FP32; %keep stays in FP64, since %e is also stored;
;   %p, of an FP32 value and the load %d, is FP32, since only FP32 operations
;   read it;
;   %b and %c are converted once for both arms.

; CHECK-LABEL: define internal void @preprocess_k_poseidon_body(
; CHECK: %keep = fcmp ogt double %e, 1.000000e+00
; CHECK-DAG: [[A:%.*]] = fptrunc double %a to float
; CHECK-DAG: [[B:%.*]] = fptrunc double %b to float
; CHECK-DAG: [[C:%.*]] = fptrunc double %c to float
; CHECK-DAG: %gt = fcmp ogt float [[A]], [[C]]
; CHECK: br i1 %gt, label %then, label %else
; CHECK: then:
; CHECK-NOT: fptrunc
; CHECK: [[U:%.*]] = tail call float @llvm.fmuladd.f32(
; CHECK-NOT: fpext
; CHECK: else:
; CHECK-NOT: fptrunc double {{%b|%c}}
; CHECK: [[D:%.*]] = fptrunc double %d to float
; CHECK: join:
; CHECK-NEXT: phi float [ [[U]], %then ], [ [[D]], %else ]
; CHECK-NOT: fptrunc
; CHECK: ret void

;--- prof/k.fpprofile
MaxBlockDims = 256 1 1
MaxGridDims = 4 1 1
LaunchCount = 1
CanonicalHash = 93416969c7a13954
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
	SumSens = 2048.0
	SumGrad = 1024.0
	SumAbsGrad = 1024.0
	Exec = 1024
	NumOperands = 3
	Operand[0] = [1.0, 2.0, 1.0]
	Operand[1] = [1.0, 2.0, 1.0]
	Operand[2] = [1.0, 2.0, 1.0]
5
	MinRes = 1.0
	MaxRes = 8.0
	SumSens = 2048.0
	SumGrad = 1024.0
	SumAbsGrad = 1024.0
	Exec = 1024
	NumOperands = 2
	Operand[0] = [1.0, 2.0, 1.0]
	Operand[1] = [1.0, 2.0, 1.0]
;--- kernel.ll
target datalayout = "e-p6:32:32-i64:64-i128:128-i256:256-v16:16-v32:32-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

define ptx_kernel void @k(ptr noundef readonly captures(none) %in, ptr noundef writeonly captures(none) %out, ptr noundef writeonly captures(none) %n) #0 {
  %tid = tail call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %i = zext nneg i32 %tid to i64
  %pa = getelementptr inbounds nuw [40 x i8], ptr %in, i64 %i
  %pb = getelementptr inbounds nuw i8, ptr %pa, i64 8
  %pc = getelementptr inbounds nuw i8, ptr %pa, i64 16
  %pd = getelementptr inbounds nuw i8, ptr %pa, i64 24
  %pe = getelementptr inbounds nuw i8, ptr %pa, i64 32
  %a = load double, ptr %pa, align 8
  %b = load double, ptr %pb, align 8
  %c = load double, ptr %pc, align 8
  %d = load double, ptr %pd, align 8
  %e = load double, ptr %pe, align 8
  %keep = fcmp ogt double %e, 1.000000e+00
  %k = zext i1 %keep to i32
  %pn = getelementptr inbounds nuw [16 x i8], ptr %n, i64 %i
  %pn1 = getelementptr inbounds nuw i8, ptr %pn, i64 4
  %pn2 = getelementptr inbounds nuw i8, ptr %pn, i64 8
  store i32 %k, ptr %pn, align 4
  %gt = fcmp ogt double %a, %c
  br i1 %gt, label %then, label %else

then:
  %u0 = fmul double %a, %b
  %u = tail call double @llvm.fmuladd.f64(double %u0, double %u0, double %c)
  store i32 1, ptr %pn1, align 4
  br label %join

else:
  %v0 = tail call double @llvm.fmuladd.f64(double %b, double %c, double %b)
  %v = fmul double %v0, %c
  %po2 = getelementptr inbounds nuw [16 x i8], ptr %out, i64 %i
  %po3 = getelementptr inbounds nuw i8, ptr %po2, i64 8
  store double %v, ptr %po3, align 8
  store i32 2, ptr %pn2, align 4
  br label %join

join:
  %p = phi double [ %u, %then ], [ %d, %else ]
  %w0 = tail call double @llvm.fmuladd.f64(double %p, double %p, double %c)
  %w = fmul double %w0, %p
  %po = getelementptr inbounds nuw [16 x i8], ptr %out, i64 %i
  %poe = getelementptr inbounds nuw i8, ptr %po, i64 65536
  store double %e, ptr %poe, align 8
  store double %w, ptr %po, align 8
  ret void
}

declare double @llvm.fmuladd.f64(double, double, double)
declare noundef range(i32 0, 1024) i32 @llvm.nvvm.read.ptx.sreg.tid.x()
attributes #0 = { mustprogress nofree noinline norecurse nosync nounwind willreturn "target-cpu"="sm_120" "target-features"="+ptx88,+sm_120" }
