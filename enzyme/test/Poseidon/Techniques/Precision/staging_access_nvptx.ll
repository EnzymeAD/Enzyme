; DEFINE: %{opt} = %opt %t/kernels.ll %newLoadEnzyme -passes="poseidon,poseidon-finalize" \
; DEFINE:   -poseidon-kernels=.* -poseidon-profile-use=%t/prof -poseidon-early-prune \
; DEFINE:   -poseidon-enable-algebraic=false -poseidon-enable-precision=true \
; DEFINE:   -poseidon-precision-tier-step=100 -poseidon-precision-three-tier=false \
; DEFINE:   -poseidon-cost-model=%cost_models/cm_sm_120_synthetic.csv -poseidon-print -S
; RUN: rm -rf %t && split-file %s %t
; RUN: %{opt} -poseidon-cache=%t/f32 -poseidon-pin=tiles:P0_0,tiles:P1_0 -o %t/f32.ll 2> %t/f32.log
; RUN: FileCheck --check-prefix=F32 %s < %t/f32.ll
; RUN: %{opt} -poseidon-cache=%t/ds -poseidon-pin=tiles:P0_2,tiles:P1_2 -o %t/ds.ll 2> %t/ds.log
; RUN: FileCheck --check-prefix=DS %s < %t/ds.ll

; Kernels that stage values through a __shared__ buffer, each reaching it in
; another way. Hand-written IR and profiles of one launch <<<1, 4>>>.

; tiles: a tile is copied into the buffer and a result stored over its first
; value. Copy, stores and loads narrow together, and the pair of the result is
; stored without a sum in FP64.
; F32-LABEL: define internal void @preprocess_tiles_poseidon_body(
; F32: [[T0:%[0-9]+]] = load double, ptr [[SRC:%[a-z0-9]+]]
; F32-NEXT: [[F0:%[0-9]+]] = fptrunc double [[T0]] to float
; F32-NEXT: store float [[F0]], ptr [[TILE:%[a-z0-9]+]], align 4
; F32-NEXT: [[SRC1:%[0-9]+]] = getelementptr i8, ptr [[SRC]], i64 8
; F32-NEXT: [[T1:%[0-9]+]] = load double, ptr [[SRC1]]
; F32-NEXT: [[F1:%[0-9]+]] = fptrunc double [[T1]] to float
; F32-NEXT: [[TILE1:%[0-9]+]] = getelementptr i8, ptr [[TILE]], i64 4
; F32-NEXT: store float [[F1]], ptr [[TILE1]], align 4
; F32-NOT: double
; F32: store float {{%[0-9]+}}, ptr [[TILE]], align 4
; F32-NOT: load double
; F32: ret void

; DS-LABEL: define internal void @preprocess_tiles_poseidon_body(
; DS: store float {{%[0-9]+}}, ptr [[TILE:%[a-z0-9]+]], align 4
; DS-NEXT: [[LO:%[0-9]+]] = getelementptr i8, ptr [[TILE]], i64 4
; DS-NEXT: store float {{%[0-9]+}}, ptr [[LO]], align 4
; DS-NOT: memcpy
; DS: call void @llvm.nvvm.barrier.cta.sync.aligned.all(i32 0)
; DS-NOT: double
; DS: store float {{%[a-z0-9.]+}}, ptr [[TILE]], align 4
; DS-NEXT: store float {{%[a-z0-9.]+}}, ptr [[LO]], align 4
; DS-NOT: load double
; DS: ret void

;--- prof/tiles.fpprofile
MaxBlockDims = 4 1 1
MaxGridDims = 1 1 1
LaunchCount = 1
CanonicalHash = 11aa4803b2361bcd
0
	MinRes = 2.0
	MaxRes = 5.0
	SumSens = 14.0
	SumGrad = 4.0
	SumAbsGrad = 4.0
	Exec = 4
	NumOperands = 3
	Operand[0] = [1.0, 2.0, 1.0]
	Operand[1] = [1.0, 2.0, 1.0]
	Operand[2] = [1.0, 1.0, 1.0]
1
	MinRes = 3.0
	MaxRes = 6.0
	SumSens = 18.0
	SumGrad = 4.0
	SumAbsGrad = 4.0
	Exec = 4
	NumOperands = 2
	Operand[0] = [2.0, 5.0, 2.0]
	Operand[1] = [1.0, 1.0, 1.0]
2
	MinRes = 11.0
	MaxRes = 20.0
	SumSens = 60.0
	SumGrad = 4.0
	SumAbsGrad = 4.0
	Exec = 4
	NumOperands = 3
	Operand[0] = [3.0, 6.0, 3.0]
	Operand[1] = [3.0, 3.0, 3.0]
	Operand[2] = [2.0, 2.0, 2.0]
3
	MinRes = 12.0
	MaxRes = 21.0
	SumSens = 64.0
	SumGrad = 4.0
	SumAbsGrad = 4.0
	Exec = 4
	NumOperands = 2
	Operand[0] = [11.0, 20.0, 11.0]
	Operand[1] = [1.0, 1.0, 1.0]

;--- kernels.ll
target datalayout = "e-p6:32:32-i64:64-i128:128-i256:256-v16:16-v32:32-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

@tiles.sm = internal addrspace(3) global [4 x [2 x double]] undef, align 8

define ptx_kernel void @tiles(ptr %in, ptr %out) #0 {
  %tid = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %i = zext nneg i32 %tid to i64
  %src = getelementptr inbounds nuw [16 x i8], ptr %in, i64 %i
  %tile = getelementptr inbounds nuw [16 x i8], ptr addrspacecast (ptr addrspace(3) @tiles.sm to ptr), i64 %i
  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %tile, ptr align 4 %src, i64 16, i1 false)
  call void @llvm.nvvm.barrier.cta.sync.aligned.all(i32 0)
  %j = xor i64 %i, 1
  %other = getelementptr inbounds nuw [16 x i8], ptr addrspacecast (ptr addrspace(3) @tiles.sm to ptr), i64 %j
  %u = load double, ptr %other, align 8
  %other1 = getelementptr inbounds nuw i8, ptr %other, i64 8
  %v = load double, ptr %other1, align 8
  %p = call double @llvm.fmuladd.f64(double %u, double %v, double 1.0)
  %s = fadd double %p, 1.0
  call void @llvm.nvvm.barrier.cta.sync.aligned.all(i32 0)
  store double %s, ptr %tile, align 8
  call void @llvm.nvvm.barrier.cta.sync.aligned.all(i32 0)
  %w = load double, ptr %other, align 8
  %q = call double @llvm.fmuladd.f64(double %w, double 3.0, double 2.0)
  %r = fadd double %q, 1.0
  %res = getelementptr inbounds nuw [8 x i8], ptr %out, i64 %i
  store double %r, ptr %res, align 8
  ret void
}

declare double @llvm.fmuladd.f64(double, double, double)
declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)
declare void @llvm.nvvm.barrier.cta.sync.aligned.all(i32)
declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()

attributes #0 = { "target-cpu"="sm_120" "target-features"="+ptx88" }
