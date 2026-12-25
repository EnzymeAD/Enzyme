; DEFINE: %{opt} = %opt %t/kernels.ll %newLoadEnzyme -passes="poseidon,poseidon-finalize" \
; DEFINE:   -poseidon-kernels=.* -poseidon-profile-use=%t/prof -poseidon-early-prune \
; DEFINE:   -poseidon-enable-algebraic=false -poseidon-enable-precision=true \
; DEFINE:   -poseidon-precision-three-tier=false \
; DEFINE:   -poseidon-cost-model=%cost_models/cm_sm_120_synthetic.csv -poseidon-print -S
; RUN: rm -rf %t && split-file %s %t
; RUN: sed 's/^CanonicalHash = .*/CanonicalHash = 0eba23351b421d14/' %t/two_ops > %t/prof/offset.fpprofile
; RUN: sed 's/^CanonicalHash = .*/CanonicalHash = 7d943ea27b7f923c/' %t/two_ops > %t/prof/both_body.fpprofile
; RUN: sed 's/^CanonicalHash = .*/CanonicalHash = 7d7e020d24f06c4e/' %t/two_ops > %t/prof/part_body.fpprofile
; RUN: sed 's/^CanonicalHash = .*/CanonicalHash = 7d943ea27b7f923c/' %t/two_ops > %t/prof/backwards.fpprofile
; RUN: sed 's/^CanonicalHash = .*/CanonicalHash = 7d943ea27b7f923c/' %t/two_ops > %t/prof/packed.fpprofile
; RUN: sed 's/^CanonicalHash = .*/CanonicalHash = 359e9a7a51ba2b9e/' %t/two_ops > %t/prof/ordered.fpprofile
; RUN: sed 's/^CanonicalHash = .*/CanonicalHash = 7d943ea27b7f923c/' %t/two_ops > %t/prof/compared.fpprofile
; RUN: sed 's/^CanonicalHash = .*/CanonicalHash = d2bdb325e01401b6/' %t/two_ops > %t/prof/twice_body.fpprofile
; RUN: %{opt} -poseidon-precision-tier-step=100 -poseidon-cache=%t/f32 -poseidon-pin=tiles:P0_0,tiles:P1_0,offset:P0_0,both_body:P0_0,part_body:P0_0,backwards:P0_0,packed:P0_0,ordered:P0_0,compared:P0_0,twice_body:P0_0 -o %t/f32.ll 2> %t/f32.log
; RUN: FileCheck --check-prefix=F32 %s < %t/f32.ll
; RUN: %{opt} -poseidon-precision-tier-step=100 -poseidon-cache=%t/ds -poseidon-pin=tiles:P0_2,tiles:P1_2,compared:P0_2 -o %t/ds.ll 2> %t/ds.log
; RUN: FileCheck --check-prefix=DS %s < %t/ds.ll
; RUN: %{opt} -poseidon-precision-tier-step=50 -poseidon-cache=%t/mixed -poseidon-pin=both_body:P0_7 -o /dev/null 2>&1 | FileCheck --check-prefix=MIXED %s

; Kernels that stage values through a __shared__ buffer, each reaching it in
; another way. Hand-written IR and profiles of one launch <<<1, 4>>>.

; tiles: a tile is copied into the buffer and a result stored over its first
; value. Copy, stores and loads narrow together, and the pair of the result is
; stored without a sum in FP64.
; F32-LABEL: define internal void @preprocess_tiles_poseidon_body(
; F32: [[TILE:%[a-z0-9]+]] = getelementptr {{.*}}[8 x i8], ptr addrspacecast (ptr addrspace(3) @tiles.sm to ptr)
; F32: load double, ptr [[SRC:%[a-z0-9]+]], align 4
; F32: store float {{%[0-9]+}}, ptr [[TILE]], align 4
; F32-DAG: [[SRC1:%[0-9]+]] = getelementptr i8, ptr [[SRC]], i64 8
; F32-DAG: [[TILE1:%[0-9]+]] = getelementptr i8, ptr [[TILE]], i64 4
; F32-DAG: load double, ptr [[SRC1]], align 4
; F32: store float {{%[0-9]+}}, ptr [[TILE1]], align 4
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

; offset: an element is read at a constant offset from the buffer's address.
; F32-LABEL: define internal void @preprocess_offset_poseidon_body(
; F32: store float {{%[0-9]+}}, ptr [[SLOT:%[a-z0-9]+]], align 4
; F32: load float, ptr [[SLOT]], align 4
; F32-NEXT: load float, ptr getelementptr {{.*}}(i8, ptr addrspacecast (ptr addrspace(3) @offset.sm to ptr), i64 4), align 4

; backwards: elements at negative byte offsets from the last one, of a buffer
; aligned to 2 bytes.
; F32-LABEL: define internal void @preprocess_backwards_poseidon_body(
; F32: [[OFF:%[a-z0-9]+]] = mul nsw i64 {{%[a-z0-9]+}}, -8
; F32-NEXT: ashr exact i64 [[OFF]], 1
; F32: store float {{%[a-z0-9]+}}, ptr {{%[a-z0-9]+}}, align 2
; F32: load float, ptr addrspacecast (ptr addrspace(3) @backwards.sm to ptr), align 2

; packed: half of a 10-byte element is not a whole number of floats.
; F32-LABEL: define internal void @preprocess_packed_poseidon_body(
; F32: store double {{%[a-z0-9]+}}, ptr {{%[a-z0-9]+}}, align 2
; F32: load double, ptr addrspacecast (ptr addrspace(3) @packed.sm to ptr), align 2

; ordered: one buffer has a volatile load, the other an atomic store.
; F32-LABEL: define internal void @preprocess_ordered_poseidon_body(
; F32: store double {{%[a-z0-9]+}}, ptr {{%[a-z0-9]+}}, align 8
; F32: store atomic double {{%[a-z0-9]+}}, ptr {{%[a-z0-9]+}} release, align 8
; F32: load volatile double, ptr addrspacecast (ptr addrspace(3) @volatile.sm to ptr), align 8
; F32: load double, ptr addrspacecast (ptr addrspace(3) @atomic.sm to ptr), align 8

; compared: the staged value is compared against the FP64 value it was stored
; from, which its FP32 or df64 form need not equal.
; F32-LABEL: define internal void @preprocess_compared_poseidon_body(
; F32: store double [[X:%[a-z0-9]+]], ptr [[SLOT:%[a-z0-9]+]], align 8
; F32: [[U:%[a-z0-9]+]] = load double, ptr [[SLOT]], align 8
; F32: fcmp oeq double [[U]], [[X]]
; DS-LABEL: define internal void @preprocess_compared_poseidon_body(
; DS: store double [[X:%[a-z0-9]+]], ptr [[SLOT:%[a-z0-9]+]], align 8
; DS: [[U:%[a-z0-9]+]] = load double, ptr [[SLOT]], align 8
; DS: fcmp oeq double [[U]], [[X]]

; both: the buffer is written through a parameter and read through its address.
; F32-LABEL: define void @preprocess_both_body(
; F32: [[SLOT:%[a-z0-9]+]] = getelementptr {{.*}}[4 x i8], ptr %sm, i64
; F32: store float {{%[0-9]+}}, ptr [[SLOT]], align 4
; F32: [[OTHER:%[a-z0-9]+]] = getelementptr {{.*}}[4 x i8], ptr addrspacecast (ptr addrspace(3) @both.sm to ptr), i64
; F32-NEXT: load float, ptr [[OTHER]], align 4
; The buffer narrows to FP32 in the price too when its reader is FP32 and the
; other operation is not. All FP32 is one candidate, and P0_6, its other name,
; none.
; MIXED-LABEL: [poseidon] Optimizing preprocess_both_body
; MIXED: All FP64(0%) + FP32(100%)
; MIXED-NOT: {{[[:space:]]}}All Expansion2(0%)
; MIXED: -1.456000e+03{{[[:space:]]+}}All Expansion2(50%) + FP32(50%)
; MIXED: [poseidon] pin: both_body:P0=All Expansion2(50%) + FP32(50%)
; MIXED-LABEL: [poseidon] Optimizing

; part: the site is passed the buffer and the buffer's second half. What it
; reaches through the second is not found from the first, so nothing narrows.
; F32-LABEL: define void @preprocess_part_body(
; F32: store double {{%[a-z0-9]+}}, ptr {{%[a-z0-9]+}}, align 8
; F32: load double, ptr %upper, align 8

; twice: two calls of one body in a kernel, each with its own buffer; the kernel
; reads the second itself.
; F32-LABEL: define void @preprocess_twice_body(
; F32: store float {{%[a-z0-9]+}}, ptr {{%[a-z0-9]+}}, align 4
; F32: load float, ptr %sm, align 4
; F32-LABEL: define void @preprocess_twice_body{{[0-9]+}}(
; F32: store double {{%[a-z0-9]+}}, ptr {{%[a-z0-9]+}}, align 8
; F32: load double, ptr %sm, align 8

;--- prof/tiles.fpprofile
MaxBlockDims = 4 1 1
MaxGridDims = 1 1 1
LaunchCount = 1
CanonicalHash = 223e01e7103daf9c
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
	Operand[0] = [3.0, 3.0, 3.0]
	Operand[1] = [3.0, 6.0, 3.0]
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

;--- two_ops
MaxBlockDims = 4 1 1
MaxGridDims = 1 1 1
LaunchCount = 1
CanonicalHash = 0eba23351b421d14
0
	MinRes = 2.0
	MaxRes = 7.0
	SumSens = 16.0
	SumGrad = 4.0
	SumAbsGrad = 4.0
	Exec = 4
	NumOperands = 3
	Operand[0] = [1.0, 2.0, 1.0]
	Operand[1] = [1.0, 3.0, 1.0]
	Operand[2] = [1.0, 1.0, 1.0]
1
	MinRes = 3.0
	MaxRes = 8.0
	SumSens = 20.0
	SumGrad = 4.0
	SumAbsGrad = 4.0
	Exec = 4
	NumOperands = 2
	Operand[0] = [2.0, 7.0, 2.0]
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

@offset.sm = internal addrspace(3) global [4 x double] undef, align 8

define ptx_kernel void @offset(ptr %in, ptr %out) #0 {
  %tid = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %i = zext nneg i32 %tid to i64
  %src = getelementptr inbounds nuw [8 x i8], ptr %in, i64 %i
  %x = load double, ptr %src, align 8
  %slot = getelementptr inbounds nuw [8 x i8], ptr addrspacecast (ptr addrspace(3) @offset.sm to ptr), i64 %i
  store double %x, ptr %slot, align 8
  call void @llvm.nvvm.barrier.cta.sync.aligned.all(i32 0)
  %u = load double, ptr %slot, align 8
  %v = load double, ptr getelementptr inbounds nuw (i8, ptr addrspacecast (ptr addrspace(3) @offset.sm to ptr), i64 8), align 8
  %p = call double @llvm.fmuladd.f64(double %u, double %v, double 1.0)
  %s = fadd double %p, 1.0
  %res = getelementptr inbounds nuw [8 x i8], ptr %out, i64 %i
  store double %s, ptr %res, align 8
  ret void
}

@both.sm = internal addrspace(3) global [4 x double] undef, align 8

define void @both_body(ptr %sm, ptr %in, ptr %out) #0 {
  %tid = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %i = zext nneg i32 %tid to i64
  %src = getelementptr inbounds nuw [8 x i8], ptr %in, i64 %i
  %x = load double, ptr %src, align 8
  %slot = getelementptr inbounds nuw [8 x i8], ptr %sm, i64 %i
  store double %x, ptr %slot, align 8
  call void @llvm.nvvm.barrier.cta.sync.aligned.all(i32 0)
  %j = xor i64 %i, 1
  %other = getelementptr inbounds nuw [8 x i8], ptr addrspacecast (ptr addrspace(3) @both.sm to ptr), i64 %j
  %v = load double, ptr %other, align 8
  %p = call double @llvm.fmuladd.f64(double %v, double 3.0, double 1.0)
  %s = fadd double %p, 1.0
  %res = getelementptr inbounds nuw [8 x i8], ptr %out, i64 %i
  store double %s, ptr %res, align 8
  ret void
}

define ptx_kernel void @both(ptr %in, ptr %out) #0 {
  call void (ptr, ...) @__poseidon_optimize(ptr @both_body, metadata !"enzyme_const", ptr addrspacecast (ptr addrspace(3) @both.sm to ptr), metadata !"enzyme_const", ptr %in, metadata !"enzyme_const", ptr %out)
  ret void
}

@part.sm = internal addrspace(3) global [4 x double] undef, align 8

define void @part_body(ptr %sm, ptr %upper, ptr %in, ptr %out) #0 {
  %tid = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %i = zext nneg i32 %tid to i64
  %src = getelementptr inbounds nuw [8 x i8], ptr %in, i64 %i
  %x = load double, ptr %src, align 8
  %slot = getelementptr inbounds nuw [8 x i8], ptr %sm, i64 %i
  store double %x, ptr %slot, align 8
  call void @llvm.nvvm.barrier.cta.sync.aligned.all(i32 0)
  %v = load double, ptr %upper, align 8
  %p = call double @llvm.fmuladd.f64(double %v, double 3.0, double 1.0)
  %s = fadd double %p, 1.0
  %res = getelementptr inbounds nuw [8 x i8], ptr %out, i64 %i
  store double %s, ptr %res, align 8
  ret void
}

define ptx_kernel void @part(ptr %in, ptr %out) #0 {
  call void (ptr, ...) @__poseidon_optimize(ptr @part_body, metadata !"enzyme_const", ptr addrspacecast (ptr addrspace(3) @part.sm to ptr), metadata !"enzyme_const", ptr getelementptr inbounds (i8, ptr addrspacecast (ptr addrspace(3) @part.sm to ptr), i64 16), metadata !"enzyme_const", ptr %in, metadata !"enzyme_const", ptr %out)
  ret void
}

@backwards.sm = internal addrspace(3) global [4 x double] undef, align 2

define ptx_kernel void @backwards(ptr %in, ptr %out) #0 {
  %tid = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %i = zext nneg i32 %tid to i64
  %src = getelementptr inbounds nuw [8 x i8], ptr %in, i64 %i
  %x = load double, ptr %src, align 8
  %off = mul nsw i64 %i, -8
  %slot = getelementptr inbounds i8, ptr getelementptr inbounds (i8, ptr addrspacecast (ptr addrspace(3) @backwards.sm to ptr), i64 24), i64 %off
  store double %x, ptr %slot, align 2
  call void @llvm.nvvm.barrier.cta.sync.aligned.all(i32 0)
  %v = load double, ptr addrspacecast (ptr addrspace(3) @backwards.sm to ptr), align 2
  %p = call double @llvm.fmuladd.f64(double %v, double 3.0, double 1.0)
  %s = fadd double %p, 1.0
  %res = getelementptr inbounds nuw [8 x i8], ptr %out, i64 %i
  store double %s, ptr %res, align 8
  ret void
}

@packed.sm = internal addrspace(3) global [40 x i8] undef, align 2

define ptx_kernel void @packed(ptr %in, ptr %out) #0 {
  %tid = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %i = zext nneg i32 %tid to i64
  %src = getelementptr inbounds nuw [8 x i8], ptr %in, i64 %i
  %x = load double, ptr %src, align 8
  %slot = getelementptr inbounds nuw [10 x i8], ptr addrspacecast (ptr addrspace(3) @packed.sm to ptr), i64 %i
  store double %x, ptr %slot, align 2
  call void @llvm.nvvm.barrier.cta.sync.aligned.all(i32 0)
  %v = load double, ptr addrspacecast (ptr addrspace(3) @packed.sm to ptr), align 2
  %p = call double @llvm.fmuladd.f64(double %v, double 3.0, double 1.0)
  %s = fadd double %p, 1.0
  %res = getelementptr inbounds nuw [8 x i8], ptr %out, i64 %i
  store double %s, ptr %res, align 8
  ret void
}

@volatile.sm = internal addrspace(3) global [4 x double] undef, align 8
@atomic.sm = internal addrspace(3) global [4 x double] undef, align 8

define ptx_kernel void @ordered(ptr %in, ptr %out) #0 {
  %tid = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %i = zext nneg i32 %tid to i64
  %src = getelementptr inbounds nuw [8 x i8], ptr %in, i64 %i
  %x = load double, ptr %src, align 8
  %vslot = getelementptr inbounds nuw [8 x i8], ptr addrspacecast (ptr addrspace(3) @volatile.sm to ptr), i64 %i
  store double %x, ptr %vslot, align 8
  %aslot = getelementptr inbounds nuw [8 x i8], ptr addrspacecast (ptr addrspace(3) @atomic.sm to ptr), i64 %i
  store atomic double %x, ptr %aslot release, align 8
  call void @llvm.nvvm.barrier.cta.sync.aligned.all(i32 0)
  %u = load volatile double, ptr addrspacecast (ptr addrspace(3) @volatile.sm to ptr), align 8
  %v = load double, ptr addrspacecast (ptr addrspace(3) @atomic.sm to ptr), align 8
  %p = call double @llvm.fmuladd.f64(double %u, double %v, double 1.0)
  %s = fadd double %p, 1.0
  %res = getelementptr inbounds nuw [8 x i8], ptr %out, i64 %i
  store double %s, ptr %res, align 8
  ret void
}

@compared.sm = internal addrspace(3) global [4 x double] undef, align 8

define ptx_kernel void @compared(ptr %in, ptr %out) #0 {
  %tid = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %i = zext nneg i32 %tid to i64
  %src = getelementptr inbounds nuw [8 x i8], ptr %in, i64 %i
  %x = load double, ptr %src, align 8
  %slot = getelementptr inbounds nuw [8 x i8], ptr addrspacecast (ptr addrspace(3) @compared.sm to ptr), i64 %i
  store double %x, ptr %slot, align 8
  call void @llvm.nvvm.barrier.cta.sync.aligned.all(i32 0)
  %u = load double, ptr %slot, align 8
  %same = fcmp oeq double %u, %x
  %p = call double @llvm.fmuladd.f64(double %u, double 3.0, double 1.0)
  %s = fadd double %p, 1.0
  %y = select i1 %same, double %s, double 0.0
  %res = getelementptr inbounds nuw [8 x i8], ptr %out, i64 %i
  store double %y, ptr %res, align 8
  ret void
}

@first.sm = internal addrspace(3) global [4 x double] undef, align 8
@second.sm = internal addrspace(3) global [4 x double] undef, align 8

define void @twice_body(ptr %sm, ptr %in, ptr %out) #0 {
  %tid = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %i = zext nneg i32 %tid to i64
  %src = getelementptr inbounds nuw [8 x i8], ptr %in, i64 %i
  %x = load double, ptr %src, align 8
  %slot = getelementptr inbounds nuw [8 x i8], ptr %sm, i64 %i
  store double %x, ptr %slot, align 8
  call void @llvm.nvvm.barrier.cta.sync.aligned.all(i32 0)
  %v = load double, ptr %sm, align 8
  %p = call double @llvm.fmuladd.f64(double %v, double 3.0, double 1.0)
  %s = fadd double %p, 1.0
  %res = getelementptr inbounds nuw [8 x i8], ptr %out, i64 %i
  store double %s, ptr %res, align 8
  ret void
}

define ptx_kernel void @twice(ptr %in, ptr %out) #0 {
  call void (ptr, ...) @__poseidon_optimize(ptr @twice_body, metadata !"enzyme_const", ptr addrspacecast (ptr addrspace(3) @first.sm to ptr), metadata !"enzyme_const", ptr %in, metadata !"enzyme_const", ptr %out)
  call void (ptr, ...) @__poseidon_optimize(ptr @twice_body, metadata !"enzyme_const", ptr addrspacecast (ptr addrspace(3) @second.sm to ptr), metadata !"enzyme_const", ptr %in, metadata !"enzyme_const", ptr %out)
  %y = load double, ptr addrspacecast (ptr addrspace(3) @second.sm to ptr), align 8
  store double %y, ptr %out, align 8
  ret void
}

declare void @__poseidon_optimize(ptr, ...)
declare double @llvm.fmuladd.f64(double, double, double)
declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)
declare void @llvm.nvvm.barrier.cta.sync.aligned.all(i32)
declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()

attributes #0 = { "target-cpu"="sm_120" "target-features"="+ptx88" }
