; DEFINE: %{opt} = %opt %s %loadPoseidon -passes="poseidon,poseidon-finalize" \
; DEFINE:   -poseidon-profile-use=%S/Inputs/staging_access -poseidon-early-prune \
; DEFINE:   -poseidon-enable-algebraic=false -poseidon-enable-precision=true \
; DEFINE:   -poseidon-precision-tier-step=100 -poseidon-precision-three-tier=false \
; DEFINE:   -poseidon-cost-model=%cost_models/cm_sm_120_synthetic.csv -S
; RUN: rm -rf %t && mkdir %t
; RUN: %{opt} -poseidon-cache=%t/f32 -poseidon-pin=constant_view:P0_0,negative_offset:P0_0,volatile_access:P0_0 | FileCheck %s

; Accesses of a __shared__ buffer the FP32 narrowing must follow or refuse.
; @constant_view also reads the buffer, in FP64, at a constant offset, which is
; a constant expression and no instruction of the site: the layout stays.
; @negative_offset reads it a run-time number of elements below the slot, in
; bytes: halving the offset keeps its sign. @volatile_access stays as written.
; Hand-written IR in clang's -O2 sm_120 shape; hand-written profiles.

; CHECK-LABEL: define internal void @preprocess_constant_view_poseidon_body(
; CHECK: store double %{{.*}}, ptr [[SLOT:%.*]], align 8
; CHECK: load double, ptr [[SLOT]], align 8
; CHECK: load double, ptr getelementptr inbounds nuw (i8, ptr addrspacecast (ptr addrspace(3) @sm_constant_view to ptr), i64 8), align 8
; CHECK-LABEL: define internal void @preprocess_negative_offset_poseidon_body(
; CHECK: store float %{{.*}}, ptr [[SLOT:%.*]], align 4
; CHECK: [[BYTES:%.*]] = mul nsw i64 %n, -8
; CHECK: [[HALF:%.*]] = ashr exact i64 [[BYTES]], 1
; CHECK: [[P:%.*]] = getelementptr inbounds i8, ptr [[SLOT]], i64 [[HALF]]
; CHECK: load float, ptr [[P]], align 4
; CHECK-LABEL: define internal void @preprocess_volatile_access_poseidon_body(
; CHECK: store volatile double %{{.*}}, ptr [[SLOT:%.*]], align 8
; CHECK: load volatile double, ptr [[SLOT]], align 8

target datalayout = "e-p6:32:32-i64:64-i128:128-i256:256-v16:16-v32:32-n16:32:64"
target triple = "nvptx64-nvidia-cuda"
@sm_constant_view = internal unnamed_addr addrspace(3) global [8 x double] undef, align 8
@sm_negative_offset = internal unnamed_addr addrspace(3) global [8 x double] undef, align 8
@sm_volatile_access = internal unnamed_addr addrspace(3) global [8 x double] undef, align 8
@.str = private unnamed_addr constant [9 x i8] c"poseidon\00", section "llvm.metadata"
@.str1 = private unnamed_addr constant [45 x i8] c"Techniques/Precision/staging_access_nvptx.ll\00", section "llvm.metadata"
@llvm.global.annotations = appending global [3 x { ptr, ptr, ptr, i32, ptr }] [{ ptr, ptr, ptr, i32, ptr } { ptr @constant_view, ptr @.str, ptr @.str1, i32 1, ptr null }, { ptr, ptr, ptr, i32, ptr } { ptr @negative_offset, ptr @.str, ptr @.str1, i32 2, ptr null }, { ptr, ptr, ptr, i32, ptr } { ptr @volatile_access, ptr @.str, ptr @.str1, i32 3, ptr null }], section "llvm.metadata"

define dso_local ptx_kernel void @constant_view(ptr noalias %a, i64 %n, ptr noalias %o) #0 {
  %t = tail call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %i = zext nneg i32 %t to i64
  %pa = getelementptr inbounds nuw [8 x i8], ptr %a, i64 %i
  %a.v = load double, ptr %pa, align 8
  %slot = getelementptr inbounds nuw [8 x i8], ptr addrspacecast (ptr addrspace(3) @sm_constant_view to ptr), i64 %i
  store double %a.v, ptr %slot, align 8
  tail call void @llvm.nvvm.barrier.cta.sync.aligned.all(i32 0)
  %x = load double, ptr %slot, align 8
  %y = load double, ptr getelementptr inbounds nuw (i8, ptr addrspacecast (ptr addrspace(3) @sm_constant_view to ptr), i64 8), align 8
  store double %y, ptr %pa, align 8
  %m = fmul double %x, %x
  %s = fadd double %m, %x
  %po = getelementptr inbounds nuw [8 x i8], ptr %o, i64 %i
  store double %s, ptr %po, align 8
  ret void
}

define dso_local ptx_kernel void @negative_offset(ptr noalias %a, i64 %n, ptr noalias %o) #0 {
  %t = tail call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %i = zext nneg i32 %t to i64
  %pa = getelementptr inbounds nuw [8 x i8], ptr %a, i64 %i
  %a.v = load double, ptr %pa, align 8
  %slot = getelementptr inbounds nuw [8 x i8], ptr addrspacecast (ptr addrspace(3) @sm_negative_offset to ptr), i64 %i
  store double %a.v, ptr %slot, align 8
  tail call void @llvm.nvvm.barrier.cta.sync.aligned.all(i32 0)
  %bytes = mul nsw i64 %n, -8
  %below = getelementptr inbounds i8, ptr %slot, i64 %bytes
  %x = load double, ptr %below, align 8
  %m = fmul double %x, %x
  %s = fadd double %m, %x
  %po = getelementptr inbounds nuw [8 x i8], ptr %o, i64 %i
  store double %s, ptr %po, align 8
  ret void
}

define dso_local ptx_kernel void @volatile_access(ptr noalias %a, i64 %n, ptr noalias %o) #0 {
  %t = tail call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %i = zext nneg i32 %t to i64
  %pa = getelementptr inbounds nuw [8 x i8], ptr %a, i64 %i
  %a.v = load double, ptr %pa, align 8
  %slot = getelementptr inbounds nuw [8 x i8], ptr addrspacecast (ptr addrspace(3) @sm_volatile_access to ptr), i64 %i
  store volatile double %a.v, ptr %slot, align 8
  tail call void @llvm.nvvm.barrier.cta.sync.aligned.all(i32 0)
  %x = load volatile double, ptr %slot, align 8
  %m = fmul double %x, %x
  %s = fadd double %m, %x
  %po = getelementptr inbounds nuw [8 x i8], ptr %o, i64 %i
  store double %s, ptr %po, align 8
  ret void
}

declare void @llvm.nvvm.barrier.cta.sync.aligned.all(i32) #1
declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()
attributes #0 = { convergent mustprogress noinline norecurse nounwind "target-cpu"="sm_120" "target-features"="+ptx88" }
attributes #1 = { convergent nocallback nounwind }
