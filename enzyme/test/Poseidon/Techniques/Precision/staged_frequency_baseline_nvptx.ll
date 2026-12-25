; RUN: rm -rf %t && mkdir %t
; RUN: %opt %s %newLoadEnzyme -passes="poseidon,poseidon-finalize" \
; RUN:   -poseidon-profile-use=%S/Inputs/staged_frequency_baseline -poseidon-early-prune -poseidon-cache=%t/c \
; RUN:   -poseidon-enable-algebraic=false -poseidon-enable-precision=true \
; RUN:   -poseidon-subgraph-merge-staging -poseidon-precision-tier-step=25 -poseidon-precision-three-tier=false \
; RUN:   -poseidon-tau=1e-6 -poseidon-cost-model=%cost_models/cm_sm_120_synthetic.csv \
; RUN:   -poseidon-print -S -o /dev/null 2>&1 | FileCheck %s

; Two stages of an element loop share a __shared__ buffer, so their subgraphs
; join one unit whose operations are all at one loop depth: stage a runs on 4
; threads per element, stage b on 2 and computes the first output. Moving only
; the fneg of stage b to FP32 saves 1 on this model and adds a conversion each
; way (2 * 64), so the candidate is priced above the unit as written.
; Hand-written IR in clang's -O2 sm_120 shape; hand-written profile of one
; launch <<<1, 4>>> over 8 elements.

; CHECK: [poseidon] merged 2 FP subgraphs sharing {{[0-9]+}} staging buffer(s) into one optimization unit (4 operations
; CHECK-NOT: frequency-heterogeneous subgraph
; CHECK: [poseidon] precision candidate 'All FP64(75%) + FP32(25%)': initial=1.538000e+03 cand=1.665000e+03

target datalayout = "e-p6:32:32-i64:64-i128:128-i256:256-v16:16-v32:32-n16:32:64"
target triple = "nvptx64-nvidia-cuda"
@sm = internal unnamed_addr addrspace(3) global [4 x double] undef, align 8
@.str = private unnamed_addr constant [18 x i8] c"poseidon_optimize\00", section "llvm.metadata"
@.str1 = private unnamed_addr constant [10 x i8] c"stages.cu\00", section "llvm.metadata"
@llvm.global.annotations = appending global [1 x { ptr, ptr, ptr, i32, ptr }] [{ ptr, ptr, ptr, i32, ptr } { ptr @_Z6stagesPKdS0_Pdi, ptr @.str, ptr @.str1, i32 1, ptr null }], section "llvm.metadata"

define dso_local ptx_kernel void @_Z6stagesPKdS0_Pdi(ptr noalias nofree noundef readonly captures(none) %x, ptr noalias nofree noundef readnone captures(none) %z, ptr noalias nofree noundef writeonly captures(none) %y, i32 noundef %n) #0 {
entry:
  %tid = tail call noundef i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %reader = icmp ult i32 %tid, 2
  %tid64 = zext nneg i32 %tid to i64
  %sma = getelementptr inbounds nuw [8 x i8], ptr addrspacecast (ptr addrspace(3) @sm to ptr), i64 %tid64
  %smb = getelementptr inbounds nuw i8, ptr %sma, i64 16
  br label %loop

loop:
  %e = phi i32 [ 0, %entry ], [ %e.next, %latch ]
  %base = shl nsw i32 %e, 2
  %i = add nsw i32 %base, %tid
  %i64 = sext i32 %i to i64
  %xp = getelementptr inbounds [8 x i8], ptr %x, i64 %i64
  %xv = load double, ptr %xp, align 8
  %p = fmul double %xv, %xv
  %r = fadd double %p, 1.000000e+00
  store double %r, ptr %sma, align 8
  tail call void @llvm.nvvm.barrier.cta.sync.aligned.all(i32 0)
  br i1 %reader, label %stage.b, label %latch

stage.b:
  %s = load double, ptr %smb, align 8
  %q = fneg double %s
  %t = fmul double %q, %s
  %yp = getelementptr inbounds [8 x i8], ptr %y, i64 %i64
  store double %t, ptr %yp, align 8
  br label %latch

latch:
  tail call void @llvm.nvvm.barrier.cta.sync.aligned.all(i32 0)
  %e.next = add nuw nsw i32 %e, 1
  %done = icmp eq i32 %e.next, %n
  br i1 %done, label %exit, label %loop

exit:
  ret void
}

declare void @llvm.nvvm.barrier.cta.sync.aligned.all(i32) #1
declare noundef range(i32 0, 1024) i32 @llvm.nvvm.read.ptx.sreg.tid.x() #2
attributes #0 = { convergent mustprogress noinline norecurse nounwind "frame-pointer"="all" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="sm_120" "target-features"="+ptx88" "uniform-work-group-size" }
attributes #1 = { convergent nocallback nounwind }
attributes #2 = { mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none) }
