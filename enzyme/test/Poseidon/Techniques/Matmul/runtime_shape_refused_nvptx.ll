; DEFINE: %{p} = %t/prof
; RUN: rm -rf %t && mkdir -p %{p}
; RUN: tee %{p}/product.fpprofile %{p}/masked_a.fpprofile %{p}/masked_c.fpprofile \
; RUN:   %{p}/skipped.fpprofile %{p}/left_early.fpprofile %{p}/repeated.fpprofile %{p}/unguarded.fpprofile \
; RUN:   %{p}/shifted.fpprofile %{p}/enabled.fpprofile %{p}/window.fpprofile \
; RUN:   %{p}/short_extent.fpprofile %{p}/counted.fpprofile %{p}/one_plane.fpprofile %{p}/second_bound.fpprofile %{p}/first_plane.fpprofile \
; RUN:   < %S/../../Inputs/runtime_shape_product/product.fpprofile > /dev/null
; RUN: cp %S/../../Inputs/matmul_site_profile/matmul_body.fpprofile %{p}/conditional.fpprofile
; RUN: sed 's/^CanonicalHash = .*/CanonicalHash = 01700344a1c50dc4/' %{p}/product.fpprofile > %{p}/conditional_half.fpprofile
; RUN: sed 's/^CanonicalHash = .*/CanonicalHash = ca3b6ddf5aa8cf15/' %{p}/product.fpprofile > %{p}/in_place.fpprofile
; RUN: sed 's/^CanonicalHash = .*/CanonicalHash = e7a804f14ae3848c/' %{p}/product.fpprofile > %{p}/floats.fpprofile
; RUN: sed 's/^CanonicalHash = .*/CanonicalHash = fc82a7aeaf1fdb24/' %{p}/product.fpprofile > %{p}/converted.fpprofile
; RUN: %opt %s %newLoadEnzyme -passes="poseidon,poseidon-finalize" -poseidon-profile-use=%{p} -poseidon-cache=%t/c \
; RUN:   -poseidon-enable-algebraic=false -poseidon-enable-precision=false -poseidon-enable-matmul \
; RUN:   -poseidon-cost-model=%cost_models/cm_sm_120_synthetic_library.csv -poseidon-print -disable-output 2>&1 \
; RUN:   | FileCheck --implicit-check-not='wrote descriptor' %s

; Kernels that differ from the product C += A^T * B of run-time extents in one
; place, which makes them compute something else: no library call takes their
; place. Inputs/runtime_shape_product is a launch of m, n, p = 64, 32, 16 on
; one 32 x 16 block. A thread's column is j = ctaid.x * ntid.x + tid.x, its rows
; are i = tid.y, tid.y + ntid.y, ... below m, and k runs over the p elements of
; the reduction.

target datalayout = "e-p6:32:32-i64:64-i128:128-i256:256-v16:16-v32:32-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

@hits = addrspace(1) externally_initialized global i32 0, align 4
@.str = private unnamed_addr constant [18 x i8] c"poseidon_optimize\00", section "llvm.metadata"
@.str1 = private unnamed_addr constant [25 x i8] c"runtime_shape_refused.cu\00", section "llvm.metadata"
@.args = private unnamed_addr constant { double } { double 0x3D719799812DEA11 }, section "llvm.metadata"
@llvm.global.annotations = appending global [20 x { ptr, ptr, ptr, i32, ptr }] [
  { ptr, ptr, ptr, i32, ptr } { ptr @masked_a, ptr @.str, ptr @.str1, i32 1, ptr @.args },
  { ptr, ptr, ptr, i32, ptr } { ptr @masked_c, ptr @.str, ptr @.str1, i32 2, ptr @.args },
  { ptr, ptr, ptr, i32, ptr } { ptr @skipped, ptr @.str, ptr @.str1, i32 3, ptr @.args },
  { ptr, ptr, ptr, i32, ptr } { ptr @left_early, ptr @.str, ptr @.str1, i32 4, ptr @.args },
  { ptr, ptr, ptr, i32, ptr } { ptr @repeated, ptr @.str, ptr @.str1, i32 5, ptr @.args },
  { ptr, ptr, ptr, i32, ptr } { ptr @conditional, ptr @.str, ptr @.str1, i32 6, ptr @.args },
  { ptr, ptr, ptr, i32, ptr } { ptr @conditional_half, ptr @.str, ptr @.str1, i32 7, ptr @.args },
  { ptr, ptr, ptr, i32, ptr } { ptr @unguarded, ptr @.str, ptr @.str1, i32 8, ptr @.args },
  { ptr, ptr, ptr, i32, ptr } { ptr @shifted, ptr @.str, ptr @.str1, i32 9, ptr @.args },
  { ptr, ptr, ptr, i32, ptr } { ptr @enabled, ptr @.str, ptr @.str1, i32 10, ptr @.args },
  { ptr, ptr, ptr, i32, ptr } { ptr @window, ptr @.str, ptr @.str1, i32 11, ptr @.args },
  { ptr, ptr, ptr, i32, ptr } { ptr @in_place, ptr @.str, ptr @.str1, i32 12, ptr @.args },
  { ptr, ptr, ptr, i32, ptr } { ptr @floats, ptr @.str, ptr @.str1, i32 13, ptr @.args },
  { ptr, ptr, ptr, i32, ptr } { ptr @converted, ptr @.str, ptr @.str1, i32 14, ptr @.args },
  { ptr, ptr, ptr, i32, ptr } { ptr @short_extent, ptr @.str, ptr @.str1, i32 15, ptr @.args },
  { ptr, ptr, ptr, i32, ptr } { ptr @counted, ptr @.str, ptr @.str1, i32 16, ptr @.args },
  { ptr, ptr, ptr, i32, ptr } { ptr @one_plane, ptr @.str, ptr @.str1, i32 17, ptr @.args },
  { ptr, ptr, ptr, i32, ptr } { ptr @second_bound, ptr @.str, ptr @.str1, i32 18, ptr @.args },
  { ptr, ptr, ptr, i32, ptr } { ptr @first_plane, ptr @.str, ptr @.str1, i32 19, ptr @.args },
  { ptr, ptr, ptr, i32, ptr } { ptr @product, ptr @.str, ptr @.str1, i32 20, ptr @.args }
], section "llvm.metadata"
@llvm.compiler.used = appending global [1 x ptr] [ptr addrspacecast (ptr addrspace(1) @hits to ptr)], section "llvm.metadata"

; CHECK: [poseidon] preprocess_masked_a_poseidon_body: reduction chain of 1 loop(s) is not a library-call runtime-shape product: cannot expand an operand address (it depends on the thread or the iteration in a way that is no sum of multiples of indices)
define ptx_kernel void @masked_a(ptr %A, ptr %B, ptr %C, i32 %m, i32 %n, i32 %p) #0 {
entry:
  %0 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %1 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %mul = mul nuw nsw i32 %0, %1
  %2 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %add = add nuw nsw i32 %mul, %2
  %cmp.not = icmp slt i32 %add, %n
  br i1 %cmp.not, label %if.end, label %cleanup

if.end:
  %3 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y()
  %cmp116 = icmp slt i32 %3, %m
  br i1 %cmp116, label %for.cond2.preheader.lr.ph, label %cleanup

for.cond2.preheader.lr.ph:
  %cmp313 = icmp sgt i32 %p, 0
  %mul8 = mul nuw nsw i32 %p, %add
  %mul14 = mul nsw i32 %m, %add
  %4 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y()
  br label %for.cond2.preheader

for.cond2.preheader:
  %i.017 = phi i32 [ %3, %for.cond2.preheader.lr.ph ], [ %add20, %for.cond.cleanup4 ]
  br i1 %cmp313, label %for.body5.lr.ph, label %for.cond.cleanup4

for.body5.lr.ph:
  %and = and i32 %i.017, 7
  %mul6 = mul nuw nsw i32 %and, %p
  br label %for.body5

for.cond.cleanup4:
  %s.0.lcssa = phi double [ 0.000000e+00, %for.cond2.preheader ], [ %add13, %for.body5 ]
  %add15 = add nsw i32 %i.017, %mul14
  %idxprom16 = sext i32 %add15 to i64
  %arrayidx17 = getelementptr inbounds [8 x i8], ptr %C, i64 %idxprom16
  %5 = load double, ptr %arrayidx17, align 8
  %add18 = fadd contract double %s.0.lcssa, %5
  store double %add18, ptr %arrayidx17, align 8
  %add20 = add nuw nsw i32 %i.017, %4
  %cmp1 = icmp slt i32 %add20, %m
  br i1 %cmp1, label %for.cond2.preheader, label %cleanup

for.body5:
  %k.015 = phi i32 [ 0, %for.body5.lr.ph ], [ %inc, %for.body5 ]
  %s.014 = phi double [ 0.000000e+00, %for.body5.lr.ph ], [ %add13, %for.body5 ]
  %add7 = add nuw nsw i32 %k.015, %mul6
  %idxprom = zext nneg i32 %add7 to i64
  %arrayidx = getelementptr inbounds nuw [8 x i8], ptr %A, i64 %idxprom
  %6 = load double, ptr %arrayidx, align 8
  %add9 = add nuw nsw i32 %k.015, %mul8
  %idxprom10 = zext nneg i32 %add9 to i64
  %arrayidx11 = getelementptr inbounds nuw [8 x i8], ptr %B, i64 %idxprom10
  %7 = load double, ptr %arrayidx11, align 8
  %mul12 = fmul contract double %6, %7
  %add13 = fadd contract double %s.014, %mul12
  %inc = add nuw nsw i32 %k.015, 1
  %exitcond.not = icmp eq i32 %inc, %p
  br i1 %exitcond.not, label %for.cond.cleanup4, label %for.body5

cleanup:
  ret void
}

; CHECK: [poseidon] preprocess_masked_c_poseidon_body: reduction chain of 1 loop(s) is not a library-call runtime-shape product: cannot expand the output address (it depends on the thread or the iteration in a way that is no sum of multiples of indices)
define ptx_kernel void @masked_c(ptr %A, ptr %B, ptr %C, i32 %m, i32 %n, i32 %p) #0 {
entry:
  %0 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %1 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %mul = mul nuw nsw i32 %0, %1
  %2 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %add = add nuw nsw i32 %mul, %2
  %cmp.not = icmp slt i32 %add, %n
  br i1 %cmp.not, label %if.end, label %cleanup

if.end:
  %3 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y()
  %cmp116 = icmp slt i32 %3, %m
  br i1 %cmp116, label %for.cond2.preheader.lr.ph, label %cleanup

for.cond2.preheader.lr.ph:
  %cmp313 = icmp sgt i32 %p, 0
  %mul8 = mul nuw nsw i32 %p, %add
  %mul14 = mul nsw i32 %m, %add
  %4 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y()
  br label %for.cond2.preheader

for.cond2.preheader:
  %i.017 = phi i32 [ %3, %for.cond2.preheader.lr.ph ], [ %add20, %for.cond.cleanup4 ]
  br i1 %cmp313, label %for.body5.lr.ph, label %for.cond.cleanup4

for.body5.lr.ph:
  %mul6 = mul nuw nsw i32 %i.017, %p
  br label %for.body5

for.cond.cleanup4:
  %s.0.lcssa = phi double [ 0.000000e+00, %for.cond2.preheader ], [ %add13, %for.body5 ]
  %and = and i32 %i.017, 7
  %add15 = add nuw nsw i32 %and, %mul14
  %idxprom16 = zext nneg i32 %add15 to i64
  %arrayidx17 = getelementptr inbounds nuw [8 x i8], ptr %C, i64 %idxprom16
  %5 = load double, ptr %arrayidx17, align 8
  %add18 = fadd contract double %s.0.lcssa, %5
  store double %add18, ptr %arrayidx17, align 8
  %add20 = add nuw nsw i32 %i.017, %4
  %cmp1 = icmp slt i32 %add20, %m
  br i1 %cmp1, label %for.cond2.preheader, label %cleanup

for.body5:
  %k.015 = phi i32 [ 0, %for.body5.lr.ph ], [ %inc, %for.body5 ]
  %s.014 = phi double [ 0.000000e+00, %for.body5.lr.ph ], [ %add13, %for.body5 ]
  %add7 = add nuw nsw i32 %k.015, %mul6
  %idxprom = zext nneg i32 %add7 to i64
  %arrayidx = getelementptr inbounds nuw [8 x i8], ptr %A, i64 %idxprom
  %6 = load double, ptr %arrayidx, align 8
  %add9 = add nuw nsw i32 %k.015, %mul8
  %idxprom10 = zext nneg i32 %add9 to i64
  %arrayidx11 = getelementptr inbounds nuw [8 x i8], ptr %B, i64 %idxprom10
  %7 = load double, ptr %arrayidx11, align 8
  %mul12 = fmul contract double %6, %7
  %add13 = fadd contract double %s.014, %mul12
  %inc = add nuw nsw i32 %k.015, 1
  %exitcond.not = icmp eq i32 %inc, %p
  br i1 %exitcond.not, label %for.cond.cleanup4, label %for.body5

cleanup:
  ret void
}

; Some threads leave out elements.
; CHECK: [poseidon] preprocess_skipped_poseidon_body: reduction chain of 1 loop(s) is not a library-call runtime-shape product: the output store is gated by a condition that is not a bound of the product's indices
define ptx_kernel void @skipped(ptr %A, ptr %B, ptr %C, i32 %m, i32 %n, i32 %p, ptr %X) #0 {
entry:
  %0 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %1 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %mul = mul nuw nsw i32 %0, %1
  %2 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %add = add nuw nsw i32 %mul, %2
  %cmp.not = icmp slt i32 %add, %n
  br i1 %cmp.not, label %if.end, label %cleanup

if.end:
  %3 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y()
  %cmp118 = icmp slt i32 %3, %m
  br i1 %cmp118, label %for.body.lr.ph, label %cleanup

for.body.lr.ph:
  %idxprom = zext nneg i32 %add to i64
  %arrayidx = getelementptr inbounds nuw [8 x i8], ptr %X, i64 %idxprom
  %cmp915 = icmp sgt i32 %p, 0
  %mul16 = mul nuw nsw i32 %p, %add
  %mul22 = mul nsw i32 %m, %add
  %4 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y()
  br label %for.body

for.body:
  %i.019 = phi i32 [ %3, %for.body.lr.ph ], [ %add28, %for.inc27 ]
  %cmp2 = icmp samesign ugt i32 %i.019, 5
  br i1 %cmp2, label %if.then3, label %if.end7

if.then3:
  %5 = load double, ptr %arrayidx, align 8
  %cmp4 = fcmp contract ogt double %5, 0.000000e+00
  br i1 %cmp4, label %for.inc27, label %if.end7

if.end7:
  br i1 %cmp915, label %for.body11.lr.ph, label %for.cond.cleanup10

for.body11.lr.ph:
  %mul12 = mul nuw nsw i32 %i.019, %p
  br label %for.body11

for.cond.cleanup10:
  %s.0.lcssa = phi double [ 0.000000e+00, %if.end7 ], [ %add21, %for.body11 ]
  %add23 = add nsw i32 %i.019, %mul22
  %idxprom24 = sext i32 %add23 to i64
  %arrayidx25 = getelementptr inbounds [8 x i8], ptr %C, i64 %idxprom24
  %6 = load double, ptr %arrayidx25, align 8
  %add26 = fadd contract double %s.0.lcssa, %6
  store double %add26, ptr %arrayidx25, align 8
  br label %for.inc27

for.body11:
  %k.017 = phi i32 [ 0, %for.body11.lr.ph ], [ %inc, %for.body11 ]
  %s.016 = phi double [ 0.000000e+00, %for.body11.lr.ph ], [ %add21, %for.body11 ]
  %add13 = add nuw nsw i32 %k.017, %mul12
  %idxprom14 = zext nneg i32 %add13 to i64
  %arrayidx15 = getelementptr inbounds nuw [8 x i8], ptr %A, i64 %idxprom14
  %7 = load double, ptr %arrayidx15, align 8
  %add17 = add nuw nsw i32 %k.017, %mul16
  %idxprom18 = zext nneg i32 %add17 to i64
  %arrayidx19 = getelementptr inbounds nuw [8 x i8], ptr %B, i64 %idxprom18
  %8 = load double, ptr %arrayidx19, align 8
  %mul20 = fmul contract double %7, %8
  %add21 = fadd contract double %s.016, %mul20
  %inc = add nuw nsw i32 %k.017, 1
  %exitcond.not = icmp eq i32 %inc, %p
  br i1 %exitcond.not, label %for.cond.cleanup10, label %for.body11

for.inc27:
  %add28 = add nuw nsw i32 %i.019, %4
  %cmp1 = icmp slt i32 %add28, %m
  br i1 %cmp1, label %for.body, label %cleanup

cleanup:
  ret void
}

; A thread may stop after any of its rows.
; CHECK: [poseidon] preprocess_left_early_poseidon_body: reduction chain of 1 loop(s) is not a library-call runtime-shape product: the contraction repeats in a loop that is not a block-strided thread loop
define ptx_kernel void @left_early(ptr %A, ptr %B, ptr %C, i32 %m, i32 %n, i32 %p, ptr %X) #0 {
entry:
  %0 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %1 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %mul = mul nuw nsw i32 %0, %1
  %2 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %add = add nuw nsw i32 %mul, %2
  %cmp.not = icmp slt i32 %add, %n
  br i1 %cmp.not, label %if.end, label %cleanup31

if.end:
  %3 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y()
  %mul14 = mul nsw i32 %m, %add
  %cmp119 = icmp slt i32 %3, %m
  br i1 %cmp119, label %for.cond2.preheader.lr.ph, label %cleanup31

for.cond2.preheader.lr.ph:
  %cmp316 = icmp sgt i32 %p, 0
  %mul8 = mul nuw nsw i32 %p, %add
  %idxprom22 = zext nneg i32 %add to i64
  %arrayidx23 = getelementptr inbounds nuw [8 x i8], ptr %X, i64 %idxprom22
  %4 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y()
  br label %for.cond2.preheader

for.cond2.preheader:
  %i.020 = phi i32 [ %3, %for.cond2.preheader.lr.ph ], [ %add28, %for.cond.cleanup4 ]
  br i1 %cmp316, label %for.body5.lr.ph, label %for.cond.cleanup4

for.body5.lr.ph:
  %mul6 = mul nuw nsw i32 %i.020, %p
  br label %for.body5

for.cond.cleanup4:
  %s.0.lcssa = phi double [ 0.000000e+00, %for.cond2.preheader ], [ %add13, %for.body5 ]
  %add15 = add nsw i32 %i.020, %mul14
  %idxprom16 = sext i32 %add15 to i64
  %arrayidx17 = getelementptr inbounds [8 x i8], ptr %C, i64 %idxprom16
  %5 = load double, ptr %arrayidx17, align 8
  %add18 = fadd contract double %s.0.lcssa, %5
  store double %add18, ptr %arrayidx17, align 8
  %mul19 = mul nuw nsw i32 %i.020, 3
  %idxprom20 = zext nneg i32 %mul19 to i64
  %arrayidx21 = getelementptr inbounds nuw [8 x i8], ptr %X, i64 %idxprom20
  %6 = load double, ptr %arrayidx21, align 8
  %7 = load double, ptr %arrayidx23, align 8
  %cmp24 = fcmp contract uge double %6, %7
  %add28 = add nuw nsw i32 %i.020, %4
  %cmp1 = icmp slt i32 %add28, %m
  %or.cond = select i1 %cmp24, i1 %cmp1, i1 false
  br i1 %or.cond, label %for.cond2.preheader, label %cleanup31

for.body5:
  %k.018 = phi i32 [ 0, %for.body5.lr.ph ], [ %inc, %for.body5 ]
  %s.017 = phi double [ 0.000000e+00, %for.body5.lr.ph ], [ %add13, %for.body5 ]
  %add7 = add nuw nsw i32 %k.018, %mul6
  %idxprom = zext nneg i32 %add7 to i64
  %arrayidx = getelementptr inbounds nuw [8 x i8], ptr %A, i64 %idxprom
  %8 = load double, ptr %arrayidx, align 8
  %add9 = add nuw nsw i32 %k.018, %mul8
  %idxprom10 = zext nneg i32 %add9 to i64
  %arrayidx11 = getelementptr inbounds nuw [8 x i8], ptr %B, i64 %idxprom10
  %9 = load double, ptr %arrayidx11, align 8
  %mul12 = fmul contract double %8, %9
  %add13 = fadd contract double %s.017, %mul12
  %inc = add nuw nsw i32 %k.018, 1
  %exitcond.not = icmp eq i32 %inc, %p
  br i1 %exitcond.not, label %for.cond.cleanup4, label %for.body5

cleanup31:
  ret void
}

; CHECK: [poseidon] preprocess_repeated_poseidon_body: reduction chain of 1 loop(s) is not a library-call runtime-shape product: the contraction repeats in a loop that is not a block-strided thread loop
define ptx_kernel void @repeated(ptr %A, ptr %B, ptr %C, i32 %m, i32 %n, i32 %p) #0 {
entry:
  %0 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %1 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %mul = mul nuw nsw i32 %0, %1
  %2 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %add = add nuw nsw i32 %mul, %2
  %cmp.not = icmp slt i32 %add, %n
  br i1 %cmp.not, label %for.cond.preheader, label %cleanup

for.cond.preheader:
  %3 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y()
  %cmp317 = icmp slt i32 %3, %m
  %cmp714 = icmp sgt i32 %p, 0
  %mul12 = mul nuw nsw i32 %p, %add
  %mul18 = mul nsw i32 %m, %add
  %4 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y()
  br i1 %cmp317, label %for.body, label %cleanup

for.body:
  %it.019 = phi i32 [ %inc27, %for.cond2.for.cond.cleanup4_crit_edge ], [ 0, %for.cond.preheader ]
  br label %for.cond6.preheader

for.cond6.preheader:
  %i.018 = phi i32 [ %3, %for.body ], [ %add24, %for.cond.cleanup8 ]
  br i1 %cmp714, label %for.body9.lr.ph, label %for.cond.cleanup8

for.body9.lr.ph:
  %mul10 = mul nuw nsw i32 %i.018, %p
  br label %for.body9

for.cond2.for.cond.cleanup4_crit_edge:
  %inc27 = add nuw nsw i32 %it.019, 1
  %exitcond20.not = icmp eq i32 %inc27, 5
  br i1 %exitcond20.not, label %cleanup, label %for.body

for.cond.cleanup8:
  %s.0.lcssa = phi double [ 0.000000e+00, %for.cond6.preheader ], [ %add17, %for.body9 ]
  %add19 = add nsw i32 %i.018, %mul18
  %idxprom20 = sext i32 %add19 to i64
  %arrayidx21 = getelementptr inbounds [8 x i8], ptr %C, i64 %idxprom20
  %5 = load double, ptr %arrayidx21, align 8
  %add22 = fadd contract double %s.0.lcssa, %5
  store double %add22, ptr %arrayidx21, align 8
  %add24 = add nuw nsw i32 %i.018, %4
  %cmp3 = icmp slt i32 %add24, %m
  br i1 %cmp3, label %for.cond6.preheader, label %for.cond2.for.cond.cleanup4_crit_edge

for.body9:
  %k.016 = phi i32 [ 0, %for.body9.lr.ph ], [ %inc, %for.body9 ]
  %s.015 = phi double [ 0.000000e+00, %for.body9.lr.ph ], [ %add17, %for.body9 ]
  %add11 = add nuw nsw i32 %k.016, %mul10
  %idxprom = zext nneg i32 %add11 to i64
  %arrayidx = getelementptr inbounds nuw [8 x i8], ptr %A, i64 %idxprom
  %6 = load double, ptr %arrayidx, align 8
  %add13 = add nuw nsw i32 %k.016, %mul12
  %idxprom14 = zext nneg i32 %add13 to i64
  %arrayidx15 = getelementptr inbounds nuw [8 x i8], ptr %B, i64 %idxprom14
  %7 = load double, ptr %arrayidx15, align 8
  %mul16 = fmul contract double %6, %7
  %add17 = fadd contract double %s.015, %mul16
  %inc = add nuw nsw i32 %k.016, 1
  %exitcond.not = icmp eq i32 %inc, %p
  br i1 %exitcond.not, label %for.cond.cleanup8, label %for.body9

cleanup:
  ret void
}

; C is 7 where the flag is not set.
; CHECK: [poseidon] preprocess_conditional_poseidon_body: reduction chain of 1 loop(s) is not a library-call runtime-shape product: the output store writes another value where the contraction does not run
define ptx_kernel void @conditional(ptr %A, ptr %B, ptr %C, i32 %m, i32 %n, i32 %p, i32 %flag) #0 {
entry:
  %0 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %1 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %mul = mul nuw nsw i32 %0, %1
  %2 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %add = add nuw nsw i32 %mul, %2
  %cmp.not = icmp slt i32 %add, %n
  br i1 %cmp.not, label %if.end, label %cleanup

if.end:
  %3 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y()
  %cmp116 = icmp slt i32 %3, %m
  br i1 %cmp116, label %for.body.lr.ph, label %cleanup

for.body.lr.ph:
  %tobool.not = icmp eq i32 %flag, 0
  %cmp413 = icmp slt i32 %p, 1
  %mul9 = mul nuw nsw i32 %p, %add
  %mul16 = mul nsw i32 %m, %add
  %4 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y()
  %brmerge = or i1 %tobool.not, %cmp413
  %.mux = select i1 %tobool.not, double 7.000000e+00, double 0.000000e+00
  br label %for.body

for.body:
  %i.017 = phi i32 [ %3, %for.body.lr.ph ], [ %add21, %if.end15 ]
  br i1 %brmerge, label %if.end15, label %for.body6.lr.ph

for.body6.lr.ph:
  %mul7 = mul nuw nsw i32 %i.017, %p
  br label %for.body6

for.body6:
  %k.015 = phi i32 [ 0, %for.body6.lr.ph ], [ %inc, %for.body6 ]
  %s.014 = phi double [ 0.000000e+00, %for.body6.lr.ph ], [ %add14, %for.body6 ]
  %add8 = add nuw nsw i32 %k.015, %mul7
  %idxprom = zext nneg i32 %add8 to i64
  %arrayidx = getelementptr inbounds nuw [8 x i8], ptr %A, i64 %idxprom
  %5 = load double, ptr %arrayidx, align 8
  %add10 = add nuw nsw i32 %k.015, %mul9
  %idxprom11 = zext nneg i32 %add10 to i64
  %arrayidx12 = getelementptr inbounds nuw [8 x i8], ptr %B, i64 %idxprom11
  %6 = load double, ptr %arrayidx12, align 8
  %mul13 = fmul contract double %5, %6
  %add14 = fadd contract double %s.014, %mul13
  %inc = add nuw nsw i32 %k.015, 1
  %exitcond.not = icmp eq i32 %inc, %p
  br i1 %exitcond.not, label %if.end15, label %for.body6

if.end15:
  %s.1 = phi double [ %.mux, %for.body ], [ %add14, %for.body6 ]
  %add17 = add nsw i32 %i.017, %mul16
  %idxprom18 = sext i32 %add17 to i64
  %arrayidx19 = getelementptr inbounds [8 x i8], ptr %C, i64 %idxprom18
  store double %s.1, ptr %arrayidx19, align 8
  %add21 = add nuw nsw i32 %i.017, %4
  %cmp1 = icmp slt i32 %add21, %m
  br i1 %cmp1, label %for.body, label %cleanup

cleanup:
  ret void
}

; The second half of the reduction runs where the flag is set.
; CHECK: [poseidon] preprocess_conditional_half_poseidon_body: reduction chain of 2 loop(s) is not a library-call runtime-shape product: the accumulating fadd adds another value where the contraction does not run
define ptx_kernel void @conditional_half(ptr %A, ptr %B, ptr %C, i32 %m, i32 %n, i32 %p, i32 %flag) #0 {
entry:
  %0 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %1 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %mul = mul nuw nsw i32 %0, %1
  %2 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %add = add nuw nsw i32 %mul, %2
  %cmp.not = icmp slt i32 %add, %n
  br i1 %cmp.not, label %if.end, label %cleanup

if.end:
  %3 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y()
  %factor.op.mul32 = shl i32 %p, 1
  %cmp133 = icmp slt i32 %3, %m
  br i1 %cmp133, label %for.cond2.preheader.lr.ph, label %cleanup

for.cond2.preheader.lr.ph:
  %factor.op.mul24.reass = mul i32 %factor.op.mul32, %add
  %cmp325 = icmp sgt i32 %p, 0
  %tobool.not = icmp eq i32 %flag, 0
  %cmp1928 = icmp slt i32 %p, 1
  %mul28 = shl nuw nsw i32 %add, 1
  %add29 = or disjoint i32 %mul28, 1
  %mul30 = mul nuw nsw i32 %p, %add29
  %mul40 = mul nsw i32 %m, %add
  %4 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y()
  %brmerge = or i1 %tobool.not, %cmp1928
  br label %for.cond2.preheader

for.cond2.preheader:
  %i.034 = phi i32 [ %3, %for.cond2.preheader.lr.ph ], [ %add46, %if.end39 ]
  %factor.op.mul.reass = mul i32 %factor.op.mul32, %i.034
  br i1 %cmp325, label %for.body5, label %for.cond.cleanup4

for.cond.cleanup4:
  %s.0.lcssa = phi double [ 0.000000e+00, %for.cond2.preheader ], [ %add15, %for.body5 ]
  br i1 %brmerge, label %if.end39, label %for.body21.lr.ph

for.body21.lr.ph:
  %mul22 = shl nuw nsw i32 %i.034, 1
  %add23 = or disjoint i32 %mul22, 1
  %mul24 = mul nuw nsw i32 %add23, %p
  br label %for.body21

for.body5:
  %k.027 = phi i32 [ %inc, %for.body5 ], [ 0, %for.cond2.preheader ]
  %s.026 = phi double [ %add15, %for.body5 ], [ 0.000000e+00, %for.cond2.preheader ]
  %add8 = add nsw i32 %k.027, %factor.op.mul.reass
  %idxprom = sext i32 %add8 to i64
  %arrayidx = getelementptr inbounds [8 x i8], ptr %A, i64 %idxprom
  %5 = load double, ptr %arrayidx, align 8
  %add11 = add nsw i32 %k.027, %factor.op.mul24.reass
  %idxprom12 = sext i32 %add11 to i64
  %arrayidx13 = getelementptr inbounds [8 x i8], ptr %B, i64 %idxprom12
  %6 = load double, ptr %arrayidx13, align 8
  %mul14 = fmul contract double %5, %6
  %add15 = fadd contract double %s.026, %mul14
  %inc = add nuw nsw i32 %k.027, 1
  %exitcond.not = icmp eq i32 %inc, %p
  br i1 %exitcond.not, label %for.cond.cleanup4, label %for.body5

for.body21:
  %k17.030 = phi i32 [ 0, %for.body21.lr.ph ], [ %inc37, %for.body21 ]
  %s.129 = phi double [ %s.0.lcssa, %for.body21.lr.ph ], [ %add35, %for.body21 ]
  %add25 = add nuw nsw i32 %k17.030, %mul24
  %idxprom26 = zext nneg i32 %add25 to i64
  %arrayidx27 = getelementptr inbounds nuw [8 x i8], ptr %A, i64 %idxprom26
  %7 = load double, ptr %arrayidx27, align 8
  %add31 = add nuw nsw i32 %k17.030, %mul30
  %idxprom32 = zext nneg i32 %add31 to i64
  %arrayidx33 = getelementptr inbounds nuw [8 x i8], ptr %B, i64 %idxprom32
  %8 = load double, ptr %arrayidx33, align 8
  %mul34 = fmul contract double %7, %8
  %add35 = fadd contract double %s.129, %mul34
  %inc37 = add nuw nsw i32 %k17.030, 1
  %exitcond36.not = icmp eq i32 %inc37, %p
  br i1 %exitcond36.not, label %if.end39, label %for.body21

if.end39:
  %s.2 = phi double [ %s.0.lcssa, %for.cond.cleanup4 ], [ %add35, %for.body21 ]
  %add41 = add nsw i32 %i.034, %mul40
  %idxprom42 = sext i32 %add41 to i64
  %arrayidx43 = getelementptr inbounds [8 x i8], ptr %C, i64 %idxprom42
  %9 = load double, ptr %arrayidx43, align 8
  %add44 = fadd contract double %s.2, %9
  store double %add44, ptr %arrayidx43, align 8
  %add46 = add nuw nsw i32 %i.034, %4
  %cmp1 = icmp slt i32 %add46, %m
  br i1 %cmp1, label %for.cond2.preheader, label %cleanup

cleanup:
  ret void
}

; A thread at or above m computes a row past the last.
; CHECK: [poseidon] preprocess_unguarded_poseidon_body: reduction chain of 1 loop(s) is not a library-call runtime-shape product: a thread whose index is past the bound of its loop enters the loop
define ptx_kernel void @unguarded(ptr %A, ptr %B, ptr %C, i32 %m, i32 %n, i32 %p) #0 {
entry:
  %0 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %1 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %mul = mul nuw nsw i32 %0, %1
  %2 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %add = add nuw nsw i32 %mul, %2
  %cmp.not = icmp slt i32 %add, %n
  br i1 %cmp.not, label %if.end, label %cleanup

if.end:
  %3 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y()
  %mul10 = mul nsw i32 %m, %add
  %cmp113 = icmp sgt i32 %p, 0
  %4 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y()
  %mul4 = mul nuw nsw i32 %p, %add
  br label %do.body

do.body:
  %i.0 = phi i32 [ %3, %if.end ], [ %add15, %for.cond.cleanup ]
  br i1 %cmp113, label %for.body.lr.ph, label %for.cond.cleanup

for.body.lr.ph:
  %mul2 = mul nuw nsw i32 %i.0, %p
  br label %for.body

for.cond.cleanup:
  %s.0.lcssa = phi double [ 0.000000e+00, %do.body ], [ %add9, %for.body ]
  %add11 = add nsw i32 %i.0, %mul10
  %idxprom12 = sext i32 %add11 to i64
  %arrayidx13 = getelementptr inbounds [8 x i8], ptr %C, i64 %idxprom12
  %5 = load double, ptr %arrayidx13, align 8
  %add14 = fadd contract double %s.0.lcssa, %5
  store double %add14, ptr %arrayidx13, align 8
  %add15 = add nuw nsw i32 %i.0, %4
  %cmp16 = icmp slt i32 %add15, %m
  br i1 %cmp16, label %do.body, label %cleanup

for.body:
  %k.015 = phi i32 [ 0, %for.body.lr.ph ], [ %inc, %for.body ]
  %s.014 = phi double [ 0.000000e+00, %for.body.lr.ph ], [ %add9, %for.body ]
  %add3 = add nuw nsw i32 %k.015, %mul2
  %idxprom = zext nneg i32 %add3 to i64
  %arrayidx = getelementptr inbounds nuw [8 x i8], ptr %A, i64 %idxprom
  %6 = load double, ptr %arrayidx, align 8
  %add5 = add nuw nsw i32 %k.015, %mul4
  %idxprom6 = zext nneg i32 %add5 to i64
  %arrayidx7 = getelementptr inbounds nuw [8 x i8], ptr %B, i64 %idxprom6
  %7 = load double, ptr %arrayidx7, align 8
  %mul8 = fmul contract double %6, %7
  %add9 = fadd contract double %s.014, %mul8
  %inc = add nuw nsw i32 %k.015, 1
  %exitcond.not = icmp eq i32 %inc, %p
  br i1 %exitcond.not, label %for.cond.cleanup, label %for.body

cleanup:
  ret void
}

; Row 0 is not computed.
; CHECK: [poseidon] preprocess_shifted_poseidon_body: reduction chain of 1 loop(s) is not a library-call runtime-shape product: the output store is gated by a condition that is not a bound of the product's indices
define ptx_kernel void @shifted(ptr %A, ptr %B, ptr %C, i32 %m, i32 %n, i32 %p) #0 {
entry:
  %0 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %1 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %mul = mul nuw nsw i32 %0, %1
  %2 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %add = add nuw nsw i32 %mul, %2
  %cmp.not = icmp slt i32 %add, %n
  br i1 %cmp.not, label %if.end, label %cleanup19

if.end:
  %3 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y()
  %add1 = add nuw nsw i32 %3, 1
  %cmp2.not = icmp slt i32 %add1, %m
  br i1 %cmp2.not, label %for.cond.preheader, label %cleanup19

for.cond.preheader:
  %cmp512 = icmp sgt i32 %p, 0
  br i1 %cmp512, label %for.body.lr.ph, label %for.cond.cleanup

for.body.lr.ph:
  %mul6 = mul nuw nsw i32 %p, %add1
  %mul8 = mul nuw nsw i32 %p, %add
  br label %for.body

for.cond.cleanup:
  %s.0.lcssa = phi double [ 0.000000e+00, %for.cond.preheader ], [ %add13, %for.body ]
  %mul14 = mul nsw i32 %m, %add
  %add15 = add nuw nsw i32 %mul14, %add1
  %idxprom16 = zext nneg i32 %add15 to i64
  %arrayidx17 = getelementptr inbounds nuw [8 x i8], ptr %C, i64 %idxprom16
  %4 = load double, ptr %arrayidx17, align 8
  %add18 = fadd contract double %s.0.lcssa, %4
  store double %add18, ptr %arrayidx17, align 8
  br label %cleanup19

for.body:
  %k.014 = phi i32 [ 0, %for.body.lr.ph ], [ %inc, %for.body ]
  %s.013 = phi double [ 0.000000e+00, %for.body.lr.ph ], [ %add13, %for.body ]
  %add7 = add nuw nsw i32 %k.014, %mul6
  %idxprom = zext nneg i32 %add7 to i64
  %arrayidx = getelementptr inbounds nuw [8 x i8], ptr %A, i64 %idxprom
  %5 = load double, ptr %arrayidx, align 8
  %add9 = add nuw nsw i32 %k.014, %mul8
  %idxprom10 = zext nneg i32 %add9 to i64
  %arrayidx11 = getelementptr inbounds nuw [8 x i8], ptr %B, i64 %idxprom10
  %6 = load double, ptr %arrayidx11, align 8
  %mul12 = fmul contract double %5, %6
  %add13 = fadd contract double %s.013, %mul12
  %inc = add nuw nsw i32 %k.014, 1
  %exitcond.not = icmp eq i32 %inc, %p
  br i1 %exitcond.not, label %for.cond.cleanup, label %for.body

cleanup19:
  ret void
}

; No thread computes anything where the argument is 0.
; CHECK: [poseidon] preprocess_enabled_poseidon_body: reduction chain of 1 loop(s) is not a library-call runtime-shape product: an index that moves nothing decides how often the product runs
define ptx_kernel void @enabled(ptr %A, ptr %B, ptr %C, i32 %m, i32 %n, i32 %p, i32 %enable) #0 {
entry:
  %0 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %1 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %mul = mul nuw nsw i32 %0, %1
  %2 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %add = add nuw nsw i32 %mul, %2
  %cmp.not = icmp slt i32 %add, %n
  %3 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z()
  %cmp1.not = icmp slt i32 %3, %enable
  %or.cond = and i1 %cmp.not, %cmp1.not
  br i1 %or.cond, label %if.end3, label %cleanup

if.end3:
  %4 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y()
  %cmp416 = icmp slt i32 %4, %m
  br i1 %cmp416, label %for.cond5.preheader.lr.ph, label %cleanup

for.cond5.preheader.lr.ph:
  %cmp613 = icmp sgt i32 %p, 0
  %mul11 = mul nuw nsw i32 %p, %add
  %mul17 = mul nsw i32 %m, %add
  %5 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y()
  br label %for.cond5.preheader

for.cond5.preheader:
  %i.017 = phi i32 [ %4, %for.cond5.preheader.lr.ph ], [ %add23, %for.cond.cleanup7 ]
  br i1 %cmp613, label %for.body8.lr.ph, label %for.cond.cleanup7

for.body8.lr.ph:
  %mul9 = mul nuw nsw i32 %i.017, %p
  br label %for.body8

for.cond.cleanup7:
  %s.0.lcssa = phi double [ 0.000000e+00, %for.cond5.preheader ], [ %add16, %for.body8 ]
  %add18 = add nsw i32 %i.017, %mul17
  %idxprom19 = sext i32 %add18 to i64
  %arrayidx20 = getelementptr inbounds [8 x i8], ptr %C, i64 %idxprom19
  %6 = load double, ptr %arrayidx20, align 8
  %add21 = fadd contract double %s.0.lcssa, %6
  store double %add21, ptr %arrayidx20, align 8
  %add23 = add nuw nsw i32 %i.017, %5
  %cmp4 = icmp slt i32 %add23, %m
  br i1 %cmp4, label %for.cond5.preheader, label %cleanup

for.body8:
  %k.015 = phi i32 [ 0, %for.body8.lr.ph ], [ %inc, %for.body8 ]
  %s.014 = phi double [ 0.000000e+00, %for.body8.lr.ph ], [ %add16, %for.body8 ]
  %add10 = add nuw nsw i32 %k.015, %mul9
  %idxprom = zext nneg i32 %add10 to i64
  %arrayidx = getelementptr inbounds nuw [8 x i8], ptr %A, i64 %idxprom
  %7 = load double, ptr %arrayidx, align 8
  %add12 = add nuw nsw i32 %k.015, %mul11
  %idxprom13 = zext nneg i32 %add12 to i64
  %arrayidx14 = getelementptr inbounds nuw [8 x i8], ptr %B, i64 %idxprom13
  %8 = load double, ptr %arrayidx14, align 8
  %mul15 = fmul contract double %7, %8
  %add16 = fadd contract double %s.014, %mul15
  %inc = add nuw nsw i32 %k.015, 1
  %exitcond.not = icmp eq i32 %inc, %p
  br i1 %exitcond.not, label %for.cond.cleanup7, label %for.body8

cleanup:
  ret void
}

; A leading dimension the library stops the program at.
; CHECK: [poseidon] preprocess_window_poseidon_body: reduction chain of 1 loop(s) is not a library-call runtime-shape product: the leading dimension 1 of A is below the 16 elements of the reduction it spans
define ptx_kernel void @window(ptr %A, ptr %B, ptr %C, i32 %m, i32 %n, i32 %p) #0 {
entry:
  %0 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %1 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %mul = mul nuw nsw i32 %0, %1
  %2 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %add = add nuw nsw i32 %mul, %2
  %cmp.not = icmp slt i32 %add, %n
  br i1 %cmp.not, label %if.end, label %cleanup

if.end:
  %3 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y()
  %cmp115 = icmp slt i32 %3, %m
  br i1 %cmp115, label %for.cond2.preheader.lr.ph, label %cleanup

for.cond2.preheader.lr.ph:
  %cmp312 = icmp sgt i32 %p, 0
  %mul7 = mul nuw nsw i32 %p, %add
  %mul13 = mul nsw i32 %m, %add
  %4 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y()
  br label %for.cond2.preheader

for.cond2.preheader:
  %i.016 = phi i32 [ %3, %for.cond2.preheader.lr.ph ], [ %add19, %for.cond.cleanup4 ]
  br i1 %cmp312, label %for.body5, label %for.cond.cleanup4

for.cond.cleanup4:
  %s.0.lcssa = phi double [ 0.000000e+00, %for.cond2.preheader ], [ %add12, %for.body5 ]
  %add14 = add nsw i32 %i.016, %mul13
  %idxprom15 = sext i32 %add14 to i64
  %arrayidx16 = getelementptr inbounds [8 x i8], ptr %C, i64 %idxprom15
  %5 = load double, ptr %arrayidx16, align 8
  %add17 = fadd contract double %s.0.lcssa, %5
  store double %add17, ptr %arrayidx16, align 8
  %add19 = add nuw nsw i32 %i.016, %4
  %cmp1 = icmp slt i32 %add19, %m
  br i1 %cmp1, label %for.cond2.preheader, label %cleanup

for.body5:
  %k.014 = phi i32 [ %inc, %for.body5 ], [ 0, %for.cond2.preheader ]
  %s.013 = phi double [ %add12, %for.body5 ], [ 0.000000e+00, %for.cond2.preheader ]
  %add6 = add nuw nsw i32 %k.014, %i.016
  %idxprom = zext nneg i32 %add6 to i64
  %arrayidx = getelementptr inbounds nuw [8 x i8], ptr %A, i64 %idxprom
  %6 = load double, ptr %arrayidx, align 8
  %add8 = add nuw nsw i32 %k.014, %mul7
  %idxprom9 = zext nneg i32 %add8 to i64
  %arrayidx10 = getelementptr inbounds nuw [8 x i8], ptr %B, i64 %idxprom9
  %7 = load double, ptr %arrayidx10, align 8
  %mul11 = fmul contract double %6, %7
  %add12 = fadd contract double %s.013, %mul11
  %inc = add nuw nsw i32 %k.014, 1
  %exitcond.not = icmp eq i32 %inc, %p
  br i1 %exitcond.not, label %for.cond.cleanup4, label %for.body5

cleanup:
  ret void
}

; CHECK: [poseidon] preprocess_in_place_poseidon_body: reduction chain of 1 loop(s) is not a library-call runtime-shape product: the product is stored to one of its operands, and the library call takes no operand it writes
define ptx_kernel void @in_place(ptr %A, ptr %B, i32 %m, i32 %n, i32 %p) #0 {
entry:
  %0 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %1 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %mul = mul nuw nsw i32 %0, %1
  %2 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %add = add nuw nsw i32 %mul, %2
  %cmp.not = icmp slt i32 %add, %n
  br i1 %cmp.not, label %if.end, label %cleanup

if.end:
  %3 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y()
  %cmp117 = icmp slt i32 %3, %m
  br i1 %cmp117, label %for.cond2.preheader.lr.ph, label %cleanup

for.cond2.preheader.lr.ph:
  %cmp314 = icmp sgt i32 %p, 0
  %mul8 = mul nuw nsw i32 %p, %add
  %mul14 = mul nsw i32 %m, %add
  %4 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y()
  br label %for.cond2.preheader

for.cond2.preheader:
  %i.018 = phi i32 [ %3, %for.cond2.preheader.lr.ph ], [ %add20, %for.cond.cleanup4 ]
  br i1 %cmp314, label %for.body5.lr.ph, label %for.cond.cleanup4

for.body5.lr.ph:
  %mul6 = mul nuw nsw i32 %i.018, %p
  br label %for.body5

for.cond.cleanup4:
  %s.0.lcssa = phi double [ 0.000000e+00, %for.cond2.preheader ], [ %add13, %for.body5 ]
  %add15 = add nsw i32 %i.018, %mul14
  %idxprom16 = sext i32 %add15 to i64
  %arrayidx17 = getelementptr inbounds [8 x i8], ptr %A, i64 %idxprom16
  %5 = load double, ptr %arrayidx17, align 8
  %add18 = fadd contract double %s.0.lcssa, %5
  store double %add18, ptr %arrayidx17, align 8
  %add20 = add nuw nsw i32 %i.018, %4
  %cmp1 = icmp slt i32 %add20, %m
  br i1 %cmp1, label %for.cond2.preheader, label %cleanup

for.body5:
  %k.016 = phi i32 [ 0, %for.body5.lr.ph ], [ %inc, %for.body5 ]
  %s.015 = phi double [ 0.000000e+00, %for.body5.lr.ph ], [ %add13, %for.body5 ]
  %add7 = add nuw nsw i32 %k.016, %mul6
  %idxprom = zext nneg i32 %add7 to i64
  %arrayidx = getelementptr inbounds nuw [8 x i8], ptr %A, i64 %idxprom
  %6 = load double, ptr %arrayidx, align 8
  %add9 = add nuw nsw i32 %k.016, %mul8
  %idxprom10 = zext nneg i32 %add9 to i64
  %arrayidx11 = getelementptr inbounds nuw [8 x i8], ptr %B, i64 %idxprom10
  %7 = load double, ptr %arrayidx11, align 8
  %mul12 = fmul contract double %6, %7
  %add13 = fadd contract double %s.015, %mul12
  %inc = add nuw nsw i32 %k.016, 1
  %exitcond.not = icmp eq i32 %inc, %p
  br i1 %exitcond.not, label %for.cond.cleanup4, label %for.body5

cleanup:
  ret void
}

; A product of floats: every library-call entry is a GEMM of doubles.
; CHECK: [poseidon] preprocess_floats_poseidon_body: reduction chain of 1 loop(s) is not a library-call runtime-shape product: the product's elements are f32, and every library-call entry is a GEMM of doubles{{$}}
define ptx_kernel void @floats(ptr %A, ptr %B, ptr %C, i32 %m, i32 %n, i32 %p) #0 {
entry:
  %0 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %1 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %mul = mul nuw nsw i32 %0, %1
  %2 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %add = add nuw nsw i32 %mul, %2
  %cmp.not = icmp slt i32 %add, %n
  br i1 %cmp.not, label %if.end, label %cleanup

if.end:
  %3 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y()
  %cmp116 = icmp slt i32 %3, %m
  br i1 %cmp116, label %for.cond2.preheader.lr.ph, label %cleanup

for.cond2.preheader.lr.ph:
  %cmp313 = icmp sgt i32 %p, 0
  %mul8 = mul nuw nsw i32 %p, %add
  %mul14 = mul nsw i32 %m, %add
  %4 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y()
  br label %for.cond2.preheader

for.cond2.preheader:
  %i.017 = phi i32 [ %3, %for.cond2.preheader.lr.ph ], [ %add20, %for.cond.cleanup4 ]
  br i1 %cmp313, label %for.body5.lr.ph, label %for.cond.cleanup4

for.body5.lr.ph:
  %mul6 = mul nuw nsw i32 %i.017, %p
  br label %for.body5

for.cond.cleanup4:
  %s.0.lcssa = phi float [ 0.000000e+00, %for.cond2.preheader ], [ %add13, %for.body5 ]
  %add15 = add nsw i32 %i.017, %mul14
  %idxprom16 = sext i32 %add15 to i64
  %arrayidx17 = getelementptr inbounds [4 x i8], ptr %C, i64 %idxprom16
  %5 = load float, ptr %arrayidx17, align 4
  %add18 = fadd contract float %s.0.lcssa, %5
  store float %add18, ptr %arrayidx17, align 4
  %add20 = add nuw nsw i32 %i.017, %4
  %cmp1 = icmp slt i32 %add20, %m
  br i1 %cmp1, label %for.cond2.preheader, label %cleanup

for.body5:
  %k.015 = phi i32 [ 0, %for.body5.lr.ph ], [ %inc, %for.body5 ]
  %s.014 = phi float [ 0.000000e+00, %for.body5.lr.ph ], [ %add13, %for.body5 ]
  %add7 = add nuw nsw i32 %k.015, %mul6
  %idxprom = zext nneg i32 %add7 to i64
  %arrayidx = getelementptr inbounds nuw [4 x i8], ptr %A, i64 %idxprom
  %6 = load float, ptr %arrayidx, align 4
  %add9 = add nuw nsw i32 %k.015, %mul8
  %idxprom10 = zext nneg i32 %add9 to i64
  %arrayidx11 = getelementptr inbounds nuw [4 x i8], ptr %B, i64 %idxprom10
  %7 = load float, ptr %arrayidx11, align 4
  %mul12 = fmul contract float %6, %7
  %add13 = fadd contract float %s.014, %mul12
  %inc = add nuw nsw i32 %k.015, 1
  %exitcond.not = icmp eq i32 %inc, %p
  br i1 %exitcond.not, label %for.cond.cleanup4, label %for.body5

cleanup:
  ret void
}

; A product of doubles stored to floats.
; CHECK: [poseidon] preprocess_converted_poseidon_body: reduction chain of 1 loop(s) is not a library-call runtime-shape product: the accumulator is converted before it is stored, and the library call stores it as computed{{$}}
define ptx_kernel void @converted(ptr %A, ptr %B, ptr %C, i32 %m, i32 %n, i32 %p) #0 {
entry:
  %0 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %1 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %mul = mul nuw nsw i32 %0, %1
  %2 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %add = add nuw nsw i32 %mul, %2
  %cmp.not = icmp slt i32 %add, %n
  br i1 %cmp.not, label %if.end, label %cleanup

if.end:
  %3 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y()
  %cmp116 = icmp slt i32 %3, %m
  br i1 %cmp116, label %for.cond2.preheader.lr.ph, label %cleanup

for.cond2.preheader.lr.ph:
  %cmp313 = icmp sgt i32 %p, 0
  %mul8 = mul nuw nsw i32 %p, %add
  %mul14 = mul nsw i32 %m, %add
  %4 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y()
  br label %for.cond2.preheader

for.cond2.preheader:
  %i.017 = phi i32 [ %3, %for.cond2.preheader.lr.ph ], [ %add21, %for.cond.cleanup4 ]
  br i1 %cmp313, label %for.body5.lr.ph, label %for.cond.cleanup4

for.body5.lr.ph:
  %mul6 = mul nuw nsw i32 %i.017, %p
  br label %for.body5

for.cond.cleanup4:
  %s.0.lcssa = phi double [ 0.000000e+00, %for.cond2.preheader ], [ %add13, %for.body5 ]
  %add15 = add nsw i32 %i.017, %mul14
  %idxprom16 = sext i32 %add15 to i64
  %arrayidx17 = getelementptr inbounds [4 x i8], ptr %C, i64 %idxprom16
  %5 = load float, ptr %arrayidx17, align 4
  %conv = fpext contract float %5 to double
  %add18 = fadd contract double %s.0.lcssa, %conv
  %conv19 = fptrunc contract double %add18 to float
  store float %conv19, ptr %arrayidx17, align 4
  %add21 = add nuw nsw i32 %i.017, %4
  %cmp1 = icmp slt i32 %add21, %m
  br i1 %cmp1, label %for.cond2.preheader, label %cleanup

for.body5:
  %k.015 = phi i32 [ 0, %for.body5.lr.ph ], [ %inc, %for.body5 ]
  %s.014 = phi double [ 0.000000e+00, %for.body5.lr.ph ], [ %add13, %for.body5 ]
  %add7 = add nuw nsw i32 %k.015, %mul6
  %idxprom = zext nneg i32 %add7 to i64
  %arrayidx = getelementptr inbounds nuw [8 x i8], ptr %A, i64 %idxprom
  %6 = load double, ptr %arrayidx, align 8
  %add9 = add nuw nsw i32 %k.015, %mul8
  %idxprom10 = zext nneg i32 %add9 to i64
  %arrayidx11 = getelementptr inbounds nuw [8 x i8], ptr %B, i64 %idxprom10
  %7 = load double, ptr %arrayidx11, align 8
  %mul12 = fmul contract double %6, %7
  %add13 = fadd contract double %s.014, %mul12
  %inc = add nuw nsw i32 %k.015, 1
  %exitcond.not = icmp eq i32 %inc, %p
  br i1 %exitcond.not, label %for.cond.cleanup4, label %for.body5

cleanup:
  ret void
}

; The number of columns is a 16-bit parameter.
; CHECK: [poseidon] preprocess_short_extent_poseidon_body: reduction chain of 1 loop(s) is not a library-call runtime-shape product: a GEMM dimension depends on param4, an i16, but the host reads each launch value as an i32{{$}}
define ptx_kernel void @short_extent(ptr %A, ptr %B, ptr %C, i32 %m, i16 signext %n, i32 %p) #0 {
entry:
  %0 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %1 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %mul = mul nuw nsw i32 %0, %1
  %2 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %add = add nuw nsw i32 %mul, %2
  %conv = sext i16 %n to i32
  %cmp.not = icmp slt i32 %add, %conv
  br i1 %cmp.not, label %if.end, label %cleanup

if.end:
  %3 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y()
  %cmp116 = icmp slt i32 %3, %m
  br i1 %cmp116, label %for.cond2.preheader.lr.ph, label %cleanup

for.cond2.preheader.lr.ph:
  %cmp313 = icmp sgt i32 %p, 0
  %mul8 = mul nuw nsw i32 %p, %add
  %mul14 = mul nsw i32 %m, %add
  %4 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y()
  br label %for.cond2.preheader

for.cond2.preheader:
  %i.017 = phi i32 [ %3, %for.cond2.preheader.lr.ph ], [ %add20, %for.cond.cleanup4 ]
  br i1 %cmp313, label %for.body5.lr.ph, label %for.cond.cleanup4

for.body5.lr.ph:
  %mul6 = mul nuw nsw i32 %i.017, %p
  br label %for.body5

for.cond.cleanup4:
  %s.0.lcssa = phi double [ 0.000000e+00, %for.cond2.preheader ], [ %add13, %for.body5 ]
  %add15 = add nsw i32 %i.017, %mul14
  %idxprom16 = sext i32 %add15 to i64
  %arrayidx17 = getelementptr inbounds [8 x i8], ptr %C, i64 %idxprom16
  %5 = load double, ptr %arrayidx17, align 8
  %add18 = fadd contract double %s.0.lcssa, %5
  store double %add18, ptr %arrayidx17, align 8
  %add20 = add nuw nsw i32 %i.017, %4
  %cmp1 = icmp slt i32 %add20, %m
  br i1 %cmp1, label %for.cond2.preheader, label %cleanup

for.body5:
  %k.015 = phi i32 [ 0, %for.body5.lr.ph ], [ %inc, %for.body5 ]
  %s.014 = phi double [ 0.000000e+00, %for.body5.lr.ph ], [ %add13, %for.body5 ]
  %add7 = add nuw nsw i32 %k.015, %mul6
  %idxprom = zext nneg i32 %add7 to i64
  %arrayidx = getelementptr inbounds nuw [8 x i8], ptr %A, i64 %idxprom
  %6 = load double, ptr %arrayidx, align 8
  %add9 = add nuw nsw i32 %k.015, %mul8
  %idxprom10 = zext nneg i32 %add9 to i64
  %arrayidx11 = getelementptr inbounds nuw [8 x i8], ptr %B, i64 %idxprom10
  %7 = load double, ptr %arrayidx11, align 8
  %mul12 = fmul contract double %6, %7
  %add13 = fadd contract double %s.014, %mul12
  %inc = add nuw nsw i32 %k.015, 1
  %exitcond.not = icmp eq i32 %inc, %p
  br i1 %exitcond.not, label %for.cond.cleanup4, label %for.body5

cleanup:
  ret void
}

; The kernel also counts the elements it writes.
; CHECK: [poseidon] preprocess_counted_poseidon_body: reduction chain of 1 loop(s) is not a library-call runtime-shape product: the body has an effect besides the product's store, which the library call in place of its launch would lose{{$}}
define ptx_kernel void @counted(ptr %A, ptr %B, ptr %C, i32 %m, i32 %n, i32 %p) #0 {
entry:
  %0 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %1 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %mul = mul nuw nsw i32 %0, %1
  %2 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %add = add nuw nsw i32 %mul, %2
  %cmp.not = icmp slt i32 %add, %n
  br i1 %cmp.not, label %if.end, label %cleanup

if.end:
  %3 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y()
  %cmp116 = icmp slt i32 %3, %m
  br i1 %cmp116, label %for.cond2.preheader.lr.ph, label %cleanup

for.cond2.preheader.lr.ph:
  %cmp313 = icmp sgt i32 %p, 0
  %mul8 = mul nuw nsw i32 %p, %add
  %mul14 = mul nsw i32 %m, %add
  %4 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y()
  br label %for.cond2.preheader

for.cond2.preheader:
  %i.017 = phi i32 [ %3, %for.cond2.preheader.lr.ph ], [ %add20, %for.cond.cleanup4 ]
  br i1 %cmp313, label %for.body5.lr.ph, label %for.cond.cleanup4

for.body5.lr.ph:
  %mul6 = mul nuw nsw i32 %i.017, %p
  br label %for.body5

for.cond.cleanup4:
  %s.0.lcssa = phi double [ 0.000000e+00, %for.cond2.preheader ], [ %add13, %for.body5 ]
  %add15 = add nsw i32 %i.017, %mul14
  %idxprom16 = sext i32 %add15 to i64
  %arrayidx17 = getelementptr inbounds [8 x i8], ptr %C, i64 %idxprom16
  %5 = load double, ptr %arrayidx17, align 8
  %add18 = fadd contract double %s.0.lcssa, %5
  store double %add18, ptr %arrayidx17, align 8
  %6 = atomicrmw add ptr addrspacecast (ptr addrspace(1) @hits to ptr), i32 1 syncscope("device") monotonic, align 4
  %add20 = add nuw nsw i32 %i.017, %4
  %cmp1 = icmp slt i32 %add20, %m
  br i1 %cmp1, label %for.cond2.preheader, label %cleanup

for.body5:
  %k.015 = phi i32 [ 0, %for.body5.lr.ph ], [ %inc, %for.body5 ]
  %s.014 = phi double [ 0.000000e+00, %for.body5.lr.ph ], [ %add13, %for.body5 ]
  %add7 = add nuw nsw i32 %k.015, %mul6
  %idxprom = zext nneg i32 %add7 to i64
  %arrayidx = getelementptr inbounds nuw [8 x i8], ptr %A, i64 %idxprom
  %7 = load double, ptr %arrayidx, align 8
  %add9 = add nuw nsw i32 %k.015, %mul8
  %idxprom10 = zext nneg i32 %add9 to i64
  %arrayidx11 = getelementptr inbounds nuw [8 x i8], ptr %B, i64 %idxprom10
  %8 = load double, ptr %arrayidx11, align 8
  %mul12 = fmul contract double %7, %8
  %add13 = fadd contract double %s.014, %mul12
  %inc = add nuw nsw i32 %k.015, 1
  %exitcond.not = icmp eq i32 %inc, %p
  br i1 %exitcond.not, label %for.cond.cleanup4, label %for.body5

cleanup:
  ret void
}

; Only the threads of the second plane of the block multiply.
; CHECK: [poseidon] preprocess_one_plane_poseidon_body: reduction chain of 1 loop(s) is not a library-call runtime-shape product: the contraction runs only where a launch index equals 1, one plane of the index, which the library call does not place{{$}}
define ptx_kernel void @one_plane(ptr %A, ptr %B, ptr %C, i32 %m, i32 %n, i32 %p) #0 {
entry:
  %0 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %1 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %mul = mul nuw nsw i32 %0, %1
  %2 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %add = add nuw nsw i32 %mul, %2
  %cmp.not = icmp slt i32 %add, %n
  %3 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z()
  %cmp1.not = icmp eq i32 %3, 1
  %or.cond = and i1 %cmp1.not, %cmp.not
  br i1 %or.cond, label %if.end3, label %cleanup

if.end3:
  %4 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y()
  %cmp416 = icmp slt i32 %4, %m
  br i1 %cmp416, label %for.cond5.preheader.lr.ph, label %cleanup

for.cond5.preheader.lr.ph:
  %cmp613 = icmp sgt i32 %p, 0
  %mul11 = mul nuw nsw i32 %p, %add
  %mul17 = mul nsw i32 %m, %add
  %5 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y()
  br label %for.cond5.preheader

for.cond5.preheader:
  %i.017 = phi i32 [ %4, %for.cond5.preheader.lr.ph ], [ %add23, %for.cond.cleanup7 ]
  br i1 %cmp613, label %for.body8.lr.ph, label %for.cond.cleanup7

for.body8.lr.ph:
  %mul9 = mul nuw nsw i32 %i.017, %p
  br label %for.body8

for.cond.cleanup7:
  %s.0.lcssa = phi double [ 0.000000e+00, %for.cond5.preheader ], [ %add16, %for.body8 ]
  %add18 = add nsw i32 %i.017, %mul17
  %idxprom19 = sext i32 %add18 to i64
  %arrayidx20 = getelementptr inbounds [8 x i8], ptr %C, i64 %idxprom19
  %6 = load double, ptr %arrayidx20, align 8
  %add21 = fadd contract double %s.0.lcssa, %6
  store double %add21, ptr %arrayidx20, align 8
  %add23 = add nuw nsw i32 %i.017, %5
  %cmp4 = icmp slt i32 %add23, %m
  br i1 %cmp4, label %for.cond5.preheader, label %cleanup

for.body8:
  %k.015 = phi i32 [ 0, %for.body8.lr.ph ], [ %inc, %for.body8 ]
  %s.014 = phi double [ 0.000000e+00, %for.body8.lr.ph ], [ %add16, %for.body8 ]
  %add10 = add nuw nsw i32 %k.015, %mul9
  %idxprom = zext nneg i32 %add10 to i64
  %arrayidx = getelementptr inbounds nuw [8 x i8], ptr %A, i64 %idxprom
  %7 = load double, ptr %arrayidx, align 8
  %add12 = add nuw nsw i32 %k.015, %mul11
  %idxprom13 = zext nneg i32 %add12 to i64
  %arrayidx14 = getelementptr inbounds nuw [8 x i8], ptr %B, i64 %idxprom13
  %8 = load double, ptr %arrayidx14, align 8
  %mul15 = fmul contract double %7, %8
  %add16 = fadd contract double %s.014, %mul15
  %inc = add nuw nsw i32 %k.015, 1
  %exitcond.not = icmp eq i32 %inc, %p
  br i1 %exitcond.not, label %for.cond.cleanup7, label %for.body8

cleanup:
  ret void
}

; The columns have two bounds.
; CHECK: [poseidon] preprocess_second_bound_poseidon_body: reduction chain of 1 loop(s) is not a library-call runtime-shape product: two index sources share a launch axis{{$}}
define ptx_kernel void @second_bound(ptr %A, ptr %B, ptr %C, i32 %m, i32 %n, i32 %p, i32 %q) #0 {
entry:
  %0 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %1 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %mul = mul nuw nsw i32 %0, %1
  %2 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %add = add nuw nsw i32 %mul, %2
  %cmp.not = icmp slt i32 %add, %n
  %cmp1.not = icmp slt i32 %add, %q
  %or.cond = and i1 %cmp.not, %cmp1.not
  br i1 %or.cond, label %if.end3, label %cleanup

if.end3:
  %3 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y()
  %cmp417 = icmp slt i32 %3, %m
  br i1 %cmp417, label %for.cond5.preheader.lr.ph, label %cleanup

for.cond5.preheader.lr.ph:
  %cmp614 = icmp sgt i32 %p, 0
  %mul11 = mul nuw nsw i32 %p, %add
  %mul17 = mul nsw i32 %m, %add
  %4 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y()
  br label %for.cond5.preheader

for.cond5.preheader:
  %i.018 = phi i32 [ %3, %for.cond5.preheader.lr.ph ], [ %add23, %for.cond.cleanup7 ]
  br i1 %cmp614, label %for.body8.lr.ph, label %for.cond.cleanup7

for.body8.lr.ph:
  %mul9 = mul nuw nsw i32 %i.018, %p
  br label %for.body8

for.cond.cleanup7:
  %s.0.lcssa = phi double [ 0.000000e+00, %for.cond5.preheader ], [ %add16, %for.body8 ]
  %add18 = add nsw i32 %i.018, %mul17
  %idxprom19 = sext i32 %add18 to i64
  %arrayidx20 = getelementptr inbounds [8 x i8], ptr %C, i64 %idxprom19
  %5 = load double, ptr %arrayidx20, align 8
  %add21 = fadd contract double %s.0.lcssa, %5
  store double %add21, ptr %arrayidx20, align 8
  %add23 = add nuw nsw i32 %i.018, %4
  %cmp4 = icmp slt i32 %add23, %m
  br i1 %cmp4, label %for.cond5.preheader, label %cleanup

for.body8:
  %k.016 = phi i32 [ 0, %for.body8.lr.ph ], [ %inc, %for.body8 ]
  %s.015 = phi double [ 0.000000e+00, %for.body8.lr.ph ], [ %add16, %for.body8 ]
  %add10 = add nuw nsw i32 %k.016, %mul9
  %idxprom = zext nneg i32 %add10 to i64
  %arrayidx = getelementptr inbounds nuw [8 x i8], ptr %A, i64 %idxprom
  %6 = load double, ptr %arrayidx, align 8
  %add12 = add nuw nsw i32 %k.016, %mul11
  %idxprom13 = zext nneg i32 %add12 to i64
  %arrayidx14 = getelementptr inbounds nuw [8 x i8], ptr %B, i64 %idxprom13
  %7 = load double, ptr %arrayidx14, align 8
  %mul15 = fmul contract double %6, %7
  %add16 = fadd contract double %s.015, %mul15
  %inc = add nuw nsw i32 %k.016, 1
  %exitcond.not = icmp eq i32 %inc, %p
  br i1 %exitcond.not, label %for.cond.cleanup7, label %for.body8

cleanup:
  ret void
}

; Every block has a first plane, whose threads write the whole product.
; CHECK: [poseidon] wrote descriptor for first_plane: C=arg2 A=arg0 B=arg1 arg3xarg4xarg5 nm=12 (standalone){{$}}
define ptx_kernel void @first_plane(ptr %A, ptr %B, ptr %C, i32 %m, i32 %n, i32 %p) #0 {
entry:
  %0 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %1 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %mul = mul nuw nsw i32 %0, %1
  %2 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %add = add nuw nsw i32 %mul, %2
  %cmp.not = icmp slt i32 %add, %n
  %3 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z()
  %cmp1.not = icmp eq i32 %3, 0
  %or.cond = and i1 %cmp1.not, %cmp.not
  br i1 %or.cond, label %if.end3, label %cleanup

if.end3:
  %4 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y()
  %cmp416 = icmp slt i32 %4, %m
  br i1 %cmp416, label %for.cond5.preheader.lr.ph, label %cleanup

for.cond5.preheader.lr.ph:
  %cmp613 = icmp sgt i32 %p, 0
  %mul11 = mul nuw nsw i32 %p, %add
  %mul17 = mul nsw i32 %m, %add
  %5 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y()
  br label %for.cond5.preheader

for.cond5.preheader:
  %i.017 = phi i32 [ %4, %for.cond5.preheader.lr.ph ], [ %add23, %for.cond.cleanup7 ]
  br i1 %cmp613, label %for.body8.lr.ph, label %for.cond.cleanup7

for.body8.lr.ph:
  %mul9 = mul nuw nsw i32 %i.017, %p
  br label %for.body8

for.cond.cleanup7:
  %s.0.lcssa = phi double [ 0.000000e+00, %for.cond5.preheader ], [ %add16, %for.body8 ]
  %add18 = add nsw i32 %i.017, %mul17
  %idxprom19 = sext i32 %add18 to i64
  %arrayidx20 = getelementptr inbounds [8 x i8], ptr %C, i64 %idxprom19
  %6 = load double, ptr %arrayidx20, align 8
  %add21 = fadd contract double %s.0.lcssa, %6
  store double %add21, ptr %arrayidx20, align 8
  %add23 = add nuw nsw i32 %i.017, %5
  %cmp4 = icmp slt i32 %add23, %m
  br i1 %cmp4, label %for.cond5.preheader, label %cleanup

for.body8:
  %k.015 = phi i32 [ 0, %for.body8.lr.ph ], [ %inc, %for.body8 ]
  %s.014 = phi double [ 0.000000e+00, %for.body8.lr.ph ], [ %add16, %for.body8 ]
  %add10 = add nuw nsw i32 %k.015, %mul9
  %idxprom = zext nneg i32 %add10 to i64
  %arrayidx = getelementptr inbounds nuw [8 x i8], ptr %A, i64 %idxprom
  %7 = load double, ptr %arrayidx, align 8
  %add12 = add nuw nsw i32 %k.015, %mul11
  %idxprom13 = zext nneg i32 %add12 to i64
  %arrayidx14 = getelementptr inbounds nuw [8 x i8], ptr %B, i64 %idxprom13
  %8 = load double, ptr %arrayidx14, align 8
  %mul15 = fmul contract double %7, %8
  %add16 = fadd contract double %s.014, %mul15
  %inc = add nuw nsw i32 %k.015, 1
  %exitcond.not = icmp eq i32 %inc, %p
  br i1 %exitcond.not, label %for.cond.cleanup7, label %for.body8

cleanup:
  ret void
}

; The product itself is one.
; CHECK: [poseidon] wrote descriptor for product: C=arg2 A=arg0 B=arg1 arg3xarg4xarg5 nm=12 (standalone){{$}}
define ptx_kernel void @product(ptr %A, ptr %B, ptr %C, i32 %m, i32 %n, i32 %p) #0 {
entry:
  %0 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %1 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %mul = mul nuw nsw i32 %0, %1
  %2 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %add = add nuw nsw i32 %mul, %2
  %cmp.not = icmp slt i32 %add, %n
  br i1 %cmp.not, label %if.end, label %cleanup

if.end:
  %3 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y()
  %cmp116 = icmp slt i32 %3, %m
  br i1 %cmp116, label %for.cond2.preheader.lr.ph, label %cleanup

for.cond2.preheader.lr.ph:
  %cmp313 = icmp sgt i32 %p, 0
  %mul8 = mul nuw nsw i32 %p, %add
  %mul14 = mul nsw i32 %m, %add
  %4 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y()
  br label %for.cond2.preheader

for.cond2.preheader:
  %i.017 = phi i32 [ %3, %for.cond2.preheader.lr.ph ], [ %add20, %for.cond.cleanup4 ]
  br i1 %cmp313, label %for.body5.lr.ph, label %for.cond.cleanup4

for.body5.lr.ph:
  %mul6 = mul nuw nsw i32 %i.017, %p
  br label %for.body5

for.cond.cleanup4:
  %s.0.lcssa = phi double [ 0.000000e+00, %for.cond2.preheader ], [ %add13, %for.body5 ]
  %add15 = add nsw i32 %i.017, %mul14
  %idxprom16 = sext i32 %add15 to i64
  %arrayidx17 = getelementptr inbounds [8 x i8], ptr %C, i64 %idxprom16
  %5 = load double, ptr %arrayidx17, align 8
  %add18 = fadd contract double %s.0.lcssa, %5
  store double %add18, ptr %arrayidx17, align 8
  %add20 = add nuw nsw i32 %i.017, %4
  %cmp1 = icmp slt i32 %add20, %m
  br i1 %cmp1, label %for.cond2.preheader, label %cleanup

for.body5:
  %k.015 = phi i32 [ 0, %for.body5.lr.ph ], [ %inc, %for.body5 ]
  %s.014 = phi double [ 0.000000e+00, %for.body5.lr.ph ], [ %add13, %for.body5 ]
  %add7 = add nuw nsw i32 %k.015, %mul6
  %idxprom = zext nneg i32 %add7 to i64
  %arrayidx = getelementptr inbounds nuw [8 x i8], ptr %A, i64 %idxprom
  %6 = load double, ptr %arrayidx, align 8
  %add9 = add nuw nsw i32 %k.015, %mul8
  %idxprom10 = zext nneg i32 %add9 to i64
  %arrayidx11 = getelementptr inbounds nuw [8 x i8], ptr %B, i64 %idxprom10
  %7 = load double, ptr %arrayidx11, align 8
  %mul12 = fmul contract double %6, %7
  %add13 = fadd contract double %s.014, %mul12
  %inc = add nuw nsw i32 %k.015, 1
  %exitcond.not = icmp eq i32 %inc, %p
  br i1 %exitcond.not, label %for.cond.cleanup4, label %for.body5

cleanup:
  ret void
}

declare i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.ntid.y()
declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.tid.y()
declare i32 @llvm.nvvm.read.ptx.sreg.tid.z()

attributes #0 = { "target-cpu"="sm_120" }
