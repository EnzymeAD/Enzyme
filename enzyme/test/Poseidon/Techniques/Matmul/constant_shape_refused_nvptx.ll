; DEFINE: %{opt} = %opt %newLoadEnzyme -passes="poseidon,poseidon-finalize" -poseidon-profile-use=%t/prof \
; DEFINE:   -poseidon-enable-algebraic=false -poseidon-enable-precision=false -poseidon-enable-matmul \
; DEFINE:   -poseidon-cost-model=%cost_models/cm_sm_120_synthetic_library.csv -poseidon-print -disable-output
; DEFINE: %{p} = %t/prof
; RUN: rm -rf %t && split-file %s %t && mkdir %{p}
; RUN: tee %{p}/masked.fpprofile %{p}/both_axes.fpprofile %{p}/diagonal.fpprofile %{p}/two_columns.fpprofile %{p}/skipped.fpprofile \
; RUN:   %{p}/every_block.fpprofile %{p}/other_block.fpprofile %{p}/window.fpprofile %{p}/wide_fused.fpprofile \
; RUN:   %{p}/zeroed.fpprofile %{p}/prepared.fpprofile %{p}/early_use.fpprofile %{p}/in_place.fpprofile %{p}/copied.fpprofile %{p}/product.fpprofile \
; RUN:   < %S/../../Inputs/matmul_site_profile/matmul_body.fpprofile > /dev/null
; RUN: sed 's/^CanonicalHash = .*/CanonicalHash = 986b1c7d00a84c52/' %{p}/product.fpprofile > %{p}/negated.fpprofile
; RUN: sed 's/^CanonicalHash = .*/CanonicalHash = 02e8f2ad97cbe5e2/' %{p}/product.fpprofile > %{p}/own_matrix.fpprofile
; RUN: sed 's/^CanonicalHash = .*/CanonicalHash = 78a05218533fd155/' %{p}/product.fpprofile > %{p}/other_sum.fpprofile
; RUN: %{opt} %t/no_product.ll -poseidon-tau=1e-12 -poseidon-cache=%t/lib 2>&1 | FileCheck --check-prefixes=CHECK,LIB --implicit-check-not='wrote descriptor' %s
; RUN: %{opt} %t/no_product.ll -poseidon-tau=1e-6 -poseidon-matmul-library-calls=false -poseidon-cache=%t/raise 2>&1 | FileCheck --implicit-check-not='Applying solution for matmul' %s
; RUN: %{opt} %t/block_product.ll -poseidon-tau=1e-12 -poseidon-cache=%t/lib 2>&1 | FileCheck --check-prefix=LIBRARY --implicit-check-not='wrote descriptor' %s

; Constant-trip reductions that look like the product C = A * B and compute
; something else: neither realization takes their place. The profile is that of
; Inputs/matmul_site_profile, whose hash is that of any body with one
; multiply-add of an element of A and one of B. The kernels are launched in 16 x
; 16 blocks, and k is the iteration of the reduction.

;--- no_product.ll
target datalayout = "e-p6:32:32-i64:64-i128:128-i256:256-v16:16-v32:32-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

@.str = private unnamed_addr constant [18 x i8] c"poseidon_optimize\00", section "llvm.metadata"
@.str1 = private unnamed_addr constant [32 x i8] c"constant_shape_refused_nvptx.cu\00", section "llvm.metadata"
@llvm.global.annotations = appending global [7 x { ptr, ptr, ptr, i32, ptr }] [
  { ptr, ptr, ptr, i32, ptr } { ptr @masked, ptr @.str, ptr @.str1, i32 1, ptr null },
  { ptr, ptr, ptr, i32, ptr } { ptr @negated, ptr @.str, ptr @.str1, i32 2, ptr null },
  { ptr, ptr, ptr, i32, ptr } { ptr @both_axes, ptr @.str, ptr @.str1, i32 3, ptr null },
  { ptr, ptr, ptr, i32, ptr } { ptr @own_matrix, ptr @.str, ptr @.str1, i32 4, ptr null },
  { ptr, ptr, ptr, i32, ptr } { ptr @diagonal, ptr @.str, ptr @.str1, i32 5, ptr null },
  { ptr, ptr, ptr, i32, ptr } { ptr @two_columns, ptr @.str, ptr @.str1, i32 6, ptr null },
  { ptr, ptr, ptr, i32, ptr } { ptr @skipped, ptr @.str, ptr @.str1, i32 7, ptr null }
], section "llvm.metadata"

; The product repeats A's first eight rows.
; CHECK: [poseidon] reject loop in preprocess_masked_poseidon_body: A's address is not a row of a matrix: it depends on the thread or the iteration in a way that is no sum of multiples of indices
define ptx_kernel void @masked(ptr %A, ptr %B, ptr %C) #0 {
entry:
  %0 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y()
  %1 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %and = shl nuw nsw i32 %0, 4
  %mul = and i32 %and, 112
  br label %for.body

for.cond.cleanup:
  %add8 = add nuw nsw i32 %and, %1
  %idxprom9 = zext nneg i32 %add8 to i64
  %arrayidx10 = getelementptr inbounds nuw [8 x i8], ptr %C, i64 %idxprom9
  store double %add6, ptr %arrayidx10, align 8
  ret void

for.body:
  %k.08 = phi i32 [ 0, %entry ], [ %inc, %for.body ]
  %s.07 = phi double [ 0.000000e+00, %entry ], [ %add6, %for.body ]
  %add = or disjoint i32 %k.08, %mul
  %idxprom = zext nneg i32 %add to i64
  %arrayidx = getelementptr inbounds nuw [8 x i8], ptr %A, i64 %idxprom
  %2 = load double, ptr %arrayidx, align 8
  %mul1 = shl nuw nsw i32 %k.08, 4
  %add2 = add nuw nsw i32 %mul1, %1
  %idxprom3 = zext nneg i32 %add2 to i64
  %arrayidx4 = getelementptr inbounds nuw [8 x i8], ptr %B, i64 %idxprom3
  %3 = load double, ptr %arrayidx4, align 8
  %mul5 = fmul contract double %2, %3
  %add6 = fadd contract double %s.07, %mul5
  %inc = add nuw nsw i32 %k.08, 1
  %exitcond.not = icmp eq i32 %inc, 16
  br i1 %exitcond.not, label %for.cond.cleanup, label %for.body
}

; A's rows run backwards.
; CHECK: [poseidon] reject loop in preprocess_negated_poseidon_body: A's address is not a row of a matrix: it does not step by a positive constant per thread
define ptx_kernel void @negated(ptr %A, ptr %B, ptr %C) #0 {
entry:
  %0 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y()
  %1 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %2 = shl nuw nsw i32 %0, 4
  br label %for.body

for.cond.cleanup:
  %add8 = add nuw nsw i32 %2, %1
  %idxprom9 = zext nneg i32 %add8 to i64
  %arrayidx10 = getelementptr inbounds nuw [8 x i8], ptr %C, i64 %idxprom9
  store double %add6, ptr %arrayidx10, align 8
  ret void

for.body:
  %k.08 = phi i32 [ 0, %entry ], [ %inc, %for.body ]
  %s.07 = phi double [ 0.000000e+00, %entry ], [ %add6, %for.body ]
  %reass.sub = sub nsw i32 %k.08, %2
  %3 = sext i32 %reass.sub to i64
  %4 = getelementptr [8 x i8], ptr %A, i64 %3
  %arrayidx = getelementptr i8, ptr %4, i64 1920
  %5 = load double, ptr %arrayidx, align 8
  %mul1 = shl nuw nsw i32 %k.08, 4
  %add2 = add nuw nsw i32 %mul1, %1
  %idxprom3 = zext nneg i32 %add2 to i64
  %arrayidx4 = getelementptr inbounds nuw [8 x i8], ptr %B, i64 %idxprom3
  %6 = load double, ptr %arrayidx4, align 8
  %mul5 = fmul contract double %5, %6
  %add6 = fadd contract double %s.07, %mul5
  %inc = add nuw nsw i32 %k.08, 1
  %exitcond.not = icmp eq i32 %inc, 16
  br i1 %exitcond.not, label %for.cond.cleanup, label %for.body
}

; A's element depends on the column too.
; CHECK: [poseidon] reject loop in preprocess_both_axes_poseidon_body: A's address is not a row of a matrix: it does not step by a positive constant per thread
define ptx_kernel void @both_axes(ptr %As, ptr %B, ptr %C, i32 %n) #0 {
entry:
  %0 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y()
  %1 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %conv = zext nneg i32 %1 to i64
  %conv1 = sext i32 %n to i64
  %mul = mul nsw i64 %conv1, %conv
  %add.ptr = getelementptr inbounds [8 x i8], ptr %As, i64 %mul
  %mul2 = shl nuw nsw i32 %0, 4
  %idx.ext = zext nneg i32 %mul2 to i64
  %add.ptr3 = getelementptr inbounds nuw [8 x i8], ptr %add.ptr, i64 %idx.ext
  br label %for.body

for.cond.cleanup:
  %add10 = add nuw nsw i32 %mul2, %1
  %idxprom11 = zext nneg i32 %add10 to i64
  %arrayidx12 = getelementptr inbounds nuw [8 x i8], ptr %C, i64 %idxprom11
  store double %add8, ptr %arrayidx12, align 8
  ret void

for.body:
  %k.09 = phi i32 [ 0, %entry ], [ %inc, %for.body ]
  %s.08 = phi double [ 0.000000e+00, %entry ], [ %add8, %for.body ]
  %idxprom = zext nneg i32 %k.09 to i64
  %arrayidx = getelementptr inbounds nuw [8 x i8], ptr %add.ptr3, i64 %idxprom
  %2 = load double, ptr %arrayidx, align 8
  %mul4 = shl nuw nsw i32 %k.09, 4
  %add = add nuw nsw i32 %mul4, %1
  %idxprom5 = zext nneg i32 %add to i64
  %arrayidx6 = getelementptr inbounds nuw [8 x i8], ptr %B, i64 %idxprom5
  %3 = load double, ptr %arrayidx6, align 8
  %mul7 = fmul contract double %2, %3
  %add8 = fadd contract double %s.08, %mul7
  %inc = add nuw nsw i32 %k.09, 1
  %exitcond.not = icmp eq i32 %inc, 16
  br i1 %exitcond.not, label %for.cond.cleanup, label %for.body
}

; Each column of threads has an A of its own.
; CHECK: [poseidon] reject loop in preprocess_own_matrix_poseidon_body: A's address is not a row of a matrix: it depends on the thread or the iteration in a way that is no sum of multiples of indices
define ptx_kernel void @own_matrix(ptr %As, ptr %B, ptr %C) #0 {
entry:
  %0 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y()
  %1 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %idxprom = zext nneg i32 %1 to i64
  %arrayidx = getelementptr inbounds nuw [8 x i8], ptr %As, i64 %idxprom
  %2 = load ptr, ptr %arrayidx, align 8
  %mul = shl nuw nsw i32 %0, 4
  br label %for.body

for.cond.cleanup:
  %add10 = add nuw nsw i32 %mul, %1
  %idxprom11 = zext nneg i32 %add10 to i64
  %arrayidx12 = getelementptr inbounds nuw [8 x i8], ptr %C, i64 %idxprom11
  store double %add8, ptr %arrayidx12, align 8
  ret void

for.body:
  %k.09 = phi i32 [ 0, %entry ], [ %inc, %for.body ]
  %s.08 = phi double [ 0.000000e+00, %entry ], [ %add8, %for.body ]
  %add = add nuw nsw i32 %k.09, %mul
  %idxprom1 = zext nneg i32 %add to i64
  %arrayidx2 = getelementptr inbounds nuw [8 x i8], ptr %2, i64 %idxprom1
  %3 = load double, ptr %arrayidx2, align 8
  %mul3 = shl nuw nsw i32 %k.09, 4
  %add4 = add nuw nsw i32 %mul3, %1
  %idxprom5 = zext nneg i32 %add4 to i64
  %arrayidx6 = getelementptr inbounds nuw [8 x i8], ptr %B, i64 %idxprom5
  %4 = load double, ptr %arrayidx6, align 8
  %mul7 = fmul contract double %3, %4
  %add8 = fadd contract double %s.08, %mul7
  %inc = add nuw nsw i32 %k.09, 1
  %exitcond.not = icmp eq i32 %inc, 16
  br i1 %exitcond.not, label %for.cond.cleanup, label %for.body
}

; Each thread computes one element of the diagonal of A * B^T.
; CHECK: [poseidon] reject loop in preprocess_diagonal_poseidon_body: A's row and B's column run along one thread axis
define ptx_kernel void @diagonal(ptr %A, ptr %B, ptr %C) #0 {
entry:
  %0 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %mul = shl nuw nsw i32 %0, 4
  br label %for.body

for.cond.cleanup:
  %idxprom7 = zext nneg i32 %0 to i64
  %arrayidx8 = getelementptr inbounds nuw [8 x i8], ptr %C, i64 %idxprom7
  store double %add6, ptr %arrayidx8, align 8
  ret void

for.body:
  %k.08 = phi i32 [ 0, %entry ], [ %inc, %for.body ]
  %s.07 = phi double [ 0.000000e+00, %entry ], [ %add6, %for.body ]
  %add = add nuw nsw i32 %k.08, %mul
  %idxprom = zext nneg i32 %add to i64
  %arrayidx = getelementptr inbounds nuw [8 x i8], ptr %A, i64 %idxprom
  %1 = load double, ptr %arrayidx, align 8
  %arrayidx4 = getelementptr inbounds nuw [8 x i8], ptr %B, i64 %idxprom
  %2 = load double, ptr %arrayidx4, align 8
  %mul5 = fmul contract double %1, %2
  %add6 = fadd contract double %s.07, %mul5
  %inc = add nuw nsw i32 %k.08, 1
  %exitcond.not = icmp eq i32 %inc, 16
  br i1 %exitcond.not, label %for.cond.cleanup, label %for.body
}

; CHECK: [poseidon] reject loop in preprocess_two_columns_poseidon_body: B is K-strided but its column step is not one element
define ptx_kernel void @two_columns(ptr %A, ptr %B, ptr %C) #0 {
entry:
  %0 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y()
  %1 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %mul = shl nuw nsw i32 %0, 4
  %mul2 = shl nuw nsw i32 %1, 1
  br label %for.body

for.cond.cleanup:
  %add9 = add nuw nsw i32 %mul, %1
  %idxprom10 = zext nneg i32 %add9 to i64
  %arrayidx11 = getelementptr inbounds nuw [8 x i8], ptr %C, i64 %idxprom10
  store double %add7, ptr %arrayidx11, align 8
  ret void

for.body:
  %k.08 = phi i32 [ 0, %entry ], [ %inc, %for.body ]
  %s.07 = phi double [ 0.000000e+00, %entry ], [ %add7, %for.body ]
  %add = add nuw nsw i32 %k.08, %mul
  %idxprom = zext nneg i32 %add to i64
  %arrayidx = getelementptr inbounds nuw [8 x i8], ptr %A, i64 %idxprom
  %2 = load double, ptr %arrayidx, align 8
  %mul1 = shl nuw nsw i32 %k.08, 5
  %add3 = add nuw nsw i32 %mul1, %mul2
  %idxprom4 = zext nneg i32 %add3 to i64
  %arrayidx5 = getelementptr inbounds nuw [8 x i8], ptr %B, i64 %idxprom4
  %3 = load double, ptr %arrayidx5, align 8
  %mul6 = fmul contract double %2, %3
  %add7 = fadd contract double %s.07, %mul6
  %inc = add nuw nsw i32 %k.08, 1
  %exitcond.not = icmp eq i32 %inc, 16
  br i1 %exitcond.not, label %for.cond.cleanup, label %for.body
}

; Some threads leave out elements.
; CHECK: [poseidon] preprocess_skipped_poseidon_body: not every thread of the block reaches the reduction loop once, so it has no in-kernel raise
; LIB: [poseidon] preprocess_skipped_poseidon_body: a condition gating the GEMM store is not a thread-index bound
define ptx_kernel void @skipped(ptr %A, ptr %B, ptr %C, ptr %X) #0 {
entry:
  %0 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y()
  %1 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %cmp = icmp samesign ugt i32 %0, 5
  br i1 %cmp, label %if.then, label %if.end3

if.then:
  %idxprom = zext nneg i32 %1 to i64
  %arrayidx = getelementptr inbounds nuw [8 x i8], ptr %X, i64 %idxprom
  %2 = load double, ptr %arrayidx, align 8
  %cmp1 = fcmp contract ogt double %2, 0.000000e+00
  br i1 %cmp1, label %cleanup, label %if.end3

if.end3:
  %mul = shl nuw nsw i32 %0, 4
  br label %for.body

for.cond.cleanup:
  %add14 = add nuw nsw i32 %mul, %1
  %idxprom15 = zext nneg i32 %add14 to i64
  %arrayidx16 = getelementptr inbounds nuw [8 x i8], ptr %C, i64 %idxprom15
  store double %add12, ptr %arrayidx16, align 8
  br label %cleanup

for.body:
  %k.010 = phi i32 [ 0, %if.end3 ], [ %inc, %for.body ]
  %s.09 = phi double [ 0.000000e+00, %if.end3 ], [ %add12, %for.body ]
  %add = add nuw nsw i32 %k.010, %mul
  %idxprom5 = zext nneg i32 %add to i64
  %arrayidx6 = getelementptr inbounds nuw [8 x i8], ptr %A, i64 %idxprom5
  %3 = load double, ptr %arrayidx6, align 8
  %mul7 = shl nuw nsw i32 %k.010, 4
  %add8 = add nuw nsw i32 %mul7, %1
  %idxprom9 = zext nneg i32 %add8 to i64
  %arrayidx10 = getelementptr inbounds nuw [8 x i8], ptr %B, i64 %idxprom9
  %4 = load double, ptr %arrayidx10, align 8
  %mul11 = fmul contract double %3, %4
  %add12 = fadd contract double %s.09, %mul11
  %inc = add nuw nsw i32 %k.010, 1
  %exitcond.not = icmp eq i32 %inc, 16
  br i1 %exitcond.not, label %for.cond.cleanup, label %for.body

cleanup:
  ret void
}

declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.tid.y()

attributes #0 = { "target-cpu"="sm_120" }

;--- block_product.ll
; The rows below are products in each block, and no product across the blocks
; of the launch, which is what a library call computes.

target datalayout = "e-p6:32:32-i64:64-i128:128-i256:256-v16:16-v32:32-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

@.str = private unnamed_addr constant [18 x i8] c"poseidon_optimize\00", section "llvm.metadata"
@.str1 = private unnamed_addr constant [32 x i8] c"constant_shape_refused_nvptx.cu\00", section "llvm.metadata"
@llvm.global.annotations = appending global [11 x { ptr, ptr, ptr, i32, ptr }] [
  { ptr, ptr, ptr, i32, ptr } { ptr @every_block, ptr @.str, ptr @.str1, i32 1, ptr null },
  { ptr, ptr, ptr, i32, ptr } { ptr @other_block, ptr @.str, ptr @.str1, i32 2, ptr null },
  { ptr, ptr, ptr, i32, ptr } { ptr @window, ptr @.str, ptr @.str1, i32 3, ptr null },
  { ptr, ptr, ptr, i32, ptr } { ptr @wide_fused, ptr @.str, ptr @.str1, i32 4, ptr null },
  { ptr, ptr, ptr, i32, ptr } { ptr @zeroed, ptr @.str, ptr @.str1, i32 5, ptr null },
  { ptr, ptr, ptr, i32, ptr } { ptr @prepared, ptr @.str, ptr @.str1, i32 6, ptr null },
  { ptr, ptr, ptr, i32, ptr } { ptr @other_sum, ptr @.str, ptr @.str1, i32 7, ptr null },
  { ptr, ptr, ptr, i32, ptr } { ptr @early_use, ptr @.str, ptr @.str1, i32 8, ptr null },
  { ptr, ptr, ptr, i32, ptr } { ptr @in_place, ptr @.str, ptr @.str1, i32 9, ptr null },
  { ptr, ptr, ptr, i32, ptr } { ptr @copied, ptr @.str, ptr @.str1, i32 10, ptr null },
  { ptr, ptr, ptr, i32, ptr } { ptr @product, ptr @.str, ptr @.str1, i32 11, ptr null }
], section "llvm.metadata"

declare i32 @llvm.nvvm.read.ptx.sreg.tid.y()

declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()

; Every block multiplies the same rows of A.
; LIBRARY: [poseidon] preprocess_every_block_poseidon_body: the blocks of the launch do not continue the rows and columns of A, B and C alike
define ptx_kernel void @every_block(ptr %A, ptr %B, ptr %C) #0 {
entry:
  %0 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y()
  %1 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %2 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %mul1 = mul nuw nsw i32 %1, %2
  %3 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %add2 = add nuw nsw i32 %mul1, %3
  %mul3 = shl nuw nsw i32 %0, 4
  br label %for.body

for.cond.cleanup:
  %4 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.y()
  %5 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y()
  %mul = mul nuw nsw i32 %4, %5
  %add = add nuw nsw i32 %mul, %0
  %mul11 = shl nuw nsw i32 %add, 4
  %add12 = add nuw nsw i32 %mul11, %add2
  %idxprom13 = zext nneg i32 %add12 to i64
  %arrayidx14 = getelementptr inbounds nuw [8 x i8], ptr %C, i64 %idxprom13
  store double %add10, ptr %arrayidx14, align 8
  ret void

for.body:
  %k.07 = phi i32 [ 0, %entry ], [ %inc, %for.body ]
  %s.06 = phi double [ 0.000000e+00, %entry ], [ %add10, %for.body ]
  %add4 = add nuw nsw i32 %k.07, %mul3
  %idxprom = zext nneg i32 %add4 to i64
  %arrayidx = getelementptr inbounds nuw [8 x i8], ptr %A, i64 %idxprom
  %6 = load double, ptr %arrayidx, align 8
  %mul5 = shl nuw nsw i32 %k.07, 4
  %add6 = add nuw nsw i32 %mul5, %add2
  %idxprom7 = zext nneg i32 %add6 to i64
  %arrayidx8 = getelementptr inbounds nuw [8 x i8], ptr %B, i64 %idxprom7
  %7 = load double, ptr %arrayidx8, align 8
  %mul9 = fmul contract double %6, %7
  %add10 = fadd contract double %s.06, %mul9
  %inc = add nuw nsw i32 %k.07, 1
  %exitcond.not = icmp eq i32 %inc, 16
  br i1 %exitcond.not, label %for.cond.cleanup, label %for.body
}

; The blocks take every other tile of A's rows.
; LIBRARY: [poseidon] preprocess_other_block_poseidon_body: an operand of the product does not start where its pointer parameter points
define ptx_kernel void @other_block(ptr %A, ptr %B, ptr %C) #0 {
entry:
  %0 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.y()
  %1 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y()
  %2 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y()
  %3 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %4 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %mul1 = mul nuw nsw i32 %3, %4
  %5 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %add2 = add nuw nsw i32 %mul1, %5
  %mul3 = shl nuw nsw i32 %0, 1
  %mul4 = mul nuw nsw i32 %mul3, %1
  %add5 = add nuw nsw i32 %mul4, %2
  %mul6 = shl nuw nsw i32 %add5, 4
  br label %for.body

for.cond.cleanup:
  %mul = mul nuw nsw i32 %0, %1
  %add = add nuw nsw i32 %mul, %2
  %mul14 = shl nuw nsw i32 %add, 4
  %add15 = add nuw nsw i32 %mul14, %add2
  %idxprom16 = zext nneg i32 %add15 to i64
  %arrayidx17 = getelementptr inbounds nuw [8 x i8], ptr %C, i64 %idxprom16
  store double %add13, ptr %arrayidx17, align 8
  ret void

for.body:
  %k.07 = phi i32 [ 0, %entry ], [ %inc, %for.body ]
  %s.06 = phi double [ 0.000000e+00, %entry ], [ %add13, %for.body ]
  %add7 = add nuw nsw i32 %k.07, %mul6
  %idxprom = zext nneg i32 %add7 to i64
  %arrayidx = getelementptr inbounds nuw [8 x i8], ptr %A, i64 %idxprom
  %6 = load double, ptr %arrayidx, align 8
  %mul8 = shl nuw nsw i32 %k.07, 4
  %add9 = add nuw nsw i32 %mul8, %add2
  %idxprom10 = zext nneg i32 %add9 to i64
  %arrayidx11 = getelementptr inbounds nuw [8 x i8], ptr %B, i64 %idxprom10
  %7 = load double, ptr %arrayidx11, align 8
  %mul12 = fmul contract double %6, %7
  %add13 = fadd contract double %s.06, %mul12
  %inc = add nuw nsw i32 %k.07, 1
  %exitcond.not = icmp eq i32 %inc, 16
  br i1 %exitcond.not, label %for.cond.cleanup, label %for.body
}

; A leading dimension the library stops the program at.
; LIBRARY: [poseidon] preprocess_window_poseidon_body: the leading dimension 1 of A is below the 16 elements of the reduction it spans
define ptx_kernel void @window(ptr %A, ptr %B, ptr %C) #0 {
entry:
  %0 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.y()
  %1 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y()
  %mul = mul nuw nsw i32 %0, %1
  %2 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y()
  %add = add nuw nsw i32 %mul, %2
  %3 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %4 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %mul1 = mul nuw nsw i32 %3, %4
  %5 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %add2 = add nuw nsw i32 %mul1, %5
  br label %for.body

for.cond.cleanup:
  %mul10 = shl nuw nsw i32 %add, 4
  %add11 = add nuw nsw i32 %mul10, %add2
  %idxprom12 = zext nneg i32 %add11 to i64
  %arrayidx13 = getelementptr inbounds nuw [8 x i8], ptr %C, i64 %idxprom12
  store double %add9, ptr %arrayidx13, align 8
  ret void

for.body:
  %k.08 = phi i32 [ 0, %entry ], [ %inc, %for.body ]
  %s.07 = phi double [ 0.000000e+00, %entry ], [ %add9, %for.body ]
  %add3 = add nuw nsw i32 %k.08, %add
  %idxprom = zext nneg i32 %add3 to i64
  %arrayidx = getelementptr inbounds nuw [8 x i8], ptr %A, i64 %idxprom
  %6 = load double, ptr %arrayidx, align 8
  %mul4 = shl nuw nsw i32 %k.08, 4
  %add5 = add nuw nsw i32 %mul4, %add2
  %idxprom6 = zext nneg i32 %add5 to i64
  %arrayidx7 = getelementptr inbounds nuw [8 x i8], ptr %B, i64 %idxprom6
  %7 = load double, ptr %arrayidx7, align 8
  %mul8 = fmul contract double %6, %7
  %add9 = fadd contract double %s.07, %mul8
  %inc = add nuw nsw i32 %k.08, 1
  %exitcond.not = icmp eq i32 %inc, 16
  br i1 %exitcond.not, label %for.cond.cleanup, label %for.body
}

; A grid of more than 16 columns reads the next row of B, and its kernel is
; needed for D.
; LIBRARY: [poseidon] preprocess_wide_fused_poseidon_body: a launch may have more columns than a row of B has elements, and the kernel that does the body's other work cannot run in place of the library call
define ptx_kernel void @wide_fused(ptr %A, ptr %B, ptr %C, ptr %D) #0 {
entry:
  %0 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.y()
  %1 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y()
  %mul = mul nuw nsw i32 %0, %1
  %2 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y()
  %add = add nuw nsw i32 %mul, %2
  %3 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %4 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %mul1 = mul nuw nsw i32 %3, %4
  %5 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %add2 = add nuw nsw i32 %mul1, %5
  %mul3 = shl nuw nsw i32 %add, 4
  br label %for.body

for.cond.cleanup:
  %mul11 = shl nuw nsw i32 %add2, 4
  %add12 = add nuw nsw i32 %mul11, %add
  %idxprom13 = zext nneg i32 %add12 to i64
  %arrayidx14 = getelementptr inbounds nuw [8 x i8], ptr %C, i64 %idxprom13
  store double %add10, ptr %arrayidx14, align 8
  %arrayidx18 = getelementptr inbounds nuw [8 x i8], ptr %D, i64 %idxprom13
  store double %add10, ptr %arrayidx18, align 8
  ret void

for.body:
  %k.011 = phi i32 [ 0, %entry ], [ %inc, %for.body ]
  %s.010 = phi double [ 0.000000e+00, %entry ], [ %add10, %for.body ]
  %add4 = add nuw nsw i32 %k.011, %mul3
  %idxprom = zext nneg i32 %add4 to i64
  %arrayidx = getelementptr inbounds nuw [8 x i8], ptr %A, i64 %idxprom
  %6 = load double, ptr %arrayidx, align 8
  %mul5 = shl nuw nsw i32 %k.011, 4
  %add6 = add nuw nsw i32 %mul5, %add2
  %idxprom7 = zext nneg i32 %add6 to i64
  %arrayidx8 = getelementptr inbounds nuw [8 x i8], ptr %B, i64 %idxprom7
  %7 = load double, ptr %arrayidx8, align 8
  %mul9 = fmul contract double %6, %7
  %add10 = fadd contract double %s.010, %mul9
  %inc = add nuw nsw i32 %k.011, 1
  %exitcond.not = icmp eq i32 %inc, 16
  br i1 %exitcond.not, label %for.cond.cleanup, label %for.body
}

; The kernel of a body with other work runs after the library call, where the
; zeros would replace the product.
; LIBRARY: [poseidon] preprocess_zeroed_poseidon_body: before it stores the product, the body may read C or write A, B or C, and the library call comes before all of the body's other work
define ptx_kernel void @zeroed(ptr %A, ptr %B, ptr %C) #0 {
entry:
  %0 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.y()
  %1 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y()
  %mul = mul nuw nsw i32 %0, %1
  %2 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y()
  %add = add nuw nsw i32 %mul, %2
  %3 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %4 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %mul1 = mul nuw nsw i32 %3, %4
  %5 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %add2 = add nuw nsw i32 %mul1, %5
  %mul3 = shl nuw nsw i32 %add, 4
  %add4 = add nuw nsw i32 %mul3, %add2
  %idxprom = zext nneg i32 %add4 to i64
  %arrayidx = getelementptr inbounds nuw [8 x i8], ptr %C, i64 %idxprom
  store double 0.000000e+00, ptr %arrayidx, align 8
  br label %for.body

for.cond.cleanup:
  store double %add14, ptr %arrayidx, align 8
  ret void

for.body:
  %k.011 = phi i32 [ 0, %entry ], [ %inc, %for.body ]
  %s.010 = phi double [ 0.000000e+00, %entry ], [ %add14, %for.body ]
  %add6 = or disjoint i32 %k.011, %mul3
  %idxprom7 = zext nneg i32 %add6 to i64
  %arrayidx8 = getelementptr inbounds nuw [8 x i8], ptr %A, i64 %idxprom7
  %6 = load double, ptr %arrayidx8, align 8
  %mul9 = shl nuw nsw i32 %k.011, 4
  %add10 = add nuw nsw i32 %mul9, %add2
  %idxprom11 = zext nneg i32 %add10 to i64
  %arrayidx12 = getelementptr inbounds nuw [8 x i8], ptr %B, i64 %idxprom11
  %7 = load double, ptr %arrayidx12, align 8
  %mul13 = fmul contract double %6, %7
  %add14 = fadd contract double %s.010, %mul13
  %inc = add nuw nsw i32 %k.011, 1
  %exitcond.not = icmp eq i32 %inc, 16
  br i1 %exitcond.not, label %for.cond.cleanup, label %for.body
}

; The call would multiply the A of before the launch.
; LIBRARY: [poseidon] preprocess_prepared_poseidon_body: before it stores the product, the body may read C or write A, B or C, and the library call comes before all of the body's other work
define ptx_kernel void @prepared(ptr %A, ptr %B, ptr %C, ptr %X) #0 {
entry:
  %0 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y()
  %1 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %mul = shl nuw nsw i32 %0, 4
  %add = add nuw nsw i32 %mul, %1
  %idxprom = zext nneg i32 %add to i64
  %arrayidx = getelementptr inbounds nuw [8 x i8], ptr %X, i64 %idxprom
  %2 = load double, ptr %arrayidx, align 8
  %arrayidx4 = getelementptr inbounds nuw [8 x i8], ptr %A, i64 %idxprom
  store double %2, ptr %arrayidx4, align 8
  call void @llvm.nvvm.barrier.cta.sync.aligned.all(i32 0)
  br label %for.body

for.cond.cleanup:
  %arrayidx18 = getelementptr inbounds nuw [8 x i8], ptr %C, i64 %idxprom
  store double %add14, ptr %arrayidx18, align 8
  ret void

for.body:
  %k.013 = phi i32 [ 0, %entry ], [ %inc, %for.body ]
  %s.012 = phi double [ 0.000000e+00, %entry ], [ %add14, %for.body ]
  %add6 = or disjoint i32 %k.013, %mul
  %idxprom7 = zext nneg i32 %add6 to i64
  %arrayidx8 = getelementptr inbounds nuw [8 x i8], ptr %A, i64 %idxprom7
  %3 = load double, ptr %arrayidx8, align 8
  %mul9 = shl nuw nsw i32 %k.013, 4
  %add10 = add nuw nsw i32 %mul9, %1
  %idxprom11 = zext nneg i32 %add10 to i64
  %arrayidx12 = getelementptr inbounds nuw [8 x i8], ptr %B, i64 %idxprom11
  %4 = load double, ptr %arrayidx12, align 8
  %mul13 = fmul contract double %3, %4
  %add14 = fadd contract double %s.012, %mul13
  %inc = add nuw nsw i32 %k.013, 1
  %exitcond.not = icmp eq i32 %inc, 16
  br i1 %exitcond.not, label %for.cond.cleanup, label %for.body
}

; C gets the sum of A's row, and the product is only added up in D.
; LIBRARY: [poseidon] preprocess_other_sum_poseidon_body: no store writes the product itself through a pointer parameter
define ptx_kernel void @other_sum(ptr %A, ptr %B, ptr %C, ptr %D) #0 {
entry:
  %0 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.y()
  %1 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y()
  %mul = mul nuw nsw i32 %0, %1
  %2 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y()
  %add = add nuw nsw i32 %mul, %2
  %3 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %4 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %mul1 = mul nuw nsw i32 %3, %4
  %5 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %add2 = add nuw nsw i32 %mul1, %5
  %mul3 = shl nuw nsw i32 %add, 4
  br label %for.body

for.cond.cleanup:
  %6 = atomicrmw fadd ptr %D, double %add10 monotonic, align 8
  %add17 = add nuw nsw i32 %mul3, %add2
  %idxprom18 = zext nneg i32 %add17 to i64
  %arrayidx19 = getelementptr inbounds nuw [8 x i8], ptr %C, i64 %idxprom18
  store double %add15, ptr %arrayidx19, align 8
  ret void

for.body:
  %k.013 = phi i32 [ 0, %entry ], [ %inc, %for.body ]
  %s.012 = phi double [ 0.000000e+00, %entry ], [ %add10, %for.body ]
  %sum.011 = phi double [ 0.000000e+00, %entry ], [ %add15, %for.body ]
  %add4 = add nuw nsw i32 %k.013, %mul3
  %idxprom = zext nneg i32 %add4 to i64
  %arrayidx = getelementptr inbounds nuw [8 x i8], ptr %A, i64 %idxprom
  %7 = load double, ptr %arrayidx, align 8
  %mul5 = shl nuw nsw i32 %k.013, 4
  %add6 = add nuw nsw i32 %mul5, %add2
  %idxprom7 = zext nneg i32 %add6 to i64
  %arrayidx8 = getelementptr inbounds nuw [8 x i8], ptr %B, i64 %idxprom7
  %8 = load double, ptr %arrayidx8, align 8
  %mul9 = fmul contract double %7, %8
  %add10 = fadd contract double %s.012, %mul9
  %add15 = fadd contract double %sum.011, %7
  %inc = add nuw nsw i32 %k.013, 1
  %exitcond.not = icmp eq i32 %inc, 16
  br i1 %exitcond.not, label %for.cond.cleanup, label %for.body
}

; D gets the product's high word before C has the product.
; LIBRARY: [poseidon] preprocess_early_use_poseidon_body: the body uses the product before it stores it to C, from where the kernel that does the body's other work reads it back
define ptx_kernel void @early_use(ptr %A, ptr %B, ptr %C, ptr %D) #0 {
entry:
  %0 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.y()
  %1 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y()
  %mul = mul nuw nsw i32 %0, %1
  %2 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y()
  %add = add nuw nsw i32 %mul, %2
  %3 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %4 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %mul1 = mul nuw nsw i32 %3, %4
  %5 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %add2 = add nuw nsw i32 %mul1, %5
  %mul3 = shl nuw nsw i32 %add, 4
  br label %for.body

for.cond.cleanup:
  %6 = bitcast double %add10 to i64
  %shr = lshr i64 %6, 32
  %conv = trunc nuw i64 %shr to i32
  %add12 = add nuw nsw i32 %mul3, %add2
  %idxprom13 = zext nneg i32 %add12 to i64
  %arrayidx14 = getelementptr inbounds nuw [4 x i8], ptr %D, i64 %idxprom13
  store i32 %conv, ptr %arrayidx14, align 4
  %arrayidx18 = getelementptr inbounds nuw [8 x i8], ptr %C, i64 %idxprom13
  store double %add10, ptr %arrayidx18, align 8
  ret void

for.body:
  %k.010 = phi i32 [ 0, %entry ], [ %inc, %for.body ]
  %s.09 = phi double [ 0.000000e+00, %entry ], [ %add10, %for.body ]
  %add4 = add nuw nsw i32 %k.010, %mul3
  %idxprom = zext nneg i32 %add4 to i64
  %arrayidx = getelementptr inbounds nuw [8 x i8], ptr %A, i64 %idxprom
  %7 = load double, ptr %arrayidx, align 8
  %mul5 = shl nuw nsw i32 %k.010, 4
  %add6 = add nuw nsw i32 %mul5, %add2
  %idxprom7 = zext nneg i32 %add6 to i64
  %arrayidx8 = getelementptr inbounds nuw [8 x i8], ptr %B, i64 %idxprom7
  %8 = load double, ptr %arrayidx8, align 8
  %mul9 = fmul contract double %7, %8
  %add10 = fadd contract double %s.09, %mul9
  %inc = add nuw nsw i32 %k.010, 1
  %exitcond.not = icmp eq i32 %inc, 16
  br i1 %exitcond.not, label %for.cond.cleanup, label %for.body
}

; LIBRARY: [poseidon] preprocess_in_place_poseidon_body: the product is stored to one of its operands, and the library call takes no operand it writes
define ptx_kernel void @in_place(ptr %A, ptr %B) #0 {
entry:
  %0 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y()
  %1 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %mul = shl nuw nsw i32 %0, 4
  br label %for.body

for.cond.cleanup:
  call void @llvm.nvvm.barrier.cta.sync.aligned.all(i32 0)
  %add8 = add nuw nsw i32 %mul, %1
  %idxprom9 = zext nneg i32 %add8 to i64
  %arrayidx10 = getelementptr inbounds nuw [8 x i8], ptr %A, i64 %idxprom9
  store double %add6, ptr %arrayidx10, align 8
  ret void

for.body:
  %k.09 = phi i32 [ 0, %entry ], [ %inc, %for.body ]
  %s.08 = phi double [ 0.000000e+00, %entry ], [ %add6, %for.body ]
  %add = add nuw nsw i32 %k.09, %mul
  %idxprom = zext nneg i32 %add to i64
  %arrayidx = getelementptr inbounds nuw [8 x i8], ptr %A, i64 %idxprom
  %2 = load double, ptr %arrayidx, align 8
  %mul1 = shl nuw nsw i32 %k.09, 4
  %add2 = add nuw nsw i32 %mul1, %1
  %idxprom3 = zext nneg i32 %add2 to i64
  %arrayidx4 = getelementptr inbounds nuw [8 x i8], ptr %B, i64 %idxprom3
  %3 = load double, ptr %arrayidx4, align 8
  %mul5 = fmul contract double %2, %3
  %add6 = fadd contract double %s.08, %mul5
  %inc = add nuw nsw i32 %k.09, 1
  %exitcond.not = icmp eq i32 %inc, 16
  br i1 %exitcond.not, label %for.cond.cleanup, label %for.body
}

; Work before the product that has nothing to do with it stays in the kernel.
; LIBRARY: [poseidon] fissioned the product in preprocess_copied_poseidon_body
define ptx_kernel void @copied(ptr %A, ptr %B, ptr %C, ptr %X, ptr %D, ptr %E) #0 {
entry:
  %0 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.y()
  %1 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y()
  %mul = mul nuw nsw i32 %0, %1
  %2 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y()
  %add = add nuw nsw i32 %mul, %2
  %3 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %4 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %mul1 = mul nuw nsw i32 %3, %4
  %5 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %add2 = add nuw nsw i32 %mul1, %5
  %mul3 = shl nuw nsw i32 %add, 4
  %add4 = add nuw nsw i32 %mul3, %add2
  %idxprom = zext nneg i32 %add4 to i64
  %arrayidx = getelementptr inbounds nuw [8 x i8], ptr %X, i64 %idxprom
  %6 = load double, ptr %arrayidx, align 8
  %arrayidx8 = getelementptr inbounds nuw [8 x i8], ptr %D, i64 %idxprom
  store double %6, ptr %arrayidx8, align 8
  call void @llvm.nvvm.barrier.cta.sync.aligned.all(i32 0)
  br label %for.body

for.cond.cleanup:
  %arrayidx22 = getelementptr inbounds nuw [8 x i8], ptr %C, i64 %idxprom
  store double %add18, ptr %arrayidx22, align 8
  %arrayidx26 = getelementptr inbounds nuw [8 x i8], ptr %E, i64 %idxprom
  store double %add18, ptr %arrayidx26, align 8
  ret void

for.body:
  %k.015 = phi i32 [ 0, %entry ], [ %inc, %for.body ]
  %s.014 = phi double [ 0.000000e+00, %entry ], [ %add18, %for.body ]
  %add10 = or disjoint i32 %k.015, %mul3
  %idxprom11 = zext nneg i32 %add10 to i64
  %arrayidx12 = getelementptr inbounds nuw [8 x i8], ptr %A, i64 %idxprom11
  %7 = load double, ptr %arrayidx12, align 8
  %mul13 = shl nuw nsw i32 %k.015, 4
  %add14 = add nuw nsw i32 %mul13, %add2
  %idxprom15 = zext nneg i32 %add14 to i64
  %arrayidx16 = getelementptr inbounds nuw [8 x i8], ptr %B, i64 %idxprom15
  %8 = load double, ptr %arrayidx16, align 8
  %mul17 = fmul contract double %7, %8
  %add18 = fadd contract double %s.014, %mul17
  %inc = add nuw nsw i32 %k.015, 1
  %exitcond.not = icmp eq i32 %inc, 16
  br i1 %exitcond.not, label %for.cond.cleanup, label %for.body
}

; The product itself is one.
; LIBRARY: [poseidon] wrote descriptor for copied: C=arg2 A=arg0 B=arg1 16x16x16 nm=12 (fused)
; LIBRARY: [poseidon] wrote descriptor for product: C=arg2 A=arg0 B=arg1 16x16x16 nm=12 (standalone)
define ptx_kernel void @product(ptr %A, ptr %B, ptr %C) #0 {
entry:
  %0 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.y()
  %1 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.y()
  %mul = mul nuw nsw i32 %0, %1
  %2 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y()
  %add = add nuw nsw i32 %mul, %2
  %3 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %4 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %mul1 = mul nuw nsw i32 %3, %4
  %5 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %add2 = add nuw nsw i32 %mul1, %5
  %mul3 = shl nuw nsw i32 %add, 4
  br label %for.body

for.cond.cleanup:
  %add12 = add nuw nsw i32 %mul3, %add2
  %idxprom13 = zext nneg i32 %add12 to i64
  %arrayidx14 = getelementptr inbounds nuw [8 x i8], ptr %C, i64 %idxprom13
  store double %add10, ptr %arrayidx14, align 8
  ret void

for.body:
  %k.08 = phi i32 [ 0, %entry ], [ %inc, %for.body ]
  %s.07 = phi double [ 0.000000e+00, %entry ], [ %add10, %for.body ]
  %add4 = add nuw nsw i32 %k.08, %mul3
  %idxprom = zext nneg i32 %add4 to i64
  %arrayidx = getelementptr inbounds nuw [8 x i8], ptr %A, i64 %idxprom
  %6 = load double, ptr %arrayidx, align 8
  %mul5 = shl nuw nsw i32 %k.08, 4
  %add6 = add nuw nsw i32 %mul5, %add2
  %idxprom7 = zext nneg i32 %add6 to i64
  %arrayidx8 = getelementptr inbounds nuw [8 x i8], ptr %B, i64 %idxprom7
  %7 = load double, ptr %arrayidx8, align 8
  %mul9 = fmul contract double %6, %7
  %add10 = fadd contract double %s.07, %mul9
  %inc = add nuw nsw i32 %k.08, 1
  %exitcond.not = icmp eq i32 %inc, 16
  br i1 %exitcond.not, label %for.cond.cleanup, label %for.body
}

declare i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.ctaid.y()
declare i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
declare i32 @llvm.nvvm.read.ptx.sreg.ntid.y()
declare void @llvm.nvvm.barrier.cta.sync.aligned.all(i32)

attributes #0 = { "target-cpu"="sm_120" }
