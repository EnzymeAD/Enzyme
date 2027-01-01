; RUN: rm -rf %t && mkdir -p %t/prof
; RUN: cp %S/../Inputs/expansion_two_components/fms_body.fpprofile %t/prof/fms_kernel.fpprofile
; DEFINE: %{opt} = %opt %s %newLoadEnzyme -passes="poseidon,poseidon-finalize" \
; DEFINE:   -poseidon-profile-use=%t/prof -poseidon-early-prune -poseidon-enable-algebraic=false \
; DEFINE:   -poseidon-enable-precision=true -poseidon-precision-expansions=true -poseidon-precision-tier-step=100 \
; DEFINE:   -poseidon-precision-three-tier=false -poseidon-cost-model=%cost_models/cm_sm_120_synthetic.csv \
; DEFINE:   -poseidon-cache=%t/c -poseidon-print -S
; RUN: %{opt} 2>&1 | FileCheck --check-prefixes=APPLIED,DEFAULT %s
; RUN: %{opt} -poseidon-min-gain=0.9 2>&1 | FileCheck --check-prefix=APPLIED --implicit-check-not="poseidon-min-gain" %s
; RUN: %{opt} -poseidon-min-gain=0.95 -poseidon-explain=%t/ex 2>&1 | FileCheck --check-prefix=KEPT --implicit-check-not=fmuladd.f32 %s
; RUN: FileCheck --check-prefix=KEPT-JSON %s < %t/ex/fms_kernel.explain.json

; Under the target 1e-7 the cheapest point that meets it, FP32 throughout,
; saves 92.2% of the site's cost and is less accurate than the code as written:
; applied by default and under -poseidon-min-gain=0.9, left for the code as
; written under -poseidon-min-gain=0.95. The DP table, cached by the first run,
; does not depend on the flag.

; DEFAULT: Solving the DP for preprocess_fms_kernel_poseidon_body.
; APPLIED: [poseidon] preprocess_fms_kernel_poseidon_body: tau=1.000000e-07 {{.*}} selected cost=-9.223869e-01 accCost=1.697296e-04 rel=1.428768e-08
; APPLIED: Applying solution for precision change All FP64(0%) + FP32(100%) (#0)
; APPLIED-LABEL: define {{.*}} @preprocess_fms_kernel_poseidon_body(
; APPLIED: call float @llvm.fmuladd.f32(

; KEPT: Cache entry for preprocess_fms_kernel_poseidon_body found. Loaded DP tables from cache.
; KEPT: [poseidon] preprocess_fms_kernel_poseidon_body: tau=1.000000e-07 {{.*}} selected cost=-9.223869e-01 accCost=1.697296e-04 rel=1.428768e-08
; KEPT-NEXT: [poseidon] preprocess_fms_kernel_poseidon_body: modelled gain 9.223869e-01 of the site's cost, no more accurate than as written, is below -poseidon-min-gain=9.500000e-01; the code as written stays
; KEPT-NOT: Applying solution
; KEPT-JSON: "reason": "the selected frontier point is not more accurate than the code as written and saves less than -poseidon-min-gain=0.95 of the site's cost"
; KEPT-JSON: "status": "as_written",

source_filename = "annotated_kernel.cu"
target datalayout = "e-p6:32:32-i64:64-i128:128-i256:256-v16:16-v32:32-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

@.str = private unnamed_addr constant [18 x i8] c"poseidon_optimize\00", section "llvm.metadata"
@.str.1 = private unnamed_addr constant [12 x i8] c"min_gain.cu\00", section "llvm.metadata"
@.args = private unnamed_addr constant { double } { double 1.000000e-07 }, section "llvm.metadata"
@llvm.global.annotations = appending global [1 x { ptr, ptr, ptr, i32, ptr }] [{ ptr, ptr, ptr, i32, ptr } { ptr @fms_kernel, ptr @.str, ptr @.str.1, i32 2, ptr @.args }], section "llvm.metadata"

define dso_local ptx_kernel void @fms_kernel(ptr noundef readonly captures(none) %0, ptr noundef readonly captures(none) %1, ptr noundef writeonly captures(none) %2) #0 {
  %4 = tail call noundef i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %5 = tail call noundef i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %6 = mul i32 %4, %5
  %7 = tail call noundef i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %8 = add i32 %6, %7
  %9 = zext i32 %8 to i64
  %10 = getelementptr inbounds nuw [8 x i8], ptr %0, i64 %9
  %11 = load double, ptr %10, align 8
  %12 = getelementptr inbounds nuw [8 x i8], ptr %1, i64 %9
  %13 = load double, ptr %12, align 8
  %14 = tail call double @llvm.fmuladd.f64(double %11, double %13, double %11)
  %15 = fneg double %13
  %16 = tail call double @llvm.fmuladd.f64(double %14, double %14, double %15)
  %17 = tail call double @llvm.fmuladd.f64(double %16, double %13, double %14)
  %18 = fneg double %11
  %19 = tail call double @llvm.fmuladd.f64(double %17, double %17, double %18)
  %20 = tail call double @llvm.fmuladd.f64(double %19, double %16, double %17)
  %21 = getelementptr inbounds nuw [8 x i8], ptr %2, i64 %9
  store double %20, ptr %21, align 8
  ret void
}

declare double @llvm.fmuladd.f64(double, double, double) #1
declare noundef range(i32 0, 2147483647) i32 @llvm.nvvm.read.ptx.sreg.ctaid.x() #4
declare noundef range(i32 1, 1025) i32 @llvm.nvvm.read.ptx.sreg.ntid.x() #4
declare noundef range(i32 0, 1024) i32 @llvm.nvvm.read.ptx.sreg.tid.x() #4
attributes #0 = { mustprogress nofree noinline norecurse nosync nounwind willreturn memory(argmem: readwrite) "frame-pointer"="all" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="sm_120" "target-features"="+ptx88,+sm_120" "uniform-work-group-size" }
attributes #1 = { mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none) }
attributes #4 = { mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none) }
