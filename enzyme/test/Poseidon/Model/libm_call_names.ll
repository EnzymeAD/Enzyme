; RUN: rm -rf %t
; RUN: env FAKE_HERBIE_DIR=%S/Inputs/fmod_operator %opt %s %newLoadEnzyme -passes="poseidon,poseidon-finalize" -poseidon-profile-use=%S/Inputs/libm_call_names \
; RUN:   -poseidon-early-prune -poseidon-cost-model=%cost_models/cm_cpu_native.csv -poseidon-enable-algebraic=true -poseidon-herbie-binary=%S/../Inputs/fake-herbie.sh \
; RUN:   -poseidon-enable-precision=true -poseidon-cost-budget=-0.5 -poseidon-print -poseidon-cache=%t/c -S -o %t.ll 2>&1 | FileCheck %s
; RUN: FileCheck --check-prefix=IR %s < %t.ll

; A host call to erf is erf, not the float form of "er": Herbie gets (erf ...),
; the erf row prices it (8, fadd 4) and the float site calls erff (2 + 1 + 2).
; The profile is that of x[i] = -2 + i / 16, i < 64.

; CHECK: :name "0" (+ v0 (erf v0)))
; CHECK: Initial ComputationCost: 1.200000e+01
; CHECK-NEXT: Initial HerbieAccuracy:
; CHECK-NEXT: Initial Expression: (+ v0 (erf v0))
; CHECK: [poseidon] precision candidate 'All FP64(0%) + FP32(100%)': initial=1.200000e+01 cand=5.000000e+00
; CHECK: Applying solution for precision change All FP64(0%) + FP32(100%)

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

@.str = private unnamed_addr constant [18 x i8] c"poseidon_optimize\00", section "llvm.metadata"
@.file = private unnamed_addr constant [6 x i8] c"erf.c\00", section "llvm.metadata"
@llvm.global.annotations = appending global [1 x { ptr, ptr, ptr, i32, ptr }] [{ ptr, ptr, ptr, i32, ptr } { ptr @kernel, ptr @.str, ptr @.file, i32 1, ptr null }], section "llvm.metadata"

; IR-LABEL: define {{.*}} @preprocess_kernel_poseidon_body(
; IR: call float @erff(float
define void @kernel(ptr %x, ptr %y, i32 %n) #0 {
entry:
  %cmp6 = icmp sgt i32 %n, 0
  br i1 %cmp6, label %for.body.preheader, label %for.cond.cleanup

for.body.preheader:
  %wide.trip.count = zext nneg i32 %n to i64
  br label %for.body

for.cond.cleanup:
  ret void

for.body:
  %indvars.iv = phi i64 [ 0, %for.body.preheader ], [ %indvars.iv.next, %for.body ]
  %arrayidx = getelementptr inbounds nuw [8 x i8], ptr %x, i64 %indvars.iv
  %0 = load double, ptr %arrayidx, align 8
  %call = call double @erf(double %0)
  %add = fadd double %0, %call
  %arrayidx4 = getelementptr inbounds nuw [8 x i8], ptr %y, i64 %indvars.iv
  store double %add, ptr %arrayidx4, align 8
  %indvars.iv.next = add nuw nsw i64 %indvars.iv, 1
  %exitcond.not = icmp eq i64 %indvars.iv.next, %wide.trip.count
  br i1 %exitcond.not, label %for.cond.cleanup, label %for.body
}

declare double @erf(double)

attributes #0 = { "target-cpu"="x86-64" }
