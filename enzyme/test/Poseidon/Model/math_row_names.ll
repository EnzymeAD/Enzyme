; RUN: rm -rf %t
; RUN: %opt %s %newLoadEnzyme -passes="poseidon,poseidon-finalize" -poseidon-profile-use=%S/Inputs/math_row_names -poseidon-early-prune \
; RUN:   -poseidon-cost-model=%cost_models/cm_cpu_native.csv -poseidon-enable-algebraic=false -poseidon-cost-budget=-0.5 -poseidon-print \
; RUN:   -poseidon-cache=%t/c -S -o %t.ll 2>&1 | FileCheck %s
; RUN: FileCheck --check-prefix=IR %s < %t.ll

; Math functions priced by another function's row: erfc by erf's (8 of 12, or
; 2 of 5 as erfcf) and nearbyint, which is no operation of a subgraph but
; narrows with its operand, by rint's (1 of 5). The profile is that of
; x[i] = 0.5 + i / 16, i < 64.

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

@.str = private unnamed_addr constant [18 x i8] c"poseidon_optimize\00", section "llvm.metadata"
@.file = private unnamed_addr constant [7 x i8] c"math.c\00", section "llvm.metadata"
@llvm.global.annotations = appending global [2 x { ptr, ptr, ptr, i32, ptr }] [{ ptr, ptr, ptr, i32, ptr } { ptr @tail, ptr @.str, ptr @.file, i32 1, ptr null }, { ptr, ptr, ptr, i32, ptr } { ptr @cell, ptr @.str, ptr @.file, i32 2, ptr null }], section "llvm.metadata"

; CHECK: [poseidon] precision candidate 'All FP64(0%) + FP32(100%)': initial=1.200000e+01 cand=5.000000e+00
; IR-LABEL: define {{.*}} @preprocess_tail_poseidon_body(
; IR: call float @erfcf(float
define void @tail(ptr %x, ptr %y, i32 %n) #0 {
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
  %call = call double @erfc(double %0)
  %add = fadd double %call, %0
  %arrayidx4 = getelementptr inbounds nuw [8 x i8], ptr %y, i64 %indvars.iv
  store double %add, ptr %arrayidx4, align 8
  %indvars.iv.next = add nuw nsw i64 %indvars.iv, 1
  %exitcond.not = icmp eq i64 %indvars.iv.next, %wide.trip.count
  br i1 %exitcond.not, label %for.cond.cleanup, label %for.body
}

declare double @erfc(double)

; CHECK: [poseidon] precision candidate 'All FP64(0%) + FP32(100%)': initial=8.000000e+00 cand=5.000000e+00
define void @cell(ptr %x, ptr %y, i32 %n) #0 {
entry:
  %cmp7 = icmp sgt i32 %n, 0
  br i1 %cmp7, label %for.body.preheader, label %for.cond.cleanup

for.body.preheader:
  %wide.trip.count = zext nneg i32 %n to i64
  br label %for.body

for.cond.cleanup:
  ret void

for.body:
  %indvars.iv = phi i64 [ 0, %for.body.preheader ], [ %indvars.iv.next, %for.body ]
  %arrayidx = getelementptr inbounds nuw [8 x i8], ptr %x, i64 %indvars.iv
  %0 = load double, ptr %arrayidx, align 8
  %1 = call double @llvm.fmuladd.f64(double %0, double 1.062500e+00, double 3.125000e-02)
  %2 = call double @llvm.nearbyint.f64(double %1)
  %3 = call double @llvm.fmuladd.f64(double %2, double %0, double %1)
  %arrayidx4 = getelementptr inbounds nuw [8 x i8], ptr %y, i64 %indvars.iv
  store double %3, ptr %arrayidx4, align 8
  %indvars.iv.next = add nuw nsw i64 %indvars.iv, 1
  %exitcond.not = icmp eq i64 %indvars.iv.next, %wide.trip.count
  br i1 %exitcond.not, label %for.cond.cleanup, label %for.body
}

declare double @llvm.fmuladd.f64(double, double, double)

declare double @llvm.nearbyint.f64(double)

attributes #0 = { "target-cpu"="x86-64" }
