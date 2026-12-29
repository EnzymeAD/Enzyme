; RUN: rm -rf %t
; RUN: not %opt %s %newLoadEnzyme -passes="poseidon" -poseidon-profile-use=%S/Inputs/unpriced_instruction -poseidon-tau=1e-4 \
; RUN:   -poseidon-cost-model=%cost_models/cm_cpu_native.csv -poseidon-enable-algebraic=false -poseidon-cache=%t/c -disable-output 2>&1 | FileCheck %s

; An instruction the cost model has no row for, met while a candidate is
; priced on a copy of the site, is an error at the site. The profile is that of
; x = {0.3, 0.7}.

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

@.str = private unnamed_addr constant [18 x i8] c"poseidon_optimize\00", section "llvm.metadata"
@.file = private unnamed_addr constant [7 x i8] c"poly.c\00", section "llvm.metadata"
@llvm.global.annotations = appending global [1 x { ptr, ptr, ptr, i32, ptr }] [{ ptr, ptr, ptr, i32, ptr } { ptr @poly, ptr @.str, ptr @.file, i32 1, ptr null }], section "llvm.metadata"

define void @poly(ptr %x, ptr %y) #0 {
entry:
  %0 = load double, ptr %x, align 8
  %1 = call double @llvm.fmuladd.f64(double %0, double %0, double 1.000000e+00)
  ; CHECK: error: <unknown>:0:0: in function preprocess_poly_poseidon_body void (ptr, ptr): Poseidon: no cost-model row family prices the instruction{{.*}}@llvm.roundeven.f32
  %2 = call double @llvm.roundeven.f64(double %1)
  %arrayidx2 = getelementptr inbounds nuw i8, ptr %x, i64 8
  %3 = load double, ptr %arrayidx2, align 8
  %4 = call double @llvm.fmuladd.f64(double %2, double %3, double %1)
  store double %4, ptr %y, align 8
  ret void
}

declare double @llvm.fmuladd.f64(double, double, double)

declare double @llvm.roundeven.f64(double)

attributes #0 = { "target-cpu"="x86-64" }
