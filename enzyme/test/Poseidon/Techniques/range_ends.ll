; RUN: rm -rf %t && split-file %s %t
; RUN: env FAKE_HERBIE_DIR=%t %opt %t/planck.ll %newLoadEnzyme -passes="poseidon" -poseidon-profile-use=%S/Inputs/range_ends \
; RUN:   -poseidon-tau=1e-6 -poseidon-cost-model=%cost_models/cm_cpu_native.csv -poseidon-herbie-binary=%S/../Inputs/fake-herbie.sh \
; RUN:   -poseidon-cache=%t/u -poseidon-explain=%t/explain -disable-output
; RUN: %poseidon_explain --all %t/explain | FileCheck %s

; The profiled run, of x[i] = i / 63, i < 64, reached x[0] = 1e-15, where
; e^x - 1 is 0 in FP32 and the rewrite divides by 0 as well. No uniform sample
; of [1e-15, 1] comes near it, so a candidate is also evaluated at the ends of
; the profiled ranges.

; CHECK: with Poseidon: {{.*}}applied nothing
; CHECK: rejected algebraic {{.*}} v0 / (v0 + 1e+03 - 1e+03)
; CHECK-NEXT: it returns a non-finite value at an end of a profiled range where the exact result is finite
; CHECK-NEXT: rejected precision {{.*}} All FP64(0%) + FP32(100%)
; CHECK-NEXT: it returns a non-finite value at a sampled input where the exact result is finite

;--- planck.ll
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

@.str = private unnamed_addr constant [18 x i8] c"poseidon_optimize\00", section "llvm.metadata"
@.file = private unnamed_addr constant [11 x i8] c"planck.cpp\00", section "llvm.metadata"
@llvm.global.annotations = appending global [1 x { ptr, ptr, ptr, i32, ptr }] [{ ptr, ptr, ptr, i32, ptr } { ptr @planck, ptr @.str, ptr @.file, i32 1, ptr null }], section "llvm.metadata"

define void @planck(ptr %x, ptr %b, i32 %n) #0 {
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
  %1 = call double @llvm.exp.f64(double %0)
  %sub = fadd double %1, -1.000000e+00
  %div = fdiv double %0, %sub
  %arrayidx4 = getelementptr inbounds nuw [8 x i8], ptr %b, i64 %indvars.iv
  store double %div, ptr %arrayidx4, align 8
  %indvars.iv.next = add nuw nsw i64 %indvars.iv, 1
  %exitcond.not = icmp eq i64 %indvars.iv.next, %wide.trip.count
  br i1 %exitcond.not, label %for.cond.cleanup, label %for.body
}

declare double @llvm.exp.f64(double)

attributes #0 = { "target-cpu"="x86-64" }

;--- results.json
{"tests": [
  {"bits": 64, "name": "0", "status": "imp-start", "time": 1.0, "start": 0.5, "end": 0.25,
   "output": "(/.f64 v0 (-.f64 (+.f64 v0 #s(literal 1000 binary64)) #s(literal 1000 binary64)))",
   "cost-accuracy": [[1.0, 0.5], [0.5, 0.25], []]}]}
