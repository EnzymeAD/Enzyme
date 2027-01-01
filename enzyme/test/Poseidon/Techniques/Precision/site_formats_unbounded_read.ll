; RUN: rm -rf %t
; RUN: %opt %s %newLoadEnzyme -passes="poseidon" -poseidon-profile-use=%S/Inputs/site_formats_unbounded_read -poseidon-early-prune \
; RUN:   -poseidon-error-sum=relative -poseidon-tau=1e-6 -poseidon-cost-model=%cost_models/cm_cpu_native.csv -poseidon-enable-algebraic=false \
; RUN:   -poseidon-cache=%t -poseidon-print -disable-output 2>&1 | FileCheck --implicit-check-not="not proposed" %s

; How far exp carries a rounding of d is known from the profile of d alone, and
; only if nothing else reads d. Here it is stored, so exp stays in FP64 with it
; and the operations after it are proposed in FP32. The profile is that of
; y[i] = w[i] = 1 + i / 300, x[i] = y[i] + 1e-4 * (1 + i % 5), i < 256.

; CHECK: site formats: 6 operation(s) in FP32
; CHECK: pin: {{.*}}:P0=Site FP64(2) + FP32(6) at 2-7

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

@.str = private unnamed_addr constant [18 x i8] c"poseidon_optimize\00", section "llvm.metadata"
@.file = private unnamed_addr constant [10 x i8] c"decay.cpp\00", section "llvm.metadata"
@llvm.global.annotations = appending global [1 x { ptr, ptr, ptr, i32, ptr }] [{ ptr, ptr, ptr, i32, ptr } { ptr @decay, ptr @.str, ptr @.file, i32 1, ptr null }], section "llvm.metadata"

define void @decay(ptr %x, ptr %y, ptr %w, ptr %a, ptr %b, i32 %n) #0 {
entry:
  %cmp17 = icmp sgt i32 %n, 0
  br i1 %cmp17, label %for.body.preheader, label %for.cond.cleanup

for.body.preheader:
  %wide.trip.count = zext nneg i32 %n to i64
  br label %for.body

for.cond.cleanup:
  ret void

for.body:
  %indvars.iv = phi i64 [ 0, %for.body.preheader ], [ %indvars.iv.next, %for.body ]
  %arrayidx = getelementptr inbounds nuw [8 x i8], ptr %x, i64 %indvars.iv
  %0 = load double, ptr %arrayidx, align 8
  %arrayidx2 = getelementptr inbounds nuw [8 x i8], ptr %y, i64 %indvars.iv
  %1 = load double, ptr %arrayidx2, align 8
  %sub = fsub double %0, %1
  %2 = call double @llvm.exp.f64(double %sub)
  %arrayidx4 = getelementptr inbounds nuw [8 x i8], ptr %w, i64 %indvars.iv
  %3 = load double, ptr %arrayidx4, align 8
  %4 = call double @llvm.fmuladd.f64(double %2, double %3, double %3)
  %mul9 = fmul double %3, %2
  %5 = call double @llvm.fmuladd.f64(double %4, double %2, double %mul9)
  %add = fadd double %3, %2
  %mul = fmul double %add, %5
  %mul12 = fmul double %mul, 1.000000e-03
  %arrayidx14 = getelementptr inbounds nuw [8 x i8], ptr %a, i64 %indvars.iv
  store double %mul12, ptr %arrayidx14, align 8
  %arrayidx16 = getelementptr inbounds nuw [8 x i8], ptr %b, i64 %indvars.iv
  store double %sub, ptr %arrayidx16, align 8
  %indvars.iv.next = add nuw nsw i64 %indvars.iv, 1
  %exitcond.not = icmp eq i64 %indvars.iv.next, %wide.trip.count
  br i1 %exitcond.not, label %for.cond.cleanup, label %for.body
}

declare double @llvm.exp.f64(double)

declare double @llvm.fmuladd.f64(double, double, double)

attributes #0 = { "target-cpu"="x86-64" }
