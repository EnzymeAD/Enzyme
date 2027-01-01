; RUN: rm -rf %t && split-file %s %t
; RUN: env FAKE_HERBIE_DIR=%t %opt %t/sums.ll %newLoadEnzyme -passes="poseidon" -poseidon-profile-use=%S/Inputs/rewritten_output_price \
; RUN:   -poseidon-tau=1e-6 -poseidon-cost-model=%cost_models/cm_cpu_native.csv -poseidon-herbie-binary=%S/../../Inputs/fake-herbie.sh \
; RUN:   -poseidon-cache=%t/u -poseidon-print -disable-output 2>&1 | FileCheck %s

; `Funcs` converts the square root the three sums share and the one of `c`
; alone. With `c` rewritten it converts the shared one, whether `a` is rewritten
; too or not, and the two prices come from one simplified copy of the function:
; the price that counts `a` still counts its FP64 operations. The profile is
; that of x[i] = 1 + i / 64, and 0 for every eighth i, i < 64.

; CHECK: precision candidate 'Funcs FP64(0%) + FP32(100%)': initial=1.600000e+01 cand=1.500000e+01
; CHECK-NEXT: precision candidate 'Funcs FP64(0%) + FP32(100%)': initial=3.600000e+01 cand=3.500000e+01

;--- sums.ll
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

@.str = private unnamed_addr constant [18 x i8] c"poseidon_optimize\00", section "llvm.metadata"
@.file = private unnamed_addr constant [9 x i8] c"sums.cpp\00", section "llvm.metadata"
@llvm.global.annotations = appending global [1 x { ptr, ptr, ptr, i32, ptr }] [{ ptr, ptr, ptr, i32, ptr } { ptr @sums, ptr @.str, ptr @.file, i32 1, ptr null }], section "llvm.metadata"

define void @sums(ptr %x, ptr %out, i32 %n) #0 {
entry:
  %cmp21 = icmp sgt i32 %n, 0
  br i1 %cmp21, label %for.body.preheader, label %for.cond.cleanup

for.body.preheader:
  %wide.trip.count = zext nneg i32 %n to i64
  br label %for.body

for.cond.cleanup:
  %b.0.lcssa = phi double [ 0.000000e+00, %entry ], [ %b.1, %for.inc ]
  %c.0.lcssa = phi double [ 0.000000e+00, %entry ], [ %c.1, %for.inc ]
  %a.0.lcssa = phi double [ 0.000000e+00, %entry ], [ %a.1, %for.inc ]
  store double %a.0.lcssa, ptr %out, align 8
  %arrayidx17 = getelementptr inbounds nuw i8, ptr %out, i64 8
  store double %b.0.lcssa, ptr %arrayidx17, align 8
  %arrayidx18 = getelementptr inbounds nuw i8, ptr %out, i64 16
  store double %c.0.lcssa, ptr %arrayidx18, align 8
  ret void

for.body:
  %indvars.iv = phi i64 [ 0, %for.body.preheader ], [ %indvars.iv.next, %for.inc ]
  %a.025 = phi double [ 0.000000e+00, %for.body.preheader ], [ %a.1, %for.inc ]
  %c.023 = phi double [ 0.000000e+00, %for.body.preheader ], [ %c.1, %for.inc ]
  %b.022 = phi double [ 0.000000e+00, %for.body.preheader ], [ %b.1, %for.inc ]
  %arrayidx = getelementptr inbounds nuw [8 x i8], ptr %x, i64 %indvars.iv
  %0 = load double, ptr %arrayidx, align 8
  %cmp1 = fcmp oeq double %0, 0.000000e+00
  br i1 %cmp1, label %for.inc, label %if.end

if.end:
  %add = fadd double %0, 1.000000e+00
  %1 = call double @llvm.sqrt.f64(double %add)
  %mul = fmul double %1, %1
  %div = fdiv double %mul, %1
  %mul4 = fmul double %1, %div
  %div5 = fdiv double %mul4, %1
  %add6 = fadd double %a.025, %div5
  %mul9 = fmul double %0, %1
  %add10 = fadd double %b.022, %mul9
  %2 = call double @llvm.sqrt.f64(double %0)
  %mul13 = fmul double %2, %1
  %div14 = fdiv double %mul13, %1
  %add15 = fadd double %c.023, %div14
  br label %for.inc

for.inc:
  %b.1 = phi double [ %b.022, %for.body ], [ %add10, %if.end ]
  %c.1 = phi double [ %c.023, %for.body ], [ %add15, %if.end ]
  %a.1 = phi double [ %a.025, %for.body ], [ %add6, %if.end ]
  %indvars.iv.next = add nuw nsw i64 %indvars.iv, 1
  %exitcond.not = icmp eq i64 %indvars.iv.next, %wide.trip.count
  br i1 %exitcond.not, label %for.cond.cleanup, label %for.body
}

declare double @llvm.sqrt.f64(double)

attributes #0 = { "target-cpu"="x86-64" }

;--- results.json
{"tests": [
  {"bits": 64, "name": "0", "status": "ex-start", "time": 1.0, "start": 0.5, "end": 0.25,
   "output": "(+.f64 v1 (sqrt.f64 (+.f64 v0 #s(literal 1000000001/1000000000 binary64))))",
   "cost-accuracy": [[1.0, 0.5], [0.75, 0.25], []]},
  {"bits": 64, "name": "4", "status": "ex-start", "time": 1.0, "start": 0.5, "end": 0.25,
   "output": "(+.f64 v3 (sqrt.f64 (+.f64 v0 #s(literal 1/1000000000000 binary64))))",
   "cost-accuracy": [[1.0, 0.5], [0.75, 0.25], []]}]}
