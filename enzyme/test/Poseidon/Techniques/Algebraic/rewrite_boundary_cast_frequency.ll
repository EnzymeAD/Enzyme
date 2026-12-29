; RUN: rm -rf %t && split-file %s %t
; RUN: env FAKE_HERBIE_DIR=%t/h %opt %t/iterate.ll %newLoadEnzyme -passes="poseidon,poseidon-finalize" -poseidon-profile-use=%S/Inputs/rewrite_boundary_cast_frequency \
; RUN:   -poseidon-early-prune -poseidon-cost-model=%cost_models/cm_cpu_native.csv -poseidon-enable-algebraic=true -poseidon-herbie-binary=%S/../../Inputs/fake-herbie.sh \
; RUN:   -poseidon-herbie-processes=1 -poseidon-enable-precision=false -poseidon-subgraph-split-uses=2 -poseidon-subgraph-split-ops=1 \
; RUN:   -poseidon-cost-budget=-0.01 -poseidon-print -poseidon-cache=%t/c -S -o %t/use.ll 2>&1 | FileCheck --check-prefix=PRICE %s
; RUN: FileCheck --check-prefix=IR %s < %t/use.ll

; A binary32 rewrite of the value a loop carries, with Herbie's answer canned.
; Written after the loop's output x * a + b * a, the rewrite truncates x, p and
; q and extends its result; in the emitted code x stays binary32 across the back
; edge, truncated once before the loop and extended once after it. The price
; follows: per execution of the output, three binary32 operations (1 each), the
; two conversions of the arguments (1 each: nothing measured says how often they
; run) and the conversions of x and of the result at the loop's one entry per
; eight iterations (1/8 each), against the 12 the rewrite erases, over 512
; executions, those of iterate(0.5 + 0.001 * i, 0.25) for i = 1 to 64.

; PRICE: Initial ComputationCost: 1.200000e+01
; PRICE: {{^}}2.227679e-14 -2.944000e+03 7.500000e-01 9.921875e-01 (*.f32 (*.f32 v0 v1) (+.f32 v3 (+.f32 v0 v1))){{$}}
; PRICE: [poseidon] pin: iterate:A3=(*.f32 (*.f32 v0 v1) (+.f32 v3 (+.f32 v0 v1))){{$}}

; IR-LABEL: define {{.*}} @preprocess_iterate(
; IR: [[X:%.+]] = fdiv double
; IR: [[XF:%.+]] = fptrunc double [[X]] to float
; IR-NOT: fpext
; IR: for.cond.cleanup:
; IR-NEXT: fpext float [[XN:%.+]] to double
; IR-NOT: fptrunc
; IR-NOT: fpext
; IR: [[XPHI:%.+]] = phi float [ [[XN]], %{{.+}} ], [ [[XF]], %entry ]
; IR-NOT: fptrunc
; IR-NOT: fpext
; IR: [[S:%.+]] = fadd float {{.*}}[[XPHI]]{{(,|$)}}
; IR-NOT: fptrunc
; IR-NOT: fpext
; IR: [[XN]] = fmul float {{.*}}[[S]]{{(,|$)}}
; IR-NOT: fptrunc
; IR-NOT: fpext
; IR: br i1 {{.*}} !llvm.loop

;--- iterate.ll
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

define double @iterate(double %p, double %q) #0 {
entry:
  %mul = fmul double %p, %q
  %add = fadd double %p, %q
  %sub = fsub double %p, %q
  %neg = fneg double %q
  %0 = call double @llvm.fmuladd.f64(double %neg, double %q, double %p)
  %div = fdiv double %sub, %0
  %mul3 = fmul double %add, %mul
  br label %for.body

for.cond.cleanup:
  %div4 = fdiv double %1, %p
  ret double %div4

for.body:
  %i.013 = phi i32 [ 0, %entry ], [ %inc, %for.body ]
  %x.012 = phi double [ %div, %entry ], [ %1, %for.body ]
  %1 = call double @llvm.fmuladd.f64(double %x.012, double %mul, double %mul3)
  %inc = add nuw nsw i32 %i.013, 1
  %exitcond.not = icmp eq i32 %inc, 8
  br i1 %exitcond.not, label %for.cond.cleanup, label %for.body, !llvm.loop !0
}

declare double @llvm.fmuladd.f64(double, double, double)

define double @site(double %p, double %q) {
  %r = call double (ptr, ...) @__poseidon_optimize(ptr @iterate, double %p, double %q)
  ret double %r
}

declare double @__poseidon_optimize(ptr, ...)

attributes #0 = { "target-cpu"="x86-64" }

!0 = distinct !{!0, !1}
!1 = !{!"llvm.loop.unroll.disable"}

;--- h/answers
r1.json | :precision binary32 | :name "1" (fma v3 (* v0 v1) (* (+ v0 v1) (* v0 v1)))
none

;--- h/r1.json
{"tests":[{"bits":32,"name":"1","status":"ex-start","time":1.0,"start":0.5,"end":0.25,"output":"(*.f32 (*.f32 v0 v1) (+.f32 v3 (+.f32 v0 v1)))","cost-accuracy":[[1.0,0.5],[0.75,0.25],[]]}]}
