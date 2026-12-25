; RUN: rm -rf %t && split-file %s %t
; RUN: %opt %t/kernel.ll %newLoadEnzyme -passes="poseidon,poseidon-finalize" \
; RUN:   -poseidon-profile-use=%t/prof -poseidon-early-prune -poseidon-enable-algebraic=false \
; RUN:   -poseidon-precision-tier-step=100 -poseidon-cost-model=%cost_models/cm_cpu_native.csv \
; RUN:   -poseidon-tau=1 -poseidon-cache=%t/c -S -o - | FileCheck %s

; Only operations in FP32 read %p, which stays FP64: %v is known only on the edge
; it comes in by.

; CHECK-LABEL: define {{.*}}@preprocess_k(
; CHECK: [[V:%.+]] = invoke double @g(double %a)
; CHECK: [[P:%.+]] = phi double [ %a, {{.+}} ], [ [[V]], {{.+}} ]
; CHECK: fptrunc double [[P]] to float
; CHECK: fmul float

;--- prof/k.fpprofile
Entries = 1024
CanonicalHash = e9dc940359f50bb2
0
	MinRes = 1.0
	MaxRes = 1.1
	SumSens = 1024.0
	SumGrad = 1024.0
	SumAbsGrad = 1024.0
	Exec = 1024
	NumOperands = 2
	Operand[0] = [1.0, 1.1, 1.0]
	Operand[1] = [1.0, 1.1, 1.0]
1
	MinRes = 1.0
	MaxRes = 1.1
	SumSens = 1024.0
	SumGrad = 1024.0
	SumAbsGrad = 1024.0
	Exec = 1024
	NumOperands = 2
	Operand[0] = [1.0, 1.1, 1.0]
	Operand[1] = [1.0, 1.1, 1.0]
;--- kernel.ll
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

define void @k(ptr noundef %in, ptr noundef %out) #0 personality ptr @__gxx_personality_v0 {
entry:
  %pb = getelementptr inbounds nuw i8, ptr %in, i64 8
  %a = load double, ptr %in, align 8
  %b = load double, ptr %pb, align 8
  %c = fcmp ogt double %a, 1.000000e+00
  br i1 %c, label %call, label %join

call:
  %v = invoke double @g(double %a)
          to label %join unwind label %lpad

lpad:
  %e = landingpad { ptr, i32 }
          cleanup
  store i32 1, ptr %out, align 4
  resume { ptr, i32 } %e

join:
  %p = phi double [ %a, %entry ], [ %v, %call ]
  %x0 = fmul double %p, %b
  %x1 = fmul double %x0, %b
  store double %x1, ptr %out, align 8
  ret void
}

define void @site(ptr %in, ptr %din, ptr %out, ptr %dout) {
  call void (ptr, ...) @__poseidon_optimize(ptr @k, metadata !"enzyme_dup", ptr %in, ptr %din, metadata !"enzyme_dup", ptr %out, ptr %dout)
  ret void
}

declare void @__poseidon_optimize(ptr, ...)

declare double @g(double)
declare i32 @__gxx_personality_v0(...)
attributes #0 = { noinline mustprogress uwtable "target-cpu"="x86-64" }
