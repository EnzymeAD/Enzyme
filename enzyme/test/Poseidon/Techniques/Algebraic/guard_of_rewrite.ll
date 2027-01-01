; DEFINE: %{opt} = env FAKE_HERBIE_DIR=%t/herbie %opt %t/kernel.ll %newLoadEnzyme -passes="poseidon,poseidon-finalize" \
; DEFINE:   -poseidon-profile-use=%t/prof -poseidon-early-prune -poseidon-enable-precision=false \
; DEFINE:   -poseidon-herbie-binary=%S/../../Inputs/fake-herbie.sh -poseidon-cost-model=%cost_models/cm_cpu_native.csv -S
; RUN: rm -rf %t && split-file %s %t
; RUN: %{opt} -poseidon-cache=%t/f32 "-poseidon-pin=A1=(/.f32 (+.f32 v0 v1) v1)" | FileCheck %s
; RUN: %{opt} -poseidon-cache=%t/f64 "-poseidon-pin=A0=(/.f64 (+.f64 v0 v1) v1)" | FileCheck --check-prefix=FP64 %s

; Where %x and %y are 1e-60, the rewrite in FP32 computes 0/0, so the guard
; tests the %x that it reads: in FP32, or, as later LLVMs fold that, in FP64
; against 2^-150, up to which a value rounds to zero. The rewrite in FP64 leaves
; the guard as it is, and so does either one the comparison for the flag.

; CHECK-LABEL: define {{.*}} @preprocess_tester(
; CHECK-DAG: [[GUARD:%.+]] = fcmp ogt {{float %.+, 0.000000e\+00|double %x, f?0x3690000000000000}}
; CHECK-DAG: [[POSITIVE:%.+]] = fcmp ogt double %x, 0.000000e+00
; CHECK-DAG: zext i1 [[POSITIVE]] to i32
; CHECK: br i1 [[GUARD]]
; CHECK: fdiv float

; FP64-LABEL: define {{.*}} @preprocess_tester(
; FP64: [[POSITIVE:%.+]] = fcmp ogt double %x, 0.000000e+00
; FP64-NOT: fcmp
; FP64: br i1 [[POSITIVE]]
; FP64: fdiv double

;--- kernel.ll
define double @tester(double %x, double %y, ptr noalias %p) #0 {
entry:
  %positive = fcmp ogt double %x, 0.0
  %flag = zext i1 %positive to i32
  store i32 %flag, ptr %p, align 4
  br i1 %positive, label %divide, label %join
divide:
  %q = fdiv double %y, %x
  %s = fadd double %q, 1.0
  br label %join
join:
  %r = phi double [ %s, %divide ], [ 1.0, %entry ]
  ret double %r
}

define double @site(double %x, double %y, ptr %p) {
  %r = call double (ptr, ...) @__poseidon_fp_optimize(ptr @tester, double %x, double %y, metadata !"enzyme_const", ptr %p)
  ret double %r
}

declare double @__poseidon_fp_optimize(ptr, ...)

attributes #0 = { "target-cpu"="x86-64" }

;--- herbie/results.json
{"tests": [
{"bits": 64, "name": "0", "status": "imp-start", "output": "(/.f64 (+.f64 v0 v1) v1)", "cost-accuracy": [[4.0, 1.0], [4.0, 0.5, "(/.f64 (+.f64 v0 v1) v1)"], []]},
{"bits": 32, "name": "1", "status": "imp-start", "output": "(/.f32 (+.f32 v0 v1) v1)", "cost-accuracy": [[4.0, 1.0], [4.0, 0.5, "(/.f32 (+.f32 v0 v1) v1)"], []]}]}

;--- prof/tester.fpprofile
Entries = 16
CanonicalHash = 0a51537b1bdf7727
0
	MinRes = 0.5
	MaxRes = 2.0
	SumSens = 16.0
	SumGrad = 16.0
	SumAbsGrad = 16.0
	Exec = 16
	NumOperands = 2
	Operand[0] = [0.5, 1.0, 0.5]
	Operand[1] = [0.5, 1.0, 0.5]
1
	MinRes = 1.5
	MaxRes = 3.0
	SumSens = 16.0
	SumGrad = 16.0
	SumAbsGrad = 16.0
	Exec = 16
	NumOperands = 2
	Operand[0] = [0.5, 2.0, 0.5]
	Operand[1] = [1.0, 1.0, 1.0]
