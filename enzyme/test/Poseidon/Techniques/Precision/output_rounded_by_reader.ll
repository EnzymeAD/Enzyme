; RUN: rm -rf %t && split-file %s %t
; RUN: env FAKE_HERBIE_DIR=%t %opt %t/tester.ll %newLoadEnzyme -passes="poseidon,poseidon-finalize" -poseidon-profile-use=%t -poseidon-enable-algebraic=true -poseidon-herbie-binary=%S/../../Inputs/fake-herbie.sh -poseidon-cost-model=%cost_models/cm_cpu_native.csv -poseidon-tau=1e-6 -poseidon-cache=%t/cache -poseidon-print -S -o /dev/null 2>&1 | FileCheck %s

; The site rounds %t to FP32. With %p and %q in FP32, InstCombine computes the
; rounded sum as an FP32 one and erases %t: the price follows the conversion.
; Whole site: three FP32 products, the FP32 sum and six conversions. Once a
; rewrite has replaced %r, %t is the only output left to price: two products,
; the sum and four conversions.

; CHECK: -6.000000e+02{{.*}}All FP64(30%) + FP32(70%)
; CHECK: precision candidate 'All FP64(30%) + FP32(70%)': initial=1.600000e+01 cand=1.000000e+01
; CHECK: precision candidate 'All FP64(30%) + FP32(70%)': initial=1.200000e+01 cand=7.000000e+00
; CHECK: [poseidon] pin: tester:P0=All FP64(30%) + FP32(70%)

;--- tester.ll
define void @tester(double %a, double %b, double %c, double %d, double %e, ptr %o1, ptr %o2) #0 {
entry:
  %p = fmul double %a, %b
  %q = fmul double %c, %d
  %t = fadd double %p, %q
  %r = fmul double %p, %e
  %f = fptrunc double %t to float
  store double %r, ptr %o1, align 8
  store float %f, ptr %o2, align 4
  ret void
}

define void @site(double %a, double %b, double %c, double %d, double %e, ptr %o1, ptr %do1, ptr %o2, ptr %do2) #0 {
entry:
  tail call void (ptr, ...) @__poseidon_fp_optimize(ptr nonnull @tester, double %a, double %b, double %c, double %d, double %e, metadata !"enzyme_dup", ptr %o1, ptr %do1, metadata !"enzyme_dup", ptr %o2, ptr %do2)
  ret void
}

declare void @__poseidon_fp_optimize(ptr, ...)

attributes #0 = { nounwind "target-cpu"="x86-64" }

;--- tester.fpprofile
CanonicalHash = f87c5f085daeec9e
Entries = 100
0
	MinRes = 1.0
	MaxRes = 4.0
	SumSens = 10.0
	SumGrad = 10.0
	SumAbsGrad = 10.0
	Exec = 100
	NumOperands = 2
	Operand[0] = [1.0, 2.0, 0.0]
	Operand[1] = [1.0, 2.0, 0.0]
1
	MinRes = 1.0
	MaxRes = 4.0
	SumSens = 10.0
	SumGrad = 10.0
	SumAbsGrad = 10.0
	Exec = 100
	NumOperands = 2
	Operand[0] = [1.0, 2.0, 0.0]
	Operand[1] = [1.0, 2.0, 0.0]
2
	MinRes = 2.0
	MaxRes = 8.0
	SumSens = 100.0
	SumGrad = 100.0
	SumAbsGrad = 100.0
	Exec = 100
	NumOperands = 2
	Operand[0] = [1.0, 4.0, 0.0]
	Operand[1] = [1.0, 4.0, 0.0]
3
	MinRes = 1.0
	MaxRes = 8.0
	SumSens = 20.0
	SumGrad = 20.0
	SumAbsGrad = 20.0
	Exec = 100
	NumOperands = 2
	Operand[0] = [1.0, 4.0, 0.0]
	Operand[1] = [1.0, 2.0, 0.0]
;--- results.json
{"tests":[{"bits":64,"name":"2","status":"imp-start","prec":"binary64","output":"(*.f64 v0 (*.f64 v1 v4))","cost-accuracy":[[1.0,30.0],[1.0,0.5,"(*.f64 v0 (*.f64 v1 v4))"],[]]}]}
