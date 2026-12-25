; RUN: rm -rf %t && split-file %s %t
; RUN: %opt %t/tester.ll %newLoadEnzyme -passes="poseidon,poseidon-finalize" \
; RUN:   -poseidon-enable-algebraic=false -poseidon-cost-model=%cost_models/cm_cpu_native.csv \
; RUN:   -poseidon-profile-use=%t/prof -poseidon-tau=1e-3 -poseidon-print -S -o /dev/null \
; RUN:   -poseidon-error-sum=relative -poseidon-cache=%t/r 2>&1 | FileCheck %s

; Under relative the subgraph as written is priced as its candidates are, each
; operation rounding in its written format at its SumSqSens: 2 x 16 x v^2/3
; with v = 2^-53 for the two FP64 operations of hyp.
; hypot moves by at most the relative error of an argument, so a converted
; argument is charged at hypot's SumSqSens as a factor is: x, y and w at
; 16 x u^2/3 each (u = 2^-24).
; cos moves by at most the error of its argument, so the converted x of wave is
; charged at the bound SumSqGrad(c) x max|x|^2 = 4 x 5^2, times u^2/3.
; In pick the select holds the literal 1 or m, which the candidate computes in
; FP32, so reading it in FP32 converts nothing: x, z and w are the converted
; values, the select is not a fourth.

; CHECK-LABEL: Optimizing preprocess_hyp
; CHECK: relative accuracy cost of 'All FP64(0%) + FP32(100%)': own 3.789561e-14, first order 5.684342e-14, range bound 0.000000e+00
; CHECK: Initial AccuracyCost: 1.314768e-31
; CHECK-LABEL: Optimizing preprocess_wave
; CHECK: relative accuracy cost of 'All FP64(0%) + FP32(100%)': own 3.789561e-14, first order 1.894781e-14, range bound 1.184238e-13
; CHECK-LABEL: Optimizing preprocess_pick
; CHECK: relative accuracy cost of 'All FP64(0%) + FP32(100%)': own 5.684342e-14, first order 5.684342e-14, range bound 0.000000e+00

;--- tester.ll
define double @hyp(double %x, double %y, double %w) #0 {
entry:
  %h = call fast double @hypot(double %x, double %y)
  %n = fmul fast double %h, %w
  ret double %n
}

define double @hyp_opt(double %x, double %y, double %w) {
entry:
  %0 = tail call double (double (double, double, double)*, ...) @__poseidon_fp_optimize(double (double, double, double)* nonnull @hyp, double %x, double %y, double %w)
  ret double %0
}

define double @wave(double %x, double %z) #0 {
entry:
  %c = call fast double @cos(double %x)
  %n = fmul fast double %c, %z
  ret double %n
}

define double @wave_opt(double %x, double %z) {
entry:
  %0 = tail call double (double (double, double)*, ...) @__poseidon_fp_optimize(double (double, double)* nonnull @wave, double %x, double %z)
  ret double %0
}

define double @pick(double %x, double %z, double %w) #0 {
entry:
  %m = fmul fast double %x, %z
  %big = fcmp ogt double %m, 1.000000e+00
  %s = select i1 %big, double 1.000000e+00, double %m
  %t = fmul fast double %s, %w
  %r = fdiv fast double %t, %m
  ret double %r
}

define double @pick_opt(double %x, double %z, double %w) {
entry:
  %0 = tail call double (double (double, double, double)*, ...) @__poseidon_fp_optimize(double (double, double, double)* nonnull @pick, double %x, double %z, double %w)
  ret double %0
}

declare double @hypot(double, double)

declare double @cos(double)

declare double @__poseidon_fp_optimize(...)

attributes #0 = { "target-cpu"="x86-64" }

;--- prof/hyp.fpprofile
Entries = 100
CanonicalHash = ef45fd868c1b386e
0
	MinRes = 1.0
	MaxRes = 10.0
	SumSens = 40.0
	SumGrad = 20.0
	SumAbsGrad = 20.0
	SumSqGrad = 4.0
	SumSqSens = 16.0
	Exec = 100
	NumOperands = 2
	Operand[0] = [1.0, 5.0, 1.0]
	Operand[1] = [1.0, 2.0, 1.0]
1
	MinRes = 2.0
	MaxRes = 40.0
	SumSens = 40.0
	SumGrad = 10.0
	SumAbsGrad = 10.0
	SumSqGrad = 1.0
	SumSqSens = 16.0
	Exec = 100
	NumOperands = 2
	Operand[0] = [1.0, 10.0, 1.0]
	Operand[1] = [2.0, 4.0, 2.0]
;--- prof/wave.fpprofile
Entries = 100
CanonicalHash = 950cac757a7a7f18
0
	MinRes = -1.0
	MaxRes = 1.0
	SumSens = 40.0
	SumGrad = 20.0
	SumAbsGrad = 20.0
	SumSqGrad = 4.0
	SumSqSens = 16.0
	Exec = 100
	NumOperands = 1
	Operand[0] = [1.0, 5.0, 1.0]
1
	MinRes = -4.0
	MaxRes = 4.0
	SumSens = 40.0
	SumGrad = 10.0
	SumAbsGrad = 10.0
	SumSqGrad = 1.0
	SumSqSens = 16.0
	Exec = 100
	NumOperands = 2
	Operand[0] = [-1.0, 1.0, 0.5]
	Operand[1] = [2.0, 4.0, 2.0]
;--- prof/pick.fpprofile
Entries = 100
CanonicalHash = 816036005cc7fd54
0
	MinRes = 0.5
	MaxRes = 2.0
	SumSens = 40.0
	SumGrad = 20.0
	SumAbsGrad = 20.0
	SumSqGrad = 4.0
	SumSqSens = 16.0
	Exec = 100
	NumOperands = 2
	Operand[0] = [0.5, 1.0, 0.5]
	Operand[1] = [1.0, 2.0, 1.0]
1
	MinRes = 1.0
	MaxRes = 4.0
	SumSens = 40.0
	SumGrad = 10.0
	SumAbsGrad = 10.0
	SumSqGrad = 1.0
	SumSqSens = 16.0
	Exec = 100
	NumOperands = 2
	Operand[0] = [0.5, 1.0, 0.5]
	Operand[1] = [2.0, 4.0, 2.0]
2
	MinRes = 1.0
	MaxRes = 8.0
	SumSens = 40.0
	SumGrad = 10.0
	SumAbsGrad = 10.0
	SumSqGrad = 1.0
	SumSqSens = 16.0
	Exec = 100
	NumOperands = 2
	Operand[0] = [1.0, 4.0, 1.0]
	Operand[1] = [0.5, 2.0, 0.5]
