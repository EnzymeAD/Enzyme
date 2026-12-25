; RUN: rm -rf %t && split-file %s %t
; RUN: %opt %t/tester.ll %newLoadEnzyme -passes="poseidon,poseidon-finalize" \
; RUN:   -poseidon-enable-algebraic=false -poseidon-cost-model=%cost_models/cm_cpu_native.csv \
; RUN:   -poseidon-profile-use=%t/prof -poseidon-tau=1e-3 -poseidon-print -poseidon-error-sum=relative \
; RUN:   -poseidon-cache=%t/c -S -o /dev/null 2>&1 | FileCheck %s

; In under, x is 1e-50 at some executions and at most 1: the conversion to FP32
; loses at most the least normal value there, not x at every execution, so x
; costs what y does, u^2/3 x SumSqGrad(a).
; In unseen, x - y cancels to 1e-15 and only decides a comparison, so its
; measured gradient is 0. The sensitivity floor gives it a gradient of 1e-6 of
; the site's largest sensitivity over 1e-15; the operands' roundings are not
; charged at that gradient times 1.
; In root, x is 1e-97 at some executions, where the square root's gradient is
; 1e49: SumSqGrad says nothing about what those executions lose. The profile's
; SumSqSensSubnormal does, 1e-60 of the operations and, through the maximum that
; returns x, of the conversion of x.

; CHECK-LABEL: Optimizing preprocess_under
; CHECK: relative accuracy cost of 'All FP64(0%) + FP32(100%)': own {{.*}}, first order {{.*}}, range bound 9.473903e-15;
; CHECK-LABEL: Optimizing preprocess_unseen
; CHECK: sensitivity floor raised the accuracy weight of 2 of 4 profiled instruction(s)
; CHECK: relative accuracy cost of 'All FP64(0%) + FP32(100%)': own 0.000000e+00, first order 0.000000e+00, range bound 0.000000e+00;
; CHECK-LABEL: Optimizing preprocess_root
; CHECK: relative accuracy cost of 'All FP64(0%) + FP32(100%)': own {{.*}}e-15, first order {{.*}}e-15, range bound 0.000000e+00;

;--- tester.ll
define double @under(double %x, double %y, double %z) #0 {
entry:
  %a = fadd fast double %x, %y
  %b = fmul fast double %a, %z
  ret double %b
}

define double @under_opt(double %x, double %y, double %z) {
entry:
  %0 = tail call double (double (double, double, double)*, ...) @__poseidon_fp_optimize(double (double, double, double)* nonnull @under, double %x, double %y, double %z)
  ret double %0
}

define double @unseen(double %x, double %y, double %z) #0 {
entry:
  %d = fsub double %x, %y
  %e = fmul double %d, %z
  %c = fcmp olt double %e, 1.0
  %r = fmul double %x, %y
  %s = fmul double %r, %z
  %o = select i1 %c, double %s, double %x
  ret double %o
}

define double @unseen_opt(double %x, double %y, double %z) {
entry:
  %0 = tail call double (double (double, double, double)*, ...) @__poseidon_fp_optimize(double (double, double, double)* nonnull @unseen, double %x, double %y, double %z)
  ret double %0
}

define double @root(double %x) #0 {
entry:
  %m = call double @llvm.maxnum.f64(double %x, double 0.0)
  %s = fmul double %m, 5.625e-01
  %r = call double @llvm.sqrt.f64(double %s)
  ret double %r
}

define double @root_opt(double %x) {
entry:
  %0 = tail call double (double (double)*, ...) @__poseidon_fp_optimize(double (double)* nonnull @root, double %x)
  ret double %0
}

declare double @llvm.maxnum.f64(double, double)
declare double @llvm.sqrt.f64(double)

declare double @__poseidon_fp_optimize(...)

attributes #0 = { "target-cpu"="x86-64" }

;--- prof/under.fpprofile
Entries = 100
CanonicalHash = f623d3d085ae29d4
0
	MinRes = 1.0
	MaxRes = 2.0
	SumSens = 10.0
	SumGrad = 20.0
	SumAbsGrad = 20.0
	SumSqGrad = 4.0
	SumSqSens = 1.0
	Exec = 100
	NumOperands = 2
	Operand[0] = [1.0e-50, 1.0, 1.0e-50]
	Operand[1] = [0.5, 1.0, 0.5]
1
	MinRes = 1.0
	MaxRes = 4.0
	SumSens = 10.0
	SumGrad = 10.0
	SumAbsGrad = 10.0
	SumSqGrad = 1.0
	SumSqSens = 1.0
	Exec = 100
	NumOperands = 2
	Operand[0] = [1.0, 2.0, 1.0]
	Operand[1] = [1.0, 2.0, 1.0]
;--- prof/unseen.fpprofile
Entries = 100
CanonicalHash = 5c84b8af8eba098e
0
	MinRes = -1.0e-15
	MaxRes = 1.0e-15
	SumSens = 0.0
	SumGrad = 0.0
	SumAbsGrad = 0.0
	SumSqGrad = 0.0
	SumSqSens = 0.0
	Exec = 100
	NumOperands = 2
	Operand[0] = [0.5, 1.0, 0.5]
	Operand[1] = [0.5, 1.0, 0.5]
1
	MinRes = -1.0e-15
	MaxRes = 1.0e-15
	SumSens = 0.0
	SumGrad = 0.0
	SumAbsGrad = 0.0
	SumSqGrad = 0.0
	SumSqSens = 0.0
	Exec = 100
	NumOperands = 2
	Operand[0] = [-1.0e-15, 1.0e-15, 1.0e-20]
	Operand[1] = [0.5, 1.0, 0.5]
2
	MinRes = 0.25
	MaxRes = 1.0
	SumSens = 40.0
	SumGrad = 20.0
	SumAbsGrad = 20.0
	SumSqGrad = 4.0
	SumSqSens = 16.0
	Exec = 100
	NumOperands = 2
	Operand[0] = [0.5, 1.0, 0.5]
	Operand[1] = [0.5, 1.0, 0.5]
3
	MinRes = 0.125
	MaxRes = 1.0
	SumSens = 40.0
	SumGrad = 10.0
	SumAbsGrad = 10.0
	SumSqGrad = 1.0
	SumSqSens = 16.0
	Exec = 100
	NumOperands = 2
	Operand[0] = [0.25, 1.0, 0.25]
	Operand[1] = [0.5, 1.0, 0.5]
;--- prof/root.fpprofile
Entries = 100
CanonicalHash = 2de44039894232aa
0
	MinRes = 0.0
	MaxRes = 16.0
	SumSens = 10.0
	SumGrad = 1.0e50
	SumAbsGrad = 1.0e50
	SumSqGrad = 1.0e99
	SumSqSens = 1.0
	SumSqSensSubnormal = 1.0e-60
	Exec = 100
	NumOperands = 2
	Operand[0] = [-2.0, 16.0, 1.0e-97]
	Operand[1] = [0.0, 0.0, 0.0]
1
	MinRes = 0.0
	MaxRes = 9.0
	SumSens = 10.0
	SumGrad = 1.0e50
	SumAbsGrad = 1.0e50
	SumSqGrad = 1.0e99
	SumSqSens = 1.0
	SumSqSensSubnormal = 1.0e-60
	Exec = 100
	NumOperands = 2
	Operand[0] = [0.0, 16.0, 1.0e-97]
	Operand[1] = [5.625e-1, 5.625e-1, 5.625e-1]
2
	MinRes = 0.0
	MaxRes = 3.0
	SumSens = 10.0
	SumGrad = 1.0e50
	SumAbsGrad = 1.0e50
	SumSqGrad = 1.0
	SumSqSens = 1.0
	SumSqSensSubnormal = 1.0e-60
	Exec = 100
	NumOperands = 1
	Operand[0] = [0.0, 9.0, 5.625e-98]
