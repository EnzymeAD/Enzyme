; DEFINE: %{opt} = %opt %t/tester.ll %newLoadEnzyme -passes="poseidon,poseidon-finalize" \
; DEFINE:   -poseidon-enable-algebraic=false -poseidon-cost-model=%cost_models/cm_cpu_native.csv \
; DEFINE:   -poseidon-profile-use=%t/prof -poseidon-tau=1e-3 -poseidon-print -S -o /dev/null
; RUN: rm -rf %t && split-file %s %t
; RUN: %{opt} -poseidon-error-sum=relative -poseidon-cache=%t/r 2>&1 | FileCheck %s
; RUN: %{opt} -poseidon-error-sum=squares -poseidon-cache=%t/s 2>&1 | FileCheck --check-prefix=SQUARES %s

; Under relative a precision candidate's accuracy cost is first order: each
; operation it lowers rounds relative to its own result (u^2/3 with u = 2^-24
; for FP32) at the operation's SumSqSens, and so does each argument it
; converts, charged at its consumer. In prod every argument is a factor of a
; product: FP32 costs 5 x 16 x u^2/3 (m, x, z, n, w), the split 3 x 16 x u^2/3.
; In cancel x + y cancels: the two converted terms are charged at the bound
; SumSqGrad(a) x max|operand|^2 = 4 x (1.000001e6)^2 each, above the sampled
; squares cost, so the cancellation is never priced below its range bound.
; In fmac the fma's product x * z cancels against y: each converted factor is
; charged as a term, at SumSqGrad(f) x (max|x| x max|z|)^2, not at the fma's
; small result. In fmaown the addend c has the fma as its only use, in its
; block, so x * z = f - c bounds the product's moment by
; 2 (SumSqSens(f) + SumSqSens(c)), far below the range bound. Both operations
; of either read z, whose one rounding costs the square of the sum of the root
; costs: (2 + 1)^2 x u^2/3 in fmaown.
; In zread m * zero is always 0: lowering it alone (30%) converts m, which
; the fma still reads in FP64, so m's rounding reaches the output only through
; that read, at its SumSqSens 0, not at m's own SumSqSens of 16.
; In fprod the program is written in FP32: the split computes one product in
; FP64 and leaves the other in FP32, where it still rounds, at 16 x u^2/3, so
; the split is not priced as exact.

; CHECK-LABEL: Optimizing preprocess_prod
; CHECK: relative accuracy cost of 'All FP64(0%) + FP32(100%)': own 3.789561e-14, first order 5.684342e-14, range bound 0.000000e+00
; CHECK: {{^}}9.473903e-14{{[[:space:]]+}}-2.000000e+02{{[[:space:]]+}}All FP64(0%) + FP32(100%)
; CHECK-NEXT: {{^}}5.684342e-14{{[[:space:]]+}}0.000000e+00{{[[:space:]]+}}All FP64(50%) + FP32(50%)
; CHECK: preprocess_prod: tau=1.000000e-03 S=3.200000e+01 {{.*}} rel=5.441135e-08
; CHECK-LABEL: Optimizing preprocess_cancel
; CHECK: relative accuracy cost of 'All FP64(0%) + FP32(100%)': own 2.368476e-15, first order 1.184238e-15, range bound 9.473922e-03
; CHECK: {{^}}9.473922e-03{{[[:space:]]+}}-2.000000e+02{{[[:space:]]+}}All FP64(0%) + FP32(100%)
; CHECK: preprocess_cancel: tau=1.000000e-03 {{.*}} accCost=0.000000e+00
; CHECK: [poseidon] pin: {{$}}
; CHECK-LABEL: Optimizing preprocess_fmac
; CHECK: relative accuracy cost of 'All FP64(0%) + FP32(100%)': own 2.368476e-15, first order 2.372028e-12, range bound 1.424166e-08; fma addends: own 0, carried 0, zero 0, range 2
; CHECK: preprocess_fmac: tau=1.000000e-03 {{.*}} accCost=1.424404e-08 rel=8.439205e-05
; CHECK-LABEL: Optimizing preprocess_fmaown
; CHECK: relative accuracy cost of 'All FP64(0%) + FP32(100%)': own 2.368476e-15, first order 4.736952e-15, range bound 1.184238e-14; fma addends: own 2, carried 0, zero 0, range 0
; CHECK: preprocess_fmaown: tau=1.000000e-03 {{.*}} accCost=1.894781e-14 rel=9.733398e-08
; CHECK-LABEL: Optimizing preprocess_zread
; CHECK: relative accuracy cost of 'All FP64(70%) + FP32(30%)': own 0.000000e+00, first order 0.000000e+00, range bound 0.000000e+00
; CHECK-LABEL: Optimizing preprocess_fprod
; CHECK: relative accuracy cost of 'All FP64(50%) + FP32(50%)': own 6.573841e-32, first order 0.000000e+00, range bound 0.000000e+00; fma addends: own 0, carried 0, zero 0, range 0; as written 1.894781e-14

; SQUARES-LABEL: Optimizing preprocess_prod
; SQUARES: {{^}}7.396785e-13{{[[:space:]]+}}-2.000000e+02{{[[:space:]]+}}All FP64(0%) + FP32(100%)
; SQUARES-LABEL: Optimizing preprocess_cancel
; SQUARES: {{^}}1.414249e-03{{[[:space:]]+}}-2.000000e+02{{[[:space:]]+}}All FP64(0%) + FP32(100%)
; SQUARES-LABEL: Optimizing preprocess_fmac
; SQUARES: {{^}}6.237937e-10{{[[:space:]]+}}-2.000000e+02{{[[:space:]]+}}All FP64(0%) + FP32(100%)
; SQUARES-LABEL: Optimizing preprocess_fmaown
; SQUARES: {{^}}4.922012e-04{{[[:space:]]+}}-2.000000e+02{{[[:space:]]+}}All FP64(0%) + FP32(100%)

;--- tester.ll
define double @prod(double %x, double %z, double %w) #0 {
entry:
  %m = fmul fast double %x, %z
  %n = fmul fast double %m, %w
  ret double %n
}

define double @prod_opt(double %x, double %z, double %w) {
entry:
  %0 = tail call double (double (double, double, double)*, ...) @__poseidon_fp_optimize(double (double, double, double)* nonnull @prod, double %x, double %z, double %w)
  ret double %0
}

define double @cancel(double %x, double %y, double %z) #0 {
entry:
  %a = fadd fast double %x, %y
  %b = fmul fast double %a, %z
  ret double %b
}

define double @cancel_opt(double %x, double %y, double %z) {
entry:
  %0 = tail call double (double (double, double, double)*, ...) @__poseidon_fp_optimize(double (double, double, double)* nonnull @cancel, double %x, double %y, double %z)
  ret double %0
}

define double @fmac(double %x, double %z, double %y) #0 {
entry:
  %f = call fast double @llvm.fma.f64(double %x, double %z, double %y)
  %g = fmul fast double %f, %z
  ret double %g
}

define double @fmac_opt(double %x, double %z, double %y) {
entry:
  %0 = tail call double (double (double, double, double)*, ...) @__poseidon_fp_optimize(double (double, double, double)* nonnull @fmac, double %x, double %z, double %y)
  ret double %0
}

define double @fmaown(double %x, double %z, double %y) #0 {
entry:
  %c = fmul fast double %y, %z
  %f = call fast double @llvm.fma.f64(double %x, double %z, double %c)
  ret double %f
}

define double @fmaown_opt(double %x, double %z, double %y) {
entry:
  %0 = tail call double (double (double, double, double)*, ...) @__poseidon_fp_optimize(double (double, double, double)* nonnull @fmaown, double %x, double %z, double %y)
  ret double %0
}

define double @zread(double %x, double %z, double %w, double %zero) #0 {
entry:
  %m = fmul fast double %x, %z
  %s = fmul fast double %m, %zero
  %k = fmul fast double %m, %w
  %r = fadd fast double %k, %s
  ret double %r
}

define double @zread_opt(double %x, double %z, double %w, double %zero) {
entry:
  %0 = tail call double (double (double, double, double, double)*, ...) @__poseidon_fp_optimize(double (double, double, double, double)* nonnull @zread, double %x, double %z, double %w, double %zero)
  ret double %0
}

define float @fprod(float %x, float %z, float %w) #0 {
entry:
  %m = fmul fast float %x, %z
  %n = fmul fast float %m, %w
  ret float %n
}

define float @fprod_opt(float %x, float %z, float %w) {
entry:
  %0 = tail call float (float (float, float, float)*, ...) @__poseidon_fp_optimize(float (float, float, float)* nonnull @fprod, float %x, float %z, float %w)
  ret float %0
}

declare double @llvm.fma.f64(double, double, double)

declare double @__poseidon_fp_optimize(...)

attributes #0 = { "target-cpu"="x86-64" }

;--- prof/prod.fpprofile
Entries = 100
CanonicalHash = 0ef8adfab95bcec0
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
;--- prof/cancel.fpprofile
Entries = 100
CanonicalHash = f623d3d085ae29d4
0
	MinRes = -1.0
	MaxRes = 1.0
	SumSens = 10.0
	SumGrad = 20.0
	SumAbsGrad = 20.0
	SumSqGrad = 4.0
	SumSqSens = 1.0
	Exec = 100
	NumOperands = 2
	Operand[0] = [1.0e6, 1.000001e6, 1.0e6]
	Operand[1] = [-1.000001e6, -1.0e6, 1.0e6]
1
	MinRes = -2.0
	MaxRes = 2.0
	SumSens = 10.0
	SumGrad = 10.0
	SumAbsGrad = 10.0
	SumSqGrad = 1.0
	SumSqSens = 1.0
	Exec = 100
	NumOperands = 2
	Operand[0] = [-1.0, 1.0, 0.5]
	Operand[1] = [1.0, 2.0, 1.0]
;--- prof/fmac.fpprofile
Entries = 100
CanonicalHash = 86401332d20b7024
0
	MinRes = -1.0
	MaxRes = 1.0
	SumSens = 10.0
	SumGrad = 20.0
	SumAbsGrad = 20.0
	SumSqGrad = 4.0
	SumSqSens = 1.0
	Exec = 100
	NumOperands = 3
	Operand[0] = [1.0e3, 1.001e3, 1.0e3]
	Operand[1] = [1.0, 1.0, 1.0]
	Operand[2] = [-1.001e3, -1.0e3, 1.0e3]
1
	MinRes = -1.0
	MaxRes = 1.0
	SumSens = 10.0
	SumGrad = 10.0
	SumAbsGrad = 10.0
	SumSqGrad = 1.0
	SumSqSens = 1.0
	Exec = 100
	NumOperands = 2
	Operand[0] = [-1.0, 1.0, 0.5]
	Operand[1] = [1.0, 1.0, 1.0]
;--- prof/fmaown.fpprofile
Entries = 100
CanonicalHash = b9e1d7ee7bc35f53
0
	MinRes = -1.0
	MaxRes = 1.0
	SumSens = 10.0
	SumGrad = 10.0
	SumAbsGrad = 10.0
	SumSqGrad = 1.0
	SumSqSens = 1.0
	Exec = 100
	NumOperands = 2
	Operand[0] = [-1.0e3, 1.0e3, 1.0e-3]
	Operand[1] = [-1.0e3, 1.0e3, 1.0e-3]
1
	MinRes = -1.0
	MaxRes = 1.0
	SumSens = 10.0
	SumGrad = 10.0
	SumAbsGrad = 10.0
	SumSqGrad = 1.0
	SumSqSens = 1.0
	Exec = 100
	NumOperands = 3
	Operand[0] = [-1.0e3, 1.0e3, 1.0e-3]
	Operand[1] = [-1.0e3, 1.0e3, 1.0e-3]
	Operand[2] = [-1.0, 1.0, 1.0e-3]
;--- prof/zread.fpprofile
Entries = 100
CanonicalHash = 518bca21835d49ff
0
	MinRes = 1.0
	MaxRes = 4.0
	SumSens = 40.0
	SumGrad = 10.0
	SumAbsGrad = 10.0
	SumSqGrad = 1.0
	SumSqSens = 16.0
	Exec = 100
	NumOperands = 2
	Operand[0] = [1.0, 2.0, 1.0]
	Operand[1] = [1.0, 2.0, 1.0]
1
	MinRes = 0.0
	MaxRes = 0.0
	SumSens = 0.0
	SumGrad = 10.0
	SumAbsGrad = 10.0
	SumSqGrad = 1.0
	SumSqSens = 0.0
	Exec = 100
	NumOperands = 2
	Operand[0] = [1.0, 4.0, 1.0]
	Operand[1] = [0.0, 0.0, 0.0]
2
	MinRes = 1.0
	MaxRes = 8.0
	SumSens = 40.0
	SumGrad = 10.0
	SumAbsGrad = 10.0
	SumSqGrad = 1.0
	SumSqSens = 16.0
	Exec = 100
	NumOperands = 3
	Operand[0] = [1.0, 4.0, 1.0]
	Operand[1] = [1.0, 2.0, 1.0]
	Operand[2] = [0.0, 0.0, 0.0]
;--- prof/fprod.fpprofile
Entries = 100
CanonicalHash = 13533c333887fe04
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
