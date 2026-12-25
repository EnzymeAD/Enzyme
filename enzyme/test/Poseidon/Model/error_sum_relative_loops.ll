; RUN: rm -rf %t && split-file %s %t
; RUN: %opt %t/tester.ll %newLoadEnzyme -passes="poseidon,poseidon-finalize" \
; RUN:   -poseidon-enable-algebraic=false -poseidon-cost-model=%cost_models/cm_cpu_native.csv \
; RUN:   -poseidon-profile-use=%t/prof -poseidon-tau=1e-3 -poseidon-print -poseidon-error-sum=relative \
; RUN:   -poseidon-precision-tier-step=50 -poseidon-cache=%t/c -S -o /dev/null 2>&1 | FileCheck %s

; Every value is 1, and an operation the loops run 100 times has a SumSqSens of
; 100. In argument the 100 conversions of %y are one rounding and add up in %s:
; they cost 100 x 100 x u^2/3. Those of %z reach one element each, at
; 100 x u^2/3 in all, as do those of %v, a new value each time.
; In producer the conversions of %a are all that reads it, so they cost its own
; SumSqSens of 10000.
; In arm %t is %c, computed once, at up to 100 executions: its SumSqSens says
; nothing about them, and the addend is bound by its range.
; In dead %p feeds no output.

; CHECK-LABEL: Optimizing preprocess_argument
; CHECK: relative accuracy cost of 'All FP64(0%) + FP32(100%)': own {{.*}}, first order 1.207923e-11, range bound 0.000000e+00;
; CHECK-LABEL: Optimizing preprocess_producer
; CHECK: relative accuracy cost of 'All FP64(50%) + FP32(50%)': own {{.*}}, first order 1.196080e-11, range bound 0.000000e+00;
; CHECK-LABEL: Optimizing preprocess_arm
; CHECK: relative accuracy cost of 'All FP64(0%) + FP32(100%)': {{.*}}; fma addends: own 0, carried 0, zero 0, range 2
; CHECK-LABEL: Optimizing preprocess_dead
; CHECK: relative accuracy cost of 'All FP64(0%) + FP32(100%)': own 3.552714e-13

;--- tester.ll
define double @argument(ptr %in, ptr noalias %out, double %y, double %z) #0 {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %next, %loop ]
  %sum = phi double [ 0.0, %entry ], [ %s, %loop ]
  %pv = getelementptr inbounds double, ptr %in, i64 %i
  %v = load double, ptr %pv, align 8
  %m = fmul double %v, %y
  %s = fadd double %sum, %m
  %e = fmul double %m, %z
  %po = getelementptr inbounds double, ptr %out, i64 %i
  store double %e, ptr %po, align 8
  %next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %next, 100
  br i1 %done, label %exit, label %loop

exit:
  %r = fmul double %s, %s
  ret double %r
}

define double @argument_opt(ptr %in, ptr %out, double %y, double %z) {
  %r = tail call double (ptr, ...) @__poseidon_fp_optimize(ptr nonnull @argument, metadata !"enzyme_const", ptr %in, metadata !"enzyme_const", ptr %out, double %y, double %z)
  ret double %r
}

define double @producer(ptr %in, double %x, double %y) #0 {
entry:
  %a = fmul double %x, %y
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %next, %loop ]
  %sum = phi double [ 0.0, %entry ], [ %s, %loop ]
  %pv = getelementptr inbounds double, ptr %in, i64 %i
  %v = load double, ptr %pv, align 8
  %m = fmul double %v, %a
  %s = fadd double %sum, %m
  %next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %next, 100
  br i1 %done, label %exit, label %loop

exit:
  %r = fmul double %s, %s
  ret double %r
}

define double @producer_opt(ptr %in, double %x, double %y) {
  %r = tail call double (ptr, ...) @__poseidon_fp_optimize(ptr nonnull @producer, metadata !"enzyme_const", ptr %in, double %x, double %y)
  ret double %r
}

define double @arm(ptr %in, ptr noalias %n, double %x, double %y) #0 {
entry:
  %c = fmul double %x, %y
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %next, %join ]
  %sum = phi double [ 0.0, %entry ], [ %s, %join ]
  %pv = getelementptr inbounds double, ptr %in, i64 %i
  %v = load double, ptr %pv, align 8
  %odd = trunc i64 %i to i1
  br i1 %odd, label %then, label %else

then:
  store i32 1, ptr %n, align 4
  br label %join

else:
  %n1 = getelementptr inbounds i32, ptr %n, i64 1
  store i32 7, ptr %n1, align 4
  br label %join

join:
  %t = phi double [ %c, %then ], [ 0.0, %else ]
  %f = call double @llvm.fmuladd.f64(double %v, double %y, double %t)
  %s = fadd double %sum, %f
  %next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %next, 100
  br i1 %done, label %exit, label %loop

exit:
  ret double %s
}

define double @arm_opt(ptr %in, ptr %n, double %x, double %y) {
  %r = tail call double (ptr, ...) @__poseidon_fp_optimize(ptr nonnull @arm, metadata !"enzyme_const", ptr %in, metadata !"enzyme_const", ptr %n, double %x, double %y)
  ret double %r
}

define double @dead(double %x, double %z, double %w) #0 {
  %m = fmul double %x, %z
  %p = call double @sqrt(double %m)
  %n = fmul double %m, %w
  ret double %n
}

define double @dead_opt(double %x, double %z, double %w) {
  %r = tail call double (ptr, ...) @__poseidon_fp_optimize(ptr nonnull @dead, double %x, double %z, double %w)
  ret double %r
}

declare double @llvm.fmuladd.f64(double, double, double)
declare double @sqrt(double)
declare double @__poseidon_fp_optimize(ptr, ...)

attributes #0 = { "target-cpu"="x86-64" }

;--- prof/argument.fpprofile
CanonicalHash = 638d4faead3401ae
0
	MinRes = 1.0
	MaxRes = 1.0
	SumSens = 1.0
	SumGrad = 1.0
	SumAbsGrad = 1.0
	SumSqGrad = 100.0
	SumSqSens = 100.0
	Exec = 100
	NumOperands = 2
	Operand[0] = [1.0, 1.0, 1.0]
	Operand[1] = [1.0, 1.0, 1.0]
1
	MinRes = 1.0
	MaxRes = 1.0
	SumSens = 1.0
	SumGrad = 1.0
	SumAbsGrad = 1.0
	SumSqGrad = 100.0
	SumSqSens = 100.0
	Exec = 100
	NumOperands = 2
	Operand[0] = [1.0, 1.0, 1.0]
	Operand[1] = [1.0, 1.0, 1.0]
2
	MinRes = 1.0
	MaxRes = 1.0
	SumSens = 1.0
	SumGrad = 1.0
	SumAbsGrad = 1.0
	SumSqGrad = 100.0
	SumSqSens = 100.0
	Exec = 100
	NumOperands = 2
	Operand[0] = [1.0, 1.0, 1.0]
	Operand[1] = [1.0, 1.0, 1.0]
3
	MinRes = 1.0
	MaxRes = 1.0
	SumSens = 1.0
	SumGrad = 1.0
	SumAbsGrad = 1.0
	SumSqGrad = 1.0
	SumSqSens = 1.0
	Exec = 1
	NumOperands = 2
	Operand[0] = [1.0, 1.0, 1.0]
	Operand[1] = [1.0, 1.0, 1.0]
;--- prof/producer.fpprofile
CanonicalHash = d7aead26fe61f4a3
0
	MinRes = 1.0
	MaxRes = 1.0
	SumSens = 4.0
	SumGrad = 1.0
	SumAbsGrad = 1.0
	SumSqGrad = 10000.0
	SumSqSens = 10000.0
	Exec = 1
	NumOperands = 2
	Operand[0] = [1.0, 1.0, 1.0]
	Operand[1] = [1.0, 1.0, 1.0]
1
	MinRes = 1.0
	MaxRes = 1.0
	SumSens = 1.0
	SumGrad = 1.0
	SumAbsGrad = 1.0
	SumSqGrad = 100.0
	SumSqSens = 100.0
	Exec = 100
	NumOperands = 2
	Operand[0] = [1.0, 1.0, 1.0]
	Operand[1] = [1.0, 1.0, 1.0]
2
	MinRes = 1.0
	MaxRes = 1.0
	SumSens = 2.0
	SumGrad = 1.0
	SumAbsGrad = 1.0
	SumSqGrad = 100.0
	SumSqSens = 100.0
	Exec = 100
	NumOperands = 2
	Operand[0] = [1.0, 1.0, 1.0]
	Operand[1] = [1.0, 1.0, 1.0]
3
	MinRes = 1.0
	MaxRes = 1.0
	SumSens = 8.0
	SumGrad = 1.0
	SumAbsGrad = 1.0
	SumSqGrad = 1.0
	SumSqSens = 1.0
	Exec = 1
	NumOperands = 2
	Operand[0] = [1.0, 1.0, 1.0]
	Operand[1] = [1.0, 1.0, 1.0]
;--- prof/arm.fpprofile
CanonicalHash = 9d39752959896b24
0
	MinRes = 1.0
	MaxRes = 1.0
	SumSens = 1.0
	SumGrad = 1.0
	SumAbsGrad = 1.0
	SumSqGrad = 1.0
	SumSqSens = 1.0
	Exec = 1
	NumOperands = 2
	Operand[0] = [1.0, 1.0, 1.0]
	Operand[1] = [1.0, 1.0, 1.0]
1
	MinRes = 1.0
	MaxRes = 1.0
	SumSens = 1.0
	SumGrad = 1.0
	SumAbsGrad = 1.0
	SumSqGrad = 100.0
	SumSqSens = 100.0
	Exec = 100
	NumOperands = 3
	Operand[0] = [1.0, 1.0, 1.0]
	Operand[1] = [1.0, 1.0, 1.0]
	Operand[2] = [1.0, 1.0, 1.0]
2
	MinRes = 1.0
	MaxRes = 1.0
	SumSens = 1.0
	SumGrad = 1.0
	SumAbsGrad = 1.0
	SumSqGrad = 100.0
	SumSqSens = 100.0
	Exec = 100
	NumOperands = 2
	Operand[0] = [1.0, 1.0, 1.0]
	Operand[1] = [1.0, 1.0, 1.0]
;--- prof/dead.fpprofile
CanonicalHash = 820149d0d59e92b3
0
	MinRes = 1.0
	MaxRes = 1.0
	SumSens = 1.0
	SumGrad = 1.0
	SumAbsGrad = 1.0
	SumSqGrad = 100.0
	SumSqSens = 100.0
	Exec = 100
	NumOperands = 2
	Operand[0] = [1.0, 1.0, 1.0]
	Operand[1] = [1.0, 1.0, 1.0]
1
	MinRes = 1.0
	MaxRes = 1.0
	SumSens = 1.0
	SumGrad = 1.0
	SumAbsGrad = 1.0
	SumSqGrad = 0.0
	SumSqSens = 100.0
	Exec = 100
	NumOperands = 1
	Operand[0] = [1.0, 1.0, 1.0]
2
	MinRes = 1.0
	MaxRes = 1.0
	SumSens = 1.0
	SumGrad = 1.0
	SumAbsGrad = 1.0
	SumSqGrad = 100.0
	SumSqSens = 100.0
	Exec = 100
	NumOperands = 2
	Operand[0] = [1.0, 1.0, 1.0]
	Operand[1] = [1.0, 1.0, 1.0]
