; RUN: rm -rf %t && split-file %s %t
; RUN: %opt %t/tester.ll %newLoadEnzyme -passes="poseidon,poseidon-finalize" \
; RUN:   -poseidon-enable-algebraic=false -poseidon-cost-model=%cost_models/cm_cpu_native.csv \
; RUN:   -poseidon-profile-use=%t/prof -poseidon-tau=1e-3 -poseidon-print -poseidon-error-sum=relative \
; RUN:   -poseidon-precision-tier-step=50 -poseidon-cache=%t/c -S -o /dev/null 2>&1 | FileCheck %s

; Every value is 1, and an operation the loops run 100 times has a SumSqSens of
; 100. In argument, entered once and without an operation outside its loop, the 100 conversions of %y are one rounding and add up in %s:
; they cost 100 x 100 x u^2/3. Those of %z reach one element each, at
; 100 x u^2/3 in all, as do those of %v, a new value each time.
; In producer the conversions of %a are all that reads it, so they cost its own
; SumSqSens of 10000.
; In arm %t is %c, computed once, at up to 100 executions: its SumSqSens says
; nothing about them, and the addend is bound by its range. Each sum with it
; cuts off the same digits, so that the roundings of %f add up.
; In dead %p feeds no output.
; In reload %a is loaded in each iteration, but the loop writes to another
; object only: its 100 conversions add up in %s like those of an argument. Those
; of %l, which the loop updates, do not.
; In stored what comes of %y goes to an array that a second loop sums, and in
; nested to the elements that the outer loop, whose iterations no profiled
; operation counts, updates: either way its conversions add up. In last only the
; last iteration's reaches the output, and its gradient alone is not 0: %y
; counts as one read, at u^2/3.

; CHECK-LABEL: Optimizing preprocess_argument
; CHECK: relative accuracy cost of 'All FP64(0%) + FP32(100%)': own {{.*}}, first order 1.207923e-11, range bound 0.000000e+00;
; CHECK-LABEL: Optimizing preprocess_producer
; CHECK: relative accuracy cost of 'All FP64(50%) + FP32(50%)': own {{.*}}, first order 1.196080e-11, range bound 0.000000e+00;
; CHECK-LABEL: Optimizing preprocess_arm
; CHECK: relative accuracy cost of 'All FP64(0%) + FP32(100%)': own 1.196080e-11, {{.*}}; fma addends: own 0, carried 0, zero 0, range 2
; CHECK-LABEL: Optimizing preprocess_dead
; CHECK: relative accuracy cost of 'All FP64(0%) + FP32(100%)': own 3.552714e-13
; CHECK-LABEL: Optimizing preprocess_reload
; CHECK: relative accuracy cost of 'All FP64(0%) + FP32(100%)': own {{.*}}, first order 1.207923e-11, range bound 0.000000e+00;
; CHECK-LABEL: Optimizing preprocess_stored
; CHECK: relative accuracy cost of 'All FP64(0%) + FP32(100%)': own {{.*}}, first order 1.231607e-11, range bound 0.000000e+00;
; CHECK-LABEL: Optimizing preprocess_nested
; CHECK: relative accuracy cost of 'All FP64(0%) + FP32(100%)': own {{.*}}, first order 1.196080e-11, range bound 1.184238e-13;
; CHECK-LABEL: Optimizing preprocess_last
; CHECK: relative accuracy cost of 'All FP64(0%) + FP32(100%)': own {{.*}}, first order 2.368476e-15, range bound 0.000000e+00;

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
  ret double %s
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

define double @reload(ptr %in, ptr %a, ptr %out) #0 {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %next, %loop ]
  %sum = phi double [ 0.0, %entry ], [ %s, %loop ]
  %pv = getelementptr inbounds double, ptr %in, i64 %i
  %v = load double, ptr %pv, align 8
  %c = load double, ptr %a, align 8
  %m = fmul double %v, %c
  %s = fadd double %sum, %m
  %l = load double, ptr %out, align 8
  %e = fmul double %s, %l
  store double %e, ptr %out, align 8
  %next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %next, 100
  br i1 %done, label %exit, label %loop

exit:
  ret double %s
}

define double @reload_opt(ptr %in, ptr %a, ptr %out) {
  %r = tail call double (ptr, ...) @__poseidon_fp_optimize(ptr nonnull @reload, metadata !"enzyme_const", ptr %in, metadata !"enzyme_const", ptr %a, metadata !"enzyme_const", ptr %out)
  ret double %r
}

define double @stored(ptr %in, ptr noalias %t, double %y) #0 {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %next, %loop ]
  %pv = getelementptr inbounds double, ptr %in, i64 %i
  %v = load double, ptr %pv, align 8
  %m = fmul double %v, %y
  %q = fmul double %m, %v
  %pt = getelementptr inbounds double, ptr %t, i64 %i
  store double %q, ptr %pt, align 8
  %next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %next, 100
  br i1 %done, label %sums, label %loop

sums:
  %j = phi i64 [ 0, %loop ], [ %jnext, %sums ]
  %sum = phi double [ 0.0, %loop ], [ %s, %sums ]
  %pj = getelementptr inbounds double, ptr %t, i64 %j
  %p = load double, ptr %pj, align 8
  %s = fadd double %sum, %p
  %jnext = add nuw nsw i64 %j, 1
  %jdone = icmp eq i64 %jnext, 100
  br i1 %jdone, label %exit, label %sums

exit:
  ret double %s
}

define double @stored_opt(ptr %in, ptr %t, double %y) {
  %r = tail call double (ptr, ...) @__poseidon_fp_optimize(ptr nonnull @stored, metadata !"enzyme_const", ptr %in, metadata !"enzyme_const", ptr %t, double %y)
  ret double %r
}

define double @nested(ptr %in, ptr noalias %out, double %y) #0 {
entry:
  br label %rows

rows:
  %i = phi i64 [ 0, %entry ], [ %next, %latch ]
  %row = getelementptr inbounds [10 x double], ptr %in, i64 %i
  br label %loop

loop:
  %j = phi i64 [ 0, %rows ], [ %jnext, %loop ]
  %pv = getelementptr inbounds double, ptr %row, i64 %j
  %v = load double, ptr %pv, align 8
  %m = fmul double %v, %y
  %po = getelementptr inbounds double, ptr %out, i64 %j
  %o = load double, ptr %po, align 8
  %s = fadd double %o, %m
  store double %s, ptr %po, align 8
  %jnext = add nuw nsw i64 %j, 1
  %jdone = icmp eq i64 %jnext, 10
  br i1 %jdone, label %latch, label %loop

latch:
  %next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %next, 10
  br i1 %done, label %exit, label %rows

exit:
  %r = load double, ptr %out, align 8
  ret double %r
}

define double @nested_opt(ptr %in, ptr %out, double %y) {
  %r = tail call double (ptr, ...) @__poseidon_fp_optimize(ptr nonnull @nested, metadata !"enzyme_const", ptr %in, metadata !"enzyme_const", ptr %out, double %y)
  ret double %r
}

define double @last(ptr %in, double %y) #0 {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %next, %loop ]
  %before = phi double [ 0.0, %entry ], [ %m, %loop ]
  %pv = getelementptr inbounds double, ptr %in, i64 %i
  %v = load double, ptr %pv, align 8
  %m = fmul double %v, %y
  %next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %next, 100
  br i1 %done, label %exit, label %loop

exit:
  %r = fadd double %before, %m
  ret double %r
}

define double @last_opt(ptr %in, double %y) {
  %r = tail call double (ptr, ...) @__poseidon_fp_optimize(ptr nonnull @last, metadata !"enzyme_const", ptr %in, double %y)
  ret double %r
}

declare double @llvm.fmuladd.f64(double, double, double)
declare double @sqrt(double)
declare double @__poseidon_fp_optimize(ptr, ...)

attributes #0 = { "target-cpu"="x86-64" }

;--- prof/argument.fpprofile
Entries = 1
CanonicalHash = 3aff46d9c586c006
0
	MinRes = 1.0
	MaxRes = 1.0
	SumSens = 100.0
	SumGrad = 100.0
	SumAbsGrad = 100.0
	SumSqGrad = 100.0
	SumSqSens = 100.0
	Exec = 100
	NumOperands = 2
	Operand[0] = [1.0, 1.0, 1.0]
	Operand[1] = [1.0, 1.0, 1.0]
1
	MinRes = 1.0
	MaxRes = 1.0
	SumSens = 100.0
	SumGrad = 100.0
	SumAbsGrad = 100.0
	SumSqGrad = 100.0
	SumSqSens = 100.0
	Exec = 100
	NumOperands = 2
	Operand[0] = [1.0, 1.0, 1.0]
	Operand[1] = [1.0, 1.0, 1.0]
2
	MinRes = 1.0
	MaxRes = 1.0
	SumSens = 100.0
	SumGrad = 100.0
	SumAbsGrad = 100.0
	SumSqGrad = 100.0
	SumSqSens = 100.0
	Exec = 100
	NumOperands = 2
	Operand[0] = [1.0, 1.0, 1.0]
	Operand[1] = [1.0, 1.0, 1.0]
;--- prof/producer.fpprofile
Entries = 1
CanonicalHash = d7aead26fe61f4a3
0
	MinRes = 1.0
	MaxRes = 1.0
	SumSens = 101.0
	SumGrad = 100.0
	SumAbsGrad = 100.0
	SumSqGrad = 10000.0
	SumSqSens = 10000.0
	Exec = 1
	NumOperands = 2
	Operand[0] = [1.0, 1.0, 1.0]
	Operand[1] = [1.0, 1.0, 1.0]
1
	MinRes = 1.0
	MaxRes = 1.0
	SumSens = 99.0
	SumGrad = 100.0
	SumAbsGrad = 100.0
	SumSqGrad = 100.0
	SumSqSens = 100.0
	Exec = 100
	NumOperands = 2
	Operand[0] = [1.0, 1.0, 1.0]
	Operand[1] = [1.0, 1.0, 1.0]
2
	MinRes = 1.0
	MaxRes = 1.0
	SumSens = 100.0
	SumGrad = 100.0
	SumAbsGrad = 100.0
	SumSqGrad = 100.0
	SumSqSens = 100.0
	Exec = 100
	NumOperands = 2
	Operand[0] = [1.0, 1.0, 1.0]
	Operand[1] = [1.0, 1.0, 1.0]
3
	MinRes = 1.0
	MaxRes = 1.0
	SumSens = 102.0
	SumGrad = 1.0
	SumAbsGrad = 1.0
	SumSqGrad = 1.0
	SumSqSens = 1.0
	Exec = 1
	NumOperands = 2
	Operand[0] = [1.0, 1.0, 1.0]
	Operand[1] = [1.0, 1.0, 1.0]
;--- prof/arm.fpprofile
Entries = 1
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
	SumSens = 100.0
	SumGrad = 100.0
	SumAbsGrad = 100.0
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
	SumSens = 100.0
	SumGrad = 100.0
	SumAbsGrad = 100.0
	SumSqGrad = 100.0
	SumSqSens = 100.0
	Exec = 100
	NumOperands = 2
	Operand[0] = [1.0, 1.0, 1.0]
	Operand[1] = [1.0, 1.0, 1.0]
;--- prof/dead.fpprofile
Entries = 1
CanonicalHash = 820149d0d59e92b3
0
	MinRes = 1.0
	MaxRes = 1.0
	SumSens = 100.0
	SumGrad = 100.0
	SumAbsGrad = 100.0
	SumSqGrad = 100.0
	SumSqSens = 100.0
	Exec = 100
	NumOperands = 2
	Operand[0] = [1.0, 1.0, 1.0]
	Operand[1] = [1.0, 1.0, 1.0]
1
	MinRes = 1.0
	MaxRes = 1.0
	SumSens = 100.0
	SumGrad = 0.0
	SumAbsGrad = 0.0
	SumSqGrad = 0.0
	SumSqSens = 100.0
	Exec = 100
	NumOperands = 1
	Operand[0] = [1.0, 1.0, 1.0]
2
	MinRes = 1.0
	MaxRes = 1.0
	SumSens = 100.0
	SumGrad = 100.0
	SumAbsGrad = 100.0
	SumSqGrad = 100.0
	SumSqSens = 100.0
	Exec = 100
	NumOperands = 2
	Operand[0] = [1.0, 1.0, 1.0]
	Operand[1] = [1.0, 1.0, 1.0]
;--- prof/reload.fpprofile
Entries = 1
CanonicalHash = a3218c32f7dc1e7b
0
	MinRes = 1.0
	MaxRes = 1.0
	SumSens = 100.0
	SumGrad = 100.0
	SumAbsGrad = 100.0
	SumSqGrad = 100.0
	SumSqSens = 100.0
	Exec = 100
	NumOperands = 2
	Operand[0] = [1.0, 1.0, 1.0]
	Operand[1] = [1.0, 1.0, 1.0]
1
	MinRes = 1.0
	MaxRes = 1.0
	SumSens = 100.0
	SumGrad = 100.0
	SumAbsGrad = 100.0
	SumSqGrad = 100.0
	SumSqSens = 100.0
	Exec = 100
	NumOperands = 2
	Operand[0] = [1.0, 1.0, 1.0]
	Operand[1] = [1.0, 1.0, 1.0]
2
	MinRes = 1.0
	MaxRes = 1.0
	SumSens = 100.0
	SumGrad = 100.0
	SumAbsGrad = 100.0
	SumSqGrad = 100.0
	SumSqSens = 100.0
	Exec = 100
	NumOperands = 2
	Operand[0] = [1.0, 1.0, 1.0]
	Operand[1] = [1.0, 1.0, 1.0]
;--- prof/stored.fpprofile
Entries = 1
CanonicalHash = 48365378e248ba29
0
	MinRes = 1.0
	MaxRes = 1.0
	SumSens = 100.0
	SumGrad = 100.0
	SumAbsGrad = 100.0
	SumSqGrad = 100.0
	SumSqSens = 100.0
	Exec = 100
	NumOperands = 2
	Operand[0] = [1.0, 1.0, 1.0]
	Operand[1] = [1.0, 1.0, 1.0]
1
	MinRes = 1.0
	MaxRes = 1.0
	SumSens = 100.0
	SumGrad = 100.0
	SumAbsGrad = 100.0
	SumSqGrad = 100.0
	SumSqSens = 100.0
	Exec = 100
	NumOperands = 2
	Operand[0] = [1.0, 1.0, 1.0]
	Operand[1] = [1.0, 1.0, 1.0]
2
	MinRes = 1.0
	MaxRes = 1.0
	SumSens = 100.0
	SumGrad = 100.0
	SumAbsGrad = 100.0
	SumSqGrad = 100.0
	SumSqSens = 100.0
	Exec = 100
	NumOperands = 2
	Operand[0] = [1.0, 1.0, 1.0]
	Operand[1] = [1.0, 1.0, 1.0]
;--- prof/nested.fpprofile
Entries = 1
CanonicalHash = 7920f5961f03d9ca
0
	MinRes = 1.0
	MaxRes = 1.0
	SumSens = 100.0
	SumGrad = 100.0
	SumAbsGrad = 100.0
	SumSqGrad = 100.0
	SumSqSens = 100.0
	Exec = 100
	NumOperands = 2
	Operand[0] = [1.0, 1.0, 1.0]
	Operand[1] = [1.0, 1.0, 1.0]
1
	MinRes = 1.0
	MaxRes = 1.0
	SumSens = 100.0
	SumGrad = 100.0
	SumAbsGrad = 100.0
	SumSqGrad = 100.0
	SumSqSens = 100.0
	Exec = 100
	NumOperands = 2
	Operand[0] = [1.0, 1.0, 1.0]
	Operand[1] = [1.0, 1.0, 1.0]
;--- prof/last.fpprofile
Entries = 1
CanonicalHash = bd393e4a7894ad8c
0
	MinRes = 1.0
	MaxRes = 1.0
	SumSens = 1.0
	SumGrad = 1.0
	SumAbsGrad = 1.0
	SumSqGrad = 1.0
	SumSqSens = 1.0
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
	SumSqGrad = 1.0
	SumSqSens = 1.0
	Exec = 1
	NumOperands = 2
	Operand[0] = [1.0, 1.0, 1.0]
	Operand[1] = [1.0, 1.0, 1.0]
