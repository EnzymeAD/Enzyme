; RUN: rm -rf %t && split-file %s %t
; RUN: %opt %t/site.ll %newLoadEnzyme -passes="poseidon,poseidon-finalize" -poseidon-profile-use=%t/prof \
; RUN:   -poseidon-early-prune -poseidon-enable-algebraic=false -poseidon-cost-model=%cost_models/cm_cpu_native.csv \
; RUN:   "-poseidon-pin=tester:P1=All FP64(0%) + FP32(100%),tester:P2=All FP64(0%) + FP32(100%)" \
; RUN:   -poseidon-cache=%t/c -S -o - | FileCheck %s

; The program says that %b and %copy are unlikely, and the profiling run took
; both: %p stays FP64 for the subtraction there, which the pin leaves in FP64.

; CHECK-LABEL: define void @preprocess_tester(
; CHECK: join:
; CHECK-NEXT: [[P:%.+]] = phi double [ {{.+}}, %a ], [ %y, %b ]
; CHECK: copy:
; CHECK: fsub double [[P]], %z

;--- prof/tester.fpprofile
Entries = 64
CanonicalHash = 584ad0408d5753f9
0
	MinRes = 1.0
	MaxRes = 2.0
	SumSens = 64.0
	SumGrad = 64.0
	SumAbsGrad = 64.0
	Exec = 64
	NumOperands = 2
	Operand[0] = [1.0, 2.0, 1.0]
	Operand[1] = [1.0, 2.0, 1.0]
1
	MinRes = 1.0
	MaxRes = 2.0
	SumSens = 64.0
	SumGrad = 64.0
	SumAbsGrad = 64.0
	Exec = 64
	NumOperands = 2
	Operand[0] = [1.0, 2.0, 1.0]
	Operand[1] = [1.0, 2.0, 1.0]
2
	MinRes = 1.0
	MaxRes = 2.0
	SumSens = 64.0
	SumGrad = 64.0
	SumAbsGrad = 64.0
	Exec = 64
	NumOperands = 2
	Operand[0] = [1.0, 2.0, 1.0]
	Operand[1] = [1.0, 2.0, 1.0]
3
	MinRes = 1.0
	MaxRes = 2.0
	SumSens = 64.0
	SumGrad = 64.0
	SumAbsGrad = 64.0
	Exec = 64
	NumOperands = 2
	Operand[0] = [1.0, 2.0, 1.0]
	Operand[1] = [1.0, 2.0, 1.0]
4
	MinRes = 1.0
	MaxRes = 2.0
	SumSens = 64.0
	SumGrad = 64.0
	SumAbsGrad = 64.0
	Exec = 64
	NumOperands = 2
	Operand[0] = [1.0, 2.0, 1.0]
	Operand[1] = [1.0, 2.0, 1.0]
5
	MinRes = 1.0
	MaxRes = 2.0
	SumSens = 64.0
	SumGrad = 64.0
	SumAbsGrad = 64.0
	Exec = 64
	NumOperands = 2
	Operand[0] = [1.0, 2.0, 1.0]
	Operand[1] = [1.0, 2.0, 1.0]
;--- site.ll
define void @tester(ptr %in, ptr %o, i1 %c1, i1 %c2) #0 {
entry:
  %x = load double, ptr %in, align 8
  %p1 = getelementptr inbounds i8, ptr %in, i64 8
  %y = load double, ptr %p1, align 8
  %p2 = getelementptr inbounds i8, ptr %in, i64 16
  %z = load double, ptr %p2, align 8
  %o1 = getelementptr inbounds i8, ptr %o, i64 8
  br i1 %c1, label %a, label %b, !prof !1
a:
  %u0 = fmul double %x, %z
  %u = fmul double %u0, %x
  br label %join
b:
  store i32 2, ptr %in, align 4
  br label %join
join:
  %p = phi double [ %u, %a ], [ %y, %b ]
  %m = fmul double %p, %z
  %n = fmul double %m, %p
  store double %n, ptr %o, align 8
  br i1 %c2, label %exit, label %copy, !prof !1
copy:
  %q = fsub double %p, %z
  %r = fsub double %q, %x
  store double %r, ptr %o1, align 8
  br label %exit
exit:
  ret void
}
define void @site(ptr %in, ptr %din, ptr %o, ptr %do, i1 %c1, i1 %c2) #0 {
  tail call void (ptr, ...) @__poseidon_fp_optimize(ptr nonnull @tester, metadata !"enzyme_dup", ptr %in, ptr %din, metadata !"enzyme_dup", ptr %o, ptr %do, i1 %c1, i1 %c2)
  ret void
}
declare void @__poseidon_fp_optimize(ptr, ...)
attributes #0 = { "target-cpu"="x86-64" }
!1 = !{!"branch_weights", i32 1, i32 0}
