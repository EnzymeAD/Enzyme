; DEFINE: %{chain} = %opt %t/chain.ll %newLoadEnzyme \
; DEFINE:   -passes="poseidon,poseidon-finalize,function(mem2reg,instsimplify,simplifycfg)" \
; DEFINE:   -poseidon-profile-use=%S/../Inputs/subgraph_split -poseidon-early-prune -poseidon-enable-algebraic=false \
; DEFINE:   -poseidon-enable-precision=true -poseidon-cost-model=%cost_models/cm_cpu_native.csv \
; DEFINE:   -poseidon-cost-budget=-0.05 -poseidon-print -S
; DEFINE: %{unexec} = %opt %t/unexecuted.ll %newLoadEnzyme -passes="poseidon,poseidon-finalize" \
; DEFINE:   -poseidon-profile-use=%S/Inputs/unexecuted_operations -poseidon-early-prune \
; DEFINE:   -poseidon-enable-algebraic=false -poseidon-enable-precision=true \
; DEFINE:   -poseidon-cost-model=%cost_models/cm_cpu_native.csv -poseidon-tau=1e-4 -pass-remarks=poseidon \
; DEFINE:   -pass-remarks-missed=poseidon -S
; FP subgraph formation: chain splitting, operands with no model node, and
; operations the profile never executed.
; RUN: rm -rf %t && split-file %s %t

; Chain splitting: %t has three users in the FP subgraph and four operations
; upstream used by nothing else, so the 9-operation subgraph splits at %t into
; two units exactly when both thresholds (3 uses, 4 ops) are met; one more of
; either leaves it whole and the module byte-identical. Profile: host profiler
; on x = 1 + i/8, y = 0.5 + (i % 7)/4, i < 64.

; RUN: %{chain} -poseidon-cache=%t/default -o %t/default.ll 2>&1 | FileCheck --check-prefix=NOSPLIT %s
; RUN: %{chain} -poseidon-cache=%t/split -poseidon-subgraph-split-uses=3 -poseidon-subgraph-split-ops=4 -o %t/split.ll 2>&1 | FileCheck --check-prefix=SPLIT %s
; RUN: %{chain} -poseidon-cache=%t/uses4 -poseidon-subgraph-split-uses=4 -poseidon-subgraph-split-ops=4 -o %t/uses4.ll 2>&1 | FileCheck --check-prefix=NOSPLIT %s
; RUN: diff %t/default.ll %t/uses4.ll
; RUN: %{chain} -poseidon-cache=%t/ops5 -poseidon-subgraph-split-uses=3 -poseidon-subgraph-split-ops=5 -o %t/ops5.ll 2>&1 | FileCheck --check-prefix=NOSPLIT %s
; RUN: diff %t/default.ll %t/ops5.ll

; NOSPLIT: Found a subgraph with 9 operations and 2 inputs and 2 outputs
; NOSPLIT-NOT: Bottleneck:
; NOSPLIT: [poseidon] After splitting, have 1 subgraphs in preprocess_tester
; NOSPLIT: Initial AccuracyCost: 8.837436e-11
; NOSPLIT-NEXT: Initial ComputationCost: 3.600000e+01
; NOSPLIT: Total candidate compositions: 1.000000e+01
; NOSPLIT: Minimum accuracy cost within budget: 2.672498e-03
; NOSPLIT-NEXT: Computation cost budget used: -5.555556e-02
; NOSPLIT: Applying solution for precision change All FP64(80%) + FP32(20%) (#7)

; SPLIT: Found a subgraph with 9 operations and 2 inputs and 2 outputs
; SPLIT: Bottleneck:   %t = fsub double %c, %y
; SPLIT-NEXT: Num of operations that would be moved: 4 (>=4)
; SPLIT-NEXT: Num of internal uses: 3 (>=3)
; SPLIT-NEXT: Operations that would be moved:
; SPLIT-NEXT: %t = fsub double %c, %y
; SPLIT-NEXT: %c = fmul double %b, %b
; SPLIT-NEXT: %b = fadd double %a, %x
; SPLIT-NEXT: %a = fmul double %x, %y
; SPLIT: [poseidon] After splitting, have 2 subgraphs in preprocess_tester
; SPLIT: Initial AccuracyCost: 5.730790e-11
; SPLIT-NEXT: Initial ComputationCost: 1.600000e+01
; SPLIT: Initial AccuracyCost: 2.614053e-11
; SPLIT-NEXT: Initial ComputationCost: 2.000000e+01
; SPLIT: Total candidate compositions: 3.000000e+01
; SPLIT: Minimum accuracy cost within budget: 2.672498e-03
; SPLIT-NEXT: Computation cost budget used: -5.555556e-02
; SPLIT: Applying solution for precision change All FP64(60%) + FP32(40%) (#3)

; A split leaves %p in the subgraph of %r, and the subgraph of the square root
; reads it: it stays when %r, the only output, is rewritten as 1 + sqrt(x * y).
; Profile: host profiler, x and y as above.
; RUN: env FAKE_HERBIE_DIR=%t/shared_answers %opt %t/shared.ll %newLoadEnzyme -passes="poseidon,poseidon-finalize" -poseidon-profile-use=%S/Inputs/shared_operation -poseidon-herbie-binary=%S/../Inputs/fake-herbie.sh -poseidon-enable-precision=false -poseidon-cost-budget=-0.1 -poseidon-cost-model=%cost_models/cm_cpu_native.csv -poseidon-cache=%t/shared -poseidon-subgraph-split-calls=sqrt -S | FileCheck --check-prefix=SHARED %s

; SHARED-LABEL: define double @preprocess_tester(
; SHARED-NEXT: entry:
; SHARED-NEXT: [[P:%.+]] = fmul double %x, %y
; SHARED-NEXT: [[Q:%.+]] = {{.*}}call double @llvm.sqrt.f64(double [[P]])
; SHARED-NEXT: [[R:%.+]] = fadd double [[Q]], 1.000000e+00
; SHARED-NEXT: ret double [[R]]

; An FP32 %p feeds the split call as well, so its error counts there too: at
; this target the site stays as it is. Profile: host profiler, 64 calls with x
; and y in [8, 9).
; RUN: %opt %t/shared_error.ll %newLoadEnzyme -passes="poseidon,poseidon-finalize" -poseidon-profile-use=%S/Inputs/shared_operation_error -poseidon-enable-algebraic=false -poseidon-tau=1e-8 -poseidon-cost-model=%cost_models/cm_cpu_native.csv -poseidon-cache=%t/shared_error -poseidon-print -poseidon-subgraph-split-calls=exp -S 2>&1 | FileCheck --check-prefix=SHAREDERR %s

; SHAREDERR: [poseidon] After splitting, have 2 subgraphs in preprocess_tester
; SHAREDERR: [poseidon] preprocess_tester: tau=1.000000e-08 {{.*}}selected cost=0.000000e+00
; SHAREDERR-LABEL: define double @preprocess_tester(
; SHAREDERR-NOT: float
; SHAREDERR: ret double

; A subgraph of constants alone has no input to sample and is dropped, and a
; split call no operation of its subgraph reads stays where it is. Profile:
; host profiler, x and y as above.
; RUN: %opt %t/unread.ll %newLoadEnzyme -passes="poseidon,poseidon-finalize" -poseidon-profile-use=%S/Inputs/unread_call -poseidon-enable-algebraic=false -poseidon-tau=1e-9 -poseidon-cost-model=%cost_models/cm_cpu_native.csv -poseidon-cache=%t/unread -poseidon-print -S -o /dev/null 2>&1 | FileCheck --check-prefix=UNREAD %s
; RUN: %opt %t/unread.ll %newLoadEnzyme -passes="poseidon,poseidon-finalize" -poseidon-profile-use=%S/Inputs/unread_call -poseidon-enable-algebraic=false -poseidon-tau=1e-9 -poseidon-cost-model=%cost_models/cm_cpu_native.csv -poseidon-cache=%t/unread -poseidon-print -poseidon-subgraph-split-calls=sin -S -o /dev/null 2>&1 | FileCheck --check-prefix=UNREAD %s

; UNREAD: Found a subgraph with 3 operations and 2 inputs and 2 outputs
; UNREAD: Found a subgraph with 2 operations and 0 inputs and 1 outputs
; UNREAD-NOT: Bottleneck:
; UNREAD: [poseidon] After splitting, have 1 subgraphs in preprocess_tester

; Constants without a decimal reach Herbie under FPCore's names. Profile: host
; profiler, x and y as above.
; RUN: env FAKE_HERBIE_DIR=%t/no_answer %opt %t/constants.ll %newLoadEnzyme -passes="poseidon,poseidon-finalize" -poseidon-profile-use=%S/Inputs/constants -poseidon-herbie-binary=%S/../Inputs/fake-herbie.sh -poseidon-cost-model=%cost_models/cm_cpu_native.csv -poseidon-cache=%t/constants -poseidon-print -disable-output 2>&1 | FileCheck --check-prefix=CONSTANTS %s

; CONSTANTS: Herbie input:
; CONSTANTS-NEXT: (FPCore {{.*}} (fmin (+ (fmin (* v0 v1) (copysign INFINITY v1)) (atan2 v1 (- INFINITY))) (copysign NAN v1)))

; An FP32 constant reaches Herbie at its value, not as the shortest decimal that
; rounds to it. Profile: host profiler, x and y as above.
; RUN: env FAKE_HERBIE_DIR=%t/no_answer %opt %t/tenth.ll %newLoadEnzyme -passes="poseidon,poseidon-finalize" -poseidon-profile-use=%S/Inputs/fp32_constant -poseidon-herbie-binary=%S/../Inputs/fake-herbie.sh -poseidon-cost-model=%cost_models/cm_cpu_native.csv -poseidon-cache=%t/tenth -poseidon-print -disable-output 2>&1 | FileCheck --check-prefix=TENTH %s

; TENTH: Herbie input:
; TENTH-NEXT: (FPCore {{.*}} (+ (* v0 0.10000000149011612) v1))

; An operation with an operand the accuracy model has no node for (undef, a
; constant expression, a non-FP argument) is left out of the FP subgraph and
; its result is an input. Profiles: host profiler, x = 0.5 + i/4, y = 0.5 +
; (i % 7)/4, n = 1 + i % 3, i < 64.
; RUN: %opt %t/unmodelled.ll %newLoadEnzyme -passes="poseidon,poseidon-finalize" -poseidon-profile-use=%S/Inputs/unmodelled_operand -poseidon-early-prune -poseidon-enable-algebraic=false -poseidon-enable-precision=true -poseidon-cost-budget=-0.3 -poseidon-cost-model=%cost_models/cm_cpu_native.csv -poseidon-print -poseidon-cache=%t -S -o %t/out.ll 2>&1 | FileCheck --check-prefix=UMSOLVE %s
; RUN: FileCheck --check-prefix=UMIR %s < %t/out.ll

; UMSOLVE: [poseidon] Optimizing preprocess_tester_undef
; UMSOLVE: Found a subgraph with 4 operations and 2 inputs and 2 outputs
; UMSOLVE: Applying solution for precision change All FP64(0%) + FP32(100%)
; UMSOLVE: [poseidon] Optimizing preprocess_tester_ce
; UMSOLVE: Found a subgraph with 2 operations and 3 inputs and 1 outputs
; UMSOLVE: Applying solution for precision change All FP64(0%) + FP32(100%)
; UMSOLVE: [poseidon] Optimizing preprocess_tester_powi
; UMSOLVE: Found a subgraph with 2 operations and 3 inputs and 1 outputs
; UMSOLVE: Applying solution for precision change All FP64(0%) + FP32(100%)

; UMIR-LABEL: define void @preprocess_tester_undef(
; UMIR: [[B:%.+]] = fpext float %{{.+}} to double
; UMIR-NEXT: call double @llvm.pow.f64(double [[B]], double undef)
; UMIR-LABEL: define void @preprocess_tester_ce(
; UMIR: [[B:%.+]] = fpext float %{{.+}} to double
; UMIR-NEXT: [[P:%.+]] = fmul double [[B]], bitcast (i64 ptrtoint (ptr @g to i64) to double)
; UMIR-NEXT: fptrunc double [[P]] to float
; UMIR-LABEL: define void @preprocess_tester_powi(
; UMIR: [[B:%.+]] = fpext float %{{.+}} to double
; UMIR-NEXT: [[P:%.+]] = tail call double @llvm.powi.f64.i32(double [[B]], i32 %n)
; UMIR-NEXT: fptrunc double [[P]] to float

; Operations the profiling run never executed (the matrix branch) are left as
; written with a remark naming their line; the executed subgraph around them is
; rewritten. The weight of the branch and the entry count, which the caller the
; site is inlined into gets too, tell LLVM that they do not run.
; Profile: host profiler, scalar branch only.
; RUN: %{unexec} -poseidon-cache=%t/loose -poseidon-print -o %t/loose.ll 2>&1 | FileCheck --check-prefix=LOOSE %s
; RUN: FileCheck --check-prefix=UXIR %s < %t/loose.ll

; LOOSE: remark: matrix.c:1:0: Poseidon left 2 floating-point operation(s) as written that the profiling run never executed (matrix.c:9); profile an input that runs them{{$}}
; LOOSE: [poseidon] preprocess_tester: tau=1.000000e-04 S=3.818938e+03 A0=2.850360e-11 selected cost=-5.625000e-01 accCost=2.794345e-02 rel=7.317073e-06
; LOOSE-NEXT: [poseidon] preprocess_tester: memory traffic not priced, the cost model has no stream rows; the arithmetic decides
; LOOSE-NEXT: remark: <unknown>:0:0: Poseidon runs all 4 operations in float; modelled error 7.5e-15 -> 7.3e-06, cost 1 -> 0.5625 (-44%) [P0_0]
; LOOSE: [poseidon] pin: tester:P0=All FP64(0%) + FP32(100%)

; UXIR: define void @site({{.*}} !prof [[ENTRY:![0-9]+]] {
; UXIR-LABEL: define void @preprocess_tester(
; UXIR-SAME: !prof [[ENTRY]] {
; UXIR-NEXT: entry:
; UXIR-NEXT: [[XF:%.+]] = fptrunc double %x to float
; UXIR-NEXT: [[YF:%.+]] = fptrunc double %y to float
; UXIR-NEXT: [[A:%.+]] = fmul float [[XF]], [[YF]]{{$}}
; UXIR-NEXT: [[B:%.+]] = fadd float [[A]], [[XF]]{{$}}
; UXIR: br i1 %{{.+}}, label %scal, label %mat, !prof [[NEVER:![0-9]+]]
; UXIR: [[R:%.+]] = phi double [ [[ZD:%.+]], %scal ], [ %v, %mat ]
; UXIR-NEXT: store double [[R]], ptr %o
; UXIR: mat:
; UXIR-NEXT: [[BD:%.+]] = fpext float [[B]] to double
; UXIR-NEXT: [[AD:%.+]] = fpext float [[A]] to double
; UXIR-NEXT: %mv = load double, ptr %m
; UXIR-NEXT: %u = fmul double %mv, [[BD]],
; UXIR-NEXT: %v = fadd double %u, [[AD]],
; UXIR: scal:
; UXIR-NEXT: [[W:%.+]] = fmul float [[B]], [[YF]]{{$}}
; UXIR-NEXT: [[Z:%.+]] = fadd float [[W]], [[XF]]{{$}}
; UXIR-NEXT: [[ZD]] = fpext float [[Z]] to double
; UXIR-DAG: [[ENTRY]] = !{!"function_entry_count", i64 64}
; UXIR-DAG: [[NEVER]] = !{!"branch_weights", i32 1, i32 0}

; The profiling run ended in the call, so that what follows it never ran in a
; block that did, which stays on the path the run took.
; RUN: %opt %t/ends.ll %newLoadEnzyme -passes="poseidon,poseidon-finalize" -poseidon-profile-use=%t/prof \
; RUN:   -poseidon-early-prune -poseidon-enable-algebraic=false -poseidon-cost-model=%cost_models/cm_cpu_native.csv \
; RUN:   -poseidon-tau=1e-4 -pass-remarks-missed=poseidon -poseidon-cache=%t/ends -S -o - 2>&1 | FileCheck --check-prefix=ENDS --implicit-check-not='!prof' %s

; ENDS: Poseidon left 1 floating-point operation(s) as written that the profiling run never executed
; ENDS-LABEL: define void @preprocess_ending(
; ENDS: fmul float
; ENDS: call void @leave()
; ENDS: fmul double %x, 3.000000e+00

;--- prof/ending.fpprofile
Entries = 64
CanonicalHash = 8ef7a656db4b1066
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

;--- ends.ll
define void @ending(double %x, double %y, ptr %o, i1 %c) #0 {
entry:
  br i1 %c, label %last, label %exit

last:
  %m = fmul double %x, %y
  %m2 = fmul double %m, %x
  store double %m2, ptr %o, align 8
  call void @leave()
  %n = fmul double %x, 3.0
  store double %n, ptr %o, align 8
  br label %exit

exit:
  ret void
}

define void @site(double %x, double %y, ptr %o, ptr %do, i1 %c) #0 {
entry:
  tail call void (ptr, ...) @__poseidon_fp_optimize(ptr nonnull @ending, double %x, double %y, metadata !"enzyme_dup", ptr %o, ptr %do, i1 %c)
  ret void
}

declare void @leave()
declare void @__poseidon_fp_optimize(ptr, ...)
attributes #0 = { "target-cpu"="x86-64" }

;--- chain.ll
define void @tester(double %x, double %y, ptr %o1, ptr %o2) #0 {
entry:
  %a = fmul double %x, %y
  %b = fadd double %a, %x
  %c = fmul double %b, %b
  %t = fsub double %c, %y
  %u1 = fmul double %t, %x
  %u2 = fadd double %t, %y
  %u3 = fdiv double %t, %x
  %r1 = fadd double %u1, %u2
  %r2 = fmul double %u3, %u2
  store double %r1, ptr %o1, align 8
  store double %r2, ptr %o2, align 8
  ret void
}

define void @site(double %x, double %y, ptr %o1, ptr %do1, ptr %o2, ptr %do2) #0 {
entry:
  tail call void (ptr, ...) @__poseidon_fp_optimize(ptr nonnull @tester, double %x, double %y, metadata !"enzyme_dup", ptr %o1, ptr %do1, metadata !"enzyme_dup", ptr %o2, ptr %do2)
  ret void
}

declare void @__poseidon_fp_optimize(ptr, ...)
attributes #0 = { "target-cpu"="x86-64" }

;--- shared.ll
define double @tester(double %x, double %y) #0 {
entry:
  %p = fmul double %x, %y
  %q = call double @llvm.sqrt.f64(double %p)
  %s = fadd double %q, %p
  %r = fdiv double %s, %q
  ret double %r
}

define double @site(double %x, double %y) #0 {
entry:
  %0 = tail call double (ptr, ...) @__poseidon_fp_optimize(ptr nonnull @tester, double %x, double %y)
  ret double %0
}

declare double @llvm.sqrt.f64(double)
declare double @__poseidon_fp_optimize(ptr, ...)
attributes #0 = { "target-cpu"="x86-64" }

;--- shared_error.ll
define double @tester(double %x, double %y) #0 {
entry:
  %p = fmul double %x, %y
  %e = call double @exp(double %p)
  %r = fmul double %p, %e
  ret double %r
}

define double @site(double %x, double %y) #0 {
entry:
  %0 = tail call double (ptr, ...) @__poseidon_fp_optimize(ptr nonnull @tester, double %x, double %y)
  ret double %0
}

declare double @exp(double)
declare double @__poseidon_fp_optimize(ptr, ...)
attributes #0 = { "target-cpu"="x86-64" }

;--- shared_answers/results.json
{"tests":[{"bits":64,"name":"0","status":"imp-start","prec":"binary64","output":"(+.f64 #s(literal 1 binary64) (sqrt.f64 (*.f64 v1 v2)))","cost-accuracy":[[1.0,30.0],[1.0,0.5,"(+.f64 #s(literal 1 binary64) (sqrt.f64 (*.f64 v1 v2)))"],[]]}]}

;--- unread.ll
define void @tester(double %x, double %y, ptr %o1, ptr %o2, ptr %o3) #0 {
entry:
  %t = fmul double %x, %y
  %s = call double @llvm.sin.f64(double %t)
  %u = fadd double %t, 1.000000e+00
  %c = call double @cbrt(double 2.000000e+00)
  %d = fmul double %c, 3.000000e+00
  store double %s, ptr %o1, align 8
  store double %u, ptr %o2, align 8
  store double %d, ptr %o3, align 8
  ret void
}

define void @site(double %x, double %y, ptr %o1, ptr %do1, ptr %o2, ptr %do2, ptr %o3, ptr %do3) #0 {
entry:
  tail call void (ptr, ...) @__poseidon_fp_optimize(ptr nonnull @tester, double %x, double %y, metadata !"enzyme_dup", ptr %o1, ptr %do1, metadata !"enzyme_dup", ptr %o2, ptr %do2, metadata !"enzyme_dup", ptr %o3, ptr %do3)
  ret void
}

declare double @llvm.sin.f64(double)
declare double @cbrt(double)
declare void @__poseidon_fp_optimize(ptr, ...)
attributes #0 = { "target-cpu"="x86-64" }

;--- constants.ll
define double @tester(double %x, double %y) #0 {
entry:
  %a = fmul double %x, %y
  %p = call double @llvm.copysign.f64(double 0x7FF0000000000000, double %y)
  %q = call double @atan2(double %y, double 0xFFF0000000000000)
  %n = call double @llvm.copysign.f64(double 0x7FF8000000000000, double %y)
  %r = call double @llvm.minnum.f64(double %a, double %p)
  %s = fadd double %r, %q
  %t = call double @llvm.minnum.f64(double %s, double %n)
  ret double %t
}

define double @site(double %x, double %y) #0 {
entry:
  %0 = tail call double (ptr, ...) @__poseidon_fp_optimize(ptr nonnull @tester, double %x, double %y)
  ret double %0
}

declare double @llvm.copysign.f64(double, double)
declare double @atan2(double, double)
declare double @llvm.minnum.f64(double, double)
declare double @__poseidon_fp_optimize(ptr, ...)
attributes #0 = { "target-cpu"="x86-64" }

;--- tenth.ll
define float @tester(float %x, float %y) #0 {
entry:
  %a = fmul float %x, 0x3FB99999A0000000
  %r = fadd float %a, %y
  ret float %r
}

define float @site(float %x, float %y) #0 {
entry:
  %0 = tail call float (ptr, ...) @__poseidon_fp_optimize(ptr nonnull @tester, float %x, float %y)
  ret float %0
}

declare float @__poseidon_fp_optimize(ptr, ...)
attributes #0 = { "target-cpu"="x86-64" }

;--- no_answer/results.json
{"tests":[]}

;--- unmodelled.ll
@g = global i64 0

define void @tester_undef(double %x, double %y, ptr %o, ptr %u) #0 {
entry:
  %a = fadd double %x, %y
  %b = fmul double %a, %a
  %p = call double @llvm.pow.f64(double %b, double undef)
  store double %p, ptr %u, align 8
  %s = fmul double %b, %x
  %t = fadd double %s, %y
  store double %t, ptr %o, align 8
  ret void
}

define void @tester_ce(double %x, double %y, ptr %o) #0 {
entry:
  %a = fadd double %x, %y
  %b = fmul double %a, %a
  %p = fmul double %b, bitcast (i64 ptrtoint (ptr @g to i64) to double)
  %s = fmul double %p, %x
  %t = fadd double %s, %y
  store double %t, ptr %o, align 8
  ret void
}

define void @tester_powi(double %x, double %y, i32 %n, ptr %o) #0 {
entry:
  %a = fadd double %x, %y
  %b = fmul double %a, %a
  %p = call double @llvm.powi.f64.i32(double %b, i32 %n)
  %s = fmul double %p, %x
  %t = fadd double %s, %y
  store double %t, ptr %o, align 8
  ret void
}

define void @site_undef(double %x, double %y, ptr %o, ptr %do, ptr %u, ptr %du) #0 {
entry:
  tail call void (ptr, ...) @__poseidon_fp_optimize(ptr nonnull @tester_undef, double %x, double %y, metadata !"enzyme_dup", ptr %o, ptr %do, metadata !"enzyme_dup", ptr %u, ptr %du)
  ret void
}

define void @site_ce(double %x, double %y, ptr %o, ptr %do) #0 {
entry:
  tail call void (ptr, ...) @__poseidon_fp_optimize(ptr nonnull @tester_ce, double %x, double %y, metadata !"enzyme_dup", ptr %o, ptr %do)
  ret void
}

define void @site_powi(double %x, double %y, i32 %n, ptr %o, ptr %do) #0 {
entry:
  tail call void (ptr, ...) @__poseidon_fp_optimize(ptr nonnull @tester_powi, double %x, double %y, i32 %n, metadata !"enzyme_dup", ptr %o, ptr %do)
  ret void
}

declare double @llvm.pow.f64(double, double)
declare double @llvm.powi.f64.i32(double, i32)
declare void @__poseidon_fp_optimize(ptr, ...)
attributes #0 = { "target-cpu"="x86-64" }

;--- unexecuted.ll
define void @tester(double %x, double %y, i32 %k, ptr %m, ptr %o) #0 !dbg !5 {
entry:
  %a = fmul double %x, %y
  %b = fadd double %a, %x
  %matrix = icmp ne i32 %k, 0
  br i1 %matrix, label %mat, label %scal

mat:
  %mv = load double, ptr %m, align 8, !tbaa !0
  %u = fmul double %b, %mv, !dbg !8
  %v = fadd double %u, %a, !dbg !8
  store double %v, ptr %o, align 8, !tbaa !0
  ret void

scal:
  %w = fmul double %b, %y
  %z = fadd double %w, %x
  store double %z, ptr %o, align 8, !tbaa !0
  ret void
}

define void @site(double %x, double %y, i32 %k, ptr %m, ptr %o, ptr %do) #0 {
entry:
  tail call void (ptr, ...) @__poseidon_fp_optimize(ptr nonnull @tester, double %x, double %y, i32 %k, metadata !"enzyme_const", ptr %m, metadata !"enzyme_dup", ptr %o, ptr %do)
  ret void
}

declare void @__poseidon_fp_optimize(ptr, ...)
attributes #0 = { "target-cpu"="x86-64" }
!llvm.dbg.cu = !{!4}
!llvm.module.flags = !{!9}
!0 = !{!1, !1, i64 0}
!1 = !{!"double", !2, i64 0}
!2 = !{!"omnipotent char", !3, i64 0}
!3 = !{!"Simple C/C++ TBAA"}
!4 = distinct !DICompileUnit(language: DW_LANG_C11, file: !6, emissionKind: LineTablesOnly)
!5 = distinct !DISubprogram(name: "tester", scope: !6, file: !6, line: 1, type: !7, scopeLine: 1, spFlags: DISPFlagDefinition, unit: !4)
!6 = !DIFile(filename: "matrix.c", directory: "")
!7 = !DISubroutineType(types: !{})
!8 = !DILocation(line: 9, column: 7, scope: !5)
!9 = !{i32 2, !"Debug Info Version", i32 3}
