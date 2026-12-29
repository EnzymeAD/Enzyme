; DEFINE: %{opt} = %opt %s %newLoadEnzyme -passes="poseidon,poseidon-finalize" \
; DEFINE:   -poseidon-enable-algebraic=false -poseidon-cost-model=%cost_models/cm_cpu_native.csv \
; DEFINE:   -poseidon-tau=1e-12 -poseidon-print -S
; RUN: rm -rf %t && mkdir -p %t/alternating %t/squares
; RUN: sed 's/SumGrad = .*/SumGrad = 0.0/' %S/../Inputs/fma_site_profile/tester.fpprofile > %t/alternating/tester.fpprofile
; RUN: sed 's/^\(.SumAbsGrad = .*\)$/\1\n\tSumSqGrad = 6.25\n\tSumSqSens = 25.0/' %t/alternating/tester.fpprofile > %t/squares/tester.fpprofile
; RUN: %{opt} -poseidon-profile-use=%t/alternating -poseidon-cache=%t/c -poseidon-explain=%t/x -o %t/out.ll 2>&1 | FileCheck %s
; RUN: FileCheck --check-prefix=IR %s < %t/out.ll
; RUN: FileCheck --check-prefix=JSON %s < %t/x/tester.explain.json
; RUN: %{opt} -poseidon-profile-use=%t/alternating -poseidon-cache=%t/c -poseidon-error-sum=absolute -poseidon-explain=%t/abs -o %t/abs.ll 2>&1 | FileCheck --check-prefix=ABS %s
; RUN: FileCheck --check-prefix=IR %s < %t/abs.ll
; RUN: FileCheck --check-prefix=ABS-JSON %s < %t/abs/tester.explain.json
; RUN: %{opt} -poseidon-profile-use=%t/alternating -poseidon-cache=%t/c -poseidon-error-sum=signed -poseidon-explain=%t/signed -o %t/signed.ll 2>&1 | FileCheck --check-prefix=SIGNED %s
; RUN: FileCheck --check-prefix=SIGNED-IR %s < %t/signed.ll
; RUN: FileCheck --check-prefix=SIGNED-JSON %s < %t/signed/tester.explain.json
; RUN: %poseidon_explain %t/signed --format report | FileCheck --check-prefix=SIGNED-REPORT %s
; RUN: %{opt} -poseidon-profile-use=%t/squares -poseidon-cache=%t/l -poseidon-error-sum=squares -o %t/l-squares.ll 2>&1 | FileCheck --check-prefixes=LADDER-SOLVE,LADDER %s
; RUN: %{opt} -poseidon-profile-use=%t/squares -poseidon-cache=%t/l -poseidon-explain=%t/ladder -o %t/ladder.ll 2>&1 | FileCheck --check-prefixes=LADDER-HIT,LADDER %s
; RUN: FileCheck --check-prefix=IR %s < %t/ladder.ll
; RUN: FileCheck --check-prefix=LADDER-JSON %s < %t/ladder/tester.explain.json
; RUN: not %{opt} -poseidon-profile-use=%t/alternating -poseidon-cache=%t/c -poseidon-error-sum=squares -o /dev/null 2>&1 | FileCheck --check-prefix=NO-SQUARES %s
; RUN: not %{opt} -poseidon-profile-use=%t/alternating -poseidon-cache=%t/c -poseidon-error-sum=magnitude -o /dev/null 2>&1 | FileCheck --check-prefix=BAD %s

; An operation's accuracy weight is its summed |gradient|: with gradients that
; cancel in sign (SumGrad 0), narrowing is priced, and refused at 1e-12. Without
; -poseidon-error-sum a profile is read as absolute, or as squares when it has
; the squared sums, sharing the DP table of the explicit value; signed narrows
; both operations; squares without the lines and an unknown value are refused.

; CHECK: Initial AccuracyCost: 8.094653e-14
; CHECK: {{^}}---------------------------{{$}}
; CHECK-NEXT: 9.483896e-05		-2.000000e+02		All FP64(0%) + FP32(100%)
; CHECK-NEXT: 6.665215e-05		0.000000e+00		All FP64(50%) + FP32(50%)
; CHECK-NOT: Applying solution
; CHECK: [poseidon] preprocess_tester: tau=1.000000e-12 S=1.500000e+02 A0=8.094653e-14 selected cost=0.000000e+00 accCost=0.000000e+00 rel=5.396436e-16
; CHECK-NOT: Applying solution
; CHECK: [poseidon] pin: {{$}}
; CHECK-NOT: Applying solution
; CHECK: [poseidon] no rewrite applied for preprocess_tester; calling original body tester (bit-transparent no-op)
; IR-LABEL: define double @tester(double %x, double %y, double %z)
; IR-NEXT: entry:
; IR-NEXT: %add = fadd fast double %x, %y
; IR-NEXT: %mul = fmul fast double %add, %z
; IR-NEXT: ret double %mul
; IR-LABEL: define double @test_opt(
; IR-NEXT: entry:
; IR-NEXT: [[R:%.*]] = call double @tester(double %x, double %y, double %z)
; IR-NEXT: ret double [[R]]
; JSON: "left_as_written":
; JSON-NEXT: "ops": [
; JSON-NEXT: {
; JSON-NEXT: "executions": 100,
; JSON-NEXT: "gradient": 25,
; JSON-NEXT: "max": 15,
; JSON-NEXT: "min": 3,
; JSON-NEXT: "opcode": "+",
; JSON: "executions": 100,
; JSON-NEXT: "gradient": 50,
; JSON-NEXT: "max": 150,
; JSON-NEXT: "min": 6,
; JSON-NEXT: "opcode": "*",
; ABS-NOT: Solving the DP
; ABS: [poseidon] Cache entry for preprocess_tester found. Loaded DP tables from cache.
; ABS: [poseidon] preprocess_tester: tau=1.000000e-12 S=1.500000e+02 A0=8.094653e-14 selected cost=0.000000e+00 accCost=0.000000e+00 rel=5.396436e-16
; ABS-NOT: Applying solution
; ABS: [poseidon] pin: {{$}}
; ABS-NOT: Applying solution
; ABS: [poseidon] no rewrite applied for preprocess_tester; calling original body tester (bit-transparent no-op)
; ABS-JSON: "gradient": 25,
; ABS-JSON: "gradient": 50,
; ABS-JSON-NOT: "gradient"
; ABS-JSON: "target": {
; ABS-JSON-NEXT: "cost_model": "{{.*}}/cm_cpu_native.csv",
; ABS-JSON-NEXT: "error_sum": "absolute",
; SIGNED: Initial AccuracyCost: 0.000000e+00
; SIGNED: {{^}}---------------------------{{$}}
; SIGNED-NEXT: 0.000000e+00		-2.000000e+02		All FP64(0%) + FP32(100%)
; SIGNED-NEXT: 0.000000e+00		0.000000e+00		All FP64(50%) + FP32(50%)
; SIGNED: [poseidon] Solving the DP for preprocess_tester.
; SIGNED: [poseidon] preprocess_tester: tau=1.000000e-12 S=1.500000e+02 A0=0.000000e+00 selected cost=-2.500000e-01 accCost=0.000000e+00 rel=0.000000e+00
; SIGNED: [poseidon] Applying solution for precision change All FP64(0%) + FP32(100%) (#0)
; SIGNED-NEXT: [poseidon] pin: tester:P0=All FP64(0%) + FP32(100%){{$}}
; SIGNED-JSON-COUNT-2: "gradient": 0,
; SIGNED-JSON-NOT: "gradient"
; SIGNED-JSON: "target": {
; SIGNED-JSON-NEXT: "cost_model": "{{.*}}/cm_cpu_native.csv",
; SIGNED-JSON-NEXT: "error_sum": "signed",
; SIGNED-REPORT: Poseidon site tester  [tester]
; SIGNED-REPORT-NEXT: accuracy target tau = 1e-12; cost model cm_cpu_native.csv; selector dp; error sum signed{{$}}
; SIGNED-IR-LABEL: define double @test_opt(
; SIGNED-IR-NEXT: entry:
; SIGNED-IR-NEXT: [[R:%.*]] = call double @preprocess_tester(double %x, double %y, double %z)
; SIGNED-IR-NEXT: ret double [[R]]
; SIGNED-IR-LABEL: define double @preprocess_tester(double %x, double %y, double %z)
; SIGNED-IR-NEXT: entry:
; SIGNED-IR-NEXT: [[X:%.*]] = fptrunc reassoc nsz arcp contract afn double %x to float
; SIGNED-IR-NEXT: [[Y:%.*]] = fptrunc reassoc nsz arcp contract afn double %y to float
; SIGNED-IR-NEXT: [[A:%.*]] = fadd reassoc nsz arcp contract afn float [[Y]], [[X]]
; SIGNED-IR-NEXT: [[Z:%.*]] = fptrunc reassoc nsz arcp contract afn double %z to float
; SIGNED-IR-NEXT: [[M:%.*]] = fmul reassoc nsz arcp contract afn float [[A]], [[Z]]
; SIGNED-IR-NEXT: [[F:%.*]] = fpext float [[M]] to double
; SIGNED-IR-NEXT: ret double [[F]]
; LADDER-SOLVE: Initial AccuracyCost: 9.771326e-29
; LADDER-SOLVE: {{^}}---------------------------{{$}}
; LADDER-SOLVE-NEXT: 4.876225e-11		-2.000000e+02		All FP64(0%) + FP32(100%)
; LADDER-SOLVE-NEXT: 2.368577e-11		0.000000e+00		All FP64(50%) + FP32(50%)
; LADDER-SOLVE: [poseidon] Solving the DP for preprocess_tester.
; LADDER-HIT-NOT: Solving the DP
; LADDER-HIT: [poseidon] Cache entry for preprocess_tester found. Loaded DP tables from cache.
; LADDER: [poseidon] preprocess_tester: tau=1.000000e-12 S=5.000000e+01 A0=9.771326e-29 selected cost=0.000000e+00 accCost=0.000000e+00 rel=1.397950e-15
; LADDER-NOT: Applying solution
; LADDER: [poseidon] pin: {{$}}
; LADDER-JSON: "target": {
; LADDER-JSON-NEXT: "cost_model": "{{.*}}/cm_cpu_native.csv",
; LADDER-JSON-NEXT: "error_sum": "squares",
; NO-SQUARES: error: <unknown>:0:0: in function preprocess_tester double (double, double, double): Poseidon: -poseidon-error-sum=squares sums squared errors, which needs the SumSqGrad and SumSqSens lines {{.*}}/alternating/tester.fpprofile does not have; re-run profile generation{{$}}
; BAD: error: Poseidon: -poseidon-error-sum=magnitude is not 'signed', 'absolute', 'squares' or 'relative'{{$}}

define double @tester(double %x, double %y, double %z) #0 {
entry:
  %add = fadd fast double %x, %y
  %mul = fmul fast double %add, %z
  ret double %mul
}

define double @test_opt(double %x, double %y, double %z) {
entry:
  %0 = tail call double (double (double, double, double)*, ...) @__poseidon_fp_optimize(double (double, double, double)* nonnull @tester, double %x, double %y, double %z)
  ret double %0
}

declare double @__poseidon_fp_optimize(double (double, double, double)*, ...)

attributes #0 = { "target-cpu"="x86-64" }
