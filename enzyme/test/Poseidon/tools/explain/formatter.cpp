// poseidon-explain's report, FPCore and budgets on recorded explanations, the
// modelled times of a site whose memory traffic is priced, and its errors on
// ASTs and explanations it cannot read.
// DEFINE: %{dir} = %S/../../Inputs/explain/formatter
// DEFINE: %{explain} = %poseidon_explain %{dir}/cancellation.explain.json
// RUN: rm -rf %t && mkdir %t
// RUN: %{explain} --format report | FileCheck --check-prefix=REPORT %s
// RUN: %{explain} --format fpcore | FileCheck --check-prefix=FPCORE %s
// RUN: %{explain} --format budgets | FileCheck --check-prefix=BUDGETS %s
// RUN: %{explain} --format source --source %{dir}/formatter.cpp --clang /nonexistent/clang 2>&1 | FileCheck --check-prefix=NOAST %s
// RUN: not %poseidon_explain %{dir} --function no_such_site 2>&1 | FileCheck --check-prefix=NOMATCH %s
// RUN: %poseidon_explain %{dir}/rotation.explain.json --format report | FileCheck --check-prefix=ROT-REPORT %s
// RUN: %poseidon_explain %{dir}/memory_kept.explain.json %{dir}/memory_taken.explain.json --format report | FileCheck --check-prefix=MEMORY %s
// RUN: not %{explain} --format source --source %{dir}/formatter.cpp --clang echo 2>&1 | FileCheck --check-prefix=BADAST --implicit-check-not=Traceback %s
// RUN: printf '{"schema": ' > %t/cut.explain.json
// RUN: not %poseidon_explain %t/cut.explain.json 2>&1 | FileCheck --check-prefix=BADJSON --implicit-check-not=Traceback %s
// RUN: not %poseidon_explain %t/missing.explain.json 2>&1 | FileCheck --check-prefix=MISSING --implicit-check-not=Traceback %s
// RUN: sed 's|"file": "[^"]*"|"file": ""|g' %{dir}/rotation.explain.json > %t/no_debug_info.explain.json
// RUN: not %poseidon_explain %t/no_debug_info.explain.json --format diff 2>&1 | FileCheck --check-prefix=NOFILE %s

// REPORT: Poseidon site kernel(double const*, double*, int)  [_Z6kernelPKdPdi]
// REPORT-NEXT: called at formatter.cpp:26:3
// REPORT-NEXT: accuracy target tau = 1e-06; cost model cm_x86-64_explorer.csv; selector dp
// REPORT-NEXT: as written:   modelled error 2.8e-10, cost 1
// REPORT-NEXT: with Poseidon: modelled error 1.2e-16, cost 0 (-100%); applied A0_1
// REPORT: formatter.cpp:15:37  S0: (1.0 - cos(x[i])) / (x[i] * x[i])
// REPORT-NEXT: profile: x[i] in [1e-08, 0.0001]; 1024 executions; 4 operations; cost 1
// REPORT-NEXT: applied A0_1 (algebraic, binary64): 0.5
// REPORT-NEXT: series approximation of (1.0 - cos(x[i])) / (x[i] * x[i]), valid on the profiled range x[i] in [1e-08, 0.0001]; modelled error 1.2e-16; cost change -1
// REPORT: A0_0 pareto algebraic 2.1e-25 -0.965646 fma(-0.041666666666666664, x[i] * x[i], 0.5)
// REPORT-NEXT: on the Pareto frontier; -poseidon-pin=A0_0 applies it
// REPORT: A1_0 rejected algebraic 1.2e-16 -1 (double)0.5f
// REPORT-NEXT: the selected A0_1 rewrites the same output
// REPORT: Pareto frontier (cost, modelled error; * = selected):
// REPORT: * 0 1.2e-16 A0_1 -poseidon-tau=0 -poseidon-cost-budget=-1
// REPORT-NEXT: 0.0343544 2.1e-25 A0_0 -poseidon-tau=0 -poseidon-cost-budget=-0.9656455768680218

// FPCORE: (FPCore (v0) :name "S0 output 0 as written" :precision binary64 :pre (<= 1e-08 v0 0.0001)
// FPCORE-NEXT: (/ (- 1 (cos v0)) (* v0 v0)))
// FPCORE-NEXT: (FPCore (v0) :name "S0 A0_1 (applied)" :precision binary64 :pre (<= 1e-08 v0 0.0001)
// FPCORE-NEXT: 1/2)
// FPCORE-NEXT: (FPCore (v0) :name "S0 A0_0 (pareto)" :precision binary64 :pre (<= 1e-08 v0 0.0001)
// FPCORE-NEXT: (fma -1/24 (* v0 v0) 1/2))

// BUDGETS: {{^}}-1,-0.96564557686802177{{$}}

// NOAST: poseidon-explain: no AST of kernel ({{.+}}); its rewrites are shown as comments
// NOAST: {{^}}    // Poseidon: series approximation of (1.0 - cos(x[i])) / (x[i] * x[i]): (1.0 - cos(x[i])) / (x[i] * x[i]) -> 0.5 [A0_1], modelled error 1.2e-16
// NOAST-NEXT: {{^}}    out[i] = (1.0 - std::cos(x[i])) / (x[i] * x[i]);

// NOMATCH: poseidon-explain: no explanation in {{.*}}formatter is of a site named like 'no_such_site'

// ROT-REPORT: formatter_rotation.cpp:15:22  S0: x * (sin(sqrt(z * z + (x * x + y * y)) * 0.5) / sqrt(z * z + (x * x + y * y)))
// ROT-REPORT-NEXT: output 1 (formatter_rotation.cpp:16:22): y * (sin(sqrt(z * z + (x * x + y * y)) * 0.5) / sqrt(z * z + (x * x + y * y)))
// ROT-REPORT: profile: y in [-0.5, -0.05], x in [0.001, 1], z in [0.02, 0.06]; 1000 executions; 11 operations; cost 1
// ROT-REPORT-NEXT: applied P0_10 (precision): Funcs FP64(0%) + FP32(100%): sin (13:16) and cos (14:16) in float (2 of 11 operations)

// MEMORY: Poseidon site shortpoly(int, double const*, double*)  [_Z9shortpolyiPKdPd]
// MEMORY-NEXT: accuracy target tau = 1e-06; cost model cm_sm_120_synthetic_stream.csv; selector dp
// MEMORY-NEXT: as written:   modelled error 8e-18, cost 1
// MEMORY-NEXT: with Poseidon: modelled error 8e-18, cost 1 (+0%); applied nothing
// MEMORY-NEXT: memory traffic: arithmetic 4.2e+06 -> 5.3e+05, memory 8.4e+06, combined 8.4e+06 -> 8.4e+06 (pnorm 64); modelled speedup 1, band 0.05; not taken, the code as written stays{{$}}
// MEMORY-NEXT: as written: the selected frontier point is not faster than the code as written once the memory traffic is priced{{$}}
// MEMORY-EMPTY:
// MEMORY-NEXT: Poseidon site midpoly(int, double const*, double*)  [_Z7midpolyiPKdPd]
// MEMORY-NEXT: accuracy target tau = 1e-06; cost model cm_sm_120_synthetic_stream.csv; selector dp
// MEMORY-NEXT: as written:   modelled error 1.5e-17, cost 1
// MEMORY-NEXT: with Poseidon: modelled error 1.8e-08, cost 0.0644531 (-94%); applied P0_0
// MEMORY-NEXT: memory traffic: arithmetic 8.4e+06 -> 5.4e+05, memory 8.4e+06, combined 8.5e+06 -> 8.4e+06 (pnorm 64); modelled speedup 1.011, band 0.05, inside the band; taken{{$}}

// BADAST: poseidon-explain: clang's AST of kernel is not JSON: {{.+}}

// BADJSON: poseidon-explain: {{.*}}cut.explain.json is not JSON: {{.+}}

// MISSING: poseidon-explain: cannot read {{.*}}missing.explain.json: No such file or directory

// NOFILE: poseidon-explain: the explanation names no source file: compile with -g, or name it with --source
