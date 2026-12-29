// DEFINE: %{herbie} = %clang -O1 -c -x ir -Wno-override-module %S/../../Inputs/piecewise_rewrite/tester.ll %loadClangEnzyme -mllvm -poseidon-profile-use=%S/../../Inputs/piecewise_rewrite/profiles -mllvm -poseidon-early-prune -mllvm -poseidon-enable-precision=false -mllvm -poseidon-herbie-binary=%t/no-herbie -mllvm -poseidon-cost-model=%cost_models/cm_cpu_native.csv -mllvm -poseidon-cache=%t/c
// DEFINE: %{check} = FileCheck --implicit-check-not="error in backend" --implicit-check-not="Stack dump" --implicit-check-not=PLEASE %s --check-prefix
// RUN: rm -rf %t && mkdir -p %t/tmp
// RUN: not env TMPDIR=%t/tmp %clang -O2 -c %s %loadClangEnzyme -mllvm "-poseidon-kernels=(" -mllvm -poseidon-profile-use=%S/../../Inputs/unrelated_site_profile -o %t/regex.o 2>&1 | %{check}=REGEX
// RUN: not env TMPDIR=%t/tmp %{herbie} -mllvm -poseidon-enable-algebraic=true -o %t/herbie.o 2>&1 | %{check}=HERBIE
// RUN: not ls %t/regex.o %t/herbie.o
// RUN: ls %t/tmp | count 0
// RUN: %{herbie} -Rpass-missed=poseidon -o %t/default.o 2>&1 | %{check}=DEFAULT --implicit-check-not=error: --implicit-check-not=warning:

// An error of Poseidon's, with or without a function, ends a clang compile as a
// diagnostic: no crash report, no object, no temporary file. A missing Herbie
// that nothing asked for is a missed-optimization remark.
double add(double x, double y) { return x + y; }

// REGEX: {{^}}error: Poseidon: -poseidon-kernels=( is not a valid regular expression

// HERBIE: error: {{.*}}preprocess_tester{{.*}}: Poseidon: no Herbie answer for subgraph 0 of preprocess_tester is cached in

// DEFAULT: remark: {{.*}}Poseidon proposes no algebraic rewrites: there is no Herbie at {{.*}}/no-herbie [-Rpass-missed=poseidon]
