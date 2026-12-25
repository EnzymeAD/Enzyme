// DEFINE: %{use} = %poseidon_clangxx -O2 -poseidon-profile-use=%t/prof -poseidon-early-prune -poseidon-tau=1e-6 -poseidon-cost-model=%host_cost_model -poseidon-enable-algebraic=0 -poseidon-cache=%t/u -poseidon-print -c %s -o %t/use.o
// RUN: rm -rf %t && mkdir %t
// RUN: %poseidon_clangxx -O2 -poseidon-profile-generate -poseidon-cache=%t/c %s -o %t/gen
// RUN: env POSEIDON_PROFILE_DIR=%t/prof %t/gen
// RUN: FileCheck --check-prefix=ALL %s < %t/prof/_Z5solvePKdPdS1_S1_i.fpprofile
// RUN: FileCheck --check-prefix=LONE %s < %t/prof/_Z4lonePKdPdi.fpprofile
// RUN: %{use} 2>&1 | FileCheck --check-prefix=TOGETHER --implicit-check-not="per output" %s
// RUN: env POSEIDON_PROFILE_DIR=%t/prof POSEIDON_PROFILE_OUTPUT=0 %t/gen
// RUN: env POSEIDON_PROFILE_DIR=%t/prof POSEIDON_PROFILE_OUTPUT=2 %t/gen
// RUN: not %{use} 2>&1 | FileCheck --check-prefix=PART %s
// RUN: env POSEIDON_PROFILE_DIR=%t/prof POSEIDON_PROFILE_OUTPUT=1 %t/gen
// RUN: FileCheck --check-prefix=FIRST %s < %t/prof/output0/_Z5solvePKdPdS1_S1_i.fpprofile
// RUN: FileCheck --check-prefix=SECOND %s < %t/prof/output1/_Z5solvePKdPdS1_S1_i.fpprofile
// RUN: FileCheck --check-prefix=THIRD --implicit-check-not="SumSens = {{[1-9]}}" %s < %t/prof/output2/_Z5solvePKdPdS1_S1_i.fpprofile
// RUN: %{use} 2>&1 | FileCheck --check-prefix=APART --implicit-check-not="per output" %s
// RUN: ls %t/u | count 3
// RUN: env POSEIDON_PROFILE_DIR=%t/prof POSEIDON_PROFILE_OUTPUT=1 %t/gen 1.0
// RUN: not %{use} 2>&1 | FileCheck --check-prefix=OTHER %s
// RUN: env POSEIDON_PROFILE_DIR=%t/prof POSEIDON_PROFILE_OUTPUT=1 %t/gen 0.25 1.0
// RUN: not %{use} 2>&1 | FileCheck --check-prefix=OTHER %s
// RUN: rm -r %t/prof/output1
// RUN: env POSEIDON_PROFILE_DIR=%t/prof POSEIDON_PROFILE_OUTPUT=1 %t/gen 0.25 0.25 0
// RUN: not %{use} 2>&1 | FileCheck --check-prefix=NEVER %s
// RUN: env POSEIDON_PROFILE_DIR=%t/prof POSEIDON_PROFILE_OUTPUT=1 %t/gen
// RUN: sed -i 's/\(Sum.*\) = .*/\1 = 0.0/' %t/prof/output0/_Z5solve* %t/prof/output1/_Z5solve*
// RUN: not %{use} 2>&1 | FileCheck --check-prefix=NONE %s
// RUN: not env POSEIDON_PROFILE_DIR=%t/bad POSEIDON_PROFILE_OUTPUT=first %t/gen 2>&1 | FileCheck --check-prefix=BAD %s
// RUN: not env POSEIDON_PROFILE_DIR=%t/bad POSEIDON_PROFILE_OUTPUT=-1 %t/gen 2>&1 | FileCheck --check-prefix=NEGATIVE %s

// The profile of a site with several outputs says how many, and a run under
// POSEIDON_PROFILE_OUTPUT seeds one of them alone and writes its profiles into a
// directory beside. With one such profile per output, profile use weighs each
// output on its own scale, and solves that site again; it refuses a part of
// them, and profiles of runs that did something else, be it only to a small
// output.
// The third output is a copy: no operation contributes to it.

#include "poseidon/poseidon.h"
#include <cmath>
#include <cstdlib>

__attribute__((poseidon_optimize)) void solve(const double *x, double *large,
                                              double *small, double *copy,
                                              int n) {
  for (int i = 0; i < n; ++i) {
    large[i] = 1e6 * (x[i] + 2.0);
    small[i] = 1e-6 / (x[n + i] + 3.0);
    copy[i] = x[i];
  }
}

__attribute__((poseidon_optimize)) void lone(const double *x, double *y,
                                             int n) {
  for (int i = 0; i < n; ++i)
    y[i] = std::sin(x[i]) * x[i];
}

int main(int argc, char **argv) {
  double x[128], large[64] = {}, small[64] = {}, copy[64] = {}, y[64];
  for (int i = 0; i < 64; ++i) {
    x[i] = (argc > 1 ? std::atof(argv[1]) : 0.25) + i / 64.0;
    x[64 + i] = (argc > 2 ? std::atof(argv[2]) : 0.25) + i / 64.0;
  }
  lone(x, y, 64);
  if (argc > 3)
    return 0;
  solve(x, large, small, copy, 64);
  return !(large[63] > small[63] && y[63] > 0.0 && copy[63] > 1.0);
}

// ALL: Outputs = 3
// ALL: SumSens = [[LARGE:1\.8436[0-9]+]]e+08
// ALL: SumSens = [[LARGE]]e+08
// ALL: SumSens = [[SMALL:1\.8027[0-9]+]]e-05
// ALL: SumSens = [[SMALL]]e-05
// LONE-NOT: Outputs
// FIRST: Outputs = 3
// FIRST: SumSens = 1.8436{{[0-9]+}}e+08
// FIRST: SumSens = 1.8436{{[0-9]+}}e+08
// FIRST: SumSens = 0.0
// FIRST: SumSens = 0.0
// SECOND: SumSens = 0.0
// SECOND: SumSens = 0.0
// SECOND: SumSens = 1.8027{{[0-9]+}}e-05
// SECOND: SumSens = 1.8027{{[0-9]+}}e-05
// THIRD-COUNT-4: SumSens = 0.0
// TOGETHER: Optimizing preprocess__Z5solve
// PART: error: {{.*}}output1/_Z5solvePKdPdS1_S1_i.fpprofile
// APART: preprocess__Z5solvePKdPdS1_S1_i_poseidon_body: accuracy weighted per output (2 output profiles)
// OTHER: error: {{.*}}output1/_Z5solvePKdPdS1_S1_i.fpprofile comes from a run that computed other values in {{.*}}solve{{.*}} than the one of the site's profile; repeat the runs with one input
// NEVER: error: {{.*}}output1/_Z5solvePKdPdS1_S1_i.fpprofile never executed {{.*}}solve{{.*}}; repeat it with the input of the site's profile
// NONE: error: {{.*}}no operation of {{.*}}solve{{.*}} contributes to an output any of its output profiles seeded, so nothing says what its errors do
// BAD: POSEIDON_PROFILE_OUTPUT='first' is not an integer.
// NEGATIVE: POSEIDON_PROFILE_OUTPUT='-1' is not the number of an output.
