// RUN: rm -rf %t && mkdir %t
// RUN: %clang -O2 %loadClangEnzyme %s -lm -o %t/plain
// RUN: %t/plain | FileCheck --check-prefix=FLOW %s
// RUN: %poseidon_clang -O2 -poseidon-profile-generate -poseidon-cache=%t/cg %s -lm -o %t/gen
// RUN: env POSEIDON_PROFILE_DIR=%t/prof %t/gen | FileCheck --check-prefix=FLOW %s
// RUN: FileCheck --check-prefix=ROUND %s < %t/prof/rounded.fpprofile
// RUN: %poseidon_clang -O2 -poseidon-profile-use=%t/prof -poseidon-tau=1e-6 -poseidon-cost-model=%host_cost_model -poseidon-enable-algebraic=0 -poseidon-cache=%t/c %s -lm -o %t/use
// RUN: %t/use | FileCheck --check-prefix=FLOW %s

// The canonical form of a site computes what the site was written to compute.

#include <math.h>
#include <stdio.h>

// A rounding takes a gradient and passes none on to its operand.
// ROUND: {{^}}0
// ROUND: SumGrad = 0.0
// ROUND: {{^}}1
// ROUND: SumGrad = 7.0
// ROUND: {{^}}2
// ROUND: SumGrad = 1.0
__attribute__((poseidon_optimize, noinline)) double rounded(double x,
                                                            double y) {
  return floor(x * 1.5) * y + ceil(x) + trunc(x) + rint(x) + round(x);
}

int main(void) {
  // FLOW: 31
  printf("%g\n", rounded(2.5, 7.0));
  return 0;
}
