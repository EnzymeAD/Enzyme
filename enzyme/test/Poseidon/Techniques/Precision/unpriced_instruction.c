// RUN: rm -rf %t && mkdir %t
// RUN: %poseidon_clang -O2 -poseidon-profile-generate -poseidon-cache=%t/cg %s -lm -o %t/gen
// RUN: env POSEIDON_PROFILE_DIR=%t/prof %t/gen
// RUN: not %poseidon_clang -O2 -g -poseidon-profile-use=%t/prof -poseidon-tau=1e-4 -poseidon-cost-model=%host_cost_model -poseidon-enable-algebraic=0 -poseidon-cache=%t/c %s -lm -o %t/use 2>&1 | FileCheck %s

// An instruction the cost model has no row for, met while a candidate is
// priced on a copy of the site, is an error at the site.

#include <math.h>
#include <stdio.h>

__attribute__((poseidon_optimize)) void poly(const double *x, double *y,
                                             short k) {
  // CHECK: unpriced_instruction.c:[[@LINE+1]]:{{[0-9]+}}: error: Poseidon: no cost-model row family prices the instruction{{.*}}sitofp i16
  y[0] = x[0] * x[0] + k * sin(x[1]);
}

int main(void) {
  double x[2] = {0.3, 0.7}, y[1];
  volatile short k = -3;
  poly(x, y, k);
  printf("%g\n", y[0]);
  return 0;
}
