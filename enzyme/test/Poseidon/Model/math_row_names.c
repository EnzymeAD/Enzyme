// RUN: rm -rf %t && mkdir %t
// RUN: %poseidon_clang -O2 -poseidon-profile-generate -poseidon-cache=%t/cg %s -lm -o %t/gen
// RUN: env POSEIDON_PROFILE_DIR=%t/prof %t/gen > /dev/null
// RUN: %poseidon_clang -O2 -poseidon-profile-use=%t/prof -poseidon-early-prune -poseidon-cost-model=%host_cost_model -poseidon-enable-algebraic=0 -poseidon-cost-budget=-0.5 -poseidon-print -poseidon-cache=%t/c %s -S -emit-llvm -o %t/use.ll 2>&1 | FileCheck %s
// RUN: FileCheck --check-prefix=IR %s < %t/use.ll

// Math functions priced by another function's row: erfc by erf's (8 of 12, or
// 2 of 5 as erfcf) and nearbyint, which is no operation of a subgraph but
// narrows with its operand, by rint's (1 of 5).

#include <math.h>
#include <stdio.h>

// CHECK: [poseidon] precision candidate 'All FP64(0%) + FP32(100%)': initial=1.200000e+01 cand=5.000000e+00
__attribute__((poseidon_optimize)) void tail(const double *x, double *y,
                                             int n) {
  for (int i = 0; i < n; ++i)
    y[i] = erfc(x[i]) + x[i];
}
// IR-LABEL: define {{.*}} @tail(
// IR: call float @erfcf(float

// CHECK: [poseidon] precision candidate 'All FP64(0%) + FP32(100%)': initial=8.000000e+00 cand=5.000000e+00
__attribute__((poseidon_optimize)) void cell(const double *x, double *y,
                                             int n) {
  for (int i = 0; i < n; ++i) {
    double z = x[i] * 1.0625 + 0.03125;
    y[i] = nearbyint(z) * x[i] + z;
  }
}

int main(void) {
  double x[64], y[64];
  for (int i = 0; i < 64; ++i)
    x[i] = 0.5 + i / 16.0;
  tail(x, y, 64);
  cell(x, y, 64);
  printf("%g\n", y[40]);
  return 0;
}
