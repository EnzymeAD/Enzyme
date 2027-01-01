// RUN: rm -rf %t && mkdir %t
// RUN: %clang -O2 %loadClangEnzyme %s -lm -o %t/plain
// RUN: %t/plain | FileCheck --check-prefix=FLOW %s
// RUN: %poseidon_clang -O2 -poseidon-profile-generate -poseidon-cache=%t/cg %s -lm -o %t/gen
// RUN: env POSEIDON_PROFILE_DIR=%t/prof %t/gen | FileCheck --check-prefix=FLOW %s
// RUN: env POSEIDON_PROFILE_DIR=%t/p1 not %t/gen called | FileCheck --check-prefix=GUARD %s
// RUN: env POSEIDON_PROFILE_DIR=%t/p2 not %t/gen inline | FileCheck --check-prefix=GUARD %s
// RUN: FileCheck --check-prefix=ROUND %s < %t/prof/rounded.fpprofile
// RUN: %poseidon_clang -O2 -poseidon-profile-use=%t/prof -poseidon-tau=1e-6 -poseidon-cost-model=%host_cost_model -poseidon-enable-algebraic=0 -poseidon-cache=%t/c %s -lm -o %t/use
// RUN: %t/use | FileCheck --check-prefix=FLOW %s
// RUN: not %t/use called | FileCheck --check-prefix=GUARD %s
// RUN: not %t/use inline | FileCheck --check-prefix=GUARD %s

// The canonical form of a site computes what the site was written to compute,
// and so does the derivative its profiling run takes.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

// The larger of two values as written: the second one if either is NaN.
__attribute__((poseidon_optimize, noinline)) double larger(double x, double y) {
  double a = x * 1.5, b = y * 2.0;
  return a > b ? a : b;
}

// The division stays behind the guard that ends the program.
// GUARD: no parts
__attribute__((noinline)) void check(int parts) {
  if (parts == 0) {
    puts("no parts");
    exit(1);
  }
}

__attribute__((poseidon_optimize, noinline)) void
called(const double *x, double *y, int *k, int n, int parts) {
  for (int i = 0; i < n; ++i) {
    check(parts);
    k[i] = 100 / parts + i;
    y[i] = sin(x[i]) * x[i];
  }
}

__attribute__((poseidon_optimize, noinline)) void
in_line(const double *x, double *y, int *k, int n, int parts) {
  for (int i = 0; i < n; ++i) {
    if (parts == 0) {
      puts("no parts");
      exit(1);
    }
    k[i] = 100 / parts + i;
    y[i] = sin(x[i]) * x[i];
  }
}

int main(int argc, char **argv) {
  static double x[4] = {0.5, 1.0, 1.5, 2.0}, y[4], z[4];
  static int k[4], m[4];
  called(x, y, k, 4, argc > 1 && !strcmp(argv[1], "called") ? 0 : 7);
  in_line(x, z, m, 4, argc > 1 && !strcmp(argv[1], "inline") ? 0 : 7);
  // FLOW: 1.8186 1.8186 17 17
  printf("%.5g %.5g %d %d\n", y[3], z[3], k[3], m[3]);
  // FLOW-NEXT: 31
  printf("%g\n", rounded(2.5, 7.0));
  // FLOW-NEXT: 3 nan
  printf("%g %g\n", larger(2.0, 1.0), larger(2.0, NAN));
  return 0;
}
