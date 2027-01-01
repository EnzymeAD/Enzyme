// RUN: rm -rf %t && mkdir %t
// RUN: %poseidon_clangxx -O2 -poseidon-profile-generate -poseidon-cache=%t/c %s -o %t/a
// RUN: %poseidon_clangxx -O2 -poseidon-profile-generate -poseidon-cache=%t/c -DPROGRAM_B %s -o %t/b
// RUN: env POSEIDON_KAPPA_LADDER=1e-6 POSEIDON_PROFILE_DIR=%t/prof %poseidon_kappa -- %t/a > /dev/null
// RUN: cp %t/prof/_Z1fPKdPdi.fpprofile %t/f.a
// RUN: env POSEIDON_KAPPA_LADDER=1e-6 POSEIDON_PROFILE_DIR=%t/prof %poseidon_kappa -- %t/b > /dev/null 2> %t/b.err
// RUN: cmp %t/f.a %t/prof/_Z1fPKdPdi.fpprofile
// RUN: FileCheck --check-prefix=MEASURED %s < %t/prof/_Z1fPKdPdi.fpprofile
// RUN: FileCheck --check-prefix=MEASURED %s < %t/prof/_Z1gPKdPdi.fpprofile
// RUN: FileCheck --check-prefix=MEASURE %s < %t/b.err
// RUN: env POSEIDON_KAPPA=0 POSEIDON_PROFILE_DIR=%t/declined %t/a > /dev/null
// RUN: env POSEIDON_KAPPA_LADDER=1e-6 POSEIDON_PROFILE_DIR=%t/declined %poseidon_kappa -- %t/b > /dev/null
// RUN: FileCheck --check-prefix=NOKAPPA %s < %t/declined/_Z1fPKdPdi.fpprofile
// RUN: FileCheck --check-prefix=MEASURED %s < %t/declined/_Z1gPKdPdi.fpprofile
// RUN: env POSEIDON_PROFILE_DIR=%t/only %t/b > /dev/null
// RUN: env POSEIDON_PROFILE_DIR=%t/only %t/b > /dev/null
// RUN: FileCheck --check-prefix=NEVER %s < %t/only/_Z1fPKdPdi.fpprofile
// RUN: %poseidon_clangxx -O2 -poseidon-profile-generate -poseidon-cache=%t/c -DPROGRAM_B -DEDITED %s -o %t/edited
// RUN: env POSEIDON_PROFILE_DIR=%t/prof %t/edited > /dev/null
// RUN: FileCheck --check-prefix=NEVER %s < %t/prof/_Z1fPKdPdi.fpprofile
// RUN: not diff %t/prof/_Z1fPKdPdi.fpprofile %t/only/_Z1fPKdPdi.fpprofile

// Programs a (f, h) and b (g, h) write one profile directory: b's run keeps
// a's profile of f (with or without a condition number) and measures its own
// sites; a site no run executed is written as never executed, and so is one
// edited since the run that did.

#include "poseidon/poseidon.h"
#include <cmath>
#include <cstdio>
#include <vector>

__attribute__((poseidon_optimize)) void f(const double *x, double *y, int n) {
  for (int i = 0; i < n; ++i)
#ifdef EDITED
    y[i] = std::exp(-0.5 * x[i] * x[i]) * std::sin(4.0 * x[i]);
#else
    y[i] = std::exp(-0.5 * x[i] * x[i]) * std::cos(4.0 * x[i]);
#endif
}

__attribute__((poseidon_optimize)) void g(const double *x, double *y, int n) {
  for (int i = 0; i < n; ++i)
    y[i] = std::sin(x[i]) * x[i] + 1.0;
}

__attribute__((poseidon_optimize)) void h(const double *x, double *y, int n) {
  for (int i = 0; i < n; ++i)
    y[i] = x[i] * x[i] - 0.5 * x[i];
}

int main() {
  const int n = 256;
  std::vector<double> x(n), y(n), z(n);
  for (int i = 0; i < n; ++i)
    x[i] = -2.0 + 4.0 * i / (n - 1);
#ifdef PROGRAM_B
  g(x.data(), y.data(), n);
#else
  f(x.data(), y.data(), n);
#endif
  h(x.data(), z.data(), n);
  poseidon_metric("y", y[n / 3] + z[n / 3]);
  printf("%.17g\n", y[n / 3] + z[n / 3]);
}

// MEASURED: SiteId = {{[0-9]+}}
// MEASURED: Kappa =
// MEASURED-NOT: Executed
// MEASURED: MinRes =
// MEASURE: [poseidon] measuring the condition numbers of metric "y" at 2 sites: 3 more runs of this program
// NOKAPPA-NOT: Kappa
// NOKAPPA: MinRes =
// NEVER: SiteId = {{[0-9]+}}
// NEVER: CanonicalHash = {{[0-9a-f]+}}
// NEVER-NEXT: Executed = 0
// NEVER-NOT: {{.}}
