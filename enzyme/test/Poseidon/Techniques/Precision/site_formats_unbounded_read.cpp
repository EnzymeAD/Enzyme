// RUN: rm -rf %t && mkdir %t
// RUN: %poseidon_clangxx -O2 -fno-math-errno -poseidon-profile-generate -poseidon-cache=%t/c %s -o %t/gen
// RUN: env POSEIDON_PROFILE_DIR=%t/prof %t/gen
// RUN: %poseidon_clangxx -O2 -fno-math-errno -poseidon-profile-use=%t/prof -poseidon-early-prune -poseidon-error-sum=relative -poseidon-tau=1e-6 -poseidon-cost-model=%host_cost_model -poseidon-enable-algebraic=0 -poseidon-cache=%t/u -poseidon-print %s -o %t/use 2>&1 | FileCheck --implicit-check-not="not proposed" %s

// How far exp carries a rounding of d is known from the profile of d alone, and
// only if nothing else reads d. Here it is stored, so exp stays in FP64 with it
// and the operations after it are proposed in FP32.

// CHECK: site formats: 6 operation(s) in FP32
// CHECK: pin: {{.*}}:P0=Site FP64(2) + FP32(6) at 2-7

#include "poseidon/poseidon.h"

#include <cmath>
#include <cstdio>

constexpr int N = 256;

__attribute__((poseidon_optimize)) void
decay(const double *__restrict x, const double *__restrict y,
      const double *__restrict w, double *__restrict a, double *__restrict b,
      int n) {
  for (int i = 0; i < n; ++i) {
    double d = x[i] - y[i];
    double e = std::exp(d);
    a[i] = ((e * w[i] + w[i]) * e + w[i] * e) * (e + w[i]) * 1e-3;
    b[i] = d;
  }
}

int main() {
  double x[N], y[N], w[N], a[N], b[N];
  for (int i = 0; i < N; ++i) {
    y[i] = 1 + i / 300.0;
    x[i] = y[i] + 1e-4 * (1 + i % 5);
    w[i] = 1 + i / 300.0;
  }
  decay(x, y, w, a, b, N);
  printf("%g %g\n", a[3], b[5]);
}
