// RUN: rm -rf %t && mkdir %t
// RUN: %poseidon_clangxx -O2 -poseidon-profile-generate -poseidon-cache=%t/c %s -o %t/gen
// RUN: env POSEIDON_PROFILE_DIR=%t/apart %t/gen apart
// RUN: FileCheck --check-prefix=APART %s < %t/apart/_Z4bothPKdPdPfi.fpprofile
// RUN: env POSEIDON_PROFILE_DIR=%t/arena not %t/gen arena 2>&1 | FileCheck --check-prefix=ARENA %s
// RUN: not ls %t/arena

// A shadow holds the seeds of the one element type its allocation is written
// in: a call that writes a double and a float array of one allocation is
// refused.

#include <cstdlib>
#include <cstring>

constexpr int n = 32;

__attribute__((poseidon_optimize)) void both(const double *x, double *y,
                                             float *z, int m) {
  for (int i = 0; i < m; ++i) {
    y[i] = x[i] * x[i];
    z[i] = (float)x[i] * 3.0f;
  }
}

int main(int, char **argv) {
  double *x = (double *)malloc(n * sizeof(double));
  for (int i = 0; i < n; ++i)
    x[i] = 1.0 + 0.125 * i;
  double *y = (double *)malloc(n * (sizeof(double) + sizeof(float)));
  float *z = (float *)malloc(n * sizeof(float));
  if (!strcmp(argv[1], "apart"))
    both(x, y, z, n);
  if (!strcmp(argv[1], "arena"))
    both(x, y, (float *)(y + n), n);
}

// APART: SumSens = {{.*}}e+02
// ARENA: [poseidon] both(double const*, double*, float*, int) writes the allocation at 0x{{[0-9a-f]+}} as 4-byte elements, and it is written as 8-byte elements too, which one shadow cannot be seeded for. Allocate the two arrays separately.
