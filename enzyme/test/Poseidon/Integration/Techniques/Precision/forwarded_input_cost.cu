// The cost of a candidate stops at what a PHI input of its subgraph forwards
// from outside it: simplifying the candidate folds the PHI `mult` into its
// users, and the walk would otherwise run on to the frexp call before the
// subgraph, which no cost-model row prices.
// REQUIRES: cuda-device
// RUN: rm -rf %t && mkdir %t
// RUN: %poseidon_clangxx -x cuda --cuda-gpu-arch=%gpu_arch -O2 -poseidon-profile-generate -poseidon-cache=%t/pcache %s -o %t/exe
// RUN: env POSEIDON_PROFILE_DIR=%t/profile %t/exe | FileCheck --check-prefix=PRIMAL %s
// RUN: %poseidon_clangxx -x cuda --cuda-gpu-arch=%gpu_arch -O2 -poseidon-profile-use=%t/profile -poseidon-early-prune -poseidon-cache=%t/cache -poseidon-cost-model=%gpu_cost_model -poseidon-print -poseidon-enable-algebraic=0 -poseidon-tau=1e-5 %s -o %t/opt.exe 2>&1 | FileCheck %s
// RUN: %t/opt.exe | FileCheck --check-prefix=PRIMAL %s

#include <cmath>
#include <cstdio>
#include <cuda_runtime.h>

__host__ __device__ inline double scaled(double d0, double d1, double d2) {
  double dmax = fabs(d0);
  if (dmax < fabs(d1))
    dmax = fabs(d1);
  if (dmax < fabs(d2))
    dmax = fabs(d2);
  double mult = 1.0;
  if (dmax > 0.0) {
    int e;
    mult = frexp(dmax, &e);
    if (e == 1024)
      mult *= 2.0;
    mult = dmax / mult;
  }
  d0 /= mult;
  d1 /= mult;
  d2 /= mult;
  return (d0 * d1 + d2 * d0 + d1 * d2) * mult;
}

__attribute__((poseidon_optimize)) __global__ void scale(double *o, const double *a, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    o[i] = scaled(a[3 * i], a[3 * i + 1], a[3 * i + 2]);
}

int main() {
  const int n = 4096;
  double *a, *o;
  cudaMallocManaged(&a, 3 * n * sizeof(double));
  cudaMallocManaged(&o, n * sizeof(double));
  for (int i = 0; i < 3 * n; ++i)
    a[i] = 0.25 + 2.0 * (i % 97) / 97;
  scale<<<n / 128, 128>>>(o, a, n);
  cudaDeviceSynchronize();
  double err = 0;
  for (int i = 0; i < n; ++i) {
    double ref = scaled(a[3 * i], a[3 * i + 1], a[3 * i + 2]);
    err = std::fmax(err, std::fabs(o[i] - ref) / std::fabs(ref));
  }
  printf(err < 1e-4 ? "SCALE-PASS\n" : "SCALE-FAIL %g\n", err);
  return 0;
}

// PRIMAL: SCALE-PASS

// CHECK-NOT: has no row
// CHECK: [poseidon] Optimizing preprocess__Z5scalePdPKdi_poseidon_body
// CHECK-NOT: has no row
// CHECK: [poseidon] pin: _Z5scalePdPKdi:
