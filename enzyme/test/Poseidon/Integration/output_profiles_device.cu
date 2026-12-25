// REQUIRES: cuda-device
// RUN: rm -rf %t && mkdir %t
// RUN: %poseidon_clangxx -x cuda --cuda-gpu-arch=%gpu_arch -O2 -poseidon-profile-generate -poseidon-cache=%t/c %s -o %t/gen
// RUN: env POSEIDON_PROFILE_DIR=%t/prof %t/gen
// RUN: env POSEIDON_PROFILE_DIR=%t/prof POSEIDON_PROFILE_OUTPUT=0 %t/gen
// RUN: env POSEIDON_PROFILE_DIR=%t/prof POSEIDON_PROFILE_OUTPUT=1 %t/gen
// RUN: cat %t/prof/_Z6kernelPKdPdS1_i.fpprofile %t/prof/_Z3twodRdS_.poseidon*.fpprofile | FileCheck --check-prefix=BOTH %s
// RUN: cat %t/prof/output0/_Z6kernelPKdPdS1_i.fpprofile %t/prof/output0/_Z3twodRdS_.poseidon*.fpprofile | FileCheck --check-prefix=FIRST %s
// RUN: cat %t/prof/output1/_Z6kernelPKdPdS1_i.fpprofile %t/prof/output1/_Z3twodRdS_.poseidon*.fpprofile | FileCheck --check-prefix=SECOND %s

// A run under POSEIDON_PROFILE_OUTPUT seeds one output alone of a kernel and of
// a call in device code.

#include "poseidon/poseidon.h"
#include <cuda_runtime.h>

template <typename R, typename... T>
__device__ R __poseidon_optimize(void *, T...);

__device__ void two(double x, double &large, double &small) {
  large = 1e6 * x;
  small = 1e-6 / x;
}

__attribute__((poseidon_optimize)) __global__ void
kernel(const double *x, double *large, double *small, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    two(x[i], large[i], small[i]);
}

__global__ void caller(const double *x, double *y, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  double large, small;
  __poseidon_optimize<void>((void *)two, x[i], &large, &small);
  y[i] = large + small;
}

int main() {
  const int n = 128;
  double h[n];
  for (int i = 0; i < n; ++i)
    h[i] = 1.0 + i / 128.0;
  double *x, *a, *b;
  cudaMalloc(&x, n * sizeof(double));
  cudaMalloc(&a, n * sizeof(double));
  cudaMalloc(&b, n * sizeof(double));
  cudaMemcpy(x, h, n * sizeof(double), cudaMemcpyHostToDevice);
  kernel<<<1, n>>>(x, a, b, n);
  caller<<<1, n>>>(x, a, n);
  return cudaDeviceSynchronize() != cudaSuccess;
}

// BOTH: Outputs = 2
// BOTH: SumSens = {{[1-9].*}}e+08
// BOTH: SumSens = {{[1-9].*}}e-0
// BOTH: Outputs = 2
// BOTH: SumSens = {{[1-9].*}}e+08
// BOTH: SumSens = {{[1-9].*}}e-0
// FIRST: Outputs = 2
// FIRST: SumSens = {{[1-9].*}}e+08
// FIRST: SumSens = 0.0
// FIRST: Outputs = 2
// FIRST: SumSens = {{[1-9].*}}e+08
// FIRST: SumSens = 0.0
// SECOND: Outputs = 2
// SECOND: SumSens = 0.0
// SECOND: SumSens = {{[1-9].*}}e-0
// SECOND: Outputs = 2
// SECOND: SumSens = 0.0
// SECOND: SumSens = {{[1-9].*}}e-0
