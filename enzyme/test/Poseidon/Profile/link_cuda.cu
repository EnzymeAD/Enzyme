// REQUIRES: cuda-toolkit
// RUN: rm -rf %t && mkdir %t
// RUN: %clang -x cuda --cuda-gpu-arch=%gpu_arch -O2 %loadClangEnzyme -mllvm -poseidon-profile-generate -mllvm -poseidon-cache=%t/c %s -L%cuda_lib_dir -lcudart -o %t/run
// RUN: llvm-nm %t/run | FileCheck --implicit-check-not='U _Z' %s

// A CUDA program compiled for profile generation by Enzyme's clang plugin links
// with the CUDA runtime alone, by the C driver too: the profiler takes nothing
// from the C++ library.

#include <cuda_runtime.h>
#include <poseidon/poseidon.h>

__attribute__((poseidon_optimize)) __global__ void scale(const double *x,
                                                         double *y) {
  y[threadIdx.x] = x[threadIdx.x] * 0.1 + 1.0;
}

int main() {
  double *x;
  cudaMalloc(&x, 64 * sizeof(double));
  scale<<<1, 32>>>(x, x + 32);
  poseidon_metric("status", cudaDeviceSynchronize());
  return 0;
}

// CHECK-DAG: W __poseidon_launch_profiled
// CHECK-DAG: W __poseidon_metric
