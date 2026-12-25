// REQUIRES: nvptx-device-profiler
// DEFINE: %{flags} =
// DEFINE: %{clang} = %clang -x cuda -nocudainc -nocudalib -O2 -S -emit-llvm %loadClangEnzyme -mllvm -poseidon-profile-generate -mllvm -poseidon-print %{flags} %s
// DEFINE: %{device} = %{clang} --cuda-device-only
// DEFINE: %{host} = %{clang} --cuda-host-only -o %t/host.ll 2>&1
// RUN: rm -rf %t && mkdir %t && cd %t
// One launch stub serves the kernel on every processor the unit is compiled
// for, so its device halves have to hand over the same launches: sm_90, where
// the kernel is no site, takes the arguments as written.
// REDEFINE: %{flags} = -mllvm -poseidon-cache=%t/differ
// RUN: %{device} --cuda-gpu-arch=sm_90 --cuda-gpu-arch=sm_120
// RUN: not %{host} | FileCheck --check-prefix=DIFFER %s
// RUN: rm -rf %t/differ && %{device} --cuda-gpu-arch=sm_120 && %{device} --cuda-gpu-arch=sm_90
// RUN: not %{host} | FileCheck --check-prefix=DIFFER %s
// Compiled again as a site for both, the manifests agree.
// REDEFINE: %{flags} = -mllvm -poseidon-cache=%t/agree -DEVERYWHERE
// RUN: %{device} --cuda-gpu-arch=sm_90 --cuda-gpu-arch=sm_120
// RUN: %{host} | FileCheck --check-prefix=AGREE %s

#define __global__ __attribute__((global))
struct dim3 {
  unsigned x, y, z;
};
extern "C" int cudaLaunchKernel(const void *, dim3, dim3, void **,
                                __SIZE_TYPE__, void *);

#if __CUDA_ARCH__ == 900 && !defined(EVERYWHERE)
#define SITE
#else
#define SITE __attribute__((poseidon_optimize))
#endif
SITE __global__ void step(double *x, double *y, int n) {
  x[n] = x[n] * y[n] + y[n];
}

// DIFFER: error: Poseidon: the device code of this unit takes other launches on sm_{{90|120}} than on sm_{{90|120}} ({{.*}}/differ/launches_launch_two_processors.cu_{{[0-9A-F]+}}.json and {{.*}}/differ/launches_launch_two_processors.cu_{{[0-9A-F]+}}.json), and one host half launches both; compile for one GPU architecture, and remove the manifest of another an earlier compile left{{$}}

// AGREE: [poseidon] launch of _Z4stepPdS_i now allocates and seeds 2 shadow buffer(s)
