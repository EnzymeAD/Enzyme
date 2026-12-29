// REQUIRES: amdgpu-registered-target
// DEFINE: %{clang} = %clang -x hip --cuda-device-only --offload-arch=%amdgpu_arch -nogpuinc -nogpulib -foffload-lto -O2 -c -emit-llvm %loadClangEnzyme %s
// DEFINE: %{gen} = -Xclang -mllvm -Xclang -poseidon-profile-generate -Xclang -mllvm -Xclang -poseidon-cache=%t/c
// DEFINE: %{use} = -Xclang -mllvm -Xclang -poseidon-profile-use=%S/../../Inputs/unrelated_site_profile -Xclang -mllvm -Xclang -poseidon-cache=%t/c
// RUN: rm -rf %t && mkdir %t
// RUN: %{clang} %{use} -o %t/use.bc
// RUN: llvm-dis %t/use.bc -o - | FileCheck --check-prefix=STATEMENT %s
// RUN: %{clang} %{use} -ffp-contract=fast -o %t/fast.bc
// RUN: llvm-dis %t/fast.bc -o - | FileCheck --check-prefix=FAST %s
// RUN: %{clang} -o %t/plain.bc
// RUN: llvm-dis %t/plain.bc -o - | FileCheck --check-prefix=FAST %s
// RUN: %if amdgpu-device-profiler %{ %{clang} %{gen} -o %t/gen.bc %}
// RUN: %if amdgpu-device-profiler %{ llvm-dis %t/gen.bc -o - | FileCheck --check-prefix=GEN --implicit-check-not=__enzyme %s %}
// RUN: %if amdgpu-device-profiler %{ not %{clang} %{gen} -Xclang -mllvm -Xclang -enzyme-lto-prelink=0 -o %t/off.bc 2>&1 | FileCheck --check-prefix=DEFERRED %s %}

// plugin_alone_nvptx.cu for a HIP device, whose default tells an explicit
// -ffp-contract=fast apart, and whose compile is an LTO pre-link compile: the
// plugin has Enzyme lower profile generation's derivatives in it unless the
// command line says otherwise.

#include <poseidon/poseidon.h>

__attribute__((poseidon_optimize)) __attribute__((global)) void
k(double *y, const double *x) {
  double t = x[0] * x[0];
  y[0] = t + 1.0;
}

// STATEMENT-LABEL: define {{.*}}amdgpu_kernel void @_Z1kPdPKd(
// STATEMENT: fmul double
// STATEMENT: fadd double
// FAST-LABEL: define {{.*}}amdgpu_kernel void @_Z1kPdPKd(
// FAST: fmul contract double
// FAST: fadd contract double
// GEN-DAG: call void @__poseidon_device_log_value(
// GEN-DAG: call void @__poseidon_device_log_grad(
// DEFERRED: error: Poseidon: profile generation emitted a derivative request that nothing lowered, which Enzyme leaves to the post-link run of an LTO pre-link compile; pass -mllvm -enzyme-lto-prelink=1
