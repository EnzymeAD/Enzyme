// REQUIRES: (cuda-toolkit && nvptx-registered-target) || (amdgpu-registered-target && rocm)
// DEFINE: %{nvptx} = %clang -x cuda --cuda-device-only --cuda-gpu-arch=%gpu_arch -O2 -S -Wall -Wextra -Werror %loadClangEnzyme
// DEFINE: %{amdgpu} = %clang -x hip --offload-arch=%amdgpu_arch --rocm-path=%rocm_path --cuda-device-only -O2 -S -Wall -Wextra -Werror %loadClangEnzyme
// DEFINE: %{use} = -mllvm -poseidon-profile-use=%S/../Inputs/unrelated_site_profile
// DEFINE: %{wuse} = -Wno-error -mllvm -poseidon-profile-use=%t/prof -mllvm -poseidon-early-prune -mllvm -poseidon-tau=1e-3 \
// DEFINE:   -mllvm -poseidon-enable-algebraic=0 -mllvm -poseidon-cost-model=%gpu_cost_model
// RUN: rm -rf %t && mkdir -p %t/prof
// RUN: sed -n 's/^ *{"\([a-z0-9]*\)", [a-z]*, [a-z]*, true,.*/\1/p' %S/../../../Poseidon/Targets/MathLibrary.h > %t/device
// RUN: grep -x sin %t/device
// RUN: %if cuda-toolkit && nvptx-registered-target %{ sed 's/.*/__nv_&\n__nv_&f/' %t/device > %t/nvptx.expected %}
// RUN: %if cuda-toolkit && nvptx-registered-target %{ %{nvptx} -emit-llvm -Xclang -disable-llvm-passes %{use} %s -o %t/nvptx.ll %}
// RUN: %if cuda-toolkit && nvptx-registered-target %{ sed -n 's/^define .*@\(__nv_[a-z0-9]*\)(.*/\1/p' %t/nvptx.ll > %t/nvptx.defined %}
// RUN: %if cuda-toolkit && nvptx-registered-target %{ not grep -vxF -f %t/nvptx.defined %t/nvptx.expected %}
// RUN: %if cuda-toolkit && nvptx-registered-target %{ %{nvptx} -emit-llvm -Xclang -disable-llvm-passes %s -o %t/nvptx.plain.ll %}
// RUN: %if cuda-toolkit && nvptx-registered-target %{ not grep __poseidon_device_math %t/nvptx.plain.ll %}
// RUN: %if amdgpu-registered-target && rocm %{ grep -vxF -e ceil -e copysign -e fabs -e floor -e fma -e fmax -e fmin -e powi -e rint -e round -e sqrt -e trunc %t/device \
// RUN:   | sed 's/.*/__ocml_&_f64\n__ocml_&_f32/' > %t/amdgpu.expected %}
// RUN: %if amdgpu-registered-target && rocm %{ %{amdgpu} -emit-llvm -Xclang -disable-llvm-passes %{use} %s -o %t/amdgpu.ll %}
// RUN: %if amdgpu-registered-target && rocm %{ sed -n 's/^define .*@\(__ocml_[a-z0-9_]*\)(.*/\1/p' %t/amdgpu.ll > %t/amdgpu.defined %}
// RUN: %if amdgpu-registered-target && rocm %{ not grep -vxF -f %t/amdgpu.defined %t/amdgpu.expected %}
// RUN: %if amdgpu-registered-target && rocm %{ %{amdgpu} -emit-llvm -Xclang -disable-llvm-passes %s -o %t/amdgpu.plain.ll %}
// RUN: %if amdgpu-registered-target && rocm %{ not grep __poseidon_device_math %t/amdgpu.plain.ll %}
// RUN: %if nvptx-device-profiler %{ %{nvptx} -emit-llvm -mllvm -poseidon-profile-generate -mllvm -poseidon-cache=%t/gen %s -o %t/gen.ll %}
// RUN: %if nvptx-device-profiler %{ sed -n 's/^@poseidon.static.preprocess__Z5wavedPdPKdi_poseidon_body = .*c"\(.*\)\\00".*/\1/p' %t/gen.ll | sed 's/\\0A/\n/g' > %t/waved.body %}
// RUN: %if nvptx-device-profiler %{ cat %t/waved.body %S/Inputs/device_math_defined/records > %t/prof/_Z5wavedPdPKdi.fpprofile %}
// RUN: %if nvptx-device-profiler %{ %{nvptx} %{wuse} -mllvm -poseidon-cache=%t/defined -mllvm -poseidon-print %s -o %t/defined.ptx 2>&1 | FileCheck --check-prefix=WAVED %s %}
// RUN: %if nvptx-device-profiler %{ not %{nvptx} -nocudalib %{wuse} -mllvm -poseidon-cache=%t/undefined %s -o /dev/null 2>&1 | FileCheck --check-prefix=NOLIB %s %}

// Under a profile action a device compile defines every function of the Device
// column of kMathFunctions, for a rewrite or a derivative to call: on AMDGPU
// all but the functions the header comment of MathLibrary.h names. A rewrite of
// waved to single precision (cheapest at 1e-3; profile: the generating
// compile's static header and hand-written records) calls __nv_expf, which is
// an error without the device library.

#include <poseidon/poseidon.h>

POSEIDON_OPTIMIZE __attribute__((global)) void waved(double *o, const double *a, int n) {
  for (int i = 0; i < n; ++i) {
    double x = a[i];
    o[i] = exp(-x) * x + x;
  }
}

// WAVED: {{^}}[poseidon] pin: _Z5wavedPdPKdi:P0=All FP64(0%) + FP32(100%){{$}}
// NOLIB: error: Poseidon: a rewrite in waved(double*, double const*, int) calls __nv_expf, which this device module does not define. A device compile from source links the libdevice functions a rewrite or a site's derivative may call when it loads Enzyme's plugin with -fplugin and has clang's device headers and the device library (no -nogpuinc or -nogpulib).{{$}}
