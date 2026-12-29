// REQUIRES: amdgpu-registered-target
// RUN: rm -rf %t && mkdir %t
// RUN: %clang -x hip --offload-arch=gfx942 -nogpulib -nogpuinc -O2 -c %loadClangEnzyme %s -o %t/plain.o
// RUN: %clang -x hip --offload-arch=gfx942 -nogpulib -nogpuinc --cuda-device-only -O2 -c -emit-llvm -Xclang -disable-llvm-passes %loadClangEnzyme %s -o %t/dev.bc
// RUN: llvm-dis %t/dev.bc -o - | FileCheck --check-prefix=TYPE %s
// RUN: %clang -x hip --offload-arch=gfx942 -nogpulib -nogpuinc --cuda-device-only -O2 -S -emit-llvm %loadClangEnzyme -Xclang -mllvm -Xclang -poseidon-profile-use=%S/../../Inputs/unrelated_site_profile -Xclang -mllvm -Xclang -poseidon-cache=%t/c -Xclang -mllvm -Xclang -poseidon-print %s -o /dev/null 2>&1 | FileCheck --check-prefix=READ --implicit-check-not=error: %s

// A HIP unit with both forms of the attribute compiles and links, both entries
// of llvm.global.annotations have one type, without which the bitcode does not
// read back, and the pass reads the target of the one and none of the other.
// No ROCm: the stub's runtime declarations are written out.

#include "Inputs/kernel_stub_runtime.h"

__attribute__((poseidon_optimize)) __attribute__((global)) void
plain(double *x) {
  x[0] = x[0] * x[0] + 1.0;
}

__attribute__((poseidon_optimize(1e-9))) __attribute__((global)) void
tight(double *x) {
  x[1] = x[1] * x[1] + 2.0;
}

// TYPE: [[ANN:@[^ ]+]] = private unnamed_addr addrspace(4) constant [18 x i8] c"poseidon_optimize\00", section "llvm.metadata"
// TYPE: [[FILE:@[^ ]+]] = private unnamed_addr addrspace(4) constant [{{[0-9]+}} x i8] c"{{.*}}annotation_forms_amdgpu.hip\00", section "llvm.metadata"
// TYPE: [[NOARGS:@[^ ]+]] = private unnamed_addr addrspace(1) constant { i32 } zeroinitializer, section "llvm.metadata"
// TYPE: [[TAU:@[^ ]+]] = private unnamed_addr addrspace(1) constant { double } { double 1.000000e-09 }, section "llvm.metadata"
// TYPE: @llvm.global.annotations = appending addrspace(1) global [2 x { ptr addrspace(1), ptr addrspace(4), ptr addrspace(4), i32, ptr addrspace(1) }] [{ ptr addrspace(1), ptr addrspace(4), ptr addrspace(4), i32, ptr addrspace(1) } { ptr addrspace(1) addrspacecast (ptr @_Z5plainPd to ptr addrspace(1)), ptr addrspace(4) [[ANN]], ptr addrspace(4) [[FILE]], i32 [[@LINE-13]], ptr addrspace(1) [[NOARGS]] }, { ptr addrspace(1), ptr addrspace(4), ptr addrspace(4), i32, ptr addrspace(1) } { ptr addrspace(1) addrspacecast (ptr @_Z5tightPd to ptr addrspace(1)), ptr addrspace(4) [[ANN]], ptr addrspace(4) [[FILE]], i32 [[@LINE-8]], ptr addrspace(1) [[TAU]] }], section "llvm.metadata"

// READ-NOT: plain(double*): accuracy target
// READ: annotation_forms_amdgpu.hip:[[@LINE-16]]:{{[0-9]+}}: warning: Poseidon: no profile at {{.*}}/_Z5plainPd.fpprofile:
// READ-NOT: plain(double*): accuracy target
// READ: [poseidon] site tight(double*): accuracy target 1e-09
// READ-NEXT: annotation_forms_amdgpu.hip:[[@LINE-14]]:{{[0-9]+}}: warning: Poseidon: no profile at {{.*}}/_Z5tightPd.fpprofile:
// READ: [poseidon] every site of {{.*}}annotation_forms_amdgpu.hip was left alone; emitting the module as written
