// REQUIRES: cuda-toolkit, host-runtime, x86_64-linux
// From LLVM 22 an sm_120 compile needs the PTX version of a CUDA installation.
// DEFINE: %{cc} = %clang -x cuda --cuda-gpu-arch=sm_120 -nocudainc -nocudalib -O2 -S -emit-llvm %loadClangEnzyme -mllvm -poseidon-cost-model=%cost_models/cm_sm_120_synthetic_library.csv \
// DEFINE:   -mllvm -poseidon-enable-algebraic=0 -mllvm -poseidon-enable-precision=0 -mllvm -poseidon-enable-matmul -mllvm -poseidon-profile-use=%t/prof -mllvm -poseidon-cache=%t/c -mllvm -poseidon-compilation-id=u %s
// DEFINE: %{p} = %S/../../../Inputs
// RUN: rm -rf %t && mkdir -p %t/prof
// RUN: cp %{p}/matmul_site_profile/matmul_body.fpprofile %t/prof/whole.fpprofile
// RUN: cp %{p}/matmul_site_profile/matmul_body.fpprofile %t/prof/cropped.fpprofile
// RUN: sed 's/Exec = 2048/Exec = 512/; s/Exec = 32768/Exec = 8192/' %{p}/runtime_shape_product/product.fpprofile > %t/prof/one_block_of_rows.fpprofile
// RUN: %{cc} --cuda-device-only -o /dev/null
// RUN: cat %t/c/launches_*.json | FileCheck --check-prefix=DESC %s
// RUN: %{cc} --cuda-host-only -O0 -o - | FileCheck %s

// The host takes the rows and columns of a product from the launch, whatever
// grid was profiled, and launches the kernel as written where the call would
// not compute what the kernel does.

#include "../../Sites/Inputs/kernel_stub_runtime.h"

#define KERNEL extern "C" __attribute__((global, poseidon_optimize(1e-12))) void
#define TID(a) __nvvm_read_ptx_sreg_tid_##a()
#define INDEX(a)                                                               \
  __nvvm_read_ptx_sreg_ctaid_##a() * __nvvm_read_ptx_sreg_ntid_##a() + TID(a)
#define REDUCE(N, AIndex, BIndex)                                              \
  double s = 0;                                                                \
  _Pragma("clang loop unroll(disable)") for (int k = 0; k < N; ++k)            \
      s += A[AIndex] * B[BIndex];

// Any number of rows, and no more columns than the rows of B and C hold.
// DESC-DAG: "whole 2 0 1 1 12 0 0 0 2 rd 0 1 16 0 1 16 0 1 16 0 1 16 0 1 16 0 1 16 0.000000e+00 lc 1 1 0 1 0 0 0 0 1 0"
// CHECK-LABEL: define {{.*}} @__device_stub__whole(
// CHECK: call i32 @__cudaPopCallConfiguration(ptr %[[GRID:.+]], ptr %[[BLOCK:.+]], ptr %{{.+}}, ptr %{{.+}})
// CHECK: %[[P:.+]] = getelementptr inbounds {{i32|i8}}, ptr %[[GRID]], {{i32 1|i64 4}}{{$}}
// CHECK-NEXT: %[[GY:.+]] = load i32, ptr %[[P]]
// CHECK: %[[P:.+]] = getelementptr inbounds {{i32|i8}}, ptr %[[BLOCK]], {{i32 1|i64 4}}{{$}}
// CHECK-NEXT: %[[BY:.+]] = load i32, ptr %[[P]]
// CHECK: %[[ROWS:.+]] = mul i64
// CHECK-NEXT: icmp ule i64 %[[ROWS]], 2147483647
// CHECK-NEXT: %[[M:.+]] = trunc i64 %[[ROWS]] to i32
// CHECK: %[[P:.+]] = getelementptr inbounds {{i32|i8}}, ptr %[[GRID]], {{i32 0|i64 0}}{{$}}
// CHECK: %[[P:.+]] = getelementptr inbounds {{i32|i8}}, ptr %[[BLOCK]], {{i32 0|i64 0}}{{$}}
// CHECK: %[[COLUMNS:.+]] = mul i64
// CHECK: %[[NCOLS:.+]] = trunc i64 %[[COLUMNS]] to i32
// CHECK-NEXT: icmp sge i32 16, %[[NCOLS]]
// CHECK: br i1 %{{.+}}, label %[[CALL:.+]], label %[[LAUNCH:.+]]
// CHECK: {{^}}[[CALL]]:
// CHECK-NEXT: call void @__poseidon_ozakiii_dgemm(ptr %{{.+}}, ptr %{{.+}}, ptr %{{.+}}, i32 %[[M]], i32 %[[NCOLS]], i32 16, i32 16, i32 16, i32 16,
// CHECK: {{^}}[[LAUNCH]]:
// CHECK-NEXT: call {{.*}} @cudaLaunchKernel(ptr {{.*}}@__device_stub__whole,
KERNEL whole(const double *A, const double *B, double *C) {
  const int row = INDEX(y), col = INDEX(x);
  REDUCE(16, row * 16 + k, k * 16 + col)
  C[row * 16 + col] = s;
}

// The guard keeps the columns below the leading dimensions of B and C.
// DESC-DAG: "cropped 2 0 1 1 12 0 1 0 2 rd 0 1 16 0 1 16 0 1 16 0 1 40 0 1 40 0 1 40 0.000000e+00 lc 1 1 0 1 32 0 0 0 1 32"
// CHECK-LABEL: define {{.*}} @__device_stub__cropped(
// CHECK: %[[IN:.+]] = icmp ult i64 %[[ROWS:.+]], 32
// CHECK-NEXT: %[[MIN:.+]] = select i1 %[[IN]], i64 %[[ROWS]], i64 32
// CHECK-NEXT: %[[M:.+]] = trunc i64 %[[MIN]] to i32
// CHECK: %[[IN:.+]] = icmp ult i64 %[[COLUMNS:.+]], 32
// CHECK-NEXT: %[[MIN:.+]] = select i1 %[[IN]], i64 %[[COLUMNS]], i64 32
// CHECK-NEXT: %[[NCOLS:.+]] = trunc i64 %[[MIN]] to i32
// CHECK-NEXT: call void @__poseidon_ozakiii_dgemm(ptr %{{.+}}, ptr %{{.+}}, ptr %{{.+}}, i32 %[[M]], i32 %[[NCOLS]], i32 16, i32 40, i32 40, i32 40,
// CHECK-NOT: @cudaLaunchKernel
KERNEL cropped(const double *A, const double *B, double *C) {
  const int row = INDEX(y), col = INDEX(x);
  if ((row >= 32) | (col >= 32))
    return;
  REDUCE(16, row * 40 + k, col * 40 + k)
  C[row * 40 + col] = s;
}

// The call computes all m x n elements, which takes blocks of m threads in y
// and n threads in x across the grid.
// DESC-DAG: "one_block_of_rows 2 0 1 1 12 0 1 1 2 rd 1 3 -1 1 0 1 4 -1 1 0 1 5 -1 1 0 1 5 -1 1 0 1 5 -1 1 0 1 3 -1 1 0 1.000000e+00 cv 2 -1 1 1 3 -1 1 0 0 0 1 4 -1 1 0"
// CHECK-LABEL: define {{.*}} @__device_stub__one_block_of_rows(
// CHECK: call i32 @__cudaPopCallConfiguration(ptr %[[GRID:.+]], ptr %[[BLOCK:.+]], ptr %{{.+}}, ptr %{{.+}})
// CHECK: %[[P:.+]] = getelementptr inbounds {{i32|i8}}, ptr %[[BLOCK]], {{i32 1|i64 4}}{{$}}
// CHECK-NEXT: %[[BY:.+]] = load i32, ptr %[[P]]
// CHECK-NEXT: %[[ROWS:.+]] = zext i32 %[[BY]] to i64
// CHECK: icmp uge i64 %[[ROWS]],
// CHECK: getelementptr inbounds {{i32|i8}}, ptr %[[GRID]], {{i32 0|i64 0}}{{$}}
// CHECK: getelementptr inbounds {{i32|i8}}, ptr %[[BLOCK]], {{i32 0|i64 0}}{{$}}
// CHECK: %[[COLUMNS:.+]] = mul i64
// CHECK: icmp uge i64 %[[COLUMNS]],
// CHECK: br i1 %{{.+}}, label %[[CALL:.+]], label %[[LAUNCH:.+]]
// CHECK: {{^}}[[CALL]]:
// CHECK-NEXT: call void @__poseidon_ozakiii_dgemm(
// CHECK: {{^}}[[LAUNCH]]:
// CHECK-NEXT: call {{.*}} @cudaLaunchKernel(ptr {{.*}}@__device_stub__one_block_of_rows,
KERNEL one_block_of_rows(const double *A, const double *B, double *C, int m,
                         int n, int p) {
  const int i = TID(y), j = INDEX(x);
  if (i >= m || j >= n)
    return;
  REDUCE(p, i * p + k, j * p + k)
  C[i + j * m] += s;
}
