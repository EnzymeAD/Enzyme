// REQUIRES: cuda-toolkit
// From LLVM 22 an sm_120 compile needs the PTX version of a CUDA installation.
// DEFINE: %{p} = %t/prof
// RUN: rm -rf %t && mkdir -p %{p}
// RUN: tee %{p}/product.fpprofile %{p}/masked_a.fpprofile %{p}/masked_c.fpprofile \
// RUN:   < %S/../../Inputs/runtime_shape_product/product.fpprofile > /dev/null
// RUN: %clang -x cuda --cuda-device-only --cuda-gpu-arch=sm_120 -nocudainc -nocudalib -O2 -S -emit-llvm %loadClangEnzyme -mllvm -poseidon-cost-model=%cost_models/cm_sm_120_synthetic_library.csv -mllvm -poseidon-print \
// RUN:   -mllvm -poseidon-enable-algebraic=0 -mllvm -poseidon-enable-precision=0 -mllvm -poseidon-enable-matmul -mllvm -poseidon-profile-use=%{p} -mllvm -poseidon-cache=%t/c %s -o /dev/null 2>&1 \
// RUN:   | FileCheck --implicit-check-not='wrote descriptor' %s

// Kernels that differ from the product C += A^T * B of run-time extents in one
// place, which makes them compute something else: no library call takes their
// place. Inputs/runtime_shape_product is a launch of m, n, p = 64, 32, 16 on
// one 32 x 16 block.

#define KERNEL extern "C" __attribute__((global, poseidon_optimize(1e-12))) void
#define TID(a) __nvvm_read_ptx_sreg_tid_##a()
#define NTID(a) __nvvm_read_ptx_sreg_ntid_##a()
#define CTAID(a) __nvvm_read_ptx_sreg_ctaid_##a()
#define COLUMNS                                                                \
  const int j = CTAID(x) * NTID(x) + TID(x);                                   \
  if (j >= n)                                                                  \
    return;
#define ROWS for (int i = TID(y); i < m; i += NTID(y))
#define REDUCE(AIndex, BIndex)                                                 \
  _Pragma("clang loop unroll(disable)") for (int k = 0; k < p; ++k)            \
      s += A[AIndex] * B[BIndex];

// CHECK: [poseidon] preprocess_masked_a_poseidon_body: reduction chain of 1 loop(s) is not a library-call runtime-shape product: cannot expand an operand address (it depends on the thread or the iteration in a way that is no sum of multiples of indices)
KERNEL masked_a(const double *A, const double *B, double *C, int m, int n,
                int p) {
  COLUMNS ROWS {
    double s = 0;
    REDUCE((i & 7) * p + k, j * p + k)
    C[i + j * m] += s;
  }
}

// CHECK: [poseidon] preprocess_masked_c_poseidon_body: reduction chain of 1 loop(s) is not a library-call runtime-shape product: cannot expand the output address (it depends on the thread or the iteration in a way that is no sum of multiples of indices)
KERNEL masked_c(const double *A, const double *B, double *C, int m, int n,
                int p) {
  COLUMNS ROWS {
    double s = 0;
    REDUCE(i * p + k, j * p + k)
    C[(i & 7) + j * m] += s;
  }
}

// The product itself is one.
// CHECK: [poseidon] wrote descriptor for product: C=arg2 A=arg0 B=arg1 arg3xarg4xarg5 nm=12 (standalone){{$}}
KERNEL product(const double *A, const double *B, double *C, int m, int n,
               int p) {
  COLUMNS ROWS {
    double s = 0;
    REDUCE(i * p + k, j * p + k)
    C[i + j * m] += s;
  }
}
