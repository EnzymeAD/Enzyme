// REQUIRES: cuda-toolkit
// From LLVM 22 an sm_120 compile needs the PTX version of a CUDA installation.
// DEFINE: %{p} = %t/prof
// RUN: rm -rf %t && mkdir -p %{p}
// RUN: tee %{p}/product.fpprofile %{p}/masked_a.fpprofile %{p}/masked_c.fpprofile \
// RUN:   %{p}/skipped.fpprofile %{p}/left_early.fpprofile %{p}/repeated.fpprofile %{p}/unguarded.fpprofile \
// RUN:   %{p}/shifted.fpprofile %{p}/enabled.fpprofile %{p}/window.fpprofile \
// RUN:   < %S/../../Inputs/runtime_shape_product/product.fpprofile > /dev/null
// RUN: cp %S/../../Inputs/matmul_site_profile/matmul_body.fpprofile %{p}/conditional.fpprofile
// RUN: sed 's/^CanonicalHash = .*/CanonicalHash = 01700344a1c50dc4/' %{p}/product.fpprofile > %{p}/conditional_half.fpprofile
// RUN: sed 's/^CanonicalHash = .*/CanonicalHash = ca3b6ddf5aa8cf15/' %{p}/product.fpprofile > %{p}/in_place.fpprofile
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

// Some threads leave out elements.
// CHECK: [poseidon] preprocess_skipped_poseidon_body: reduction chain of 1 loop(s) is not a library-call runtime-shape product: the output store is gated by a condition that is not a bound of the product's indices
KERNEL skipped(const double *A, const double *B, double *C, int m, int n, int p,
               const double *X) {
  COLUMNS ROWS {
    if (i > 5)
      if (X[j] > 0)
        continue;
    double s = 0;
    REDUCE(i * p + k, j * p + k)
    C[i + j * m] += s;
  }
}

// A thread may stop after any of its rows.
// CHECK: [poseidon] preprocess_left_early_poseidon_body: reduction chain of 1 loop(s) is not a library-call runtime-shape product: the contraction repeats in a loop that is not a block-strided thread loop
KERNEL left_early(const double *A, const double *B, double *C, int m, int n,
                  int p, const double *X) {
  COLUMNS ROWS {
    double s = 0;
    REDUCE(i * p + k, j * p + k)
    C[i + j * m] += s;
    if (X[3 * i] < X[j])
      break;
  }
}

// CHECK: [poseidon] preprocess_repeated_poseidon_body: reduction chain of 1 loop(s) is not a library-call runtime-shape product: the contraction repeats in a loop that is not a block-strided thread loop
KERNEL repeated(const double *A, const double *B, double *C, int m, int n,
                int p) {
  COLUMNS
  _Pragma("clang loop unroll(disable)") for (int it = 0; it < 5; ++it) ROWS {
    double s = 0;
    REDUCE(i * p + k, j * p + k)
    C[i + j * m] += s;
  }
}

// C is 7 where the flag is not set.
// CHECK: [poseidon] preprocess_conditional_poseidon_body: reduction chain of 1 loop(s) is not a library-call runtime-shape product: the output store writes another value where the contraction does not run
KERNEL conditional(const double *A, const double *B, double *C, int m, int n,
                   int p, int flag) {
  COLUMNS ROWS {
    double s = 7;
    if (flag) {
      s = 0;
      REDUCE(i * p + k, j * p + k)
    }
    C[i + j * m] = s;
  }
}

// The second half of the reduction runs where the flag is set.
// CHECK: [poseidon] preprocess_conditional_half_poseidon_body: reduction chain of 2 loop(s) is not a library-call runtime-shape product: the accumulating fadd adds another value where the contraction does not run
KERNEL conditional_half(const double *A, const double *B, double *C, int m,
                        int n, int p, int flag) {
  COLUMNS ROWS {
    double s = 0;
    REDUCE(i * 2 * p + k, j * 2 * p + k)
    if (flag)
      REDUCE((i * 2 + 1) * p + k, (j * 2 + 1) * p + k)
    C[i + j * m] += s;
  }
}

// A thread at or above m computes a row past the last.
// CHECK: [poseidon] preprocess_unguarded_poseidon_body: reduction chain of 1 loop(s) is not a library-call runtime-shape product: a thread whose index is past the bound of its loop enters the loop
KERNEL unguarded(const double *A, const double *B, double *C, int m, int n,
                 int p) {
  COLUMNS
  int i = TID(y);
  do {
    double s = 0;
    REDUCE(i * p + k, j * p + k)
    C[i + j * m] += s;
    i += NTID(y);
  } while (i < m);
}

// Row 0 is not computed.
// CHECK: [poseidon] preprocess_shifted_poseidon_body: reduction chain of 1 loop(s) is not a library-call runtime-shape product: the output store is gated by a condition that is not a bound of the product's indices
KERNEL shifted(const double *A, const double *B, double *C, int m, int n,
               int p) {
  COLUMNS
  const int i = TID(y) + 1;
  if (i >= m)
    return;
  double s = 0;
  REDUCE(i * p + k, j * p + k)
  C[i + j * m] += s;
}

// No thread computes anything where the argument is 0.
// CHECK: [poseidon] preprocess_enabled_poseidon_body: reduction chain of 1 loop(s) is not a library-call runtime-shape product: an index that moves nothing decides how often the product runs
KERNEL enabled(const double *A, const double *B, double *C, int m, int n, int p,
               int enable) {
  COLUMNS
  if (TID(z) >= enable)
    return;
  ROWS {
    double s = 0;
    REDUCE(i * p + k, j * p + k)
    C[i + j * m] += s;
  }
}

// A leading dimension the library stops the program at.
// CHECK: [poseidon] preprocess_window_poseidon_body: reduction chain of 1 loop(s) is not a library-call runtime-shape product: the leading dimension 1 of A is below the 16 elements of the reduction it spans
KERNEL window(const double *A, const double *B, double *C, int m, int n,
              int p) {
  COLUMNS ROWS {
    double s = 0;
    REDUCE(i + k, j * p + k)
    C[i + j * m] += s;
  }
}

// CHECK: [poseidon] preprocess_in_place_poseidon_body: reduction chain of 1 loop(s) is not a library-call runtime-shape product: the product is stored to one of its operands, and the library call takes no operand it writes
KERNEL in_place(double *A, const double *B, int m, int n, int p) {
  COLUMNS ROWS {
    double s = 0;
    REDUCE(i * p + k, j * p + k)
    A[i + j * m] += s;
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
