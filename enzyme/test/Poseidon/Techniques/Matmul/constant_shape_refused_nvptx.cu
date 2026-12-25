// REQUIRES: cuda-toolkit
// From LLVM 22 an sm_120 compile needs the PTX version of a CUDA installation.
// DEFINE: %{cc} = %clang -x cuda --cuda-device-only --cuda-gpu-arch=sm_120 -nocudainc -nocudalib -O2 -S -emit-llvm %loadClangEnzyme -mllvm -poseidon-cost-model=%cost_models/cm_sm_120_synthetic_library.csv -mllvm -poseidon-print \
// DEFINE:   -mllvm -poseidon-enable-algebraic=0 -mllvm -poseidon-enable-precision=0 -mllvm -poseidon-enable-matmul -mllvm -poseidon-profile-use=%t/prof %s -o /dev/null
// DEFINE: %{p} = %t/prof
// RUN: rm -rf %t && mkdir -p %{p}
// RUN: tee %{p}/masked.fpprofile %{p}/both_axes.fpprofile %{p}/diagonal.fpprofile %{p}/two_columns.fpprofile %{p}/skipped.fpprofile \
// RUN:   %{p}/every_block.fpprofile %{p}/other_block.fpprofile %{p}/window.fpprofile %{p}/wide_fused.fpprofile \
// RUN:   %{p}/zeroed.fpprofile %{p}/prepared.fpprofile %{p}/early_use.fpprofile %{p}/in_place.fpprofile %{p}/copied.fpprofile %{p}/product.fpprofile \
// RUN:   < %S/../../Inputs/matmul_site_profile/matmul_body.fpprofile > /dev/null
// RUN: sed 's/^CanonicalHash = .*/CanonicalHash = 986b1c7d00a84c52/' %{p}/product.fpprofile > %{p}/negated.fpprofile
// RUN: sed 's/^CanonicalHash = .*/CanonicalHash = 02e8f2ad97cbe5e2/' %{p}/product.fpprofile > %{p}/own_matrix.fpprofile
// RUN: sed 's/^CanonicalHash = .*/CanonicalHash = 78a05218533fd155/' %{p}/product.fpprofile > %{p}/other_sum.fpprofile
// RUN: %{cc} -DTAU=1e-12 -DLIBRARY -mllvm -poseidon-cache=%t/lib 2>&1 | FileCheck --check-prefixes=CHECK,LIB --implicit-check-not='wrote descriptor' %s
// RUN: %{cc} -DTAU=1e-6 -mllvm -poseidon-matmul-library-calls=false -mllvm -poseidon-cache=%t/raise 2>&1 | FileCheck --implicit-check-not='Applying solution for matmul' %s

// Constant-trip reductions that look like the product C = A * B and compute
// something else: neither realization takes their place. The profile is that of
// Inputs/matmul_site_profile, whose hash is that of any body with one
// multiply-add of an element of A and one of B.

#define KERNEL extern "C" __attribute__((global, poseidon_optimize(TAU))) void
#define TID(a) __nvvm_read_ptx_sreg_tid_##a()
#define BLOCK(a) __nvvm_read_ptx_sreg_ctaid_##a() * __nvvm_read_ptx_sreg_ntid_##a()
#define PRODUCT(AIndex, BIndex)                                                \
  double s = 0;                                                                \
  _Pragma("clang loop unroll(disable)") for (int k = 0; k < 16; ++k)           \
      s += A[AIndex] * B[BIndex]

// The product repeats A's first eight rows.
// CHECK: [poseidon] reject loop in preprocess_masked_poseidon_body: A's address is not a row of a matrix: it depends on the thread or the iteration in a way that is no sum of multiples of indices
KERNEL masked(const double *A, const double *B, double *C) {
  const int row = TID(y), col = TID(x);
  PRODUCT((row & 7) * 16 + k, k * 16 + col);
  C[row * 16 + col] = s;
}

// A's rows run backwards.
// CHECK: [poseidon] reject loop in preprocess_negated_poseidon_body: A's address is not a row of a matrix: it does not step by a positive constant per thread
KERNEL negated(const double *A, const double *B, double *C) {
  const int row = TID(y), col = TID(x);
  PRODUCT((15 - row) * 16 + k, k * 16 + col);
  C[row * 16 + col] = s;
}

// A's element depends on the column too.
// CHECK: [poseidon] reject loop in preprocess_both_axes_poseidon_body: A's address is not a row of a matrix: it does not step by a positive constant per thread
KERNEL both_axes(const double *As, const double *B, double *C, int n) {
  const int row = TID(y), col = TID(x);
  const double *A = As + (long)col * n + row * 16;
  PRODUCT(k, k * 16 + col);
  C[row * 16 + col] = s;
}

// Each column of threads has an A of its own.
// CHECK: [poseidon] reject loop in preprocess_own_matrix_poseidon_body: A's address is not a row of a matrix: it depends on the thread or the iteration in a way that is no sum of multiples of indices
KERNEL own_matrix(const double *const *As, const double *B, double *C) {
  const int row = TID(y), col = TID(x);
  const double *A = As[col];
  PRODUCT(row * 16 + k, k * 16 + col);
  C[row * 16 + col] = s;
}

// Each thread computes one element of the diagonal of A * B^T.
// CHECK: [poseidon] reject loop in preprocess_diagonal_poseidon_body: A's row and B's column run along one thread axis
KERNEL diagonal(const double *A, const double *B, double *C) {
  const int i = TID(x);
  PRODUCT(i * 16 + k, i * 16 + k);
  C[i] = s;
}

// CHECK: [poseidon] reject loop in preprocess_two_columns_poseidon_body: B is K-strided but its column step is not one element
KERNEL two_columns(const double *A, const double *B, double *C) {
  const int row = TID(y), col = TID(x);
  PRODUCT(row * 16 + k, k * 32 + 2 * col);
  C[row * 16 + col] = s;
}

// Some threads leave out elements.
// CHECK: [poseidon] preprocess_skipped_poseidon_body: not every thread of the block reaches the reduction loop once, so it has no in-kernel raise
// LIB: [poseidon] preprocess_skipped_poseidon_body: a condition gating the GEMM store is not a thread-index bound
KERNEL skipped(const double *A, const double *B, double *C, const double *X) {
  const int row = TID(y), col = TID(x);
  if (row > 5)
    if (X[col] > 0)
      return;
  PRODUCT(row * 16 + k, k * 16 + col);
  C[row * 16 + col] = s;
}

#ifdef LIBRARY
// The rows below are products in each block, and no product across the blocks
// of the launch, which is what a library call computes.

// Every block multiplies the same rows of A.
// LIB: [poseidon] preprocess_every_block_poseidon_body: the blocks of the launch do not continue the rows and columns of A, B and C alike
KERNEL every_block(const double *A, const double *B, double *C) {
  const int row = BLOCK(y) + TID(y), col = BLOCK(x) + TID(x);
  PRODUCT(TID(y) * 16 + k, k * 16 + col);
  C[row * 16 + col] = s;
}

// The blocks take every other tile of A's rows.
// LIB: [poseidon] preprocess_other_block_poseidon_body: an operand of the product does not start where its pointer parameter points
KERNEL other_block(const double *A, const double *B, double *C) {
  const int row = BLOCK(y) + TID(y), col = BLOCK(x) + TID(x);
  PRODUCT((2 * BLOCK(y) + TID(y)) * 16 + k, k * 16 + col);
  C[row * 16 + col] = s;
}

// A leading dimension the library stops the program at.
// LIB: [poseidon] preprocess_window_poseidon_body: the leading dimension 1 of A is below the 16 elements of the reduction it spans
KERNEL window(const double *A, const double *B, double *C) {
  const int row = BLOCK(y) + TID(y), col = BLOCK(x) + TID(x);
  PRODUCT(row + k, k * 16 + col);
  C[row * 16 + col] = s;
}

// A grid of more than 16 columns reads the next row of B, and its kernel is
// needed for D.
// LIB: [poseidon] preprocess_wide_fused_poseidon_body: a launch may have more columns than a row of B has elements, and the kernel that does the body's other work cannot run in place of the library call
KERNEL wide_fused(const double *A, const double *B, double *C, double *D) {
  const int row = BLOCK(y) + TID(y), col = BLOCK(x) + TID(x);
  PRODUCT(row * 16 + k, k * 16 + col);
  C[row + col * 16] = s;
  D[row + col * 16] = s;
}

// The kernel of a body with other work runs after the library call, where the
// zeros would replace the product.
// LIB: [poseidon] preprocess_zeroed_poseidon_body: before it stores the product, the body may read C or write A, B or C, and the library call comes before all of the body's other work
KERNEL zeroed(const double *A, const double *B, double *C) {
  const int row = BLOCK(y) + TID(y), col = BLOCK(x) + TID(x);
  C[row * 16 + col] = 0;
  PRODUCT(row * 16 + k, k * 16 + col);
  C[row * 16 + col] = s;
}

// The call would multiply the A of before the launch.
// LIB: [poseidon] preprocess_prepared_poseidon_body: before it stores the product, the body may read C or write A, B or C, and the library call comes before all of the body's other work
KERNEL prepared(double *A, const double *B, double *C, const double *X) {
  const int row = TID(y), col = TID(x);
  A[row * 16 + col] = X[row * 16 + col];
  __syncthreads();
  PRODUCT(row * 16 + k, k * 16 + col);
  C[row * 16 + col] = s;
}

// C gets the sum of A's row, and the product is only added up in D.
// LIB: [poseidon] preprocess_other_sum_poseidon_body: no store writes the product itself through a pointer parameter
KERNEL other_sum(const double *A, const double *B, double *C, double *D) {
  const int row = BLOCK(y) + TID(y), col = BLOCK(x) + TID(x);
  double sum = 0;
  PRODUCT(row * 16 + k, k * 16 + col), sum += A[row * 16 + k];
  __atomic_fetch_add(D, s, __ATOMIC_RELAXED);
  C[row * 16 + col] = sum;
}

// D gets the product's high word before C has the product.
// LIB: [poseidon] preprocess_early_use_poseidon_body: the body uses the product before it stores it to C, from where the kernel that does the body's other work reads it back
KERNEL early_use(const double *A, const double *B, double *C, int *D) {
  const int row = BLOCK(y) + TID(y), col = BLOCK(x) + TID(x);
  PRODUCT(row * 16 + k, k * 16 + col);
  D[row * 16 + col] = __builtin_bit_cast(long, s) >> 32;
  C[row * 16 + col] = s;
}

// LIB: [poseidon] preprocess_in_place_poseidon_body: the product is stored to one of its operands, and the library call takes no operand it writes
KERNEL in_place(double *A, const double *B) {
  const int row = TID(y), col = TID(x);
  PRODUCT(row * 16 + k, k * 16 + col);
  __syncthreads();
  A[row * 16 + col] = s;
}

// Work before the product that has nothing to do with it stays in the kernel.
// LIB: [poseidon] fissioned the product in preprocess_copied_poseidon_body
KERNEL copied(const double *A, const double *B, double *C, const double *X,
              double *D, double *E) {
  const int row = BLOCK(y) + TID(y), col = BLOCK(x) + TID(x);
  D[row * 16 + col] = X[row * 16 + col];
  __syncthreads();
  PRODUCT(row * 16 + k, k * 16 + col);
  C[row * 16 + col] = s;
  E[row * 16 + col] = s;
}

// The product itself is one.
// LIB: [poseidon] wrote descriptor for copied: C=arg2 A=arg0 B=arg1 16x16x16 nm=12 (fused)
// LIB: [poseidon] wrote descriptor for product: C=arg2 A=arg0 B=arg1 16x16x16 nm=12 (standalone)
KERNEL product(const double *A, const double *B, double *C) {
  const int row = BLOCK(y) + TID(y), col = BLOCK(x) + TID(x);
  PRODUCT(row * 16 + k, k * 16 + col);
  C[row * 16 + col] = s;
}
#endif
