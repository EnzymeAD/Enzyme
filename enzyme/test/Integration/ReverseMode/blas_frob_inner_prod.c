// RUN: if [ %llvmver -ge 12 ]; then %clang -O0 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O1 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O3 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme -mllvm -enzyme-inline=1 | %lli - ; fi

// Reverse mode of gemm scalar derivatives (FrobInnerProd / getorInsertInnerProd):
// tests rectangular CBLAS RowMajor and ColMajor (fast path & strided loop),
// Fortran dgemm_, cuBLAS v2 (cublasDgemm_v2 / cublasDdot_v2), and legacy cuBLAS
// (cublasDgemm / cublasDdot) in one translation unit. Under cuBLAS the
// temporary product of the alpha rule must be device memory.

#include "../test_utils.h"
#include <assert.h>
#include <stdlib.h>
#include <string.h>

void __enzyme_autodiff(void *, ...);
double __enzyme_autodiff_d(void *, ...);

enum { CblasRowMajor = 101, CblasColMajor = 102 };
enum { CblasNoTrans = 111, CblasTrans = 112 };
enum { CUBLAS_OP_N = 0, CUBLAS_OP_T = 1 };

typedef struct {
  int id;
} cublasHandle;

static cublasHandle expected_handle = {42};
static int cublas_dot_calls = 0;

// The device allocator, standing in for the one of CUDA.
static int cuda_allocs = 0, cuda_live = 0;
__attribute__((noinline)) int cudaMalloc(void **devPtr, size_t size) {
  *devPtr = malloc(size ? size : 1);
  assert(*devPtr != NULL);
  cuda_allocs++;
  cuda_live++;
  return 0;
}
__attribute__((noinline)) int cudaFree(void *devPtr) {
  free(devPtr);
  cuda_live--;
  return 0;
}

static int idx2(int row_major, int r, int c, int ld) {
  return row_major ? r * ld + c : c * ld + r;
}

static void ref_gemm(int row_major, int transA, int transB, int m, int n, int k,
                     double alpha, const double *A, int lda, const double *B,
                     int ldb, double beta, double *C, int ldc) {
  int innerC = row_major ? n : m;
  if (ldc < innerC) {
    fprintf(stderr, "invalid ldc=%d < innerC=%d (row_major=%d, m=%d, n=%d)\n",
            ldc, innerC, row_major, m, n);
    abort();
  }
  for (int i = 0; i < m; i++) {
    for (int j = 0; j < n; j++) {
      double acc = 0.0;
      for (int p = 0; p < k; p++) {
        double a = transA ? A[idx2(row_major, p, i, lda)]
                          : A[idx2(row_major, i, p, lda)];
        double b = transB ? B[idx2(row_major, j, p, ldb)]
                          : B[idx2(row_major, p, j, ldb)];
        acc += a * b;
      }
      int pos = idx2(row_major, i, j, ldc);
      double old = (beta == 0.0) ? 0.0 : beta * C[pos];
      C[pos] = alpha * acc + old;
    }
  }
}

static double ref_dot(int n, const double *x, int incx, const double *y,
                      int incy) {
  double s = 0.0;
  for (int i = 0; i < n; i++)
    s += x[i * incx] * y[i * incy];
  return s;
}

__attribute__((noinline)) void cblas_dgemm(int layout, int transa, int transb,
                                           int m, int n, int k, double alpha,
                                           const double *A, int lda,
                                           const double *B, int ldb,
                                           double beta, double *C, int ldc) {
  if (layout != CblasRowMajor && layout != CblasColMajor)
    abort();
  ref_gemm(layout == CblasRowMajor, transa == CblasTrans, transb == CblasTrans,
           m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

__attribute__((noinline)) double cblas_ddot(int n, const double *x, int incx,
                                            const double *y, int incy) {
  return ref_dot(n, x, incx, y, incy);
}

__attribute__((noinline)) void cblas_dscal(int n, double alpha, double *x,
                                           int incx) {
  for (int i = 0; i < n; i++)
    x[i * incx] *= alpha;
}

__attribute__((noinline)) void dgemm_(const char *ta, const char *tb,
                                      const int *m, const int *n, const int *k,
                                      const double *alpha, const double *A,
                                      const int *lda, const double *B,
                                      const int *ldb, const double *beta,
                                      double *C, const int *ldc) {
  ref_gemm(0, *ta == 'T' || *ta == 't', *tb == 'T' || *tb == 't', *m, *n, *k,
           *alpha, A, *lda, B, *ldb, *beta, C, *ldc);
}

__attribute__((noinline)) double ddot_(const int *n, const double *x,
                                       const int *incx, const double *y,
                                       const int *incy) {
  return ref_dot(*n, x, *incx, y, *incy);
}

__attribute__((noinline)) void dscal_(const int *n, const double *alpha,
                                      double *x, const int *incx) {
  for (int i = 0; i < *n; i++)
    x[i * (*incx)] *= *alpha;
}

__attribute__((noinline)) int cublasDgemm_v2(cublasHandle *h, int ta, int tb,
                                             int m, int n, int k,
                                             const double *alpha,
                                             const double *A, int lda,
                                             const double *B, int ldb,
                                             const double *beta, double *C,
                                             int ldc) {
  if (h != &expected_handle)
    abort();
  ref_gemm(0, ta == CUBLAS_OP_T, tb == CUBLAS_OP_T, m, n, k, *alpha, A, lda, B,
           ldb, *beta, C, ldc);
  return 0;
}

__attribute__((noinline)) int cublasDdot_v2(cublasHandle *h, int n,
                                            const double *x, int incx,
                                            const double *y, int incy,
                                            double *result) {
  if (h != &expected_handle || incx != 1 || incy != 1)
    abort();
  cublas_dot_calls++;
  *result = ref_dot(n, x, incx, y, incy);
  return 0;
}

__attribute__((noinline)) int cublasDgemm(cublasHandle *h, int ta, int tb,
                                          int m, int n, int k,
                                          const double *alpha, const double *A,
                                          int lda, const double *B, int ldb,
                                          const double *beta, double *C,
                                          int ldc) {
  if (h != &expected_handle)
    abort();
  ref_gemm(0, ta == CUBLAS_OP_T, tb == CUBLAS_OP_T, m, n, k, *alpha, A, lda, B,
           ldb, *beta, C, ldc);
  return 0;
}

__attribute__((noinline)) double cublasDdot(cublasHandle *h, int n,
                                            const double *x, int incx,
                                            const double *y, int incy) {
  if (h != &expected_handle || incx != 1 || incy != 1)
    abort();
  cublas_dot_calls++;
  return ref_dot(n, x, incx, y, incy);
}

__attribute__((noinline)) int cublasDgeam(cublasHandle *h, int ta, int tb,
                                          int m, int n, const double *alpha,
                                          const double *A, int lda,
                                          const double *beta, const double *B,
                                          int ldb, double *C, int ldc) {
  if (h != &expected_handle || ta != CUBLAS_OP_N || tb != CUBLAS_OP_N)
    abort();
  for (int j = 0; j < n; j++) {
    for (int i = 0; i < m; i++) {
      double va = (*alpha == 0.0) ? 0.0 : (*alpha) * A[j * lda + i];
      double vb = (*beta == 0.0) ? 0.0 : (*beta) * B[j * ldb + i];
      C[j * ldc + i] = va + vb;
    }
  }
  return 0;
}

static void wrap_cblas_alpha(int layout, int ta, int tb, int m, int n, int k,
                             double alpha, const double *A, int lda,
                             const double *B, int ldb, double beta, double *C,
                             int ldc) {
  cblas_dgemm(layout, ta, tb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

static void wrap_fortran(int ta, int tb, int m, int n, int k, double *alpha,
                         const double *A, int lda, const double *B, int ldb,
                         double *beta, double *C, int ldc) {
  char cta = (char)ta, ctb = (char)tb;
  dgemm_(&cta, &ctb, &m, &n, &k, alpha, A, &lda, B, &ldb, beta, C, &ldc);
}

static void wrap_cublas_v2(cublasHandle *h, int ta, int tb, int m, int n, int k,
                           double *alpha, const double *A, int lda,
                           const double *B, int ldb, double *beta, double *C,
                           int ldc) {
  cublasDgemm_v2(h, ta, tb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

static void wrap_cublas_legacy(cublasHandle *h, int ta, int tb, int m, int n,
                               int k, double *alpha, const double *A, int lda,
                               const double *B, int ldb, double *beta,
                               double *C, int ldc) {
  cublasDgemm(h, ta, tb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

static double val(int seed) { return ((seed * 37 % 19) - 9) * 0.25 + 0.125; }

static void check_cblas(int row_major, int ta, int tb, int m, int n, int k,
                        int pad) {
  int layout = row_major ? CblasRowMajor : CblasColMajor;
  int trA = ta ? CblasTrans : CblasNoTrans;
  int trB = tb ? CblasTrans : CblasNoTrans;
  int a_rows = ta ? k : m, a_cols = ta ? m : k;
  int b_rows = tb ? n : k, b_cols = tb ? k : n;
  int lda = (row_major ? a_cols : a_rows) + 2;
  int ldb = (row_major ? b_cols : b_rows) + 1;
  int ldc = (row_major ? n : m) + pad;

  int a_sz = (row_major ? a_rows : a_cols) * lda;
  int b_sz = (row_major ? b_rows : b_cols) * ldb;
  int c_sz = (row_major ? m : n) * ldc;

  double A[256], B[256], C[256], dC[256], AB[256];
  for (int i = 0; i < a_sz; i++)
    A[i] = val(i + 1);
  for (int i = 0; i < b_sz; i++)
    B[i] = val(i + 101);
  for (int i = 0; i < c_sz; i++) {
    C[i] = val(i + 201);
    dC[i] = val(i + 301);
    AB[i] = 0.0;
  }

  ref_gemm(row_major, ta, tb, m, n, k, 1.0, A, lda, B, ldb, 0.0, AB, ldc);
  double expected_dalpha = 0.0;
  double expected_dbeta = 0.0;
  for (int i = 0; i < m; i++) {
    for (int j = 0; j < n; j++) {
      int pos = idx2(row_major, i, j, ldc);
      expected_dalpha += dC[pos] * AB[pos];
      expected_dbeta += dC[pos] * C[pos];
    }
  }

  double alpha = 1.75, beta = 0.5;
  double C_run[256], dC_run[256];
  memcpy(C_run, C, sizeof(double) * c_sz);
  memcpy(dC_run, dC, sizeof(double) * c_sz);

  double dalpha = __enzyme_autodiff_d(
      (void *)wrap_cblas_alpha, enzyme_const, layout, enzyme_const, trA,
      enzyme_const, trB, enzyme_const, m, enzyme_const, n, enzyme_const, k,
      enzyme_out, alpha, enzyme_const, A, enzyme_const, lda, enzyme_const, B,
      enzyme_const, ldb, enzyme_const, beta, enzyme_dup, C_run, dC_run,
      enzyme_const, ldc);
  APPROX_EQ(dalpha, expected_dalpha, 1e-10);

  // For ColMajor also verify active beta via input<"C">.
  if (!row_major) {
    memcpy(C_run, C, sizeof(double) * c_sz);
    memcpy(dC_run, dC, sizeof(double) * c_sz);
    double dbeta = __enzyme_autodiff_d(
        (void *)wrap_cblas_alpha, enzyme_const, layout, enzyme_const, trA,
        enzyme_const, trB, enzyme_const, m, enzyme_const, n, enzyme_const, k,
        enzyme_const, alpha, enzyme_const, A, enzyme_const, lda, enzyme_const,
        B, enzyme_const, ldb, enzyme_out, beta, enzyme_dup, C_run, dC_run,
        enzyme_const, ldc);
    APPROX_EQ(dbeta, expected_dbeta, 1e-10);
  }
}

static void check_colmajor_abi(int mode, int ta, int tb, int m, int n, int k,
                               int pad) {
  int a_rows = ta ? k : m, a_cols = ta ? m : k;
  int b_rows = tb ? n : k, b_cols = tb ? k : n;
  int lda = a_rows + 2;
  int ldb = b_rows + 1;
  int ldc = m + pad;
  int a_sz = a_cols * lda;
  int b_sz = b_cols * ldb;
  int c_sz = n * ldc;

  double A[256], B[256], C[256], dC[256], AB[256];
  for (int i = 0; i < a_sz; i++)
    A[i] = val(i + 7);
  for (int i = 0; i < b_sz; i++)
    B[i] = val(i + 77);
  for (int i = 0; i < c_sz; i++) {
    C[i] = val(i + 177);
    dC[i] = val(i + 277);
    AB[i] = 0.0;
  }

  ref_gemm(0, ta, tb, m, n, k, 1.0, A, lda, B, ldb, 0.0, AB, ldc);
  double expected_dalpha = 0.0, expected_dbeta = 0.0;
  for (int i = 0; i < m; i++) {
    for (int j = 0; j < n; j++) {
      int pos = j * ldc + i;
      expected_dalpha += dC[pos] * AB[pos];
      expected_dbeta += dC[pos] * C[pos];
    }
  }

  double alpha = 1.25, dalpha = 0.0;
  double beta = -0.5, dbeta = 0.0;
  double C_run[256], dC_run[256];
  memcpy(C_run, C, sizeof(double) * c_sz);
  memcpy(dC_run, dC, sizeof(double) * c_sz);

  int before_dots = cublas_dot_calls;
  int before_allocs = cuda_allocs;
  if (mode == 0) {
    int cta = ta ? 'T' : 'N', ctb = tb ? 'T' : 'N';
    __enzyme_autodiff((void *)wrap_fortran, enzyme_const, cta, enzyme_const,
                      ctb, enzyme_const, m, enzyme_const, n, enzyme_const, k,
                      enzyme_dup, &alpha, &dalpha, enzyme_const, A,
                      enzyme_const, lda, enzyme_const, B, enzyme_const, ldb,
                      enzyme_dup, &beta, &dbeta, enzyme_dup, C_run, dC_run,
                      enzyme_const, ldc);
    // The temporary product is host memory.
    assert(cuda_allocs == before_allocs);
  } else if (mode == 1) {
    int cta = ta ? CUBLAS_OP_T : CUBLAS_OP_N;
    int ctb = tb ? CUBLAS_OP_T : CUBLAS_OP_N;
    __enzyme_autodiff((void *)wrap_cublas_v2, enzyme_const, &expected_handle,
                      enzyme_const, cta, enzyme_const, ctb, enzyme_const, m,
                      enzyme_const, n, enzyme_const, k, enzyme_dup, &alpha,
                      &dalpha, enzyme_const, A, enzyme_const, lda, enzyme_const,
                      B, enzyme_const, ldb, enzyme_dup, &beta, &dbeta,
                      enzyme_dup, C_run, dC_run, enzyme_const, ldc);
    assert(cublas_dot_calls > before_dots);
  } else {
    int cta = ta ? CUBLAS_OP_T : CUBLAS_OP_N;
    int ctb = tb ? CUBLAS_OP_T : CUBLAS_OP_N;
    __enzyme_autodiff((void *)wrap_cublas_legacy, enzyme_const,
                      &expected_handle, enzyme_const, cta, enzyme_const, ctb,
                      enzyme_const, m, enzyme_const, n, enzyme_const, k,
                      enzyme_dup, &alpha, &dalpha, enzyme_const, A,
                      enzyme_const, lda, enzyme_const, B, enzyme_const, ldb,
                      enzyme_dup, &beta, &dbeta, enzyme_dup, C_run, dC_run,
                      enzyme_const, ldc);
    assert(cublas_dot_calls > before_dots);
  }
  if (mode != 0) {
    // cuBLAS was given both the cached C and the temporary product in device
    // memory, both since freed.
    assert(cuda_allocs == before_allocs + 2);
    assert(cuda_live == 0);
  }
  APPROX_EQ(dalpha, expected_dalpha, 1e-10);
  APPROX_EQ(dbeta, expected_dbeta, 1e-10);
}

int main() {
  const int shapes[2][3] = {{2, 5, 3}, {5, 2, 4}};
  const int pads[2] = {0, 3};
  for (int s = 0; s < 2; s++) {
    int m = shapes[s][0], n = shapes[s][1], k = shapes[s][2];
    for (int p = 0; p < 2; p++) {
      for (int ta = 0; ta < 2; ta++) {
        for (int tb = 0; tb < 2; tb++) {
          check_cblas(0, ta, tb, m, n, k, pads[p]);
          check_cblas(1, ta, tb, m, n, k, pads[p]);
          check_colmajor_abi(0, ta, tb, m, n, k, pads[p]);
          check_colmajor_abi(1, ta, tb, m, n, k, pads[p]);
          check_colmajor_abi(2, ta, tb, m, n, k, pads[p]);
        }
      }
    }
  }
  return 0;
}
