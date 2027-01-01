// RUN: if [ %llvmver -ge 12 ]; then %clang -O0 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O1 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O3 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme -mllvm -enzyme-inline=1 | %lli - ; fi

// Reverse mode of C := alpha * A * B + beta * C with respect to alpha and
// beta, which are inner products with the adjoint of C. C has more than two
// columns and a leading dimension larger than its number of rows, so that
// the inner products have to skip the padding of every column.

#include "../test_utils.h"

void __enzyme_autodiff(void *, ...);

enum { M = 2, N = 4, K = 3, LDA = 3, LDB = 4, LDC = 5 };

__attribute__((noinline)) void dgemm_(const char *ta, const char *tb,
                                      const int *m, const int *n, const int *k,
                                      const double *alpha, const double *A,
                                      const int *lda, const double *B,
                                      const int *ldb, const double *beta,
                                      double *C, const int *ldc, int l1,
                                      int l2) {
  (void)l1;
  (void)l2;
  int tra = *ta != 'N' && *ta != 'n', trb = *tb != 'N' && *tb != 'n';
  for (int j = 0; j < *n; j++)
    for (int i = 0; i < *m; i++) {
      double s = 0.0;
      for (int p = 0; p < *k; p++)
        s += (tra ? A[p + i * *lda] : A[i + p * *lda]) *
             (trb ? B[j + p * *ldb] : B[p + j * *ldb]);
      double prev = *beta == 0.0 ? 0.0 : *beta * C[i + j * *ldc];
      C[i + j * *ldc] = *alpha * s + prev;
    }
}
__attribute__((noinline)) double ddot_(const int *n, const double *x,
                                       const int *incx, const double *y,
                                       const int *incy) {
  double s = 0.0;
  for (int i = 0; i < *n; i++)
    s += x[i * *incx] * y[i * *incy];
  return s;
}
__attribute__((noinline)) void dscal_(const int *n, const double *a, double *x,
                                      const int *incx) {
  if (*n <= 0 || *incx <= 0)
    return;
  for (int i = 0; i < *n; i++)
    x[i * *incx] *= *a;
}
__attribute__((noinline)) void dcopy_(const int *n, const double *x,
                                      const int *incx, double *y,
                                      const int *incy) {
  for (int i = 0; i < *n; i++)
    y[i * *incy] = x[i * *incx];
}
__attribute__((noinline)) void daxpy_(const int *n, const double *a,
                                      const double *x, const int *incx,
                                      double *y, const int *incy) {
  for (int i = 0; i < *n; i++)
    y[i * *incy] += *a * x[i * *incx];
}
__attribute__((noinline)) void dlacpy_(const char *uplo, const int *m,
                                       const int *n, const double *A,
                                       const int *lda, double *B,
                                       const int *ldb, int l) {
  (void)uplo;
  (void)l;
  for (int j = 0; j < *n; j++)
    for (int i = 0; i < *m; i++)
      B[i + j * *ldb] = A[i + j * *lda];
}
__attribute__((noinline)) void dlascl_(const char *type, const int *kl,
                                       const int *ku, const double *cfrom,
                                       const double *cto, const int *m,
                                       const int *n, double *A, const int *lda,
                                       int *info, int l) {
  (void)type;
  (void)kl;
  (void)ku;
  (void)l;
  for (int j = 0; j < *n; j++)
    for (int i = 0; i < *m; i++)
      A[i + j * *lda] = A[i + j * *lda] * *cto / *cfrom;
  *info = 0;
}

__attribute__((noinline)) void cblas_dgemm(int layout, int ta, int tb, int m,
                                           int n, int k, double alpha,
                                           const double *A, int lda,
                                           const double *B, int ldb,
                                           double beta, double *C, int ldc) {
  // Only column major is used below.
  if (layout != 102)
    abort();
  char a = ta == 111 ? 'N' : 'T', b = tb == 111 ? 'N' : 'T';
  dgemm_(&a, &b, &m, &n, &k, &alpha, A, &lda, B, &ldb, &beta, C, &ldc, 1, 1);
}
__attribute__((noinline)) double cblas_ddot(int n, const double *x, int incx,
                                            const double *y, int incy) {
  return ddot_(&n, x, &incx, y, &incy);
}
__attribute__((noinline)) void cblas_dscal(int n, double a, double *x,
                                           int incx) {
  dscal_(&n, &a, x, &incx);
}
__attribute__((noinline)) void cblas_dcopy(int n, const double *x, int incx,
                                           double *y, int incy) {
  dcopy_(&n, x, &incx, y, &incy);
}
__attribute__((noinline)) void cblas_daxpy(int n, double a, const double *x,
                                           int incx, double *y, int incy) {
  daxpy_(&n, &a, x, &incx, y, &incy);
}

static double weighted(const double *C) {
  double s = 0.0;
  for (int j = 0; j < N; j++)
    for (int i = 0; i < M; i++)
      s += (1.0 + i + 0.5 * j * j) * C[i + j * LDC];
  return s;
}

static void f(int cblas, const double *alpha, const double *A, const double *B,
              const double *beta, double *C, double *out) {
  if (cblas) {
    cblas_dgemm(102, 111, 111, M, N, K, *alpha, A, LDA, B, LDB, *beta, C, LDC);
  } else {
    char n = 'N';
    int m = M, nn = N, k = K, lda = LDA, ldb = LDB, ldc = LDC;
    dgemm_(&n, &n, &m, &nn, &k, alpha, A, &lda, B, &ldb, beta, C, &ldc, 1, 1);
  }
  *out = weighted(C);
}

static double A0[LDA * K], B0[LDB * N], C0[LDC * N];

static double eval(int cblas, double alpha, double beta) {
  double C[LDC * N], out = 0.0;
  for (int i = 0; i < LDC * N; i++)
    C[i] = C0[i];
  f(cblas, &alpha, A0, B0, &beta, C, &out);
  return out;
}

static void check(int cblas, double beta) {
  const double alpha = 1.3, h = 1e-6;
  double C[LDC * N], dC[LDC * N], dA[LDA * K], dB[LDB * N];
  for (int i = 0; i < LDC * N; i++) {
    C[i] = C0[i];
    dC[i] = 0.0;
  }
  for (int i = 0; i < LDA * K; i++)
    dA[i] = 0.0;
  for (int i = 0; i < LDB * N; i++)
    dB[i] = 0.0;

  double a = alpha, da = 0.0, b = beta, db = 0.0, out = 0.0, dout = 1.0;
  __enzyme_autodiff((void *)f, enzyme_const, cblas, enzyme_dup, &a, &da,
                    enzyme_dup, A0, dA, enzyme_dup, B0, dB, enzyme_dup, &b, &db,
                    enzyme_dup, C, dC, enzyme_dup, &out, &dout);

  double fda =
      (eval(cblas, alpha + h, beta) - eval(cblas, alpha - h, beta)) / (2 * h);
  double fdb =
      (eval(cblas, alpha, beta + h) - eval(cblas, alpha, beta - h)) / (2 * h);
  APPROX_EQ(da, fda, 1e-6);
  APPROX_EQ(db, fdb, 1e-6);
}

int main() {
  for (int i = 0; i < LDA * K; i++)
    A0[i] = 0.4 + 0.3 * ((i * 5) % 7) - 0.1 * i;
  for (int i = 0; i < LDB * N; i++)
    B0[i] = -0.7 + 0.2 * ((i * 3) % 5) + 0.05 * i;
  for (int i = 0; i < LDC * N; i++)
    C0[i] = 1.1 - 0.15 * ((i * 4) % 9) + 0.02 * i;

  const double betas[] = {0.7, 0.0, 1.0};
  for (int b = 0; b < 3; b++)
    for (int cblas = 0; cblas < 2; cblas++)
      check(cblas, betas[b]);
  return 0;
}
