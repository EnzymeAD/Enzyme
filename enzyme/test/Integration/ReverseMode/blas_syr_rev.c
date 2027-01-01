// RUN: if [ %llvmver -ge 12 ]; then %clang -O0 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O1 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O3 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme -mllvm -enzyme-inline=1 | %lli - ; fi

// Reverse and forward mode of the symmetric rank-1 and rank-2 updates
//   A := alpha * x * x^T + A                  (syr)
//   A := alpha * (x * y^T + y * x^T) + A      (syr2)
// which write one triangle of A, checked against finite differences for
// every argument: alpha, x, y and all of A.

#include "../test_utils.h"

void __enzyme_autodiff(void *, ...);
void __enzyme_fwddiff(void *, ...);

enum { N = 4, LDA = 6, INCX = 2, INCY = 3 };

static int lower(char uplo) { return uplo == 'L' || uplo == 'l'; }

// Whether the triangle that uplo selects holds the entry (i, j).
static int stored(char uplo, int i, int j) {
  return lower(uplo) ? i >= j : i <= j;
}

// The entry (i, j) of the symmetric matrix of which A stores one triangle.
static double sym(char uplo, const double *A, int lda, int i, int j) {
  return stored(uplo, i, j) ? A[i + j * lda] : A[j + i * lda];
}

__attribute__((noinline)) void dsyr_(const char *uplo, const int *n,
                                     const double *alpha, const double *x,
                                     const int *incx, double *A,
                                     const int *lda, int len) {
  (void)len;
  for (int j = 0; j < *n; j++)
    for (int i = 0; i < *n; i++)
      if (stored(*uplo, i, j))
        A[i + j * *lda] += *alpha * x[i * *incx] * x[j * *incx];
}
__attribute__((noinline)) void dsyr2_(const char *uplo, const int *n,
                                      const double *alpha, const double *x,
                                      const int *incx, const double *y,
                                      const int *incy, double *A,
                                      const int *lda, int len) {
  (void)len;
  for (int j = 0; j < *n; j++)
    for (int i = 0; i < *n; i++)
      if (stored(*uplo, i, j))
        A[i + j * *lda] += *alpha * (x[i * *incx] * y[j * *incy] +
                                     y[i * *incy] * x[j * *incx]);
}
__attribute__((noinline)) void dsymv_(const char *uplo, const int *n,
                                      const double *alpha, const double *A,
                                      const int *lda, const double *x,
                                      const int *incx, const double *beta,
                                      double *y, const int *incy, int len) {
  (void)len;
  double tmp[N];
  for (int i = 0; i < *n; i++) {
    tmp[i] = 0.0;
    for (int j = 0; j < *n; j++)
      tmp[i] += sym(*uplo, A, *lda, i, j) * x[j * *incx];
  }
  // y is not read if beta is zero.
  for (int i = 0; i < *n; i++) {
    double prev = *beta == 0.0 ? 0.0 : *beta * y[i * *incy];
    y[i * *incy] = *alpha * tmp[i] + prev;
  }
}
__attribute__((noinline)) void dcopy_(const int *n, const double *x,
                                      const int *incx, double *y,
                                      const int *incy) {
  for (int i = 0; i < *n; i++)
    y[i * *incy] = x[i * *incx];
}
__attribute__((noinline)) void dscal_(const int *n, const double *a, double *x,
                                      const int *incx) {
  if (*n <= 0 || *incx <= 0)
    return;
  for (int i = 0; i < *n; i++)
    x[i * *incx] *= *a;
}
__attribute__((noinline)) double ddot_(const int *n, const double *x,
                                       const int *incx, const double *y,
                                       const int *incy) {
  double s = 0.0;
  for (int i = 0; i < *n; i++)
    s += x[i * *incx] * y[i * *incy];
  return s;
}

// Only column major is used below.
__attribute__((noinline)) void cblas_dsyr(int layout, int uplo, int n,
                                          double alpha, const double *x,
                                          int incx, double *A, int lda) {
  (void)layout;
  char u = uplo == 122 ? 'L' : 'U';
  dsyr_(&u, &n, &alpha, x, &incx, A, &lda, 1);
}
__attribute__((noinline)) void cblas_dsyr2(int layout, int uplo, int n,
                                           double alpha, const double *x,
                                           int incx, const double *y, int incy,
                                           double *A, int lda) {
  (void)layout;
  char u = uplo == 122 ? 'L' : 'U';
  dsyr2_(&u, &n, &alpha, x, &incx, y, &incy, A, &lda, 1);
}
__attribute__((noinline)) void cblas_dsymv(int layout, int uplo, int n,
                                           double alpha, const double *A,
                                           int lda, const double *x, int incx,
                                           double beta, double *y, int incy) {
  (void)layout;
  char u = uplo == 122 ? 'L' : 'U';
  dsymv_(&u, &n, &alpha, A, &lda, x, &incx, &beta, y, &incy, 1);
}
__attribute__((noinline)) void cblas_dcopy(int n, const double *x, int incx,
                                           double *y, int incy) {
  dcopy_(&n, x, &incx, y, &incy);
}
__attribute__((noinline)) void cblas_dscal(int n, double a, double *x,
                                           int incx) {
  dscal_(&n, &a, x, &incx);
}
__attribute__((noinline)) double cblas_ddot(int n, const double *x, int incx,
                                            const double *y, int incy) {
  return ddot_(&n, x, &incx, y, &incy);
}

// All differentiable inputs of one call.
typedef struct {
  double alpha;
  double x[N * INCX];
  double y[N * INCY];
  double A[LDA * N];
} Args;
enum { NARGS = sizeof(Args) / sizeof(double) };

// Weighs every entry of A, also those the update must leave alone.
static double weighted(const double *A) {
  double s = 0.0;
  for (int i = 0; i < LDA * N; i++)
    s += (0.5 + 0.25 * i) * A[i];
  return s;
}

static void f(int rank2, int cblas, int uplo, const double *alpha,
              const double *x, const double *y, double *A, double *out) {
  char u = (char)uplo;
  int cu = lower(u) ? 122 : 121;
  int n = N, lda = LDA, incx = INCX, incy = INCY;
  if (rank2) {
    if (cblas)
      cblas_dsyr2(102, cu, N, *alpha, x, INCX, y, INCY, A, LDA);
    else
      dsyr2_(&u, &n, alpha, x, &incx, y, &incy, A, &lda, 1);
  } else {
    if (cblas)
      cblas_dsyr(102, cu, N, *alpha, x, INCX, A, LDA);
    else
      dsyr_(&u, &n, alpha, x, &incx, A, &lda, 1);
  }
  *out = weighted(A);
}

static double eval(int rank2, int cblas, int uplo, Args a) {
  double out = 0.0;
  f(rank2, cblas, uplo, &a.alpha, a.x, a.y, a.A, &out);
  return out;
}

static void init(Args *a) {
  double *v = (double *)a;
  for (int i = 0; i < NARGS; i++)
    v[i] = 0.3 + 0.17 * ((i * 7) % 11) - 0.05 * i;
  a->alpha = 1.3;
}

static void fail(const char *mode, int rank2, int cblas, int uplo, int i,
                 double got, double want) {
  fprintf(stderr,
          "%s rank2=%d cblas=%d uplo=%c: derivative %d is %.10g, expected "
          "%.10g\n",
          mode, rank2, cblas, (char)uplo, i, got, want);
  abort();
}

static void check_reverse(int rank2, int cblas, int uplo) {
  Args a, d;
  init(&a);
  double *dv = (double *)&d;
  for (int i = 0; i < NARGS; i++)
    dv[i] = 0.0;

  Args primal = a;
  double out = 0.0, dout = 1.0;
  __enzyme_autodiff((void *)f, enzyme_const, rank2, enzyme_const, cblas,
                    enzyme_const, uplo, enzyme_dup, &primal.alpha, &d.alpha,
                    enzyme_dup, primal.x, d.x, enzyme_dup, primal.y, d.y,
                    enzyme_dup, primal.A, d.A, enzyme_dup, &out, &dout);

  const double h = 1e-6;
  for (int i = 0; i < NARGS; i++) {
    Args p = a, m = a;
    ((double *)&p)[i] += h;
    ((double *)&m)[i] -= h;
    double fd =
        (eval(rank2, cblas, uplo, p) - eval(rank2, cblas, uplo, m)) / (2 * h);
    if (__builtin_fabs(dv[i] - fd) > 1e-6)
      fail("reverse", rank2, cblas, uplo, i, dv[i], fd);
  }
}

static void check_forward(int rank2, int cblas, int uplo) {
  Args a, t;
  init(&a);
  double *tv = (double *)&t;
  for (int i = 0; i < NARGS; i++)
    tv[i] = 0.4 - 0.13 * ((i * 5) % 7);

  Args primal = a, tangent = t;
  double out = 0.0, tout = 0.0;
  __enzyme_fwddiff((void *)f, enzyme_const, rank2, enzyme_const, cblas,
                   enzyme_const, uplo, enzyme_dup, &primal.alpha,
                   &tangent.alpha, enzyme_dup, primal.x, tangent.x, enzyme_dup,
                   primal.y, tangent.y, enzyme_dup, primal.A, tangent.A,
                   enzyme_dup, &out, &tout);

  const double h = 1e-6;
  Args p = a, m = a;
  for (int i = 0; i < NARGS; i++) {
    ((double *)&p)[i] += h * tv[i];
    ((double *)&m)[i] -= h * tv[i];
  }
  double fd =
      (eval(rank2, cblas, uplo, p) - eval(rank2, cblas, uplo, m)) / (2 * h);
  if (__builtin_fabs(tout - fd) > 1e-6)
    fail("forward", rank2, cblas, uplo, -1, tout, fd);
}

int main() {
  const char uplos[] = {'U', 'L'};
  for (int rank2 = 0; rank2 < 2; rank2++)
    for (int u = 0; u < 2; u++)
      for (int cblas = 0; cblas < 2; cblas++) {
        check_reverse(rank2, cblas, uplos[u]);
        check_forward(rank2, cblas, uplos[u]);
      }
  return 0;
}
