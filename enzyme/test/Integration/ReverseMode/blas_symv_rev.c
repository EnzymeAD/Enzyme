// RUN: if [ %llvmver -ge 12 ]; then %clang -O0 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O1 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O3 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme -mllvm -enzyme-inline=1 | %lli - ; fi

// Reverse mode of y := alpha * A * x + beta * y for a symmetric A of which
// only one triangle is stored, checked against finite differences for every
// argument: alpha, the stored triangle of A including its diagonal, x, beta
// and y.

#include "../test_utils.h"

void __enzyme_autodiff(void *, ...);

enum { N = 3, LDA = 5, INCX = 2, INCY = 3 };

static int lower(char uplo) { return uplo == 'L' || uplo == 'l'; }

// The entry (i, j) of the symmetric matrix of which A stores one triangle.
static double sym(int lo, const double *A, int lda, int i, int j) {
  int r = i, c = j;
  if (lo ? r < c : r > c) {
    r = j;
    c = i;
  }
  return A[r + c * lda];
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
      tmp[i] += sym(lower(*uplo), A, *lda, i, j) * x[j * *incx];
  }
  for (int i = 0; i < *n; i++) {
    double prev = *beta == 0.0 ? 0.0 : *beta * y[i * *incy];
    y[i * *incy] = *alpha * tmp[i] + prev;
  }
}
__attribute__((noinline)) void dsyr2_(const char *uplo, const int *n,
                                      const double *alpha, const double *x,
                                      const int *incx, const double *y,
                                      const int *incy, double *A,
                                      const int *lda, int len) {
  (void)len;
  for (int j = 0; j < *n; j++)
    for (int i = 0; i < *n; i++)
      if (lower(*uplo) ? i >= j : i <= j)
        A[i + j * *lda] += *alpha * (x[i * *incx] * y[j * *incy] +
                                     y[i * *incy] * x[j * *incx]);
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

__attribute__((noinline)) void cblas_dsymv(int layout, int uplo, int n,
                                           double alpha, const double *A,
                                           int lda, const double *x, int incx,
                                           double beta, double *y, int incy) {
  // Only column major is used below.
  (void)layout;
  char u = uplo == 122 ? 'L' : 'U';
  dsymv_(&u, &n, &alpha, A, &lda, x, &incx, &beta, y, &incy, 1);
}
__attribute__((noinline)) void cblas_dsyr2(int layout, int uplo, int n,
                                           double alpha, const double *x,
                                           int incx, const double *y, int incy,
                                           double *A, int lda) {
  (void)layout;
  char u = uplo == 122 ? 'L' : 'U';
  dsyr2_(&u, &n, &alpha, x, &incx, y, &incy, A, &lda, 1);
}
__attribute__((noinline)) void cblas_dcopy(int n, const double *x, int incx,
                                           double *y, int incy) {
  dcopy_(&n, x, &incx, y, &incy);
}
__attribute__((noinline)) void cblas_daxpy(int n, double a, const double *x,
                                           int incx, double *y, int incy) {
  daxpy_(&n, &a, x, &incx, y, &incy);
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
  double alpha, beta;
  double A[LDA * N];
  double x[N * INCX];
  double y[N * INCY];
} Args;
enum { NARGS = sizeof(Args) / sizeof(double) };

static double weighted(const double *y) {
  double s = 0.0;
  for (int i = 0; i < N; i++)
    s += (0.5 + i) * y[i * INCY];
  return s;
}

static void f(int cblas, int uplo, const double *alpha, const double *A,
              const double *x, const double *beta, double *y, double *out) {
  if (cblas) {
    cblas_dsymv(102, lower((char)uplo) ? 122 : 121, N, *alpha, A, LDA, x, INCX,
                *beta, y, INCY);
  } else {
    char u = (char)uplo;
    int n = N, lda = LDA, incx = INCX, incy = INCY;
    dsymv_(&u, &n, alpha, A, &lda, x, &incx, beta, y, &incy, 1);
  }
  *out = weighted(y);
}

static double eval(int cblas, int uplo, Args a) {
  double out = 0.0;
  f(cblas, uplo, &a.alpha, a.A, a.x, &a.beta, a.y, &out);
  return out;
}

static void init(Args *a, double beta) {
  double *v = (double *)a;
  for (int i = 0; i < NARGS; i++)
    v[i] = 0.3 + 0.17 * ((i * 7) % 11) - 0.05 * i;
  a->alpha = 1.3;
  a->beta = beta;
}

static void check(int cblas, int uplo, double beta) {
  Args a, d;
  init(&a, beta);
  double *dv = (double *)&d;
  for (int i = 0; i < NARGS; i++)
    dv[i] = 0.0;

  Args primal = a;
  double out = 0.0, dout = 1.0;
  __enzyme_autodiff((void *)f, enzyme_const, cblas, enzyme_const, uplo,
                    enzyme_dup, &primal.alpha, &d.alpha, enzyme_dup, primal.A,
                    d.A, enzyme_dup, primal.x, d.x, enzyme_dup, &primal.beta,
                    &d.beta, enzyme_dup, primal.y, d.y, enzyme_dup, &out,
                    &dout);

  const double h = 1e-6;
  for (int i = 0; i < NARGS; i++) {
    Args p = a, m = a;
    ((double *)&p)[i] += h;
    ((double *)&m)[i] -= h;
    double fd = (eval(cblas, uplo, p) - eval(cblas, uplo, m)) / (2 * h);
    if (__builtin_fabs(dv[i] - fd) > 1e-6) {
      fprintf(stderr,
              "cblas=%d uplo=%c beta=%g: derivative %d is %.10g, expected "
              "%.10g\n",
              cblas, (char)uplo, beta, i, dv[i], fd);
      abort();
    }
  }
}

int main() {
  const char uplos[] = {'U', 'L'};
  const double betas[] = {0.7, 0.0, 1.0};
  for (int u = 0; u < 2; u++)
    for (int b = 0; b < 3; b++)
      for (int cblas = 0; cblas < 2; cblas++)
        check(cblas, uplos[u], betas[b]);
  return 0;
}
