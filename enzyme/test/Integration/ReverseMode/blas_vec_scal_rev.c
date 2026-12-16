// RUN: if [ %llvmver -ge 12 ]; then %clang -O0 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O1 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O3 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme -mllvm -enzyme-inline=1 | %lli - ; fi

// Reverse mode of the routines that scale a vector y by beta:
//   gemv, symv:  y := alpha * A * x + beta * y
//   axpby:       y := alpha * x + beta * y
// The adjoint of y is scaled by beta. Two properties of BLAS scal make it unfit
// for that, and are reproduced by the scal below:
//  * it does nothing for a negative increment.
//  * it computes 0 * dy for a zero beta, which turns an infinite adjoint into
//    a NaN rather than into the zero adjoint of a value that is not read.

#include "../test_utils.h"

void __enzyme_autodiff(void *, ...);

enum { N = 3, LDA = 4, MAXINC = 2, LEN = N * MAXINC };

static int at(int i, int n, int inc) {
  return inc >= 0 ? i * inc : (n - 1 - i) * -inc;
}
static int lower(char uplo) { return uplo == 'L' || uplo == 'l'; }

static void ref_scal(int n, double a, double *x, int incx) {
  if (n <= 0 || incx <= 0)
    return;
  for (int i = 0; i < n; i++)
    x[i * incx] *= a;
}
static void ref_axpy(int n, double a, const double *x, int incx, double *y,
                     int incy) {
  for (int i = 0; i < n; i++)
    y[at(i, n, incy)] += a * x[at(i, n, incx)];
}
static void ref_copy(int n, const double *x, int incx, double *y, int incy) {
  for (int i = 0; i < n; i++)
    y[at(i, n, incy)] = x[at(i, n, incx)];
}
static double ref_dot(int n, const double *x, int incx, const double *y,
                      int incy) {
  double s = 0.0;
  for (int i = 0; i < n; i++)
    s += x[at(i, n, incx)] * y[at(i, n, incy)];
  return s;
}
static void ref_axpby(int n, double a, const double *x, int incx, double b,
                      double *y, int incy) {
  for (int i = 0; i < n; i++) {
    double prev = b == 0.0 ? 0.0 : b * y[at(i, n, incy)];
    y[at(i, n, incy)] = a * x[at(i, n, incx)] + prev;
  }
}
static void ref_mv(char uplo, int trans, int m, int n, double alpha,
                   const double *A, int lda, const double *x, int incx,
                   double beta, double *y, int incy) {
  int ny = trans ? n : m;
  int nx = trans ? m : n;
  double tmp[N];
  for (int i = 0; i < ny; i++) {
    tmp[i] = 0.0;
    for (int j = 0; j < nx; j++) {
      int r = trans ? j : i, c = trans ? i : j;
      if (uplo != 'G' && (lower(uplo) ? r < c : r > c)) {
        int t = r;
        r = c;
        c = t;
      }
      tmp[i] += A[r + c * lda] * x[at(j, nx, incx)];
    }
  }
  for (int i = 0; i < ny; i++) {
    double prev = beta == 0.0 ? 0.0 : beta * y[at(i, ny, incy)];
    y[at(i, ny, incy)] = alpha * tmp[i] + prev;
  }
}
static void ref_ger(int m, int n, double alpha, const double *x, int incx,
                    const double *y, int incy, double *A, int lda) {
  for (int j = 0; j < n; j++)
    for (int i = 0; i < m; i++)
      A[i + j * lda] += alpha * x[at(i, m, incx)] * y[at(j, n, incy)];
}
static void ref_syr2(char uplo, int n, double alpha, const double *x, int incx,
                     const double *y, int incy, double *A, int lda) {
  for (int j = 0; j < n; j++)
    for (int i = 0; i < n; i++)
      if (lower(uplo) ? i >= j : i <= j)
        A[i + j * lda] += alpha * (x[at(i, n, incx)] * y[at(j, n, incy)] +
                                   y[at(i, n, incy)] * x[at(j, n, incx)]);
}

__attribute__((noinline)) void dscal_(const int *n, const double *a, double *x,
                                      const int *incx) {
  ref_scal(*n, *a, x, *incx);
}
__attribute__((noinline)) void daxpy_(const int *n, const double *a,
                                      const double *x, const int *incx,
                                      double *y, const int *incy) {
  ref_axpy(*n, *a, x, *incx, y, *incy);
}
__attribute__((noinline)) void dcopy_(const int *n, const double *x,
                                      const int *incx, double *y,
                                      const int *incy) {
  ref_copy(*n, x, *incx, y, *incy);
}
__attribute__((noinline)) double ddot_(const int *n, const double *x,
                                       const int *incx, const double *y,
                                       const int *incy) {
  return ref_dot(*n, x, *incx, y, *incy);
}
__attribute__((noinline)) void daxpby_(const int *n, const double *a,
                                       const double *x, const int *incx,
                                       const double *b, double *y,
                                       const int *incy) {
  ref_axpby(*n, *a, x, *incx, *b, y, *incy);
}
__attribute__((noinline)) void dgemv_(const char *trans, const int *m,
                                      const int *n, const double *alpha,
                                      const double *A, const int *lda,
                                      const double *x, const int *incx,
                                      const double *beta, double *y,
                                      const int *incy, int len) {
  if (len != 1)
    abort();
  ref_mv('G', *trans != 'N' && *trans != 'n', *m, *n, *alpha, A, *lda, x, *incx,
         *beta, y, *incy);
}
__attribute__((noinline)) void dsymv_(const char *uplo, const int *n,
                                      const double *alpha, const double *A,
                                      const int *lda, const double *x,
                                      const int *incx, const double *beta,
                                      double *y, const int *incy, int len) {
  if (len != 1)
    abort();
  ref_mv(*uplo, 0, *n, *n, *alpha, A, *lda, x, *incx, *beta, y, *incy);
}
__attribute__((noinline)) void dger_(const int *m, const int *n,
                                     const double *alpha, const double *x,
                                     const int *incx, const double *y,
                                     const int *incy, double *A,
                                     const int *lda) {
  ref_ger(*m, *n, *alpha, x, *incx, y, *incy, A, *lda);
}
__attribute__((noinline)) void dsyr2_(const char *uplo, const int *n,
                                      const double *alpha, const double *x,
                                      const int *incx, const double *y,
                                      const int *incy, double *A,
                                      const int *lda, int len) {
  (void)len;
  ref_syr2(*uplo, *n, *alpha, x, *incx, y, *incy, A, *lda);
}
__attribute__((noinline)) void cblas_dscal(int n, double a, double *x,
                                           int incx) {
  ref_scal(n, a, x, incx);
}
__attribute__((noinline)) void cblas_daxpy(int n, double a, const double *x,
                                           int incx, double *y, int incy) {
  ref_axpy(n, a, x, incx, y, incy);
}
__attribute__((noinline)) void cblas_dcopy(int n, const double *x, int incx,
                                           double *y, int incy) {
  ref_copy(n, x, incx, y, incy);
}
__attribute__((noinline)) double cblas_ddot(int n, const double *x, int incx,
                                            const double *y, int incy) {
  return ref_dot(n, x, incx, y, incy);
}
__attribute__((noinline)) void cblas_daxpby(int n, double a, const double *x,
                                            int incx, double b, double *y,
                                            int incy) {
  ref_axpby(n, a, x, incx, b, y, incy);
}
__attribute__((noinline)) void cblas_dgemv(int layout, int trans, int m, int n,
                                           double alpha, const double *A,
                                           int lda, const double *x, int incx,
                                           double beta, double *y, int incy) {
  if (layout != 102)
    abort();
  ref_mv('G', trans != 111, m, n, alpha, A, lda, x, incx, beta, y, incy);
}
__attribute__((noinline)) void cblas_dsymv(int layout, int uplo, int n,
                                           double alpha, const double *A,
                                           int lda, const double *x, int incx,
                                           double beta, double *y, int incy) {
  if (layout != 102)
    abort();
  ref_mv(uplo == 122 ? 'L' : 'U', 0, n, n, alpha, A, lda, x, incx, beta, y,
         incy);
}
__attribute__((noinline)) void cblas_dger(int layout, int m, int n,
                                          double alpha, const double *x,
                                          int incx, const double *y, int incy,
                                          double *A, int lda) {
  if (layout != 102)
    abort();
  ref_ger(m, n, alpha, x, incx, y, incy, A, lda);
}
__attribute__((noinline)) void cblas_dsyr2(int layout, int uplo, int n,
                                           double alpha, const double *x,
                                           int incx, const double *y, int incy,
                                           double *A, int lda) {
  if (layout != 102)
    abort();
  ref_syr2(uplo == 122 ? 'L' : 'U', n, alpha, x, incx, y, incy, A, lda);
}

enum Kind {
  GEMV_N,
  GEMV_T,
  SYMV_U,
  SYMV_L,
  AXPBY,
  CBLAS_GEMV,
  CBLAS_SYMV,
  CBLAS_AXPBY,
  NKINDS
};

typedef struct {
  double alpha, beta;
  double A[LDA * N];
  double x[N];
  double y[LEN];
} Args;
enum { NARGS = sizeof(Args) / sizeof(double) };

static void call(int kind, const double *alpha, const double *A,
                 const double *x, const double *beta, double *y, int incy) {
  int n = N, lda = LDA, incx = 1;
  char c;
  switch (kind) {
  case GEMV_N:
  case GEMV_T:
    c = kind == GEMV_N ? 'N' : 'T';
    dgemv_(&c, &n, &n, alpha, A, &lda, x, &incx, beta, y, &incy, 1);
    break;
  case SYMV_U:
  case SYMV_L:
    c = kind == SYMV_U ? 'U' : 'L';
    dsymv_(&c, &n, alpha, A, &lda, x, &incx, beta, y, &incy, 1);
    break;
  case AXPBY:
    daxpby_(&n, alpha, x, &incx, beta, y, &incy);
    break;
  case CBLAS_GEMV:
    cblas_dgemv(102, 111, N, N, *alpha, A, LDA, x, 1, *beta, y, incy);
    break;
  case CBLAS_SYMV:
    cblas_dsymv(102, 121, N, *alpha, A, LDA, x, 1, *beta, y, incy);
    break;
  case CBLAS_AXPBY:
    cblas_daxpby(N, *alpha, x, 1, *beta, y, incy);
    break;
  }
}

static void f(int kind, const double *alpha, const double *A, const double *x,
              const double *beta, double *y, int incy, double *out) {
  call(kind, alpha, A, x, beta, y, incy);
  double s = 0.0;
  for (int i = 0; i < LEN; i++)
    s += (0.5 + i) * y[i];
  *out = s;
}
static void f_noout(int kind, const double *alpha, const double *A,
                    const double *x, const double *beta, double *y, int incy) {
  call(kind, alpha, A, x, beta, y, incy);
}

static double eval(int kind, Args a, int incy) {
  double out = 0.0;
  f(kind, &a.alpha, a.A, a.x, &a.beta, a.y, incy, &out);
  return out;
}

static void init(Args *a, double beta) {
  double *v = (double *)a;
  for (int i = 0; i < NARGS; i++)
    v[i] = 0.3 + 0.17 * ((i * 7) % 11) - 0.05 * i;
  a->alpha = 1.3;
  a->beta = beta;
}

static void check_gradient(int kind, double beta, int incy) {
  Args a, d;
  init(&a, beta);
  double *dv = (double *)&d;
  for (int i = 0; i < NARGS; i++)
    dv[i] = 0.0;

  Args primal = a;
  double out = 0.0, dout = 1.0;
  const int symv = kind == SYMV_U || kind == SYMV_L || kind == CBLAS_SYMV;
  if (symv)
    __enzyme_autodiff((void *)f, enzyme_const, kind, enzyme_const,
                      &primal.alpha, enzyme_const, primal.A, enzyme_dup,
                      primal.x, d.x, enzyme_dup, &primal.beta, &d.beta,
                      enzyme_dup, primal.y, d.y, enzyme_const, incy, enzyme_dup,
                      &out, &dout);
  else
    __enzyme_autodiff((void *)f, enzyme_const, kind, enzyme_dup, &primal.alpha,
                      &d.alpha, enzyme_dup, primal.A, d.A, enzyme_dup, primal.x,
                      d.x, enzyme_dup, &primal.beta, &d.beta, enzyme_dup,
                      primal.y, d.y, enzyme_const, incy, enzyme_dup, &out,
                      &dout);

  const double h = 1e-6;
  const int first_active =
      symv ? (int)(__builtin_offsetof(Args, x) / sizeof(double)) : 0;
  for (int i = first_active; i < NARGS; i++) {
    Args p = a, m = a;
    ((double *)&p)[i] += h;
    ((double *)&m)[i] -= h;
    double fd = (eval(kind, p, incy) - eval(kind, m, incy)) / (2 * h);
    if (!(__builtin_fabs(dv[i] - fd) <= 1e-6)) {
      fprintf(stderr,
              "kind=%d beta=%g incy=%d: derivative %d is %.10g, expected "
              "%.10g\n",
              kind, beta, incy, i, dv[i], fd);
      abort();
    }
  }
}

// An infinite adjoint of y when beta == 0 becomes zero rather than NaN.
static void check_unread(int kind, int incy) {
  Args a, d;
  init(&a, 0.0);
  double *dv = (double *)&d;
  for (int i = 0; i < NARGS; i++)
    dv[i] = 0.0;
  for (int i = 0; i < N; i++)
    d.y[at(i, N, incy)] = __builtin_inf();

  __enzyme_autodiff((void *)f_noout, enzyme_const, kind, enzyme_const, &a.alpha,
                    enzyme_const, a.A, enzyme_const, a.x, enzyme_const, &a.beta,
                    enzyme_dup, a.y, d.y, enzyme_const, incy);

  for (int i = 0; i < LEN; i++) {
    if (d.y[i] != 0.0) {
      fprintf(stderr, "kind=%d incy=%d: adjoint %d of y is %g, expected 0\n",
              kind, incy, i, d.y[i]);
      abort();
    }
  }
}

int main() {
  const double betas[] = {0.7, 0.0, 1.0};
  const int incs[] = {1, 2, -1, -2};
  for (int kind = 0; kind < NKINDS; kind++)
    for (int i = 0; i < 4; i++) {
      for (int b = 0; b < 3; b++)
        check_gradient(kind, betas[b], incs[i]);
      check_unread(kind, incs[i]);
    }
  return 0;
}
