// RUN: if [ %llvmver -ge 12 ]; then %clang -O0 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O1 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O3 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme -mllvm -enzyme-inline=1 | %lli - ; fi

// Forward mode of the routines that scale or overwrite a vector y:
//   gemv, symv:  y := alpha * A * x + beta * y
//   axpby:       y := alpha * x + beta * y
//   copy:        y := x
// The shadow of y is scaled by beta. Two properties of the BLAS scal make it
// unfit for that, and are reproduced by the scal below:
//  * it computes 0 * dy for a zero beta, which keeps a NaN. The routines do
//    not read y then, so its shadow may hold anything, such as the NaNs it is
//    filled with here.
//  * it does nothing for a negative increment.

#include "../test_utils.h"

void __enzyme_fwddiff(void *, ...);

enum { N = 3, LDA = 4, MAXINC = 2, LEN = N * MAXINC };

// The position of element i of a vector of n elements with increment inc.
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
static void ref_axpby(int n, double a, const double *x, int incx, double b,
                      double *y, int incy) {
  for (int i = 0; i < n; i++) {
    double prev = b == 0.0 ? 0.0 : b * y[at(i, n, incy)];
    y[at(i, n, incy)] = a * x[at(i, n, incx)] + prev;
  }
}
// y := alpha * op(A) * x + beta * y for an m x n matrix A (symmetric with the
// triangle uplo stored if uplo is not 'G').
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

// The routines under test. kind selects the routine and its ABI.
enum Kind {
  GEMV_N,
  GEMV_T,
  SYMV_U,
  SYMV_L,
  AXPBY,
  COPY,
  CBLAS_GEMV,
  CBLAS_SYMV,
  CBLAS_AXPBY,
  CBLAS_COPY,
  NKINDS
};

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
  case COPY:
    dcopy_(&n, x, &incx, y, &incy);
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
  case CBLAS_COPY:
    cblas_dcopy(N, x, 1, y, incy);
    break;
  }
}

// What the routine computes from y, for every part of its tangent.
static void expected(int kind, double alpha, const double *A, const double *x,
                     double beta, double *y, int incy) {
  switch (kind) {
  case GEMV_N:
  case CBLAS_GEMV:
    ref_mv('G', 0, N, N, alpha, A, LDA, x, 1, beta, y, incy);
    break;
  case GEMV_T:
    ref_mv('G', 1, N, N, alpha, A, LDA, x, 1, beta, y, incy);
    break;
  case SYMV_U:
  case CBLAS_SYMV:
    ref_mv('U', 0, N, N, alpha, A, LDA, x, 1, beta, y, incy);
    break;
  case SYMV_L:
    ref_mv('L', 0, N, N, alpha, A, LDA, x, 1, beta, y, incy);
    break;
  case AXPBY:
  case CBLAS_AXPBY:
    ref_axpby(N, alpha, x, 1, beta, y, incy);
    break;
  case COPY:
  case CBLAS_COPY:
    ref_copy(N, x, 1, y, incy);
    break;
  }
}
static int is_copy(int kind) { return kind == COPY || kind == CBLAS_COPY; }

static void f_all(int kind, const double *alpha, const double *A,
                  const double *x, const double *beta, double *y, int incy) {
  call(kind, alpha, A, x, beta, y, incy);
}
static void f_y(int kind, const double *alpha, const double *A,
                const double *x, const double *beta, double *y, int incy) {
  call(kind, alpha, A, x, beta, y, incy);
}

static const double alpha0 = 1.3, dalpha0 = -0.4, dbeta0 = 0.9;
static double A0[LDA * N], dA0[LDA * N], x0[N], dx0[N], y0[LEN], dy0[LEN];

static void check(int kind, int all, double beta, int incy) {
  double alpha = alpha0, dalpha = dalpha0, b = beta, db = dbeta0;
  double y[LEN], dy[LEN], want[LEN], term[LEN];
  int touched[LEN];
  for (int i = 0; i < LEN; i++) {
    y[i] = y0[i];
    dy[i] = dy0[i];
    want[i] = dy0[i];
    touched[i] = 0;
  }
  for (int i = 0; i < N; i++)
    touched[at(i, N, incy)] = 1;

  // The tangent is linear in the shadows: beta * dy, plus what the routine
  // computes for each shadow in place of its argument.
  const int reads_y = beta != 0.0 && !is_copy(kind);
  for (int i = 0; i < LEN; i++)
    if (touched[i])
      want[i] = reads_y ? beta * dy0[i] : 0.0;
  if (all) {
    for (int part = 0; part < 4; part++) {
      for (int i = 0; i < LEN; i++)
        term[i] = part == 3 ? y0[i] : 0.0;
      switch (part) {
      case 0: // dalpha
        if (is_copy(kind))
          continue;
        expected(kind, dalpha0, A0, x0, 0.0, term, incy);
        break;
      case 1: // dA
        if (kind == AXPBY || kind == CBLAS_AXPBY || is_copy(kind))
          continue;
        expected(kind, alpha0, dA0, x0, 0.0, term, incy);
        break;
      case 2: // dx
        expected(kind, alpha0, A0, dx0, 0.0, term, incy);
        break;
      case 3: // dbeta, which multiplies y
        if (is_copy(kind))
          continue;
        for (int i = 0; i < LEN; i++)
          term[i] = touched[i] ? dbeta0 * y0[i] : 0.0;
        break;
      }
      for (int i = 0; i < LEN; i++)
        if (touched[i])
          want[i] += term[i];
    }
  }

  // The routine does not read y for a zero beta, nor does copy.
  if (!reads_y)
    for (int i = 0; i < LEN; i++)
      if (touched[i])
        dy[i] = __builtin_nan("");

  if (all)
    __enzyme_fwddiff((void *)f_all, enzyme_const, kind, enzyme_dup, &alpha,
                     &dalpha, enzyme_dup, A0, dA0, enzyme_dup, x0, dx0,
                     enzyme_dup, &b, &db, enzyme_dup, y, dy, enzyme_const,
                     incy);
  else
    __enzyme_fwddiff((void *)f_y, enzyme_const, kind, enzyme_const, &alpha,
                     enzyme_const, A0, enzyme_const, x0, enzyme_const, &b,
                     enzyme_dup, y, dy, enzyme_const, incy);

  for (int i = 0; i < LEN; i++) {
    if (!(__builtin_fabs(dy[i] - want[i]) <= 1e-12)) {
      fprintf(stderr,
              "kind=%d all=%d beta=%g incy=%d: dy[%d] is %g, expected %g\n",
              kind, all, beta, incy, i, dy[i], want[i]);
      abort();
    }
  }
}

int main() {
  for (int i = 0; i < LDA * N; i++) {
    A0[i] = 0.4 + 0.3 * ((i * 5) % 7) - 0.1 * i;
    dA0[i] = -0.2 + 0.25 * ((i * 3) % 5);
  }
  for (int i = 0; i < N; i++) {
    x0[i] = 1.0 - 0.6 * i;
    dx0[i] = 0.3 + 0.5 * i;
  }
  for (int i = 0; i < LEN; i++) {
    y0[i] = -0.5 + 0.35 * i;
    dy0[i] = 2.0 - 0.75 * i;
  }

  const double betas[] = {0.7, 0.0, 1.0};
  const int incs[] = {1, 2, -1, -2};
  for (int kind = 0; kind < NKINDS; kind++)
    for (int all = 0; all < 2; all++)
      for (int b = 0; b < 3; b++)
        for (int i = 0; i < 4; i++)
          check(kind, all, betas[b], incs[i]);
  return 0;
}
