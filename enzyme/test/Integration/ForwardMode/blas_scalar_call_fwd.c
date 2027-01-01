// RUN: if [ %llvmver -ge 12 ]; then %clang -O0 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O1 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O3 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme -mllvm -enzyme-inline=1 | %lli - ; fi

// Forward mode of CBLAS routines whose scalars are the results of calls. CBLAS
// takes real scalars by value and the forward rules use their shadows, so the
// calls have to return them.

#include "../test_utils.h"

void __enzyme_fwddiff(void *, ...);

enum { N = 4 };

__attribute__((noinline)) void cblas_daxpy(int n, double a, const double *x,
                                           int incx, double *y, int incy) {
  for (int i = 0; i < n; i++)
    y[i * incy] += a * x[i * incx];
}
__attribute__((noinline)) void cblas_dscal(int n, double a, double *x,
                                           int incx) {
  for (int i = 0; i < n; i++)
    x[i * incx] *= a;
}
// x := a * x for a complex x and a real a.
__attribute__((noinline)) void cblas_zdscal(int n, double a, void *x,
                                            int incx) {
  double *xp = (double *)x;
  for (int i = 0; i < n; i++) {
    xp[2 * i * incx] *= a;
    xp[2 * i * incx + 1] *= a;
  }
}
// y := a * x + y for complex x, y and a.
__attribute__((noinline)) void cblas_zaxpy(int n, const void *a, const void *x,
                                           int incx, void *y, int incy) {
  const double *ap = (const double *)a, *xp = (const double *)x;
  double *yp = (double *)y;
  for (int i = 0; i < n; i++) {
    const double re = xp[2 * i * incx], im = xp[2 * i * incx + 1];
    yp[2 * i * incy] += ap[0] * re - ap[1] * im;
    yp[2 * i * incy + 1] += ap[0] * im + ap[1] * re;
  }
}
// C := alpha * A * B + beta * C for column major matrices that are not
// transposed.
__attribute__((noinline)) void cblas_dgemm(int layout, int transa, int transb,
                                           int m, int n, int k, double alpha,
                                           const double *A, int lda,
                                           const double *B, int ldb,
                                           double beta, double *C, int ldc) {
  if (layout != 102 || transa != 111 || transb != 111)
    abort();
  for (int j = 0; j < n; j++)
    for (int i = 0; i < m; i++) {
      double s = 0.0;
      for (int l = 0; l < k; l++)
        s += A[i + l * lda] * B[l + j * ldb];
      C[i + j * ldc] = alpha * s + beta * C[i + j * ldc];
    }
}
__attribute__((noinline)) void cblas_dgemv(int layout, int trans, int m, int n,
                                           double alpha, const double *A,
                                           int lda, const double *x, int incx,
                                           double beta, double *y, int incy) {
  if (incx != 1 || incy != 1)
    abort();
  cblas_dgemm(layout, trans, 111, m, 1, n, alpha, A, lda, x, n, beta, y, m);
}

// The scalars are c * p^2.
__attribute__((noinline)) static double scalar(const double *p, double c) {
  return c * *p * *p;
}
static const double ca = 1.5, cb = -0.5;

enum Kind { AXPY, SCAL, ZDSCAL, GEMV, GEMM, NKINDS };

static void f(int kind, const double *p, const double *A, const double *x,
              double *y) {
  switch (kind) {
  case AXPY:
    cblas_daxpy(N, scalar(p, ca), x, 1, y, 1);
    break;
  case SCAL:
    cblas_dscal(N, scalar(p, ca), y, 1);
    break;
  case ZDSCAL:
    cblas_zdscal(N / 2, scalar(p, ca), y, 1);
    break;
  case GEMV:
    cblas_dgemv(102, 111, N, N, scalar(p, ca), A, N, x, 1, scalar(p, cb), y, 1);
    break;
  case GEMM:
    cblas_dgemm(102, 111, 111, N, 1, N, scalar(p, ca), A, N, x, N,
                scalar(p, cb), y, N);
    break;
  }
}

int main() {
  const double p = 0.8, dp = 1.7;
  const double alpha = ca * p * p, dalpha = 2.0 * ca * p * dp;
  const double beta = cb * p * p, dbeta = 2.0 * cb * p * dp;
  double A[N * N], x[N], y0[N], dy0[N];
  for (int i = 0; i < N * N; i++)
    A[i] = 0.4 + 0.3 * ((i * 5) % 7) - 0.1 * i;
  for (int i = 0; i < N; i++) {
    x[i] = 1.0 - 0.6 * i;
    y0[i] = -0.5 + 0.35 * i;
    dy0[i] = 2.0 - 0.75 * i;
  }

  for (int kind = 0; kind < NKINDS; kind++) {
    double y[N], dy[N], want[N];
    for (int i = 0; i < N; i++) {
      y[i] = y0[i];
      dy[i] = dy0[i];
      double Ax = 0.0;
      for (int j = 0; j < N; j++)
        Ax += A[i + j * N] * x[j];
      switch (kind) {
      case AXPY:
        want[i] = dy0[i] + dalpha * x[i];
        break;
      case SCAL:
      case ZDSCAL:
        want[i] = alpha * dy0[i] + dalpha * y0[i];
        break;
      default:
        want[i] = dalpha * Ax + beta * dy0[i] + dbeta * y0[i];
        break;
      }
    }
    double pv = p, dpv = dp;
    __enzyme_fwddiff((void *)f, enzyme_const, kind, enzyme_dup, &pv, &dpv,
                     enzyme_const, A, enzyme_const, x, enzyme_dup, y, dy);
    for (int i = 0; i < N; i++) {
      if (!(__builtin_fabs(dy[i] - want[i]) <= 1e-12)) {
        fprintf(stderr, "kind=%d: dy[%d] is %g, expected %g\n", kind, i, dy[i],
                want[i]);
        abort();
      }
    }
  }
  return 0;
}
