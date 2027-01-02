// RUN: if [ %llvmver -ge 12 ]; then %clang -O0 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O1 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O3 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme -mllvm -enzyme-inline=1 | %lli - ; fi

// Numerical verification of cross-call and same-call BLAS array cache
// deduplication (combined mode, split mode via noinline callee, loops,
// Fortran separate allocas, and negative cases with intervening writes or
// differing strides).

#include "../test_utils.h"

double __enzyme_autodiff(void *, ...);

static int copy_calls;

__attribute__((noinline)) double cblas_dnrm2(int n, const double *x, int incx) {
  double s = 0.0;
  for (int i = 0; i < n; i++)
    s += x[i * incx] * x[i * incx];
  return __builtin_sqrt(s);
}
__attribute__((noinline)) void cblas_dscal(int n, double a, double *x,
                                           int incx) {
  for (int i = 0; i < n; i++)
    x[i * incx] *= a;
}
__attribute__((noinline)) double cblas_ddot(int n, const double *x, int incx,
                                            const double *y, int incy) {
  double s = 0.0;
  for (int i = 0; i < n; i++)
    s += x[i * incx] * y[i * incy];
  return s;
}
__attribute__((noinline)) void cblas_daxpy(int n, double a, const double *x,
                                           int incx, double *y, int incy) {
  for (int i = 0; i < n; i++)
    y[i * incy] += a * x[i * incx];
}
__attribute__((noinline)) void cblas_dcopy(int n, const double *x, int incx,
                                           double *y, int incy) {
  copy_calls++;
  for (int i = 0; i < n; i++)
    y[i * incy] = x[i * incx];
}
__attribute__((noinline)) void
cblas_dgemm(int layout, int transa, int transb, int m, int n, int k,
            double alpha, const double *A, int lda, const double *B, int ldb,
            double beta, double *C, int ldc) {
  if (layout != 102)
    abort();
  for (int j = 0; j < n; j++) {
    for (int i = 0; i < m; i++) {
      double acc = 0.0;
      for (int p = 0; p < k; p++) {
        double a = (transa == 111) ? A[i + p * lda] : A[p + i * lda];
        double b = (transb == 111) ? B[p + j * ldb] : B[j + p * ldb];
        acc += a * b;
      }
      C[i + j * ldc] =
          (beta == 0.0 ? 0.0 : beta * C[i + j * ldc]) + alpha * acc;
    }
  }
}

__attribute__((noinline)) double dnrm2_(const int *n, const double *x,
                                        const int *incx) {
  return cblas_dnrm2(*n, x, *incx);
}
__attribute__((noinline)) void dscal_(const int *n, const double *a, double *x,
                                      const int *incx) {
  cblas_dscal(*n, *a, x, *incx);
}
__attribute__((noinline)) double ddot_(const int *n, const double *x,
                                       const int *incx, const double *y,
                                       const int *incy) {
  return cblas_ddot(*n, x, *incx, y, *incy);
}
__attribute__((noinline)) void daxpy_(const int *n, const double *a,
                                      const double *x, const int *incx,
                                      double *y, const int *incy) {
  cblas_daxpy(*n, *a, x, *incx, y, *incy);
}
__attribute__((noinline)) void dcopy_(const int *n, const double *x,
                                      const int *incx, double *y,
                                      const int *incy) {
  cblas_dcopy(*n, x, *incx, y, *incy);
}

enum { N = 4, ITERS = 3 };

// 1) Normalize (CBLAS & Fortran with separate local allocas), combined & split.
__attribute__((noinline)) static void normalize_step_cblas(int n, double *x) {
  double r = cblas_dnrm2(n, x, 1);
  cblas_dscal(n, 1.0 / r, x, 1);
}

__attribute__((noinline)) static void normalize_step_fortran(int n, double *x) {
  int n1 = n, inc1 = 1;
  double r = dnrm2_(&n1, x, &inc1);
  int n2 = n, inc2 = 1;
  double inv = 1.0 / r;
  dscal_(&n2, &inv, x, &inc2);
}

static double f_normalize_split(int fortran, int n, double *x) {
  if (fortran)
    normalize_step_fortran(n, x);
  else
    normalize_step_cblas(n, x);
  double s = 0.0;
  for (int i = 0; i < n; i++)
    s += (i + 1.5) * x[i];
  return s;
}

static double f_normalize_loop(int n, double *x) {
  for (int k = 0; k < ITERS; k++) {
    double r = cblas_dnrm2(n, x, 1);
    cblas_dscal(n, 1.0 / r, x, 1);
    x[k % n] += 0.25 * (k + 1);
  }
  double s = 0.0;
  for (int i = 0; i < n; i++)
    s += (i + 1.0) * x[i];
  return s;
}

// 2) dot + axpy + overwrite x
static double f_dot_axpy(int n, double a, double *restrict x,
                         double *restrict y) {
  double d = cblas_ddot(n, x, 1, y, 1);
  cblas_daxpy(n, a, x, 1, y, 1);
  cblas_dscal(n, 1.7, x, 1);
  double s = d;
  for (int i = 0; i < n; i++)
    s += 0.5 * (i + 1) * x[i] + 0.3 * (i + 2) * y[i];
  return s;
}

// 3) Same-call dot(x, x) + overwrite x
static double f_dot_xx(int n, double *x) {
  double d = cblas_ddot(n, x, 1, x, 1);
  cblas_dscal(n, 0.75, x, 1);
  double s = d;
  for (int i = 0; i < n; i++)
    s += (i + 1.0) * x[i];
  return s;
}

// 4) Two gemms sharing A + overwrite A
static double f_gemm_pair(int n, double *restrict A, const double *restrict B,
                          const double *restrict D, double *restrict C1,
                          double *restrict C2) {
  cblas_dgemm(102, 111, 111, n, n, n, 1.0, A, n, B, n, 0.0, C1, n);
  cblas_dgemm(102, 111, 111, n, n, n, 1.0, A, n, D, n, 0.0, C2, n);
  cblas_dscal(n * n, 1.5, A, 1);
  double s = 0.0;
  for (int i = 0; i < n * n; i++)
    s += (0.2 * i + 1.0) * C1[i] + (0.3 * i - 0.5) * C2[i] + 0.1 * A[i];
  return s;
}

// 5) Negative: intervening write (dscal before ddot) + overwrite x
static double f_intervening_write(int n, double a, double *restrict x,
                                  double *restrict y) {
  cblas_dscal(n, a, x, 1);
  double d = cblas_ddot(n, x, 1, y, 1);
  cblas_dscal(n, 2.0, x, 1);
  double s = d;
  for (int i = 0; i < n; i++)
    s += (i + 1.0) * x[i];
  return s;
}

// 6) Negative: different stride (inc=1 vs inc=2)
static double f_diff_inc(int n, double *x) {
  double r = cblas_dnrm2(n, x, 1);
  cblas_dscal(n, 1.0 / r, x, 2);
  double s = 0.0;
  for (int i = 0; i < 2 * n; i++)
    s += (i + 1.0) * x[i];
  return s;
}

int main(void) {
  const double h = 1e-6;

  // Test 1: normalize (CBLAS & Fortran separate allocas, split via noinline)
  for (int fortran = 0; fortran < 2; fortran++) {
    double x0[N] = {1.2, -0.7, 0.5, 2.1};
    double x[N], dx[N];
    for (int i = 0; i < N; i++) {
      x[i] = x0[i];
      dx[i] = 0.0;
    }
    copy_calls = 0;
    __enzyme_autodiff((void *)f_normalize_split, enzyme_const, fortran,
                      enzyme_const, (int)N, enzyme_dup, x, dx);
    if (copy_calls > 1) {
      printf("expected at most 1 copy call for normalize (fortran=%d), got %d\n",
             fortran, copy_calls);
      abort();
    }
    for (int i = 0; i < N; i++) {
      double xp[N], xm[N];
      for (int j = 0; j < N; j++)
        xp[j] = xm[j] = x0[j];
      xp[i] += h;
      xm[i] -= h;
      double fd = (f_normalize_split(fortran, N, xp) -
                   f_normalize_split(fortran, N, xm)) /
                  (2.0 * h);
      APPROX_EQ(dx[i], fd, 1e-6);
    }
  }

  // Test 2: loop normalize
  {
    double x0[N] = {0.9, -1.3, 0.4, 1.6};
    double x[N], dx[N];
    for (int i = 0; i < N; i++) {
      x[i] = x0[i];
      dx[i] = 0.0;
    }
    copy_calls = 0;
    __enzyme_autodiff((void *)f_normalize_loop, enzyme_const, (int)N,
                      enzyme_dup, x, dx);
    if (copy_calls > ITERS) {
      printf("expected at most %d copy calls for loop normalize, got %d\n",
             (int)ITERS, copy_calls);
      abort();
    }
    for (int i = 0; i < N; i++) {
      double xp[N], xm[N];
      for (int j = 0; j < N; j++)
        xp[j] = xm[j] = x0[j];
      xp[i] += h;
      xm[i] -= h;
      double fd =
          (f_normalize_loop(N, xp) - f_normalize_loop(N, xm)) / (2.0 * h);
      APPROX_EQ(dx[i], fd, 1e-6);
    }
  }

  // Test 3: dot + axpy + overwrite x
  {
    double x0[N] = {0.8, -1.1, 0.6, 1.4};
    double y0[N] = {-0.5, 0.7, 1.2, -0.9};
    double x[N], dx[N], y[N], dy[N];
    double a = 1.3;
    for (int i = 0; i < N; i++) {
      x[i] = x0[i];
      dx[i] = 0.0;
      y[i] = y0[i];
      dy[i] = 0.0;
    }
    copy_calls = 0;
    double da = __enzyme_autodiff((void *)f_dot_axpy, enzyme_const, (int)N,
                                  enzyme_out, a, enzyme_dup, x, dx, enzyme_dup,
                                  y, dy);
    // One shared copy for x (reused by dot and axpy) + one copy for y
    // (overwritten by axpy), vs 3 without deduplication.
    if (copy_calls > 2) {
      printf("expected at most 2 copy calls for dot+axpy, got %d\n", copy_calls);
      abort();
    }
    {
      double xp[N], xm[N], yp[N], ym[N];
      for (int j = 0; j < N; j++) {
        xp[j] = xm[j] = x0[j];
        yp[j] = ym[j] = y0[j];
      }
      double fd = (f_dot_axpy(N, a + h, xp, yp) - f_dot_axpy(N, a - h, xm, ym)) /
                  (2.0 * h);
      APPROX_EQ(da, fd, 1e-6);
    }
    for (int i = 0; i < N; i++) {
      double xp[N], xm[N], yp[N], ym[N];
      for (int j = 0; j < N; j++) {
        xp[j] = xm[j] = x0[j];
        yp[j] = ym[j] = y0[j];
      }
      xp[i] += h;
      xm[i] -= h;
      double fdx =
          (f_dot_axpy(N, a, xp, yp) - f_dot_axpy(N, a, xm, ym)) / (2.0 * h);
      APPROX_EQ(dx[i], fdx, 1e-6);

      for (int j = 0; j < N; j++) {
        xp[j] = xm[j] = x0[j];
        yp[j] = ym[j] = y0[j];
      }
      yp[i] += h;
      ym[i] -= h;
      double fdy =
          (f_dot_axpy(N, a, xp, yp) - f_dot_axpy(N, a, xm, ym)) / (2.0 * h);
      APPROX_EQ(dy[i], fdy, 1e-6);
    }
  }

  // Test 4: same-call dot(x, x) + overwrite x
  {
    double x0[N] = {1.1, -0.4, 0.9, -1.5};
    double x[N], dx[N];
    for (int i = 0; i < N; i++) {
      x[i] = x0[i];
      dx[i] = 0.0;
    }
    copy_calls = 0;
    __enzyme_autodiff((void *)f_dot_xx, enzyme_const, (int)N, enzyme_dup, x,
                      dx);
    if (copy_calls > 1) {
      printf("expected at most 1 copy call for dot(x,x), got %d\n", copy_calls);
      abort();
    }
    for (int i = 0; i < N; i++) {
      double xp[N], xm[N];
      for (int j = 0; j < N; j++)
        xp[j] = xm[j] = x0[j];
      xp[i] += h;
      xm[i] -= h;
      double fd = (f_dot_xx(N, xp) - f_dot_xx(N, xm)) / (2.0 * h);
      APPROX_EQ(dx[i], fd, 1e-6);
    }
  }

  // Test 5: gemm pair sharing A + overwrite A
  {
    enum { M = 3, M2 = 9 };
    double A0[M2] = {0.5, -0.3, 0.8, 1.1, 0.2, -0.7, -0.4, 0.9, 0.6};
    double B0[M2] = {0.7, 0.1, -0.5, -0.2, 0.8, 0.4, 0.6, -0.9, 0.3};
    double D0[M2] = {-0.6, 0.4, 0.2, 0.9, -0.1, 0.5, 0.3, 0.7, -0.8};
    double A[M2], dA[M2], B[M2], dB[M2], D[M2], dD[M2];
    double C1[M2], dC1[M2], C2[M2], dC2[M2];
    for (int i = 0; i < M2; i++) {
      A[i] = A0[i]; dA[i] = 0.0;
      B[i] = B0[i]; dB[i] = 0.0;
      D[i] = D0[i]; dD[i] = 0.0;
      C1[i] = dC1[i] = C2[i] = dC2[i] = 0.0;
    }
    __enzyme_autodiff((void *)f_gemm_pair, enzyme_const, (int)M,
                      enzyme_dup, A, dA, enzyme_dup, B, dB, enzyme_dup, D, dD,
                      enzyme_dup, C1, dC1, enzyme_dup, C2, dC2);
    for (int i = 0; i < M2; i++) {
      double Ap[M2], Am[M2], Bp[M2], Bm[M2], Dp[M2], Dm[M2];
      double C1p[M2], C1m[M2], C2p[M2], C2m[M2];
      for (int j = 0; j < M2; j++) {
        Ap[j] = Am[j] = A0[j];
        Bp[j] = Bm[j] = B0[j];
        Dp[j] = Dm[j] = D0[j];
      }
      Ap[i] += h; Am[i] -= h;
      double fdA = (f_gemm_pair(M, Ap, Bp, Dp, C1p, C2p) -
                    f_gemm_pair(M, Am, Bm, Dm, C1m, C2m)) / (2.0 * h);
      APPROX_EQ(dA[i], fdA, 1e-6);

      for (int j = 0; j < M2; j++) {
        Ap[j] = Am[j] = A0[j];
        Bp[j] = Bm[j] = B0[j];
        Dp[j] = Dm[j] = D0[j];
      }
      Bp[i] += h; Bm[i] -= h;
      double fdB = (f_gemm_pair(M, Ap, Bp, Dp, C1p, C2p) -
                    f_gemm_pair(M, Am, Bm, Dm, C1m, C2m)) / (2.0 * h);
      APPROX_EQ(dB[i], fdB, 1e-6);

      for (int j = 0; j < M2; j++) {
        Ap[j] = Am[j] = A0[j];
        Bp[j] = Bm[j] = B0[j];
        Dp[j] = Dm[j] = D0[j];
      }
      Dp[i] += h; Dm[i] -= h;
      double fdD = (f_gemm_pair(M, Ap, Bp, Dp, C1p, C2p) -
                    f_gemm_pair(M, Am, Bm, Dm, C1m, C2m)) / (2.0 * h);
      APPROX_EQ(dD[i], fdD, 1e-6);
    }
  }

  // Test 6 (negative): intervening write must keep exact gradients
  {
    double x0[N] = {0.7, -0.8, 1.3, 0.5};
    double y0[N] = {1.1, 0.4, -0.6, 0.9};
    double x[N], dx[N], y[N], dy[N];
    double a = 1.6;
    for (int i = 0; i < N; i++) {
      x[i] = x0[i]; dx[i] = 0.0;
      y[i] = y0[i]; dy[i] = 0.0;
    }
    double da = __enzyme_autodiff((void *)f_intervening_write, enzyme_const,
                                  (int)N, enzyme_out, a, enzyme_dup, x, dx,
                                  enzyme_dup, y, dy);
    {
      double xp[N], xm[N], yp[N], ym[N];
      for (int j = 0; j < N; j++) {
        xp[j] = xm[j] = x0[j];
        yp[j] = ym[j] = y0[j];
      }
      double fd = (f_intervening_write(N, a + h, xp, yp) -
                   f_intervening_write(N, a - h, xm, ym)) / (2.0 * h);
      APPROX_EQ(da, fd, 1e-6);
    }
    for (int i = 0; i < N; i++) {
      double xp[N], xm[N], yp[N], ym[N];
      for (int j = 0; j < N; j++) {
        xp[j] = xm[j] = x0[j];
        yp[j] = ym[j] = y0[j];
      }
      xp[i] += h; xm[i] -= h;
      double fdx = (f_intervening_write(N, a, xp, yp) -
                    f_intervening_write(N, a, xm, ym)) / (2.0 * h);
      APPROX_EQ(dx[i], fdx, 1e-6);
    }
  }

  // Test 7 (negative): different strides must keep exact gradients
  {
    double x0[2 * N] = {0.9, -0.3, 1.4, 0.2, -0.7, 0.6, 1.1, -0.5};
    double x[2 * N], dx[2 * N];
    for (int i = 0; i < 2 * N; i++) {
      x[i] = x0[i];
      dx[i] = 0.0;
    }
    __enzyme_autodiff((void *)f_diff_inc, enzyme_const, (int)N, enzyme_dup, x,
                      dx);
    for (int i = 0; i < 2 * N; i++) {
      double xp[2 * N], xm[2 * N];
      for (int j = 0; j < 2 * N; j++)
        xp[j] = xm[j] = x0[j];
      xp[i] += h; xm[i] -= h;
      double fd = (f_diff_inc(N, xp) - f_diff_inc(N, xm)) / (2.0 * h);
      APPROX_EQ(dx[i], fd, 1e-6);
    }
  }

  return 0;
}
