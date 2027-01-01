// RUN: if [ %llvmver -ge 12 ]; then %clang -O0 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O1 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O3 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme -mllvm -enzyme-inline=1 | %lli - ; fi

// Reverse mode of r = nrm2(x) adds dr / r * x to the shadow of x. The norm is
// the one the call returned, so nrm2 runs once per evaluation: also when it is
// called in a loop, or when x is overwritten afterwards.

#include "../test_utils.h"

double __enzyme_autodiff(void *, ...);

static int nrm2_calls;

__attribute__((noinline)) double cblas_dnrm2(int n, const double *x, int incx) {
  nrm2_calls++;
  double s = 0.0;
  for (int i = 0; i < n; i++)
    s += x[i * incx] * x[i * incx];
  return __builtin_sqrt(s);
}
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
__attribute__((noinline)) double cblas_ddot(int n, const double *x, int incx,
                                            const double *y, int incy) {
  double s = 0.0;
  for (int i = 0; i < n; i++)
    s += x[i * incx] * y[i * incy];
  return s;
}
__attribute__((noinline)) void cblas_dcopy(int n, const double *x, int incx,
                                           double *y, int incy) {
  for (int i = 0; i < n; i++)
    y[i * incy] = x[i * incx];
}
__attribute__((noinline)) double dnrm2_(const int *n, const double *x,
                                        const int *incx) {
  return cblas_dnrm2(*n, x, *incx);
}
__attribute__((noinline)) void daxpy_(const int *n, const double *a,
                                      const double *x, const int *incx,
                                      double *y, const int *incy) {
  cblas_daxpy(*n, *a, x, *incx, y, *incy);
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
__attribute__((noinline)) void dcopy_(const int *n, const double *x,
                                      const int *incx, double *y,
                                      const int *incy) {
  cblas_dcopy(*n, x, *incx, y, *incy);
}

enum { N = 4, ITERS = 3 };

static double norm(int fortran, const double *x, int incx) {
  int n = N;
  return fortran ? dnrm2_(&n, x, &incx) : cblas_dnrm2(N, x, incx);
}

static void scale(int fortran, double a, double *x, int incx) {
  int n = N;
  if (fortran)
    dscal_(&n, &a, x, &incx);
  else
    cblas_dscal(N, a, x, incx);
}

static double f_sin(int fortran, double *x, int incx) {
  return __builtin_sin(norm(fortran, x, incx));
}

// sum_i (i + 1) * x_i / nrm2(x): x is overwritten after its norm was taken.
static double f_normalize(int fortran, double *x, int incx) {
  scale(fortran, 1.0 / norm(fortran, x, incx), x, incx);
  double s = 0.0;
  for (int i = 0; i < N; i++)
    s += (i + 1) * x[i * incx];
  return s;
}

// sum_k nrm2(x / 2^k)
static double f_loop(int fortran, double *x, int incx) {
  double s = 0.0;
  for (int k = 0; k < ITERS; k++) {
    s += norm(fortran, x, incx);
    scale(fortran, 0.5, x, incx);
  }
  return s;
}

static void init(double *x0, double *x, double *dx, int zero) {
  for (int i = 0; i < 2 * N; i++) {
    x0[i] = zero ? 0.0 : 0.5 * i - 1.25;
    x[i] = x0[i];
    dx[i] = 0.0;
  }
}

static void check(int fortran, int incx) {
  double x0[2 * N], x[2 * N], dx[2 * N];

  init(x0, x, dx, 0);
  double r = 0.0, wx = 0.0;
  for (int i = 0; i < N; i++) {
    r += x0[i * incx] * x0[i * incx];
    wx += (i + 1) * x0[i * incx];
  }
  r = __builtin_sqrt(r);

  nrm2_calls = 0;
  __enzyme_autodiff((void *)f_sin, enzyme_const, fortran, enzyme_dup, x, dx,
                    enzyme_const, incx);
  TEST_EQ(nrm2_calls, 1);
  for (int i = 0; i < 2 * N; i++) {
    int used = i % incx == 0 && i / incx < N;
    APPROX_EQ(dx[i], used ? __builtin_cos(r) * x0[i] / r : 0.0, 1e-10);
  }

  init(x0, x, dx, 0);
  nrm2_calls = 0;
  __enzyme_autodiff((void *)f_normalize, enzyme_const, fortran, enzyme_dup, x,
                    dx, enzyme_const, incx);
  TEST_EQ(nrm2_calls, 1);
  for (int i = 0; i < 2 * N; i++) {
    int used = i % incx == 0 && i / incx < N;
    APPROX_EQ(dx[i],
              used ? (i / incx + 1) / r - wx * x0[i] / (r * r * r) : 0.0,
              1e-10);
  }

  init(x0, x, dx, 0);
  nrm2_calls = 0;
  __enzyme_autodiff((void *)f_loop, enzyme_const, fortran, enzyme_dup, x, dx,
                    enzyme_const, incx);
  TEST_EQ(nrm2_calls, ITERS);
  // (1 + 1/2 + 1/4) * x / r
  for (int i = 0; i < 2 * N; i++) {
    int used = i % incx == 0 && i / incx < N;
    APPROX_EQ(dx[i], used ? 1.75 * x0[i] / r : 0.0, 1e-10);
  }

  // The norm is not differentiable at zero; its derivative is taken to be
  // zero there.
  init(x0, x, dx, 1);
  nrm2_calls = 0;
  __enzyme_autodiff((void *)f_sin, enzyme_const, fortran, enzyme_dup, x, dx,
                    enzyme_const, incx);
  TEST_EQ(nrm2_calls, 1);
  for (int i = 0; i < 2 * N; i++)
    APPROX_EQ(dx[i], 0.0, 1e-10);
}

int main() {
  for (int fortran = 0; fortran < 2; fortran++)
    for (int incx = 1; incx <= 2; incx++)
      check(fortran, incx);
  return 0;
}
