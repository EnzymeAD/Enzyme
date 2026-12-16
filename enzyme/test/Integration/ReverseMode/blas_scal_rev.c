// RUN: if [ %llvmver -ge 12 ]; then %clang -O0 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O1 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O3 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme -mllvm -enzyme-inline=1 | %lli - ; fi

// Reverse mode of x := alpha * x. The derivative with respect to alpha is
// dot(x, dx) for the x that scal was given, also when nothing but scal itself
// overwrites x.

#include "../test_utils.h"

double __enzyme_autodiff(void *, ...);

__attribute__((noinline)) void cblas_dscal(int n, double a, double *x,
                                           int incx) {
  if (n <= 0 || incx <= 0)
    return;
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

enum { N = 4 };

// sum_i (i + 1) * (alpha * x_i)
static double weighted(const double *x, int incx) {
  double s = 0.0;
  for (int i = 0; i < N; i++)
    s += (i + 1) * x[i * incx];
  return s;
}

static double f(int fortran, double alpha, double *x, int incx) {
  int n = N;
  if (fortran)
    dscal_(&n, &alpha, x, &incx);
  else
    cblas_dscal(N, alpha, x, incx);
  return weighted(x, incx);
}

// x is overwritten again after scal, which makes Enzyme cache it whatever the
// rule asks for.
static double f_overwritten(int fortran, double alpha, double *x, int incx) {
  double s = f(fortran, alpha, x, incx);
  x[0] = 0.0;
  return s;
}

static void check(int overwritten, int fortran, int incx) {
  const double alpha = 1.75;
  double x0[2 * N], x[2 * N], dx[2 * N];
  for (int i = 0; i < 2 * N; i++) {
    x0[i] = 0.5 * i - 1.25;
    x[i] = x0[i];
    dx[i] = 0.0;
  }

  double dalpha;
  if (overwritten)
    dalpha = __enzyme_autodiff((void *)f_overwritten, enzyme_const, fortran,
                               enzyme_out, alpha, enzyme_dup, x, dx,
                               enzyme_const, incx);
  else
    dalpha = __enzyme_autodiff((void *)f, enzyme_const, fortran, enzyme_out,
                               alpha, enzyme_dup, x, dx, enzyme_const, incx);

  double expected = 0.0;
  for (int i = 0; i < N; i++)
    expected += (i + 1) * x0[i * incx];
  APPROX_EQ(dalpha, expected, 1e-10);

  for (int i = 0; i < 2 * N; i++) {
    int used = i % incx == 0 && i / incx < N;
    APPROX_EQ(dx[i], used ? (i / incx + 1) * alpha : 0.0, 1e-10);
  }
}

int main() {
  for (int overwritten = 0; overwritten < 2; overwritten++)
    for (int fortran = 0; fortran < 2; fortran++)
      for (int incx = 1; incx <= 2; incx++)
        check(overwritten, fortran, incx);
  return 0;
}
