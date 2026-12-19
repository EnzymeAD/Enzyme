// RUN: if [ %llvmver -ge 12 ]; then %clang -O0 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O1 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O3 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme -mllvm -enzyme-inline=1 | %lli - ; fi

// Reverse mode of copy (y := x):
//   dx += dy (when x and y are active)
//   dy := 0  (when y is active, even when x is inactive or inc < 0 or dy = inf)

#include "../test_utils.h"

extern int enzyme_runtime_activity;
void __enzyme_autodiff(void *, ...);

enum { N = 4, MAXINC = 2, LEN = N * MAXINC };

static int at(int i, int n, int inc) {
  return inc >= 0 ? i * inc : (n - 1 - i) * -inc;
}

static void ref_copy(int n, const double *x, int incx, double *y, int incy) {
  for (int i = 0; i < n; i++)
    y[at(i, n, incy)] = x[at(i, n, incx)];
}
static void ref_axpy(int n, double a, const double *x, int incx, double *y,
                     int incy) {
  for (int i = 0; i < n; i++)
    y[at(i, n, incy)] += a * x[at(i, n, incx)];
}
static void ref_scal(int n, double a, double *x, int incx) {
  if (n <= 0 || incx <= 0)
    return;
  for (int i = 0; i < n; i++)
    x[i * incx] *= a;
}

__attribute__((noinline)) void dcopy_(const int *n, const double *x,
                                      const int *incx, double *y,
                                      const int *incy) {
  ref_copy(*n, x, *incx, y, *incy);
}
__attribute__((noinline)) void daxpy_(const int *n, const double *a,
                                      const double *x, const int *incx,
                                      double *y, const int *incy) {
  ref_axpy(*n, *a, x, *incx, y, *incy);
}
__attribute__((noinline)) void dscal_(const int *n, const double *a, double *x,
                                      const int *incx) {
  ref_scal(*n, *a, x, *incx);
}
__attribute__((noinline)) void cblas_dcopy(int n, const double *x, int incx,
                                           double *y, int incy) {
  ref_copy(n, x, incx, y, incy);
}
__attribute__((noinline)) void cblas_daxpy(int n, double a, const double *x,
                                           int incx, double *y, int incy) {
  ref_axpy(n, a, x, incx, y, incy);
}
__attribute__((noinline)) void cblas_dscal(int n, double a, double *x,
                                           int incx) {
  ref_scal(n, a, x, incx);
}

static void f(int is_cblas, const double *x, int incx, double *y, int incy) {
  int n = N;
  if (is_cblas)
    cblas_dcopy(N, x, incx, y, incy);
  else
    dcopy_(&n, x, &incx, y, &incy);
}

static void check_both(int is_cblas, int incx, int incy) {
  double x[LEN], dx[LEN], y[LEN], dy[LEN], want_dx[LEN], want_dy[LEN];
  for (int i = 0; i < LEN; i++) {
    x[i] = 1.0 + 0.25 * i;
    y[i] = -2.0 + 0.5 * i;
    dx[i] = want_dx[i] = 0.3 - 0.1 * i;
    dy[i] = want_dy[i] = 1.5 + 0.4 * i;
  }
  for (int i = 0; i < N; i++) {
    want_dx[at(i, N, incx)] += dy[at(i, N, incy)];
    want_dy[at(i, N, incy)] = 0.0;
  }
  __enzyme_autodiff((void *)f, enzyme_const, is_cblas, enzyme_dup, x, dx,
                    enzyme_const, incx, enzyme_dup, y, dy, enzyme_const, incy);
  for (int i = 0; i < LEN; i++) {
    if (!(__builtin_fabs(dx[i] - want_dx[i]) <= 1e-12) ||
        !(__builtin_fabs(dy[i] - want_dy[i]) <= 1e-12)) {
      fprintf(stderr, "both cblas=%d incx=%d incy=%d i=%d dx=%g/%g dy=%g/%g\n",
              is_cblas, incx, incy, i, dx[i], want_dx[i], dy[i], want_dy[i]);
      abort();
    }
  }
}

static void check_y_only(int is_cblas, int incx, int incy) {
  double x[LEN], y[LEN], dy[LEN], want_dy[LEN];
  for (int i = 0; i < LEN; i++) {
    x[i] = 1.0 + 0.25 * i;
    y[i] = -2.0 + 0.5 * i;
    dy[i] = want_dy[i] = 1.5 + 0.4 * i;
  }
  for (int i = 0; i < N; i++) {
    dy[at(i, N, incy)] = __builtin_inf();
    want_dy[at(i, N, incy)] = 0.0;
  }
  __enzyme_autodiff((void *)f, enzyme_const, is_cblas, enzyme_const, x,
                    enzyme_const, incx, enzyme_dup, y, dy, enzyme_const, incy);
  for (int i = 0; i < LEN; i++) {
    if (!(__builtin_fabs(dy[i] - want_dy[i]) <= 1e-12)) {
      fprintf(stderr, "y_only cblas=%d incx=%d incy=%d i=%d dy=%g/%g\n",
              is_cblas, incx, incy, i, dy[i], want_dy[i]);
      abort();
    }
  }
}

static void check_x_only(int is_cblas, int incx, int incy) {
  double x[LEN], dx[LEN], y[LEN], want_dx[LEN];
  for (int i = 0; i < LEN; i++) {
    x[i] = 1.0 + 0.25 * i;
    y[i] = -2.0 + 0.5 * i;
    dx[i] = want_dx[i] = 0.3 - 0.1 * i;
  }
  __enzyme_autodiff((void *)f, enzyme_const, is_cblas, enzyme_dup, x, dx,
                    enzyme_const, incx, enzyme_const, y, enzyme_const, incy);
  for (int i = 0; i < LEN; i++) {
    if (!(__builtin_fabs(dx[i] - want_dx[i]) <= 1e-12)) {
      fprintf(stderr, "x_only cblas=%d incx=%d incy=%d i=%d dx=%g/%g\n",
              is_cblas, incx, incy, i, dx[i], want_dx[i]);
      abort();
    }
  }
}

static void check_rt_alias(int is_cblas, int incx, int incy) {
  // x runtime-inactive (shadow == primal), y active: x must stay intact, dy cleared.
  {
    double x[LEN], orig_x[LEN], y[LEN], dy[LEN], want_dy[LEN];
    for (int i = 0; i < LEN; i++) {
      x[i] = orig_x[i] = 1.0 + 0.25 * i;
      y[i] = -2.0 + 0.5 * i;
      dy[i] = want_dy[i] = 1.5 + 0.4 * i;
    }
    for (int i = 0; i < N; i++)
      want_dy[at(i, N, incy)] = 0.0;
    __enzyme_autodiff((void *)f, enzyme_runtime_activity, enzyme_const,
                      is_cblas, enzyme_dup, x, x, enzyme_const, incx,
                      enzyme_dup, y, dy, enzyme_const, incy);
    for (int i = 0; i < LEN; i++) {
      if (!(__builtin_fabs(x[i] - orig_x[i]) <= 1e-12) ||
          !(__builtin_fabs(dy[i] - want_dy[i]) <= 1e-12)) {
        fprintf(stderr, "rt_x_alias cblas=%d incx=%d incy=%d i=%d x=%g/%g dy=%g/%g\n",
                is_cblas, incx, incy, i, x[i], orig_x[i], dy[i], want_dy[i]);
        abort();
      }
    }
  }
  // y runtime-inactive (shadow == primal), x active: dx untouched, y holds copied x.
  {
    double x[LEN], dx[LEN], want_dx[LEN], y[LEN], want_y[LEN];
    for (int i = 0; i < LEN; i++) {
      x[i] = 1.0 + 0.25 * i;
      dx[i] = want_dx[i] = 0.3 - 0.1 * i;
      y[i] = want_y[i] = -2.0 + 0.5 * i;
    }
    for (int i = 0; i < N; i++)
      want_y[at(i, N, incy)] = x[at(i, N, incx)];
    __enzyme_autodiff((void *)f, enzyme_runtime_activity, enzyme_const,
                      is_cblas, enzyme_dup, x, dx, enzyme_const, incx,
                      enzyme_dup, y, y, enzyme_const, incy);
    for (int i = 0; i < LEN; i++) {
      if (!(__builtin_fabs(dx[i] - want_dx[i]) <= 1e-12) ||
          !(__builtin_fabs(y[i] - want_y[i]) <= 1e-12)) {
        fprintf(stderr, "rt_y_alias cblas=%d incx=%d incy=%d i=%d dx=%g/%g y=%g/%g\n",
                is_cblas, incx, incy, i, dx[i], want_dx[i], y[i], want_y[i]);
        abort();
      }
    }
  }
}

int main() {
  const int incs[] = {1, 2, -1, -2};
  for (int cblas = 0; cblas < 2; cblas++)
    for (int i = 0; i < 4; i++)
      for (int j = 0; j < 4; j++) {
        check_both(cblas, incs[i], incs[j]);
        check_y_only(cblas, incs[i], incs[j]);
        check_x_only(cblas, incs[i], incs[j]);
        check_rt_alias(cblas, incs[i], incs[j]);
      }
  return 0;
}
