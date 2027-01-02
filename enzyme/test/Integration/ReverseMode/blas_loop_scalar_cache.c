// RUN: if [ %llvmver -ge 12 ]; then %clang -O0 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O1 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O3 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme -mllvm -enzyme-inline=1 | %lli - ; fi

// Numeric integration test verifying that overwritten by-ref BLAS scalar
// arguments are cached per iteration in combined-mode reverse loops rather
// than reloaded from the overwritten stack slot.

#include <stdio.h>
#include "../test_utils.h"

extern void __enzyme_autodiff(void *, ...);

__attribute__((noinline)) void dcopy_(const int *n, const double *x,
                                      const int *incx, double *y,
                                      const int *incy) {
  int N = *n, INCX = *incx, INCY = *incy;
  for (int i = 0; i < N; i++)
    y[i * INCY] = x[i * INCX];
}

__attribute__((noinline)) double ddot_(const int *n, const double *x,
                                       const int *incx, const double *y,
                                       const int *incy) {
  int N = *n, INCX = *incx, INCY = *incy;
  double s = 0.0;
  for (int i = 0; i < N; i++)
    s += x[i * INCX] * y[i * INCY];
  return s;
}

__attribute__((noinline)) void dscal_(const int *n, const double *alpha,
                                      double *x, const int *incx) {
  int N = *n, INCX = *incx;
  double a = *alpha;
  for (int i = 0; i < N; i++)
    x[i * INCX] *= a;
}

__attribute__((noinline)) static void f_loop(int iters, int n, double *x,
                                             const double *alphas) {
  int inc = 1;
  double a;
  for (int i = 0; i < iters; i++) {
    a = alphas[i];
    dscal_(&n, &a, x, &inc);
  }
}

__attribute__((noinline)) static void f_loop_carried(int iters, int n,
                                                     double *x) {
  int inc = 1;
  double a = 1.5;
  for (int i = 0; i < iters; i++) {
    dscal_(&n, &a, x, &inc);
    a = a * 2.0 + 0.5;
  }
}

__attribute__((noinline)) static void f_branch(int flag, int n, double *x,
                                               double a0, double a1) {
  int inc = 1;
  double a = flag ? a1 : a0;
  dscal_(&n, &a, x, &inc);
  a = 999.0; // overwrite stack slot after BLAS call
  (void)a;
}

__attribute__((noinline)) static void f_cond_overwrite(int cond, int n,
                                                       double *x, double a0) {
  int inc = 1;
  double a = a0;
  if (cond) {
    dscal_(&n, &a, x, &inc);
  }
  a = 999.0; // overwrite stack slot after conditional BLAS call
  (void)a;
}

int main(void) {
  // 1. Loop with distinct per-iteration alpha stored in the same stack slot.
  // Product of alphas = 2 * 3 * 5 = 30.
  {
    const double alphas[3] = {2.0, 3.0, 5.0};
    double x[3] = {1.0, -2.0, 4.0};
    double dx[3] = {1.0, 1.0, 1.0};
    __enzyme_autodiff((void *)f_loop, enzyme_const, 3, enzyme_const, 3,
                      enzyme_dup, x, dx, enzyme_const, alphas);
    for (int i = 0; i < 3; i++)
      APPROX_EQ(dx[i], 30.0, 1e-10);
  }

  // 2. Runtime-count loop with varying alpha.
  {
    const double alphas[4] = {1.5, 2.0, -3.0, 0.5};
    volatile int iters = 4;
    double x[2] = {3.0, -1.0};
    double dx[2] = {2.0, -5.0};
    __enzyme_autodiff((void *)f_loop, enzyme_const, (int)iters, enzyme_const, 2,
                      enzyme_dup, x, dx, enzyme_const, alphas);
    double prod = 1.5 * 2.0 * (-3.0) * 0.5;
    APPROX_EQ(dx[0], 2.0 * prod, 1e-10);
    APPROX_EQ(dx[1], -5.0 * prod, 1e-10);
  }

  // 3. Loop-carried scalar overwritten after each dscal_ call:
  // a_0 = 1.5, a_1 = 3.5, a_2 = 7.5 -> product = 39.375.
  {
    volatile int iters = 3;
    double x[2] = {1.0, -2.0};
    double dx[2] = {2.0, 3.0};
    __enzyme_autodiff((void *)f_loop_carried, enzyme_const, (int)iters,
                      enzyme_const, 2, enzyme_dup, x, dx);
    double prod = 1.5 * 3.5 * 7.5;
    APPROX_EQ(dx[0], 2.0 * prod, 1e-10);
    APPROX_EQ(dx[1], 3.0 * prod, 1e-10);
  }

  // 4. Post-call overwrite of by-ref scalar stack slot (unconditional & cond).
  {
    double x[2] = {1.0, 2.0};
    double dx[2] = {1.0, 1.0};
    __enzyme_autodiff((void *)f_branch, enzyme_const, 1, enzyme_const, 2,
                      enzyme_dup, x, dx, enzyme_const, 3.0, enzyme_const, 7.0);
    APPROX_EQ(dx[0], 7.0, 1e-10);
    APPROX_EQ(dx[1], 7.0, 1e-10);
  }
  {
    volatile int cond = 1;
    double x[2] = {1.0, 2.0};
    double dx[2] = {2.0, -3.0};
    __enzyme_autodiff((void *)f_cond_overwrite, enzyme_const, (int)cond,
                      enzyme_const, 2, enzyme_dup, x, dx, enzyme_const, 4.5);
    APPROX_EQ(dx[0], 9.0, 1e-10);
    APPROX_EQ(dx[1], -13.5, 1e-10);
  }
  return 0;
}
