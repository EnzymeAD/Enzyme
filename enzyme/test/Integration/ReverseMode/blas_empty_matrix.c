// RUN: if [ %llvmver -ge 12 ]; then %clang -O0 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O1 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O3 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme -mllvm -enzyme-inline=1 | %lli - ; fi

#define ENZ_HEADERS 1
#include "../test_utils.h"
#include <math.h>

extern int enzyme_dup, enzyme_const, enzyme_out;
extern double __enzyme_autodiff(void *, ...);
extern void __enzyme_fwddiff(void *, ...);

static int vec_idx(int i, int n, int inc) {
  return inc > 0 ? i * inc : (n - 1 - i) * (-inc);
}

__attribute__((noinline)) void cblas_dcopy(int n, const double *x, int incx,
                                           double *y, int incy) {
  if (n <= 0)
    return;
  for (int i = 0; i < n; i++)
    y[vec_idx(i, n, incy)] = x[vec_idx(i, n, incx)];
}

__attribute__((noinline)) double cblas_ddot(int n, const double *x, int incx,
                                            const double *y, int incy) {
  if (n <= 0)
    return 0.0;
  double s = 0.0;
  for (int i = 0; i < n; i++)
    s += x[vec_idx(i, n, incx)] * y[vec_idx(i, n, incy)];
  return s;
}

__attribute__((noinline)) void cblas_daxpy(int n, double alpha, const double *x,
                                           int incx, double *y, int incy) {
  if (n <= 0 || alpha == 0.0)
    return;
  for (int i = 0; i < n; i++)
    y[vec_idx(i, n, incy)] += alpha * x[vec_idx(i, n, incx)];
}

__attribute__((noinline)) void cblas_dgemv(int layout, int trans, int m, int n,
                                           double alpha, const double *A,
                                           int lda, const double *x, int incx,
                                           double beta, double *y, int incy) {
  if (m <= 0 || n <= 0)
    return;
  int leny = (trans == 111) ? m : n;
  int lenx = (trans == 111) ? n : m;
  for (int i = 0; i < leny; i++) {
    double acc = 0.0;
    for (int j = 0; j < lenx; j++) {
      int r = (trans == 111) ? i : j;
      int c = (trans == 111) ? j : i;
      double a = (layout == 102) ? A[r + c * lda] : A[r * lda + c];
      acc += a * x[vec_idx(j, lenx, incx)];
    }
    int yi = vec_idx(i, leny, incy);
    y[yi] = (beta == 0.0 ? 0.0 : beta * y[yi]) + alpha * acc;
  }
}

__attribute__((noinline)) void cblas_dger(int layout, int m, int n,
                                          double alpha, const double *x,
                                          int incx, const double *y, int incy,
                                          double *A, int lda) {
  if (m <= 0 || n <= 0)
    return;
  for (int i = 0; i < m; i++)
    for (int j = 0; j < n; j++) {
      double upd = alpha * x[vec_idx(i, m, incx)] * y[vec_idx(j, n, incy)];
      if (layout == 102)
        A[i + j * lda] += upd;
      else
        A[i * lda + j] += upd;
    }
}

__attribute__((noinline)) static void f_gemv(int m, int n, double alpha,
                                             const double *A, int lda,
                                             const double *x, double beta,
                                             double *y) {
  cblas_dgemv(102, 111, m, n, alpha, A, lda, x, 1, beta, y, 1);
}

__attribute__((noinline)) static void f_ger(int m, int n, double alpha,
                                            const double *x, const double *y,
                                            double *A, int lda) {
  cblas_dger(102, m, n, alpha, x, 1, y, 1, A, lda);
}

int main(void) {
  // 1) gemv with m > 0, n == 0 is a complete no-op: y is not scaled by beta,
  //    so dalpha == 0, dbeta == 0, and dy is unchanged in reverse and forward.
  {
    double A[4] = {1.0, 2.0, 3.0, 4.0};
    double x[4] = {1.0, 2.0, 3.0, 4.0};
    double y[4] = {1.0, 2.0, 3.0, 4.0};
    double dy[4] = {1.0, 1.0, 1.0, 1.0};
    double da = __enzyme_autodiff((void *)f_gemv, enzyme_const, 4, enzyme_const,
                                  0, enzyme_out, 2.0, enzyme_const, A,
                                  enzyme_const, 4, enzyme_const, x,
                                  enzyme_const, 5.0, enzyme_dup, y, dy);
    APPROX_EQ(da, 0.0, 1e-12);
    for (int i = 0; i < 4; i++)
      APPROX_EQ(dy[i], 1.0, 1e-12);

    double y2[4] = {1.0, 2.0, 3.0, 4.0};
    double dy2[4] = {1.0, 1.0, 1.0, 1.0};
    double db = __enzyme_autodiff((void *)f_gemv, enzyme_const, 4, enzyme_const,
                                  0, enzyme_const, 2.0, enzyme_const, A,
                                  enzyme_const, 4, enzyme_const, x, enzyme_out,
                                  5.0, enzyme_dup, y2, dy2);
    APPROX_EQ(db, 0.0, 1e-12);
    for (int i = 0; i < 4; i++)
      APPROX_EQ(dy2[i], 1.0, 1e-12);

    double y3[4] = {1.0, 2.0, 3.0, 4.0};
    double dy3[4] = {0.0, 0.0, 0.0, 0.0};
    __enzyme_fwddiff((void *)f_gemv, enzyme_const, 4, enzyme_const, 0,
                     enzyme_const, 2.0, enzyme_const, A, enzyme_const, 4,
                     enzyme_const, x, enzyme_dup, 5.0, 1.0, enzyme_dup, y3,
                     dy3);
    for (int i = 0; i < 4; i++)
      APPROX_EQ(dy3[i], 0.0, 1e-12);
  }

  // 2) ger with m > 0, n == 0 is a no-op: dalpha must be 0 even if dAy is
  //    uninitialized/unwritten by the empty gemv.
  {
    double x[4] = {1.0, 2.0, 3.0, 4.0};
    double y[4] = {1.0, 2.0, 3.0, 4.0};
    double A[4] = {0.0, 0.0, 0.0, 0.0};
    double dA[4] = {9.0, 9.0, 9.0, 9.0};
    double da = __enzyme_autodiff((void *)f_ger, enzyme_const, 4, enzyme_const,
                                  0, enzyme_out, 2.0, enzyme_const, x,
                                  enzyme_const, y, enzyme_dup, A, dA,
                                  enzyme_const, 4);
    APPROX_EQ(da, 0.0, 1e-12);
  }

  return 0;
}
