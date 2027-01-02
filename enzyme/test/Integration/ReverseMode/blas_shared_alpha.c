// RUN: if [ %llvmver -ge 12 ]; then %clang -O0 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O1 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O3 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme -mllvm -enzyme-inline=1 | %lli - ; fi

// Checks against finite differences the reverse-mode rules of an active alpha
// and an active operand (x or B), which share a product: real gemv, gemm and
// trmm, and complex gemm and trmm, including alpha == 0, the transposes
// ('N'/'T'/'C'), and runtime activity.

#include "../test_utils.h"

#include <complex.h>

extern int enzyme_const;
extern int enzyme_dup;
extern int enzyme_out;
extern int enzyme_runtime_activity;

void __enzyme_autodiff(void *, ...);
double __enzyme_autodiff_d(void *, ...);

typedef double _Complex c64;

enum {
  CblasRowMajor = 101,
  CblasColMajor = 102,
  CblasNoTrans = 111,
  CblasTrans = 112,
  CblasConjTrans = 113,
  CblasUpper = 121,
  CblasLower = 122,
  CblasNonUnit = 131,
  CblasUnit = 132,
  CblasLeft = 141,
  CblasRight = 142,
};

static inline int idx_cm(int i, int j, int ld) { return i + j * ld; }

__attribute__((noinline)) double cblas_ddot(int n, const double *x, int incx,
                                            const double *y, int incy) {
  double s = 0.0;
  for (int i = 0; i < n; i++)
    s += x[i * incx] * y[i * incy];
  return s;
}
__attribute__((noinline)) void cblas_dscal(int n, double a, double *x,
                                           int incx) {
  for (int i = 0; i < n; i++)
    x[i * incx] *= a;
}
__attribute__((noinline)) void cblas_daxpy(int n, double a, const double *x,
                                           int incx, double *y, int incy) {
  for (int i = 0; i < n; i++)
    y[i * incy] += a * x[i * incx];
}
__attribute__((noinline)) void cblas_dcopy(int n, const double *x, int incx,
                                           double *y, int incy) {
  for (int i = 0; i < n; i++)
    y[i * incy] = x[i * incx];
}
__attribute__((noinline)) void cblas_dgemv(int layout, int trans, int m, int n,
                                           double alpha, const double *A,
                                           int lda, const double *x, int incx,
                                           double beta, double *y, int incy) {
  if (layout != CblasColMajor)
    abort();
  int tr = trans != CblasNoTrans;
  int leny = tr ? n : m, lenx = tr ? m : n;
  for (int i = 0; i < leny; i++) {
    double s = 0.0;
    for (int j = 0; j < lenx; j++)
      s += (tr ? A[idx_cm(j, i, lda)] : A[idx_cm(i, j, lda)]) * x[j * incx];
    double prev = beta == 0.0 ? 0.0 : beta * y[i * incy];
    y[i * incy] = alpha * s + prev;
  }
}
__attribute__((noinline)) void
cblas_dgemm(int layout, int ta, int tb, int m, int n, int k, double alpha,
            const double *A, int lda, const double *B, int ldb, double beta,
            double *C, int ldc) {
  if (layout != CblasColMajor)
    abort();
  int tra = ta != CblasNoTrans, trb = tb != CblasNoTrans;
  for (int j = 0; j < n; j++)
    for (int i = 0; i < m; i++) {
      double s = 0.0;
      for (int p = 0; p < k; p++)
        s += (tra ? A[idx_cm(p, i, lda)] : A[idx_cm(i, p, lda)]) *
             (trb ? B[idx_cm(j, p, ldb)] : B[idx_cm(p, j, ldb)]);
      double prev = beta == 0.0 ? 0.0 : beta * C[idx_cm(i, j, ldc)];
      C[idx_cm(i, j, ldc)] = alpha * s + prev;
    }
}
__attribute__((noinline)) void cblas_dtrmm(int layout, int side, int uplo,
                                           int trans, int diag, int m, int n,
                                           double alpha, const double *A,
                                           int lda, double *B, int ldb) {
  if (layout != CblasColMajor)
    abort();
  double tmp[64];
  int left = side == CblasLeft, upper = uplo == CblasUpper;
  int tr = trans != CblasNoTrans, unit = diag == CblasUnit;
  for (int j = 0; j < n; j++)
    for (int i = 0; i < m; i++) {
      double s = 0.0;
      int kdim = left ? m : n;
      for (int p = 0; p < kdim; p++) {
        int r = left ? (tr ? p : i) : (tr ? j : p);
        int c = left ? (tr ? i : p) : (tr ? p : j);
        double a = 0.0;
        if (r == c)
          a = unit ? 1.0 : A[idx_cm(r, c, lda)];
        else if ((upper && r < c) || (!upper && r > c))
          a = A[idx_cm(r, c, lda)];
        double b = left ? B[idx_cm(p, j, ldb)] : B[idx_cm(i, p, ldb)];
        s += a * b;
      }
      tmp[i + j * m] = alpha * s;
    }
  for (int j = 0; j < n; j++)
    for (int i = 0; i < m; i++)
      B[idx_cm(i, j, ldb)] = tmp[i + j * m];
}

__attribute__((noinline)) void cblas_dsymv(int layout, int uplo, int n,
                                           double alpha, const double *A,
                                           int lda, const double *x, int incx,
                                           double beta, double *y, int incy) {
  if (layout != CblasColMajor)
    abort();
  int upper = uplo == CblasUpper;
  for (int i = 0; i < n; i++) {
    double s = 0.0;
    for (int j = 0; j < n; j++) {
      int r = upper ? (i <= j ? i : j) : (i >= j ? i : j);
      int c = upper ? (i <= j ? j : i) : (i >= j ? j : i);
      s += A[idx_cm(r, c, lda)] * x[j * incx];
    }
    double prev = beta == 0.0 ? 0.0 : beta * y[i * incy];
    y[i * incy] = alpha * s + prev;
  }
}
__attribute__((noinline)) void cblas_dsyr(int layout, int uplo, int n,
                                          double alpha, const double *x,
                                          int incx, double *A, int lda) {
  if (layout != CblasColMajor)
    abort();
  int upper = uplo == CblasUpper;
  for (int j = 0; j < n; j++)
    for (int i = 0; i < n; i++)
      if ((upper && i <= j) || (!upper && i >= j))
        A[idx_cm(i, j, lda)] += alpha * x[i * incx] * x[j * incx];
}
__attribute__((noinline)) void cblas_dsyr2(int layout, int uplo, int n,
                                           double alpha, const double *x,
                                           int incx, const double *y, int incy,
                                           double *A, int lda) {
  if (layout != CblasColMajor)
    abort();
  int upper = uplo == CblasUpper;
  for (int j = 0; j < n; j++)
    for (int i = 0; i < n; i++)
      if ((upper && i <= j) || (!upper && i >= j))
        A[idx_cm(i, j, lda)] +=
            alpha * (x[i * incx] * y[j * incy] + y[i * incy] * x[j * incx]);
}
__attribute__((noinline)) void cblas_dsymm(int layout, int side, int uplo,
                                           int m, int n, double alpha,
                                           const double *A, int lda,
                                           const double *B, int ldb,
                                           double beta, double *C, int ldc) {
  if (layout != CblasColMajor)
    abort();
  int left = side == CblasLeft, upper = uplo == CblasUpper;
  int k = left ? m : n;
  for (int j = 0; j < n; j++)
    for (int i = 0; i < m; i++) {
      double s = 0.0;
      for (int p = 0; p < k; p++) {
        int r0 = left ? i : p, c0 = left ? p : j;
        int r = upper ? (r0 <= c0 ? r0 : c0) : (r0 >= c0 ? r0 : c0);
        int c = upper ? (r0 <= c0 ? c0 : r0) : (r0 >= c0 ? c0 : r0);
        double b = left ? B[idx_cm(p, j, ldb)] : B[idx_cm(i, p, ldb)];
        s += A[idx_cm(r, c, lda)] * b;
      }
      double prev = beta == 0.0 ? 0.0 : beta * C[idx_cm(i, j, ldc)];
      C[idx_cm(i, j, ldc)] = alpha * s + prev;
    }
}
__attribute__((noinline)) void cblas_dsyrk(int layout, int uplo, int trans,
                                           int n, int k, double alpha,
                                           const double *A, int lda,
                                           double beta, double *C, int ldc) {
  if (layout != CblasColMajor)
    abort();
  int upper = uplo == CblasUpper, tr = trans != CblasNoTrans;
  for (int j = 0; j < n; j++)
    for (int i = 0; i < n; i++)
      if ((upper && i <= j) || (!upper && i >= j)) {
        double s = 0.0;
        for (int p = 0; p < k; p++) {
          double a1 = tr ? A[idx_cm(p, i, lda)] : A[idx_cm(i, p, lda)];
          double a2 = tr ? A[idx_cm(p, j, lda)] : A[idx_cm(j, p, lda)];
          s += a1 * a2;
        }
        double prev = beta == 0.0 ? 0.0 : beta * C[idx_cm(i, j, ldc)];
        C[idx_cm(i, j, ldc)] = alpha * s + prev;
      }
}


__attribute__((noinline)) void cblas_zdotc_sub(int n, const void *x, int incx,
                                               const void *y, int incy,
                                               void *res) {
  const c64 *cx = (const c64 *)x, *cy = (const c64 *)y;
  c64 s = 0.0;
  for (int i = 0; i < n; i++)
    s += conj(cx[i * incx]) * cy[i * incy];
  *(c64 *)res = s;
}
__attribute__((noinline)) void cblas_zscal(int n, const void *a, void *x,
                                           int incx) {
  c64 ca = *(const c64 *)a;
  c64 *cx = (c64 *)x;
  for (int i = 0; i < n; i++)
    cx[i * incx] *= ca;
}
__attribute__((noinline)) void cblas_zaxpy(int n, const void *a, const void *x,
                                           int incx, void *y, int incy) {
  c64 ca = *(const c64 *)a;
  const c64 *cx = (const c64 *)x;
  c64 *cy = (c64 *)y;
  for (int i = 0; i < n; i++)
    cy[i * incy] += ca * cx[i * incx];
}
__attribute__((noinline)) void cblas_zcopy(int n, const void *x, int incx,
                                           void *y, int incy) {
  const c64 *cx = (const c64 *)x;
  c64 *cy = (c64 *)y;
  for (int i = 0; i < n; i++)
    cy[i * incy] = cx[i * incx];
}
__attribute__((noinline)) void
cblas_zgemm(int layout, int ta, int tb, int m, int n, int k, const void *alpha,
            const void *A, int lda, const void *B, int ldb, const void *beta,
            void *C, int ldc) {
  if (layout != CblasColMajor)
    abort();
  c64 al = *(const c64 *)alpha, be = *(const c64 *)beta;
  const c64 *cA = (const c64 *)A, *cB = (const c64 *)B;
  c64 *cC = (c64 *)C;
  for (int j = 0; j < n; j++)
    for (int i = 0; i < m; i++) {
      c64 s = 0.0;
      for (int p = 0; p < k; p++) {
        c64 a = ta == CblasNoTrans ? cA[idx_cm(i, p, lda)]
                                   : cA[idx_cm(p, i, lda)];
        if (ta == CblasConjTrans)
          a = conj(a);
        c64 b = tb == CblasNoTrans ? cB[idx_cm(p, j, ldb)]
                                   : cB[idx_cm(j, p, ldb)];
        if (tb == CblasConjTrans)
          b = conj(b);
        s += a * b;
      }
      c64 prev = be == 0.0 ? 0.0 : be * cC[idx_cm(i, j, ldc)];
      cC[idx_cm(i, j, ldc)] = al * s + prev;
    }
}
__attribute__((noinline)) void
cblas_ztrmm(int layout, int side, int uplo, int trans, int diag, int m, int n,
            const void *alpha, const void *A, int lda, void *B, int ldb) {
  if (layout != CblasColMajor)
    abort();
  c64 al = *(const c64 *)alpha;
  const c64 *cA = (const c64 *)A;
  c64 *cB = (c64 *)B;
  c64 tmp[64];
  int left = side == CblasLeft, upper = uplo == CblasUpper;
  int tr = trans != CblasNoTrans, unit = diag == CblasUnit;
  for (int j = 0; j < n; j++)
    for (int i = 0; i < m; i++) {
      c64 s = 0.0;
      int kdim = left ? m : n;
      for (int p = 0; p < kdim; p++) {
        int r = left ? (tr ? p : i) : (tr ? j : p);
        int c = left ? (tr ? i : p) : (tr ? p : j);
        c64 a = 0.0;
        if (r == c)
          a = unit ? 1.0 : cA[idx_cm(r, c, lda)];
        else if ((upper && r < c) || (!upper && r > c))
          a = cA[idx_cm(r, c, lda)];
        if (trans == CblasConjTrans)
          a = conj(a);
        c64 b = left ? cB[idx_cm(p, j, ldb)] : cB[idx_cm(i, p, ldb)];
        s += a * b;
      }
      tmp[i + j * m] = al * s;
    }
  for (int j = 0; j < n; j++)
    for (int i = 0; i < m; i++)
      cB[idx_cm(i, j, ldb)] = tmp[i + j * m];
}

// 1. Real gemv (active alpha, x, y)
static double f_gemv(int trans, double alpha, const double *A, const double *x,
                     double *y) {
  cblas_dgemv(CblasColMajor, trans, 3, 2, alpha, A, 4, x, 1, 0.5, y, 1);
  int ny = trans == CblasNoTrans ? 3 : 2;
  double s = 0.0;
  for (int i = 0; i < ny; i++)
    s += (1.1 + 0.7 * i) * y[i];
  return s;
}

// 2. Real gemm (also used to test runtime activity combinations)
static void f_gemm(int ta, int tb, const double *alpha, const double *A,
                   const double *B, double *C, double *out) {
  cblas_dgemm(CblasColMajor, ta, tb, 2, 3, 2, *alpha, A, 3, B, 4, 0.4, C, 3);
  double s = 0.0;
  for (int j = 0; j < 3; j++)
    for (int i = 0; i < 2; i++)
      s += (0.5 + i + 0.3 * j) * C[idx_cm(i, j, 3)];
  *out = s;
}

// 3. Real trmm (active alpha, A, B -> tests ruleOrder + zero-temp in-place dB)
static double f_trmm(int side, int uplo, int trans, int diag, double alpha,
                     const double *A, double *B) {
  cblas_dtrmm(CblasColMajor, side, uplo, trans, diag, 3, 2, alpha, A, 4, B, 4);
  double s = 0.0;
  for (int j = 0; j < 2; j++)
    for (int i = 0; i < 3; i++)
      s += (0.7 + 0.4 * i - 0.3 * j) * B[idx_cm(i, j, 4)];
  return s;
}

// 4. Complex zgemm (all 9 transa x transb combinations, active alpha, A, B, C)
static void f_zgemm(int ta, int tb, const c64 *alpha, const c64 *A,
                    const c64 *B, c64 *C, double *out) {
  c64 beta = 0.3 - 0.4 * I;
  cblas_zgemm(CblasColMajor, ta, tb, 2, 3, 2, alpha, A, 3, B, 4, &beta, C, 3);
  double s = 0.0;
  for (int j = 0; j < 3; j++)
    for (int i = 0; i < 2; i++) {
      c64 w = (0.4 + 0.2 * i) + (-0.3 + 0.5 * j) * I;
      s += creal(conj(w) * C[idx_cm(i, j, 3)]);
    }
  *out = s;
}

// 5. Complex ztrmm (trans = N, T, C, active alpha, B)
static void f_ztrmm(int side, int uplo, int trans, int diag, const c64 *alpha,
                    const c64 *A, c64 *B, double *out) {
  cblas_ztrmm(CblasColMajor, side, uplo, trans, diag, 2, 3, alpha, A, 4, B, 4);
  double s = 0.0;
  for (int j = 0; j < 3; j++)
    for (int i = 0; i < 2; i++) {
      c64 w = (0.6 - 0.2 * i) + (0.1 + 0.4 * j) * I;
      s += creal(conj(w) * B[idx_cm(i, j, 4)]);
    }
  *out = s;
}

static void test_real_gemv() {
  double A[16], x[4], y0[4];
  for (int i = 0; i < 16; i++)
    A[i] = 0.3 + 0.2 * ((i * 5) % 7) - 0.1 * i;
  for (int i = 0; i < 4; i++) {
    x[i] = -0.4 + 0.35 * i;
    y0[i] = 0.2 + 0.15 * i;
  }
  const int trs[2] = {CblasNoTrans, CblasTrans};
  const double als[2] = {1.3, 0.0};
  const double h = 1e-6;
  for (int ti = 0; ti < 2; ti++)
    for (int ai = 0; ai < 2; ai++) {
      int tr = trs[ti];
      double alpha = als[ai];
      double dx[4] = {0}, y[4], dy[4] = {0};
      for (int i = 0; i < 4; i++)
        y[i] = y0[i];
      double dalpha = __enzyme_autodiff_d(
          (void *)f_gemv, enzyme_const, tr, enzyme_out, alpha, enzyme_const, A,
          enzyme_dup, x, dx, enzyme_dup, y, dy);
      double yp[4], ym[4];
      for (int i = 0; i < 4; i++)
        yp[i] = ym[i] = y0[i];
      double fd_a =
          (f_gemv(tr, alpha + h, A, x, yp) - f_gemv(tr, alpha - h, A, x, ym)) /
          (2 * h);
      APPROX_EQ(dalpha, fd_a, 1e-6);
      int nx = tr == CblasNoTrans ? 2 : 3;
      for (int i = 0; i < nx; i++) {
        double xp[4], xm[4];
        for (int j = 0; j < 4; j++) {
          xp[j] = xm[j] = x[j];
          yp[j] = ym[j] = y0[j];
        }
        xp[i] += h;
        xm[i] -= h;
        double fd = (f_gemv(tr, alpha, A, xp, yp) -
                     f_gemv(tr, alpha, A, xm, ym)) /
                    (2 * h);
        APPROX_EQ(dx[i], fd, 1e-6);
      }
    }
}

static void test_real_gemm_and_runtime_act() {
  double A[16], B[16], C0[16];
  for (int i = 0; i < 16; i++) {
    A[i] = 0.25 + 0.13 * ((i * 3) % 7) - 0.05 * i;
    B[i] = -0.3 + 0.19 * ((i * 5) % 6) + 0.04 * i;
    C0[i] = 0.1 + 0.07 * i;
  }
  const double h = 1e-6;
  // Test all 4 runtime-activity combinations of (alpha, B)
  for (int act_a = 0; act_a < 2; act_a++)
    for (int act_b = 0; act_b < 2; act_b++) {
      double alpha = 1.2, dalpha = 0.0, C[16], dC[16] = {0}, dA[16] = {0},
             dB[16] = {0}, out = 0.0, dout = 1.0;
      for (int i = 0; i < 16; i++)
        C[i] = C0[i];
      __enzyme_autodiff((void *)f_gemm, enzyme_runtime_activity, enzyme_const,
                        CblasNoTrans, enzyme_const, CblasTrans, enzyme_dup,
                        &alpha, act_a ? &dalpha : &alpha, enzyme_dup, A, dA,
                        enzyme_dup, B, act_b ? dB : B, enzyme_dup, C, dC,
                        enzyme_dup, &out, &dout);
      double Cp[16], Cm[16], op = 0, om = 0;
      if (act_a) {
        double ap = alpha + h, am = alpha - h;
        for (int i = 0; i < 16; i++)
          Cp[i] = Cm[i] = C0[i];
        f_gemm(CblasNoTrans, CblasTrans, &ap, A, B, Cp, &op);
        f_gemm(CblasNoTrans, CblasTrans, &am, A, B, Cm, &om);
        APPROX_EQ(dalpha, (op - om) / (2 * h), 1e-6);
      }
      if (act_b) {
        for (int j = 0; j < 2; j++)
          for (int i = 0; i < 3; i++) {
            double Bp[16], Bm[16];
            for (int q = 0; q < 16; q++) {
              Bp[q] = Bm[q] = B[q];
              Cp[q] = Cm[q] = C0[q];
            }
            Bp[idx_cm(i, j, 4)] += h;
            Bm[idx_cm(i, j, 4)] -= h;
            f_gemm(CblasNoTrans, CblasTrans, &alpha, A, Bp, Cp, &op);
            f_gemm(CblasNoTrans, CblasTrans, &alpha, A, Bm, Cm, &om);
            APPROX_EQ(dB[idx_cm(i, j, 4)], (op - om) / (2 * h), 1e-6);
          }
      }
    }
}

static void test_real_trmm() {
  double A[16], B0[16];
  for (int i = 0; i < 16; i++) {
    A[i] = 0.4 + 0.17 * ((i * 5) % 7) - 0.06 * i;
    B0[i] = -0.5 + 0.21 * ((i * 3) % 5) + 0.03 * i;
  }
  const int sides[2] = {CblasLeft, CblasRight};
  const int uplos[2] = {CblasUpper, CblasLower};
  const int trs[2] = {CblasNoTrans, CblasTrans};
  const double als[2] = {1.4, 0.0};
  const double h = 1e-6;
  for (int s = 0; s < 2; s++)
    for (int u = 0; u < 2; u++)
      for (int t = 0; t < 2; t++)
        for (int ai = 0; ai < 2; ai++) {
          double alpha = als[ai], B[16], dB[16] = {0};
          for (int i = 0; i < 16; i++)
            B[i] = B0[i];
          double dalpha = __enzyme_autodiff_d(
              (void *)f_trmm, enzyme_const, sides[s], enzyme_const, uplos[u],
              enzyme_const, trs[t], enzyme_const, CblasNonUnit, enzyme_out,
              alpha, enzyme_const, A, enzyme_dup, B, dB);
          double Bp[16], Bm[16];
          for (int i = 0; i < 16; i++)
            Bp[i] = Bm[i] = B0[i];
          double fd_a =
              (f_trmm(sides[s], uplos[u], trs[t], CblasNonUnit, alpha + h, A,
                      Bp) -
               f_trmm(sides[s], uplos[u], trs[t], CblasNonUnit, alpha - h, A,
                      Bm)) /
              (2 * h);
          APPROX_EQ(dalpha, fd_a, 1e-6);
          for (int j = 0; j < 2; j++)
            for (int i = 0; i < 3; i++) {
              for (int q = 0; q < 16; q++)
                Bp[q] = Bm[q] = B0[q];
              Bp[idx_cm(i, j, 4)] += h;
              Bm[idx_cm(i, j, 4)] -= h;
              double fd =
                  (f_trmm(sides[s], uplos[u], trs[t], CblasNonUnit, alpha, A,
                          Bp) -
                   f_trmm(sides[s], uplos[u], trs[t], CblasNonUnit, alpha, A,
                          Bm)) /
                  (2 * h);
              APPROX_EQ(dB[idx_cm(i, j, 4)], fd, 1e-6);
            }
        }
}

static void test_complex_zgemm_and_ztrmm() {
  c64 A[16], B0[16], C0[16];
  for (int i = 0; i < 16; i++) {
    A[i] = (0.3 + 0.11 * ((i * 5) % 7)) + (-0.2 + 0.13 * ((i * 3) % 5)) * I;
    B0[i] = (-0.4 + 0.17 * ((i * 7) % 5)) + (0.25 - 0.09 * i) * I;
    C0[i] = (0.1 + 0.05 * i) + (-0.15 + 0.04 * i) * I;
  }
  const int trs[3] = {CblasNoTrans, CblasTrans, CblasConjTrans};
  const double h = 1e-6;
  for (int ta = 0; ta < 3; ta++)
    for (int tb = 0; tb < 3; tb++) {
      c64 alpha = 0.7 - 0.5 * I, dalpha = 0.0;
      c64 C[16], dC[16] = {0}, dA[16] = {0}, dB[16] = {0};
      for (int i = 0; i < 16; i++)
        C[i] = C0[i];
      double out = 0.0, dout = 1.0;
      __enzyme_autodiff((void *)f_zgemm, enzyme_const, trs[ta], enzyme_const,
                        trs[tb], enzyme_dup, &alpha, &dalpha, enzyme_dup, A, dA,
                        enzyme_dup, B0, dB, enzyme_dup, C, dC, enzyme_dup, &out,
                        &dout);
      c64 Cp[16], Cm[16];
      double op = 0, om = 0;
      c64 ap = alpha + h, am = alpha - h;
      for (int i = 0; i < 16; i++)
        Cp[i] = Cm[i] = C0[i];
      f_zgemm(trs[ta], trs[tb], &ap, A, B0, Cp, &op);
      f_zgemm(trs[ta], trs[tb], &am, A, B0, Cm, &om);
      APPROX_EQ(creal(dalpha), (op - om) / (2 * h), 1e-6);
      ap = alpha + h * I;
      am = alpha - h * I;
      for (int i = 0; i < 16; i++)
        Cp[i] = Cm[i] = C0[i];
      f_zgemm(trs[ta], trs[tb], &ap, A, B0, Cp, &op);
      f_zgemm(trs[ta], trs[tb], &am, A, B0, Cm, &om);
      APPROX_EQ(cimag(dalpha), (op - om) / (2 * h), 1e-6);
      // Spot-check B[0, 0] real & imag
      c64 Bp[16], Bm[16];
      for (int i = 0; i < 16; i++) {
        Bp[i] = Bm[i] = B0[i];
        Cp[i] = Cm[i] = C0[i];
      }
      Bp[0] += h;
      Bm[0] -= h;
      f_zgemm(trs[ta], trs[tb], &alpha, A, Bp, Cp, &op);
      f_zgemm(trs[ta], trs[tb], &alpha, A, Bm, Cm, &om);
      APPROX_EQ(creal(dB[0]), (op - om) / (2 * h), 1e-6);
      for (int i = 0; i < 16; i++) {
        Bp[i] = Bm[i] = B0[i];
        Cp[i] = Cm[i] = C0[i];
      }
      Bp[0] += h * I;
      Bm[0] -= h * I;
      f_zgemm(trs[ta], trs[tb], &alpha, A, Bp, Cp, &op);
      f_zgemm(trs[ta], trs[tb], &alpha, A, Bm, Cm, &om);
      APPROX_EQ(cimag(dB[0]), (op - om) / (2 * h), 1e-6);
    }

  for (int t = 0; t < 3; t++) {
    c64 alpha = -0.6 + 0.8 * I, dalpha = 0.0, B[16], dB[16] = {0};
    for (int i = 0; i < 16; i++)
      B[i] = B0[i];
    double out = 0.0, dout = 1.0;
    __enzyme_autodiff((void *)f_ztrmm, enzyme_const, CblasLeft, enzyme_const,
                      CblasUpper, enzyme_const, trs[t], enzyme_const,
                      CblasNonUnit, enzyme_dup, &alpha, &dalpha, enzyme_const,
                      A, enzyme_dup, B, dB, enzyme_dup, &out, &dout);
    c64 Bp[16], Bm[16];
    double op = 0, om = 0;
    c64 ap = alpha + h, am = alpha - h;
    for (int i = 0; i < 16; i++)
      Bp[i] = Bm[i] = B0[i];
    f_ztrmm(CblasLeft, CblasUpper, trs[t], CblasNonUnit, &ap, A, Bp, &op);
    f_ztrmm(CblasLeft, CblasUpper, trs[t], CblasNonUnit, &am, A, Bm, &om);
    APPROX_EQ(creal(dalpha), (op - om) / (2 * h), 1e-6);
    ap = alpha + h * I;
    am = alpha - h * I;
    for (int i = 0; i < 16; i++)
      Bp[i] = Bm[i] = B0[i];
    f_ztrmm(CblasLeft, CblasUpper, trs[t], CblasNonUnit, &ap, A, Bp, &op);
    f_ztrmm(CblasLeft, CblasUpper, trs[t], CblasNonUnit, &am, A, Bm, &om);
    APPROX_EQ(cimag(dalpha), (op - om) / (2 * h), 1e-6);
    for (int i = 0; i < 16; i++)
      Bp[i] = Bm[i] = B0[i];
    Bp[0] += h;
    Bm[0] -= h;
    f_ztrmm(CblasLeft, CblasUpper, trs[t], CblasNonUnit, &alpha, A, Bp, &op);
    f_ztrmm(CblasLeft, CblasUpper, trs[t], CblasNonUnit, &alpha, A, Bm, &om);
    APPROX_EQ(creal(dB[0]), (op - om) / (2 * h), 1e-6);
    for (int i = 0; i < 16; i++)
      Bp[i] = Bm[i] = B0[i];
    Bp[0] += h * I;
    Bm[0] -= h * I;
    f_ztrmm(CblasLeft, CblasUpper, trs[t], CblasNonUnit, &alpha, A, Bp, &op);
    f_ztrmm(CblasLeft, CblasUpper, trs[t], CblasNonUnit, &alpha, A, Bm, &om);
    APPROX_EQ(cimag(dB[0]), (op - om) / (2 * h), 1e-6);
  }
}

static double f_syr(int uplo, double alpha, const double *x, double *A) {
  cblas_dsyr(CblasColMajor, uplo, 3, alpha, x, 1, A, 4);
  int upper = uplo == CblasUpper;
  double s = 0.0;
  for (int j = 0; j < 3; j++)
    for (int i = 0; i < 3; i++)
      if ((upper && i <= j) || (!upper && i >= j))
        s += (0.6 + 0.3 * i - 0.2 * j) * A[idx_cm(i, j, 4)];
  return s;
}

static double f_syr2(int uplo, double alpha, const double *x, const double *y,
                     double *A) {
  cblas_dsyr2(CblasColMajor, uplo, 3, alpha, x, 1, y, 1, A, 4);
  int upper = uplo == CblasUpper;
  double s = 0.0;
  for (int j = 0; j < 3; j++)
    for (int i = 0; i < 3; i++)
      if ((upper && i <= j) || (!upper && i >= j))
        s += (0.4 - 0.25 * i + 0.35 * j) * A[idx_cm(i, j, 4)];
  return s;
}

static void f_syrk(int uplo, int trans, const double *alpha, const double *A,
                   double *C, double *out) {
  cblas_dsyrk(CblasColMajor, uplo, trans, 3, 2, *alpha, A, 4, 0.3, C, 4);
  int upper = uplo == CblasUpper;
  double s = 0.0;
  for (int j = 0; j < 3; j++)
    for (int i = 0; i < 3; i++)
      if ((upper && i <= j) || (!upper && i >= j))
        s += (0.5 + 0.2 * i + 0.4 * j) * C[idx_cm(i, j, 4)];
  *out = s;
}

static void test_real_syr_syr2_syrk() {
  double x[4] = {-0.4, 0.7, -0.2, 0.0}, y[4] = {0.5, -0.3, 0.8, 0.0};
  double A0[16], C0[16];
  for (int i = 0; i < 16; i++) {
    A0[i] = 0.2 + 0.15 * ((i * 5) % 7) - 0.04 * i;
    C0[i] = -0.1 + 0.09 * ((i * 3) % 5);
  }
  const int uplos[2] = {CblasUpper, CblasLower};
  const int trs[2] = {CblasNoTrans, CblasTrans};
  const double als[2] = {1.3, 0.0};
  const double h = 1e-6;
  for (int u = 0; u < 2; u++)
    for (int ai = 0; ai < 2; ai++) {
      double alpha = als[ai], A[16], dA[16] = {0}, dx[4] = {0}, dy[4] = {0};
      for (int i = 0; i < 16; i++)
        A[i] = A0[i];
      double dalpha =
          __enzyme_autodiff_d((void *)f_syr, enzyme_const, uplos[u], enzyme_out,
                              alpha, enzyme_dup, x, dx, enzyme_dup, A, dA);
      double Ap[16], Am[16];
      for (int i = 0; i < 16; i++)
        Ap[i] = Am[i] = A0[i];
      double fd_a = (f_syr(uplos[u], alpha + h, x, Ap) -
                     f_syr(uplos[u], alpha - h, x, Am)) /
                    (2 * h);
      APPROX_EQ(dalpha, fd_a, 1e-6);
      for (int i = 0; i < 3; i++) {
        double xp[4], xm[4];
        for (int q = 0; q < 4; q++)
          xp[q] = xm[q] = x[q];
        for (int q = 0; q < 16; q++)
          Ap[q] = Am[q] = A0[q];
        xp[i] += h;
        xm[i] -= h;
        double fd_x = (f_syr(uplos[u], alpha, xp, Ap) -
                       f_syr(uplos[u], alpha, xm, Am)) /
                      (2 * h);
        APPROX_EQ(dx[i], fd_x, 1e-6);
      }

      for (int i = 0; i < 16; i++) {
        A[i] = A0[i];
        dA[i] = 0.0;
      }
      for (int i = 0; i < 4; i++)
        dx[i] = dy[i] = 0.0;
      dalpha = __enzyme_autodiff_d((void *)f_syr2, enzyme_const, uplos[u],
                                   enzyme_out, alpha, enzyme_dup, x, dx,
                                   enzyme_dup, y, dy, enzyme_dup, A, dA);
      for (int i = 0; i < 16; i++)
        Ap[i] = Am[i] = A0[i];
      fd_a = (f_syr2(uplos[u], alpha + h, x, y, Ap) -
              f_syr2(uplos[u], alpha - h, x, y, Am)) /
             (2 * h);
      APPROX_EQ(dalpha, fd_a, 1e-6);
      for (int i = 0; i < 3; i++) {
        double xp[4], xm[4], yp[4], ym[4];
        for (int q = 0; q < 4; q++) {
          xp[q] = xm[q] = x[q];
          yp[q] = ym[q] = y[q];
        }
        for (int q = 0; q < 16; q++)
          Ap[q] = Am[q] = A0[q];
        xp[i] += h;
        xm[i] -= h;
        double fd_x = (f_syr2(uplos[u], alpha, xp, y, Ap) -
                       f_syr2(uplos[u], alpha, xm, y, Am)) /
                      (2 * h);
        APPROX_EQ(dx[i], fd_x, 1e-6);
        for (int q = 0; q < 16; q++)
          Ap[q] = Am[q] = A0[q];
        yp[i] += h;
        ym[i] -= h;
        double fd_y = (f_syr2(uplos[u], alpha, x, yp, Ap) -
                       f_syr2(uplos[u], alpha, x, ym, Am)) /
                      (2 * h);
        APPROX_EQ(dy[i], fd_y, 1e-6);
      }
    }

  // Test dsyrk across (uplo, trans) and all 4 runtime-activity combinations.
  for (int u = 0; u < 2; u++)
    for (int t = 0; t < 2; t++)
      for (int act_al = 0; act_al < 2; act_al++)
        for (int act_a = 0; act_a < 2; act_a++) {
          double alpha = 1.1, dalpha = 0.0, dA[16] = {0}, C[16], dC[16] = {0},
                 out = 0.0, dout = 1.0;
          for (int i = 0; i < 16; i++)
            C[i] = C0[i];
          __enzyme_autodiff((void *)f_syrk, enzyme_runtime_activity,
                            enzyme_const, uplos[u], enzyme_const, trs[t],
                            enzyme_dup, &alpha, act_al ? &dalpha : &alpha,
                            enzyme_dup, A0, act_a ? dA : A0, enzyme_dup, C, dC,
                            enzyme_dup, &out, &dout);
          double Cp[16], Cm[16], op = 0.0, om = 0.0;
          if (act_al) {
            double ap = alpha + h, am = alpha - h;
            for (int i = 0; i < 16; i++)
              Cp[i] = Cm[i] = C0[i];
            f_syrk(uplos[u], trs[t], &ap, A0, Cp, &op);
            f_syrk(uplos[u], trs[t], &am, A0, Cm, &om);
            APPROX_EQ(dalpha, (op - om) / (2 * h), 1e-6);
          }
          if (act_a) {
            int rows = trs[t] == CblasNoTrans ? 3 : 2;
            int cols = trs[t] == CblasNoTrans ? 2 : 3;
            for (int j = 0; j < cols; j++)
              for (int i = 0; i < rows; i++) {
                double Ap[16], Am[16];
                for (int q = 0; q < 16; q++) {
                  Ap[q] = Am[q] = A0[q];
                  Cp[q] = Cm[q] = C0[q];
                }
                Ap[idx_cm(i, j, 4)] += h;
                Am[idx_cm(i, j, 4)] -= h;
                f_syrk(uplos[u], trs[t], &alpha, Ap, Cp, &op);
                f_syrk(uplos[u], trs[t], &alpha, Am, Cm, &om);
                APPROX_EQ(dA[idx_cm(i, j, 4)], (op - om) / (2 * h), 1e-6);
              }
          }
        }
}


int main() {
  test_real_gemv();
  test_real_gemm_and_runtime_act();
  test_real_trmm();
  test_complex_zgemm_and_ztrmm();
  test_real_syr_syr2_syrk();
  return 0;
}
