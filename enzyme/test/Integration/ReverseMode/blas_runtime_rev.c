// RUN: %clang -O0 %s -S -emit-llvm -o - %loadClangEnzyme | %lli -
// RUN: %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme | %lli -

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern void __enzyme_autodiff(void *, ...);
extern double __enzyme_autodiff_d(void *, ...);
typedef struct {
  double a;
  double b;
} DoublePair;
extern DoublePair __enzyme_autodiff_dd(void *, ...);
extern int enzyme_const, enzyme_dup, enzyme_out, enzyme_width,
    enzyme_runtime_activity;

enum {
  CblasRowMajor = 101,
  CblasColMajor = 102,
  CblasNoTrans = 111,
  CblasTrans = 112,
  CblasUpper = 121,
  CblasLower = 122,
  CblasLeft = 141,
  CblasRight = 142
};

static int idx2(int lay, int r, int c, int ld) {
  return lay == CblasColMajor ? (r + c * ld) : (r * ld + c);
}

static double sym_get(int lay, int uplo, const double *A, int lda, int i,
                      int j) {
  int lo = (uplo == CblasLower);
  int r = lo ? (i >= j ? i : j) : (i <= j ? i : j);
  int c = lo ? (i >= j ? j : i) : (i <= j ? j : i);
  return A[idx2(lay, r, c, lda)];
}

__attribute__((noinline)) void cblas_dcopy(int n, const double *x, int ix,
                                           double *y, int iy) {
  for (int i = 0; i < n; i++)
    y[i * iy] = x[i * ix];
}
__attribute__((noinline)) void cblas_daxpy(int n, double a, const double *x,
                                           int ix, double *y, int iy) {
  for (int i = 0; i < n; i++)
    y[i * iy] += a * x[i * ix];
}
__attribute__((noinline)) void cblas_dscal(int n, double a, double *x, int ix) {
  for (int i = 0; i < n; i++)
    x[i * ix] *= a;
}
__attribute__((noinline)) double cblas_ddot(int n, const double *x, int ix,
                                            const double *y, int iy) {
  double s = 0.0;
  for (int i = 0; i < n; i++)
    s += x[i * ix] * y[i * iy];
  return s;
}
__attribute__((noinline)) void cblas_dger(int lay, int m, int n, double a,
                                          const double *x, int ix,
                                          const double *y, int iy, double *A,
                                          int lda) {
  for (int j = 0; j < n; j++)
    for (int i = 0; i < m; i++)
      A[idx2(lay, i, j, lda)] += a * x[i * ix] * y[j * iy];
}
__attribute__((noinline)) void cblas_dgemv(int lay, int trans, int m, int n,
                                           double a, const double *A, int lda,
                                           const double *x, int ix, double b,
                                           double *y, int iy) {
  int tr = (trans != CblasNoTrans);
  int outn = tr ? n : m, inn = tr ? m : n;
  for (int i = 0; i < outn; i++) {
    double s = 0.0;
    for (int j = 0; j < inn; j++)
      s += A[idx2(lay, tr ? j : i, tr ? i : j, lda)] * x[j * ix];
    y[i * iy] = a * s + (b == 0.0 ? 0.0 : b * y[i * iy]);
  }
}
__attribute__((noinline)) void cblas_dsymv(int lay, int uplo, int n, double a,
                                           const double *A, int lda,
                                           const double *x, int ix, double b,
                                           double *y, int iy) {
  for (int i = 0; i < n; i++) {
    double s = 0.0;
    for (int j = 0; j < n; j++)
      s += sym_get(lay, uplo, A, lda, i, j) * x[j * ix];
    y[i * iy] = a * s + (b == 0.0 ? 0.0 : b * y[i * iy]);
  }
}
__attribute__((noinline)) void cblas_dsyr2(int lay, int uplo, int n, double a,
                                           const double *x, int ix,
                                           const double *y, int iy, double *A,
                                           int lda) {
  int lo = (uplo == CblasLower);
  for (int j = 0; j < n; j++)
    for (int i = 0; i < n; i++) {
      if (lo ? (i < j) : (i > j))
        continue;
      A[idx2(lay, i, j, lda)] +=
          a * (x[i * ix] * y[j * iy] + y[i * iy] * x[j * ix]);
    }
}
__attribute__((noinline)) void cblas_dgemm(int lay, int ta, int tb, int m,
                                           int n, int k, double a,
                                           const double *A, int lda,
                                           const double *B, int ldb, double b,
                                           double *C, int ldc) {
  int trA = (ta != CblasNoTrans), trB = (tb != CblasNoTrans);
  for (int j = 0; j < n; j++)
    for (int i = 0; i < m; i++) {
      double s = 0.0;
      for (int p = 0; p < k; p++)
        s += A[idx2(lay, trA ? p : i, trA ? i : p, lda)] *
             B[idx2(lay, trB ? j : p, trB ? p : j, ldb)];
      int id = idx2(lay, i, j, ldc);
      C[id] = a * s + (b == 0.0 ? 0.0 : b * C[id]);
    }
}
__attribute__((noinline)) void cblas_dsymm(int lay, int side, int uplo, int m,
                                           int n, double a, const double *A,
                                           int lda, const double *B, int ldb,
                                           double b, double *C, int ldc) {
  int left = (side == CblasLeft);
  int k = left ? m : n;
  for (int j = 0; j < n; j++)
    for (int i = 0; i < m; i++) {
      double s = 0.0;
      for (int p = 0; p < k; p++)
        s += left ? sym_get(lay, uplo, A, lda, i, p) * B[idx2(lay, p, j, ldb)]
                  : B[idx2(lay, i, p, ldb)] * sym_get(lay, uplo, A, lda, p, j);
      int id = idx2(lay, i, j, ldc);
      C[id] = a * s + (b == 0.0 ? 0.0 : b * C[id]);
    }
}
__attribute__((noinline)) void cblas_dsyr2k(int lay, int uplo, int trans, int n,
                                            int k, double a, const double *A,
                                            int lda, const double *B, int ldb,
                                            double b, double *C, int ldc) {
  int lo = (uplo == CblasLower), tr = (trans != CblasNoTrans);
  for (int j = 0; j < n; j++)
    for (int i = 0; i < n; i++) {
      if (lo ? (i < j) : (i > j))
        continue;
      double s = 0.0;
      for (int p = 0; p < k; p++) {
        double ai = A[idx2(lay, tr ? p : i, tr ? i : p, lda)];
        double aj = A[idx2(lay, tr ? p : j, tr ? j : p, lda)];
        double bi = B[idx2(lay, tr ? p : i, tr ? i : p, ldb)];
        double bj = B[idx2(lay, tr ? p : j, tr ? j : p, ldb)];
        s += ai * bj + bi * aj;
      }
      int id = idx2(lay, i, j, ldc);
      C[id] = a * s + (b == 0.0 ? 0.0 : b * C[id]);
    }
}

static void call_symv(int lay, int uplo, int n, double alpha, const double *A,
                      int lda, const double *x, int incx, double beta,
                      double *y, int incy) {
  cblas_dsymv(lay, uplo, n, alpha, A, lda, x, incx, beta, y, incy);
}
static void call_symm(int lay, int side, int uplo, int m, int n, double alpha,
                      const double *A, int lda, const double *B, int ldb,
                      double beta, double *C, int ldc) {
  cblas_dsymm(lay, side, uplo, m, n, alpha, A, lda, B, ldb, beta, C, ldc);
}
static void call_axpy(int n, double alpha, const double *x, int incx, double *y,
                      int incy) {
  cblas_daxpy(n, alpha, x, incx, y, incy);
}
static void call_gemv(int lay, int trans, int m, int n, double alpha,
                      const double *A, int lda, const double *x, int incx,
                      double beta, double *y, int incy) {
  cblas_dgemv(lay, trans, m, n, alpha, A, lda, x, incx, beta, y, incy);
}
static void call_gemm(int lay, int ta, int tb, int m, int n, int k,
                      double alpha, const double *A, int lda, const double *B,
                      int ldb, double beta, double *C, int ldc) {
  cblas_dgemm(lay, ta, tb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

static void test_cblas_seq_ra(void) {
  const int n = 3;
  for (int il = 0; il < 2; il++) {
    int lay = il ? CblasColMajor : CblasRowMajor;
    for (int iu = 0; iu < 2; iu++) {
      int uplo = iu ? CblasUpper : CblasLower;
      // 1. symv with dA == A (primal A must not be modified!).
      double A0[9] = {2.0, 0.5, -0.3, 0.5, 3.0, 0.7, -0.3, 0.7, 4.0};
      double A[9], x[3] = {1.1, -0.4, 0.8}, dx[3] = {0, 0, 0};
      double y[3] = {0.2, -0.5, 0.9}, dy[3] = {1.0, -2.0, 0.5};
      memcpy(A, A0, sizeof(A));
      __enzyme_autodiff((void *)call_symv, enzyme_runtime_activity,
                        enzyme_const, lay, enzyme_const, uplo, enzyme_const, n,
                        enzyme_const, 1.5, enzyme_dup, A, A, enzyme_const, n,
                        enzyme_dup, x, dx, enzyme_const, 1, enzyme_const, 0.5,
                        enzyme_dup, y, dy, enzyme_const, 1);
      for (int i = 0; i < 9; i++)
        assert(A[i] == A0[i]);
      double dx_exp[3] = {0, 0, 0};
      double dy0[3] = {1.0, -2.0, 0.5};
      cblas_dsymv(lay, uplo, n, 1.5, A0, n, dy0, 1, 0.0, dx_exp, 1);
      for (int i = 0; i < 3; i++) {
        assert(fabs(dx[i] - dx_exp[i]) < 1e-12);
        assert(fabs(dy[i] - 0.5 * dy0[i]) < 1e-12);
      }

      // 2. symm with dA == A (primal A must not be modified!).
      double B[6] = {0.4, -0.2, 0.7, 1.1, -0.6, 0.3};
      double dB[6] = {0}, C[6] = {0.1, 0.2, 0.3, 0.4, 0.5, 0.6};
      double dC[6] = {1.0, -0.5, 0.25, -1.5, 0.75, 2.0};
      double dC0[6];
      memcpy(dC0, dC, sizeof(dC));
      memcpy(A, A0, sizeof(A));
      __enzyme_autodiff(
          (void *)call_symm, enzyme_runtime_activity, enzyme_const, lay,
          enzyme_const, CblasLeft, enzyme_const, uplo, enzyme_const, 3,
          enzyme_const, 2, enzyme_const, 2.0, enzyme_dup, A, A, enzyme_const, 3,
          enzyme_dup, B, dB, enzyme_const, lay == CblasColMajor ? 3 : 2,
          enzyme_const, 0.25, enzyme_dup, C, dC, enzyme_const,
          lay == CblasColMajor ? 3 : 2);
      for (int i = 0; i < 9; i++)
        assert(A[i] == A0[i]);
      double dB_exp[6] = {0};
      cblas_dsymm(lay, CblasLeft, uplo, 3, 2, 2.0, A0, 3, dC0,
                  lay == CblasColMajor ? 3 : 2, 0.0, dB_exp,
                  lay == CblasColMajor ? 3 : 2);
      for (int i = 0; i < 6; i++) {
        assert(fabs(dB[i] - dB_exp[i]) < 1e-12);
        assert(fabs(dC[i] - 0.25 * dC0[i]) < 1e-12);
      }
    }
  }
}

static void test_cblas_byval_scalar_ra(void) {
  // 1. cblas_daxpy with active alpha and runtime-inactive vs active y.
  double x[3] = {1.5, -2.0, 0.5};
  double y[3] = {3.0, 4.0, -1.0};
  double dy[3] = {0.5, -1.5, 2.0};
  double dalpha_inact = __enzyme_autodiff_d(
      (void *)call_axpy, enzyme_runtime_activity, enzyme_const, 3, enzyme_out,
      2.5, enzyme_const, x, enzyme_const, 1, enzyme_dup, y, y, enzyme_const, 1);
  assert(dalpha_inact == 0.0);
  double dalpha_act =
      __enzyme_autodiff_d((void *)call_axpy, enzyme_runtime_activity,
                          enzyme_const, 3, enzyme_out, 2.5, enzyme_const, x,
                          enzyme_const, 1, enzyme_dup, y, dy, enzyme_const, 1);
  double exp_axpy = cblas_ddot(3, x, 1, dy, 1);
  assert(fabs(dalpha_act - exp_axpy) < 1e-12);

  // 2. cblas_dgemv with active alpha & beta and runtime-inactive vs active y.
  double A[6] = {1.0, 2.0, -1.0, 0.5, 3.0, -0.5};
  double gx[2] = {0.7, -1.2};
  double gy0[3] = {2.0, -0.5, 1.5}, gy[3], gdy[3] = {0.4, 1.2, -0.8};
  memcpy(gy, gy0, sizeof(gy));
  DoublePair p_inact = __enzyme_autodiff_dd(
      (void *)call_gemv, enzyme_runtime_activity, enzyme_const, CblasColMajor,
      enzyme_const, CblasNoTrans, enzyme_const, 3, enzyme_const, 2, enzyme_out,
      1.5, enzyme_const, A, enzyme_const, 3, enzyme_const, gx, enzyme_const, 1,
      enzyme_out, 0.75, enzyme_dup, gy, gy, enzyme_const, 1);
  assert(p_inact.a == 0.0 && p_inact.b == 0.0);
  memcpy(gy, gy0, sizeof(gy));
  double gdy_copy[3];
  memcpy(gdy_copy, gdy, sizeof(gdy));
  DoublePair p_act = __enzyme_autodiff_dd(
      (void *)call_gemv, enzyme_runtime_activity, enzyme_const, CblasColMajor,
      enzyme_const, CblasNoTrans, enzyme_const, 3, enzyme_const, 2, enzyme_out,
      1.5, enzyme_const, A, enzyme_const, 3, enzyme_const, gx, enzyme_const, 1,
      enzyme_out, 0.75, enzyme_dup, gy, gdy_copy, enzyme_const, 1);
  double Ax[3] = {0};
  cblas_dgemv(CblasColMajor, CblasNoTrans, 3, 2, 1.0, A, 3, gx, 1, 0.0, Ax, 1);
  assert(fabs(p_act.a - cblas_ddot(3, Ax, 1, gdy, 1)) < 1e-12);
  assert(fabs(p_act.b - cblas_ddot(3, gy0, 1, gdy, 1)) < 1e-12);

  // 3. cblas_dgemm with active alpha & beta and runtime-inactive vs active C.
  double MA[4] = {1.0, -0.5, 2.0, 0.25}, MB[4] = {0.5, 1.5, -1.0, 2.0};
  double MC0[4] = {1.0, 2.0, 3.0, 4.0}, MC[4];
  double MdC[4] = {0.2, -0.4, 0.6, -0.8}, MdC_copy[4];
  memcpy(MC, MC0, sizeof(MC));
  DoublePair g_inact = __enzyme_autodiff_dd(
      (void *)call_gemm, enzyme_runtime_activity, enzyme_const, CblasColMajor,
      enzyme_const, CblasNoTrans, enzyme_const, CblasNoTrans, enzyme_const, 2,
      enzyme_const, 2, enzyme_const, 2, enzyme_out, 1.25, enzyme_const, MA,
      enzyme_const, 2, enzyme_const, MB, enzyme_const, 2, enzyme_out, 0.5,
      enzyme_dup, MC, MC, enzyme_const, 2);
  assert(g_inact.a == 0.0 && g_inact.b == 0.0);
  memcpy(MC, MC0, sizeof(MC));
  memcpy(MdC_copy, MdC, sizeof(MdC));
  DoublePair g_act = __enzyme_autodiff_dd(
      (void *)call_gemm, enzyme_runtime_activity, enzyme_const, CblasColMajor,
      enzyme_const, CblasNoTrans, enzyme_const, CblasNoTrans, enzyme_const, 2,
      enzyme_const, 2, enzyme_const, 2, enzyme_out, 1.25, enzyme_const, MA,
      enzyme_const, 2, enzyme_const, MB, enzyme_const, 2, enzyme_out, 0.5,
      enzyme_dup, MC, MdC_copy, enzyme_const, 2);
  double AB[4] = {0};
  cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, 2, 2, 2, 1.0, MA, 2,
              MB, 2, 0.0, AB, 2);
  assert(fabs(g_act.a - cblas_ddot(4, AB, 1, MdC, 1)) < 1e-12);
  assert(fabs(g_act.b - cblas_ddot(4, MC0, 1, MdC, 1)) < 1e-12);
}

static void test_batched_ra(void) {
  // 1. Batched width-2 cblas_daxpy: test all 16 per-lane activity bitmasks!
  for (int mask = 0; mask < 16; mask++) {
    int x0_act = (mask >> 0) & 1;
    int x1_act = (mask >> 1) & 1;
    int y0_act = (mask >> 2) & 1;
    int y1_act = (mask >> 3) & 1;
    double x0[3] = {1.0, -2.0, 3.0}, x[3];
    double y0[3] = {0.5, 1.5, -0.5}, y[3];
    double dx0[3] = {0.1, 0.2, 0.3}, dx1[3] = {-0.4, 0.5, -0.6};
    double dy0[3] = {2.0, -1.0, 0.5}, dy1[3] = {-1.5, 3.0, 2.5};
    memcpy(x, x0, sizeof(x));
    memcpy(y, y0, sizeof(y));
    double alpha = 1.75;
    __enzyme_autodiff((void *)call_axpy, enzyme_width, 2,
                      enzyme_runtime_activity, enzyme_const, 3, enzyme_const,
                      alpha, enzyme_dup, x, x0_act ? dx0 : x, x1_act ? dx1 : x,
                      enzyme_const, 1, enzyme_dup, y, y0_act ? dy0 : y,
                      y1_act ? dy1 : y, enzyme_const, 1);
    // Primal x untouched, primal y equals y0 + alpha * x0.
    for (int i = 0; i < 3; i++) {
      assert(x[i] == x0[i]);
      assert(fabs(y[i] - (y0[i] + alpha * x0[i])) < 1e-12);
    }
    double dx0_init[3] = {0.1, 0.2, 0.3}, dx1_init[3] = {-0.4, 0.5, -0.6};
    for (int i = 0; i < 3; i++) {
      double exp0 = dx0_init[i] + ((x0_act && y0_act) ? alpha * dy0[i] : 0.0);
      double exp1 = dx1_init[i] + ((x1_act && y1_act) ? alpha * dy1[i] : 0.0);
      assert(fabs(dx0[i] - exp0) < 1e-12);
      assert(fabs(dx1[i] - exp1) < 1e-12);
    }
  }

  // 2. Batched width-2 cblas_dgemv: lane 0 has inactive A & inactive y, lane 1
  // active; and mixed lane 0 inactive A / active x vs lane 1 active A /
  // inactive x.
  {
    double A0[6] = {1.0, 2.0, -1.0, 0.5, 3.0, -0.5}, A[6];
    double x0[2] = {0.7, -1.2}, x[2];
    double y0[3] = {2.0, -0.5, 1.5}, y[3];
    double dA0[6] = {0}, dA1[6] = {0};
    double dx0[2] = {0}, dx1[2] = {0};
    double dy0[3] = {1.0, -0.5, 2.0}, dy1[3] = {-0.25, 1.5, 0.75};
    double dy0_init[3], dy1_init[3];
    memcpy(dy0_init, dy0, sizeof(dy0));
    memcpy(dy1_init, dy1, sizeof(dy1));
    memcpy(A, A0, sizeof(A));
    memcpy(x, x0, sizeof(x));
    memcpy(y, y0, sizeof(y));
    __enzyme_autodiff((void *)call_gemv, enzyme_width, 2,
                      enzyme_runtime_activity, enzyme_const, CblasColMajor,
                      enzyme_const, CblasNoTrans, enzyme_const, 3, enzyme_const,
                      2, enzyme_const, 1.5, enzyme_dup, A, A, dA1, enzyme_const,
                      3, enzyme_dup, x, dx0, x, enzyme_const, 1, enzyme_const,
                      0.5, enzyme_dup, y, dy0, dy1, enzyme_const, 1);
    for (int i = 0; i < 6; i++)
      assert(A[i] == A0[i]);
    for (int i = 0; i < 2; i++)
      assert(x[i] == x0[i]);
    // Lane 0: dx0 updated, dy0 scaled by 0.5.
    double dx0_exp[2] = {0};
    cblas_dgemv(CblasColMajor, CblasTrans, 3, 2, 1.5, A0, 3, dy0_init, 1, 0.0,
                dx0_exp, 1);
    for (int i = 0; i < 2; i++)
      assert(fabs(dx0[i] - dx0_exp[i]) < 1e-12);
    for (int i = 0; i < 3; i++)
      assert(fabs(dy0[i] - 0.5 * dy0_init[i]) < 1e-12);
    // Lane 1: dA1 updated, dy1 scaled by 0.5.
    double dA1_exp[6] = {0};
    cblas_dger(CblasColMajor, 3, 2, 1.5, dy1_init, 1, x0, 1, dA1_exp, 3);
    for (int i = 0; i < 6; i++)
      assert(fabs(dA1[i] - dA1_exp[i]) < 1e-12);
    for (int i = 0; i < 3; i++)
      assert(fabs(dy1[i] - 0.5 * dy1_init[i]) < 1e-12);
    (void)dA0;
    (void)dx1;
  }
}

int main(void) {
  test_cblas_seq_ra();
  test_cblas_byval_scalar_ra();
  test_batched_ra();
  printf("ALL PASSED\n");
  return 0;
}
