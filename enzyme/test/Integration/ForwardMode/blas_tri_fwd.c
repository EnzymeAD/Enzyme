// RUN: if [ %llvmver -ge 12 ]; then %clang -O0 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O1 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O3 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme -mllvm -enzyme-inline=1 | %lli - ; fi

#define ENZ_HEADERS 1
#include "../test_utils.h"
#include <math.h>
#include <stddef.h>

extern int enzyme_dup;
extern int enzyme_dupnoneed;
extern int enzyme_const;
extern int enzyme_width;

void __enzyme_fwddiff(void *, ...);
double __enzyme_fwddiff_d(void *, ...);

typedef struct {
  double r;
  double i;
} zcomplex;

static inline zcomplex zmake(double r, double i) {
  zcomplex z = {r, i};
  return z;
}
static inline zcomplex zadd(zcomplex a, zcomplex b) {
  return zmake(a.r + b.r, a.i + b.i);
}
static inline zcomplex zsub(zcomplex a, zcomplex b) {
  return zmake(a.r - b.r, a.i - b.i);
}
static inline zcomplex zmul(zcomplex a, zcomplex b) {
  return zmake(a.r * b.r - a.i * b.i, a.r * b.i + a.i * b.r);
}
static inline zcomplex zconj(zcomplex a) { return zmake(a.r, -a.i); }
static inline zcomplex zdiv(zcomplex a, zcomplex b) {
  double d = b.r * b.r + b.i * b.i;
  return zmake((a.r * b.r + a.i * b.i) / d, (a.i * b.r - a.r * b.i) / d);
}

static inline int is_char_eq(char c, char upper) {
  return c == upper || c == (char)(upper + 32);
}

// ============================================================================
// Self-contained Fortran BLAS / LAPACK reference implementations (real double)
// ============================================================================

__attribute__((noinline)) void dcopy_(const int *n_p, const double *x,
                                      const int *incx_p, double *y,
                                      const int *incy_p) {
  int n = *n_p, incx = *incx_p, incy = *incy_p;
  if (n <= 0)
    return;
  int ix = incx >= 0 ? 0 : (1 - n) * incx;
  int iy = incy >= 0 ? 0 : (1 - n) * incy;
  for (int i = 0; i < n; i++) {
    y[iy] = x[ix];
    ix += incx;
    iy += incy;
  }
}

__attribute__((noinline)) void dscal_(const int *n_p, const double *alpha_p,
                                      double *x, const int *incx_p) {
  int n = *n_p, incx = *incx_p;
  double alpha = *alpha_p;
  if (n <= 0 || incx <= 0)
    return;
  for (int i = 0; i < n; i++) {
    x[i * incx] *= alpha;
  }
}

__attribute__((noinline)) void daxpy_(const int *n_p, const double *alpha_p,
                                      const double *x, const int *incx_p,
                                      double *y, const int *incy_p) {
  int n = *n_p, incx = *incx_p, incy = *incy_p;
  double alpha = *alpha_p;
  if (n <= 0 || alpha == 0.0)
    return;
  int ix = incx >= 0 ? 0 : (1 - n) * incx;
  int iy = incy >= 0 ? 0 : (1 - n) * incy;
  for (int i = 0; i < n; i++) {
    y[iy] += alpha * x[ix];
    ix += incx;
    iy += incy;
  }
}

// Read entry (i, j) of triangular op(A) without touching unused triangle or
// unit diagonal (so NaN in ignored entries is never read).
static inline double read_tri_real(const double *A, int lda, int colMajor,
                                   int lower, int trans, int unit, int i,
                                   int j) {
  int row = trans ? j : i;
  int col = trans ? i : j;
  if (row == col)
    return unit ? 1.0 : A[colMajor ? (row + col * lda) : (row * lda + col)];
  if (lower ? (row > col) : (row < col))
    return A[colMajor ? (row + col * lda) : (row * lda + col)];
  return 0.0;
}

static void ref_dtrmv_impl(int colMajor, int lower, int trans, int unit, int n,
                           const double *A, int lda, double *x, int incx) {
  if (n <= 0)
    return;
  double *tmp = (double *)malloc(sizeof(double) * (size_t)n);
  int ix0 = incx >= 0 ? 0 : (1 - n) * incx;
  for (int i = 0; i < n; i++)
    tmp[i] = x[ix0 + i * incx];
  for (int i = 0; i < n; i++) {
    double sum = 0.0;
    for (int j = 0; j < n; j++) {
      double aij = read_tri_real(A, lda, colMajor, lower, trans, unit, i, j);
      if (aij != 0.0)
        sum += aij * tmp[j];
    }
    x[ix0 + i * incx] = sum;
  }
  free(tmp);
}

__attribute__((noinline)) void
dtrmv_(const char *uplo, const char *trans, const char *diag, const int *n,
       const double *A, const int *lda, double *x, const int *incx,
       size_t uplo_len, size_t trans_len, size_t diag_len) {
  (void)uplo_len;
  (void)trans_len;
  (void)diag_len;
  ref_dtrmv_impl(/*colMajor=*/1, is_char_eq(*uplo, 'L'),
                 !is_char_eq(*trans, 'N'), is_char_eq(*diag, 'U'), *n, A, *lda,
                 x, *incx);
}

// ============================================================================
// Self-contained Fortran BLAS / LAPACK reference implementations (complex128)
// ============================================================================

__attribute__((noinline)) void zcopy_(const int *n_p, const zcomplex *x,
                                      const int *incx_p, zcomplex *y,
                                      const int *incy_p) {
  int n = *n_p, incx = *incx_p, incy = *incy_p;
  if (n <= 0)
    return;
  int ix = incx >= 0 ? 0 : (1 - n) * incx;
  int iy = incy >= 0 ? 0 : (1 - n) * incy;
  for (int i = 0; i < n; i++) {
    y[iy] = x[ix];
    ix += incx;
    iy += incy;
  }
}

__attribute__((noinline)) void zscal_(const int *n_p, const zcomplex *alpha_p,
                                      zcomplex *x, const int *incx_p) {
  int n = *n_p, incx = *incx_p;
  zcomplex alpha = *alpha_p;
  if (n <= 0 || incx <= 0)
    return;
  for (int i = 0; i < n; i++) {
    x[i * incx] = zmul(alpha, x[i * incx]);
  }
}

__attribute__((noinline)) void zaxpy_(const int *n_p, const zcomplex *alpha_p,
                                      const zcomplex *x, const int *incx_p,
                                      zcomplex *y, const int *incy_p) {
  int n = *n_p, incx = *incx_p, incy = *incy_p;
  zcomplex alpha = *alpha_p;
  if (n <= 0 || (alpha.r == 0.0 && alpha.i == 0.0))
    return;
  int ix = incx >= 0 ? 0 : (1 - n) * incx;
  int iy = incy >= 0 ? 0 : (1 - n) * incy;
  for (int i = 0; i < n; i++) {
    y[iy] = zadd(y[iy], zmul(alpha, x[ix]));
    ix += incx;
    iy += incy;
  }
}

// transMode: 0='N', 1='T', 2='C'
static inline zcomplex read_tri_z(const zcomplex *A, int lda, int lower,
                                  int transMode, int unit, int i, int j,
                                  int *nonzero) {
  int row = transMode ? j : i;
  int col = transMode ? i : j;
  if (row == col) {
    *nonzero = 1;
    if (unit)
      return zmake(1.0, 0.0);
    zcomplex v = A[row + col * lda];
    return transMode == 2 ? zconj(v) : v;
  }
  if (lower ? (row > col) : (row < col)) {
    *nonzero = 1;
    zcomplex v = A[row + col * lda];
    return transMode == 2 ? zconj(v) : v;
  }
  *nonzero = 0;
  return zmake(0.0, 0.0);
}

static inline int decode_trans_char(char c) {
  if (is_char_eq(c, 'N'))
    return 0;
  if (is_char_eq(c, 'T'))
    return 1;
  return 2; // 'C'
}

__attribute__((noinline)) void
ztrmv_(const char *uplo, const char *trans, const char *diag, const int *n_p,
       const zcomplex *A, const int *lda_p, zcomplex *x, const int *incx_p,
       size_t uplo_len, size_t trans_len, size_t diag_len) {
  (void)uplo_len;
  (void)trans_len;
  (void)diag_len;
  int n = *n_p, lda = *lda_p, incx = *incx_p;
  if (n <= 0)
    return;
  int lower = is_char_eq(*uplo, 'L');
  int tm = decode_trans_char(*trans);
  int unit = is_char_eq(*diag, 'U');
  zcomplex *tmp = (zcomplex *)malloc(sizeof(zcomplex) * (size_t)n);
  int ix0 = incx >= 0 ? 0 : (1 - n) * incx;
  for (int i = 0; i < n; i++)
    tmp[i] = x[ix0 + i * incx];
  for (int i = 0; i < n; i++) {
    zcomplex sum = zmake(0.0, 0.0);
    for (int j = 0; j < n; j++) {
      int nz = 0;
      zcomplex aij = read_tri_z(A, lda, lower, tm, unit, i, j, &nz);
      if (nz)
        sum = zadd(sum, zmul(aij, tmp[j]));
    }
    x[ix0 + i * incx] = sum;
  }
  free(tmp);
}

// ============================================================================
// Standard i32-enum CBLAS implementations (ColMajor and RowMajor)
// ============================================================================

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
  CblasRight = 142
};

__attribute__((noinline)) void cblas_dcopy(int n, const double *x, int incx,
                                           double *y, int incy) {
  dcopy_(&n, x, &incx, y, &incy);
}

__attribute__((noinline)) void cblas_dscal(int n, double alpha, double *x,
                                           int incx) {
  dscal_(&n, &alpha, x, &incx);
}

__attribute__((noinline)) void cblas_daxpy(int n, double alpha, const double *x,
                                           int incx, double *y, int incy) {
  daxpy_(&n, &alpha, x, &incx, y, &incy);
}

__attribute__((noinline)) void cblas_dtrmv(int layout, int uplo, int trans,
                                           int diag, int n, const double *A,
                                           int lda, double *x, int incx) {
  assert(layout == CblasRowMajor || layout == CblasColMajor);
  assert(uplo == CblasUpper || uplo == CblasLower);
  assert(trans == CblasNoTrans || trans == CblasTrans ||
         trans == CblasConjTrans);
  assert(diag == CblasNonUnit || diag == CblasUnit);
  ref_dtrmv_impl(layout == CblasColMajor, uplo == CblasLower,
                 trans != CblasNoTrans, diag == CblasUnit, n, A, lda, x, incx);
}

// ============================================================================
// Analytical reference derivative helpers
// ============================================================================

static double deterministic_val(int seed) {
  int v = ((seed * 37 + 13) % 29) - 14;
  return 0.25 * (double)v + 0.13 * (double)((seed % 5) - 2);
}

static void fill_tri_real(double *M, int k, int ld, int colMajor, int lower,
                          int unit, int seed, double diagBoost, double scale) {
  for (int idx = 0; idx < ld * k; idx++)
    M[idx] = NAN;
  for (int i = 0; i < k; i++) {
    for (int j = 0; j < k; j++) {
      int pos = colMajor ? (i + j * ld) : (i * ld + j);
      if (i == j) {
        if (!unit)
          M[pos] = scale * (deterministic_val(seed + i * 7 + j * 11) +
                            (deterministic_val(seed + i) >= 0 ? diagBoost
                                                              : -diagBoost));
      } else if (lower ? (i > j) : (i < j)) {
        M[pos] = scale * deterministic_val(seed + i * 13 + j * 17);
      }
    }
  }
}

static void fill_tri_z(zcomplex *M, int k, int ld, int lower, int unit,
                       int seed, double diagBoost) {
  for (int idx = 0; idx < ld * k; idx++)
    M[idx] = zmake(NAN, NAN);
  for (int i = 0; i < k; i++) {
    for (int j = 0; j < k; j++) {
      int pos = i + j * ld;
      if (i == j) {
        if (!unit)
          M[pos] = zmake(deterministic_val(seed + i * 7) + diagBoost,
                         deterministic_val(seed + i * 11 + 3));
      } else if (lower ? (i > j) : (i < j)) {
        M[pos] = zmake(deterministic_val(seed + i * 13 + j * 17),
                       deterministic_val(seed + i * 19 + j * 23 + 5));
      }
    }
  }
}

// Strict-or-full triangle entry for dA (diagonal is 0 when unit == 1).
static inline double read_dtri_real(const double *dA, int lda, int colMajor,
                                    int lower, int trans, int unit, int i,
                                    int j) {
  int row = trans ? j : i;
  int col = trans ? i : j;
  if (row == col)
    return unit ? 0.0 : dA[colMajor ? (row + col * lda) : (row * lda + col)];
  if (lower ? (row > col) : (row < col))
    return dA[colMajor ? (row + col * lda) : (row * lda + col)];
  return 0.0;
}

static inline zcomplex read_dtri_z(const zcomplex *dA, int lda, int lower,
                                   int transMode, int unit, int i, int j,
                                   int *nonzero) {
  int row = transMode ? j : i;
  int col = transMode ? i : j;
  if (row == col) {
    if (unit) {
      *nonzero = 0;
      return zmake(0.0, 0.0);
    }
    *nonzero = 1;
    zcomplex v = dA[row + col * lda];
    return transMode == 2 ? zconj(v) : v;
  }
  if (lower ? (row > col) : (row < col)) {
    *nonzero = 1;
    zcomplex v = dA[row + col * lda];
    return transMode == 2 ? zconj(v) : v;
  }
  *nonzero = 0;
  return zmake(0.0, 0.0);
}

static void expected_trmv_fwd(int colMajor, int lower, int trans, int unit,
                              int n, const double *A, const double *dA, int lda,
                              const double *x0, const double *dx0, int incx,
                              double *x_exp, double *dx_exp) {
  int absinc = incx >= 0 ? incx : -incx;
  int len = n > 0 ? (1 + (n - 1) * absinc) : 0;
  for (int idx = 0; idx < len; idx++) {
    x_exp[idx] = x0[idx];
    dx_exp[idx] = dx0[idx];
  }
  if (n <= 0)
    return;
  int ix0 = incx >= 0 ? 0 : (1 - n) * incx;
  for (int i = 0; i < n; i++) {
    double s = 0.0, ds = 0.0;
    for (int j = 0; j < n; j++) {
      double aij = read_tri_real(A, lda, colMajor, lower, trans, unit, i, j);
      double daij =
          dA ? read_dtri_real(dA, lda, colMajor, lower, trans, unit, i, j)
             : 0.0;
      double xj = x0[ix0 + j * incx];
      double dxj = dx0[ix0 + j * incx];
      s += aij * xj;
      ds += aij * dxj + daij * xj;
    }
    x_exp[ix0 + i * incx] = s;
    dx_exp[ix0 + i * incx] = ds;
  }
}

// ============================================================================
// Wrapper functions differentiated by Enzyme
// ============================================================================

static void call_dtrmv_f(int uplo_i, int trans_i, int diag_i, int n, double *A,
                         int lda, double *x, int incx) {
  char uplo = (char)uplo_i, trans = (char)trans_i, diag = (char)diag_i;
  dtrmv_(&uplo, &trans, &diag, &n, A, &lda, x, &incx, 1, 1, 1);
}

static void call_ztrmv_f(int uplo_i, int trans_i, int diag_i, int n,
                         zcomplex *A, int lda, zcomplex *x, int incx) {
  char uplo = (char)uplo_i, trans = (char)trans_i, diag = (char)diag_i;
  ztrmv_(&uplo, &trans, &diag, &n, A, &lda, x, &incx, 1, 1, 1);
}

static void call_cblas_dtrmv_f(int layout, int uplo, int trans, int diag, int n,
                               double *A, int lda, double *x, int incx) {
  cblas_dtrmv(layout, uplo, trans, diag, n, A, lda, x, incx);
}

static double local_trmv_sum(int uplo_i, int trans_i, int diag_i, double *A) {
  char uplo = (char)uplo_i, trans = (char)trans_i, diag = (char)diag_i;
  int n = 3, lda = 3, incx = 1;
  double x[3] = {1.5, -2.25, 3.75};
  dtrmv_(&uplo, &trans, &diag, &n, A, &lda, x, &incx, 1, 1, 1);
  return x[0] * 2.0 + x[1] * 3.0 + x[2] * 5.0;
}

// ============================================================================
// Test suites
// ============================================================================

static void test_fortran_dtrmv(void) {
  const char uplos[] = {'U', 'L'};
  const char transs[] = {'N', 'T', 'C'};
  const char diags[] = {'N', 'U'};
  const int incs[] = {1, 2, -1, -2};
  const double sentinel = -777.5;

  for (int iu = 0; iu < 2; iu++)
    for (int it = 0; it < 3; it++)
      for (int id = 0; id < 2; id++)
        for (int ii = 0; ii < 4; ii++) {
          char uplo = uplos[iu], trans = transs[it], diag = diags[id];
          int incx = incs[ii];
          int lower = (uplo == 'L');
          int tr = (trans != 'N');
          int unit = (diag == 'U');

          int n = 4, lda = 6;
          int absinc = incx > 0 ? incx : -incx;
          int xlen = 1 + (n - 1) * absinc;
          double A[36], dA[36];
          double x0[16], dx0[16], x[16], dx[16], x_exp[16], dx_exp[16];

          fill_tri_real(A, n, lda, 1, lower, unit, 11 + iu * 3 + it * 5 + id,
                        2.0, 1.0);
          fill_tri_real(dA, n, lda, 1, lower, unit, 101 + iu * 7 + it * 9 + id,
                        0.5, 1.0);
          for (int k = 0; k < xlen; k++) {
            x0[k] = sentinel;
            dx0[k] = sentinel;
          }
          int ix0 = incx >= 0 ? 0 : (1 - n) * incx;
          for (int i = 0; i < n; i++) {
            x0[ix0 + i * incx] = deterministic_val(200 + i * 11 + ii);
            dx0[ix0 + i * incx] = deterministic_val(300 + i * 13 + ii);
          }

          // Active A + x
          memcpy(x, x0, sizeof(double) * (size_t)xlen);
          memcpy(dx, dx0, sizeof(double) * (size_t)xlen);
          expected_trmv_fwd(1, lower, tr, unit, n, A, dA, lda, x0, dx0, incx,
                            x_exp, dx_exp);
          __enzyme_fwddiff((void *)call_dtrmv_f, enzyme_const, uplo,
                           enzyme_const, trans, enzyme_const, diag,
                           enzyme_const, n, enzyme_dup, A, dA, enzyme_const,
                           lda, enzyme_dup, x, dx, enzyme_const, incx);
          for (int k = 0; k < xlen; k++) {
            APPROX_EQ(x[k], x_exp[k], 1e-11);
            APPROX_EQ(dx[k], dx_exp[k], 1e-11);
          }

          // Active x only (const A)
          memcpy(x, x0, sizeof(double) * (size_t)xlen);
          memcpy(dx, dx0, sizeof(double) * (size_t)xlen);
          expected_trmv_fwd(1, lower, tr, unit, n, A, NULL, lda, x0, dx0, incx,
                            x_exp, dx_exp);
          __enzyme_fwddiff((void *)call_dtrmv_f, enzyme_const, uplo,
                           enzyme_const, trans, enzyme_const, diag,
                           enzyme_const, n, enzyme_const, A, enzyme_const, lda,
                           enzyme_dup, x, dx, enzyme_const, incx);
          for (int k = 0; k < xlen; k++) {
            APPROX_EQ(x[k], x_exp[k], 1e-11);
            APPROX_EQ(dx[k], dx_exp[k], 1e-11);
          }

          // Const x (active A): primal runs, dx untouched
          memcpy(x, x0, sizeof(double) * (size_t)xlen);
          __enzyme_fwddiff((void *)call_dtrmv_f, enzyme_const, uplo,
                           enzyme_const, trans, enzyme_const, diag,
                           enzyme_const, n, enzyme_dup, A, dA, enzyme_const,
                           lda, enzyme_const, x, enzyme_const, incx);
          for (int k = 0; k < xlen; k++)
            APPROX_EQ(x[k], x_exp[k], 1e-11);
        }

  // Edge sizes n = 0 and n = 1 (both diag='N' and diag='U')
  for (int n = 0; n <= 1; n++)
    for (int id = 0; id < 2; id++) {
      char diag = diags[id];
      int unit = (diag == 'U');
      double A[4] = {NAN, NAN, NAN, NAN}, dA[4] = {NAN, NAN, NAN, NAN};
      if (n == 1 && !unit) {
        A[0] = 2.5;
        dA[0] = -0.75;
      }
      double x0[2] = {3.25, sentinel}, dx0[2] = {-1.5, sentinel};
      double x[2] = {3.25, sentinel}, dx[2] = {-1.5, sentinel};
      double x_exp[2] = {3.25, sentinel}, dx_exp[2] = {-1.5, sentinel};
      expected_trmv_fwd(1, 0, 0, unit, n, A, dA, 1, x0, dx0, 1, x_exp, dx_exp);
      __enzyme_fwddiff((void *)call_dtrmv_f, enzyme_const, 'U', enzyme_const,
                       'N', enzyme_const, diag, enzyme_const, n, enzyme_dup, A,
                       dA, enzyme_const, 1, enzyme_dup, x, dx, enzyme_const, 1);
      APPROX_EQ(x[0], x_exp[0], 1e-12);
      APPROX_EQ(dx[0], dx_exp[0], 1e-12);
      APPROX_EQ(x[1], sentinel, 1e-12);
      APPROX_EQ(dx[1], sentinel, 1e-12);
    }

  // Large dtrmv_ with a negative increment
  {
    int n = 40, lda = 42, incx = -2;
    int xlen = 1 + (n - 1) * 2;
    double *A = (double *)malloc(sizeof(double) * (size_t)(lda * n));
    double *dA = (double *)malloc(sizeof(double) * (size_t)(lda * n));
    double *x0 = (double *)malloc(sizeof(double) * (size_t)xlen);
    double *dx0 = (double *)malloc(sizeof(double) * (size_t)xlen);
    double *x = (double *)malloc(sizeof(double) * (size_t)xlen);
    double *dx = (double *)malloc(sizeof(double) * (size_t)xlen);
    double *x_exp = (double *)malloc(sizeof(double) * (size_t)xlen);
    double *dx_exp = (double *)malloc(sizeof(double) * (size_t)xlen);
    fill_tri_real(A, n, lda, 1, 0, 1, 13, 2.0, 0.25);
    fill_tri_real(dA, n, lda, 1, 0, 1, 29, 0.5, 0.25);
    for (int k = 0; k < xlen; k++) {
      x0[k] = sentinel;
      dx0[k] = sentinel;
    }
    int ix0 = (1 - n) * incx;
    for (int i = 0; i < n; i++) {
      x0[ix0 + i * incx] = deterministic_val(10 + i * 3);
      dx0[ix0 + i * incx] = deterministic_val(50 + i * 7);
    }
    memcpy(x, x0, sizeof(double) * (size_t)xlen);
    memcpy(dx, dx0, sizeof(double) * (size_t)xlen);
    expected_trmv_fwd(1, 0, 1, 1, n, A, dA, lda, x0, dx0, incx, x_exp, dx_exp);
    __enzyme_fwddiff((void *)call_dtrmv_f, enzyme_const, 'U', enzyme_const, 'T',
                     enzyme_const, 'U', enzyme_const, n, enzyme_dup, A, dA,
                     enzyme_const, lda, enzyme_dup, x, dx, enzyme_const, incx);
    for (int k = 0; k < xlen; k++) {
      APPROX_EQ(x[k], x_exp[k], 1e-9);
      APPROX_EQ(dx[k], dx_exp[k], 1e-9);
    }
    free(A);
    free(dA);
    free(x0);
    free(dx0);
    free(x);
    free(dx);
    free(x_exp);
    free(dx_exp);
  }
}

static void test_fortran_complex_trmv(void) {
  const char uplos[] = {'U', 'L'};
  const char transs[] = {'N', 'T', 'C'};
  const char diags[] = {'N', 'U'};

  for (int iu = 0; iu < 2; iu++)
    for (int it = 0; it < 3; it++)
      for (int id = 0; id < 2; id++) {
        char uplo = uplos[iu], trans = transs[it], diag = diags[id];
        int lower = (uplo == 'L'), tm = decode_trans_char(trans),
            unit = (diag == 'U');
        int n = 3, lda = 4, incx = -2;
        zcomplex A[16], dA[16];
        fill_tri_z(A, n, lda, lower, unit, 41 + iu * 3 + it * 5 + id, 4.0);
        fill_tri_z(dA, n, lda, lower, unit, 83 + iu * 7 + it * 9 + id, 0.5);

        zcomplex x0[5], dx0[5], x[5], dx[5];
        for (int k = 0; k < 5; k++) {
          x0[k] = zmake(deterministic_val(10 + k * 3),
                        deterministic_val(20 + k * 5));
          dx0[k] = zmake(deterministic_val(30 + k * 7),
                         deterministic_val(40 + k * 11));
        }
        memcpy(x, x0, sizeof(x));
        memcpy(dx, dx0, sizeof(dx));
        __enzyme_fwddiff((void *)call_ztrmv_f, enzyme_const, uplo, enzyme_const,
                         trans, enzyme_const, diag, enzyme_const, n, enzyme_dup,
                         A, dA, enzyme_const, lda, enzyme_dup, x, dx,
                         enzyme_const, incx);
        int ix0 = (1 - n) * incx;
        for (int i = 0; i < n; i++) {
          zcomplex s = zmake(0, 0), ds = zmake(0, 0);
          for (int j = 0; j < n; j++) {
            int nz = 0, dnz = 0;
            zcomplex aij = read_tri_z(A, lda, lower, tm, unit, i, j, &nz);
            zcomplex daij = read_dtri_z(dA, lda, lower, tm, unit, i, j, &dnz);
            zcomplex xj = x0[ix0 + j * incx];
            zcomplex dxj = dx0[ix0 + j * incx];
            if (nz) {
              s = zadd(s, zmul(aij, xj));
              ds = zadd(ds, zmul(aij, dxj));
            }
            if (dnz)
              ds = zadd(ds, zmul(daij, xj));
          }
          APPROX_EQ(x[ix0 + i * incx].r, s.r, 1e-10);
          APPROX_EQ(x[ix0 + i * incx].i, s.i, 1e-10);
          APPROX_EQ(dx[ix0 + i * incx].r, ds.r, 1e-10);
          APPROX_EQ(dx[ix0 + i * incx].i, ds.i, 1e-10);
        }
      }
}

static void test_cblas_trmv(void) {
  const int layouts[] = {CblasColMajor, CblasRowMajor};
  const int uplos[] = {CblasUpper, CblasLower};
  const int transs[] = {CblasNoTrans, CblasTrans};
  const int diags[] = {CblasNonUnit, CblasUnit};
  const double sentinel = -444.5;

  for (int il = 0; il < 2; il++) {
    int layout = layouts[il];
    int colMajor = (layout == CblasColMajor);
    for (int iu = 0; iu < 2; iu++)
      for (int it = 0; it < 2; it++)
        for (int id = 0; id < 2; id++) {
          int uplo = uplos[iu], trans = transs[it], diag = diags[id];
          int lower = (uplo == CblasLower), tr = (trans != CblasNoTrans),
              unit = (diag == CblasUnit);
          int n = 4, lda = 6;
          double A[36], dA[36];
          fill_tri_real(A, n, lda, colMajor, lower, unit, 23 + il * 5 + iu, 4.0,
                        1.0);
          fill_tri_real(dA, n, lda, colMajor, lower, unit, 73 + il * 7 + it,
                        0.5, 1.0);

          int incx = -2, xlen = 7;
          double x0[8], dx0[8], x[8], dx[8], x_exp[8], dx_exp[8];
          for (int k = 0; k < xlen; k++) {
            x0[k] = sentinel;
            dx0[k] = sentinel;
          }
          for (int i = 0; i < n; i++) {
            x0[6 - 2 * i] = deterministic_val(50 + i * 7);
            dx0[6 - 2 * i] = deterministic_val(80 + i * 11);
          }
          memcpy(x, x0, sizeof(double) * (size_t)xlen);
          memcpy(dx, dx0, sizeof(double) * (size_t)xlen);
          expected_trmv_fwd(colMajor, lower, tr, unit, n, A, dA, lda, x0, dx0,
                            incx, x_exp, dx_exp);
          __enzyme_fwddiff((void *)call_cblas_dtrmv_f, enzyme_const, layout,
                           enzyme_const, uplo, enzyme_const, trans,
                           enzyme_const, diag, enzyme_const, n, enzyme_dup, A,
                           dA, enzyme_const, lda, enzyme_dup, x, dx,
                           enzyme_const, incx);
          for (int k = 0; k < xlen; k++) {
            APPROX_EQ(x[k], x_exp[k], 1e-10);
            APPROX_EQ(dx[k], dx_exp[k], 1e-10);
          }
        }
  }
}

static void test_local_and_vector_trmv(void) {
  const double eps = 1e-6;
  const char diags[] = {'N', 'U'};
  for (int id = 0; id < 2; id++) {
    char diag = diags[id];
    int unit = (diag == 'U');

    // x is a local buffer, and only the derivative of the result is needed
    double A[9], dA[9], Ap[9], Am[9];
    fill_tri_real(A, 3, 3, 1, 0, unit, 17 + id, 3.0, 1.0);
    fill_tri_real(dA, 3, 3, 1, 0, unit, 43 + id, 0.5, 1.0);
    for (int i = 0; i < 9; i++) {
      Ap[i] = isnan(A[i]) ? NAN : (A[i] + eps * dA[i]);
      Am[i] = isnan(A[i]) ? NAN : (A[i] - eps * dA[i]);
    }
    double fd_trmv = (local_trmv_sum('U', 'T', diag, Ap) -
                      local_trmv_sum('U', 'T', diag, Am)) /
                     (2.0 * eps);
    double ad_trmv = __enzyme_fwddiff_d((void *)local_trmv_sum, enzyme_const,
                                        'U', enzyme_const, 'T', enzyme_const,
                                        diag, enzyme_dup, A, dA);
    APPROX_EQ(ad_trmv, fd_trmv, 1e-7);

    // Width-3 vector forward mode for dtrmv_ (incx = -2)
    {
      int n = 4, lda = 5, incx = -2, xlen = 7;
      double Av[20], dAv[3][20], x0[7], dx0[3][7], x[7], dx[3][7];
      double x_exp[7], dx_exp[3][7];
      fill_tri_real(Av, n, lda, 1, 0, unit, 13 + id, 2.0, 1.0);
      for (int k = 0; k < xlen; k++)
        x0[k] = deterministic_val(40 + k);
      for (int w = 0; w < 3; w++) {
        fill_tri_real(dAv[w], n, lda, 1, 0, unit, 60 + w * 17 + id, 0.5, 1.0);
        for (int k = 0; k < xlen; k++)
          dx0[w][k] = deterministic_val(90 + w * 13 + k);
        memcpy(dx[w], dx0[w], sizeof(dx[w]));
        expected_trmv_fwd(1, 0, 0, unit, n, Av, dAv[w], lda, x0, dx0[w], incx,
                          x_exp, dx_exp[w]);
      }
      memcpy(x, x0, sizeof(x));
      __enzyme_fwddiff((void *)call_dtrmv_f, enzyme_width, 3, enzyme_const, 'U',
                       enzyme_const, 'N', enzyme_const, diag, enzyme_const, n,
                       enzyme_dup, Av, dAv[0], dAv[1], dAv[2], enzyme_const,
                       lda, enzyme_dup, x, dx[0], dx[1], dx[2], enzyme_const,
                       incx);
      for (int k = 0; k < xlen; k++) {
        APPROX_EQ(x[k], x_exp[k], 1e-10);
        for (int w = 0; w < 3; w++)
          APPROX_EQ(dx[w][k], dx_exp[w][k], 1e-10);
      }
    }
  }
}

int main(void) {
  test_fortran_dtrmv();
  test_fortran_complex_trmv();
  test_cblas_trmv();
  test_local_and_vector_trmv();
  printf("ALL PASSED\n");
  return 0;
}
