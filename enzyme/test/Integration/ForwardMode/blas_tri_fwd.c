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

static void ref_dtrmm_impl(int colMajor, int left, int lower, int trans,
                           int unit, int m, int n, double alpha,
                           const double *A, int lda, double *B, int ldb) {
  if (m <= 0 || n <= 0)
    return;
  if (alpha == 0.0) {
    for (int i = 0; i < m; i++)
      for (int j = 0; j < n; j++)
        B[colMajor ? (i + j * ldb) : (i * ldb + j)] = 0.0;
    return;
  }
  double *tmp = (double *)malloc(sizeof(double) * (size_t)(m * n));
  for (int i = 0; i < m; i++)
    for (int j = 0; j < n; j++)
      tmp[i + j * m] = B[colMajor ? (i + j * ldb) : (i * ldb + j)];
  for (int i = 0; i < m; i++) {
    for (int j = 0; j < n; j++) {
      double sum = 0.0;
      if (left) {
        for (int k = 0; k < m; k++) {
          double aik =
              read_tri_real(A, lda, colMajor, lower, trans, unit, i, k);
          if (aik != 0.0)
            sum += aik * tmp[k + j * m];
        }
      } else {
        for (int k = 0; k < n; k++) {
          double akj =
              read_tri_real(A, lda, colMajor, lower, trans, unit, k, j);
          if (akj != 0.0)
            sum += tmp[i + k * m] * akj;
        }
      }
      B[colMajor ? (i + j * ldb) : (i * ldb + j)] = alpha * sum;
    }
  }
  free(tmp);
}

static void ref_dtrtrs_impl(int colMajor, int lower, int trans, int unit, int n,
                            int nrhs, const double *A, int lda, double *B,
                            int ldb) {
  if (n <= 0 || nrhs <= 0)
    return;
  // op(A) is lower-triangular iff (lower != trans)
  int opLower = (lower != trans);
  for (int rhs = 0; rhs < nrhs; rhs++) {
    if (opLower) {
      for (int i = 0; i < n; i++) {
        double sum = B[colMajor ? (i + rhs * ldb) : (i * ldb + rhs)];
        for (int k = 0; k < i; k++) {
          double aik =
              read_tri_real(A, lda, colMajor, lower, trans, unit, i, k);
          sum -= aik * B[colMajor ? (k + rhs * ldb) : (k * ldb + rhs)];
        }
        double diag = read_tri_real(A, lda, colMajor, lower, trans, unit, i, i);
        B[colMajor ? (i + rhs * ldb) : (i * ldb + rhs)] = sum / diag;
      }
    } else {
      for (int i = n - 1; i >= 0; i--) {
        double sum = B[colMajor ? (i + rhs * ldb) : (i * ldb + rhs)];
        for (int k = i + 1; k < n; k++) {
          double aik =
              read_tri_real(A, lda, colMajor, lower, trans, unit, i, k);
          sum -= aik * B[colMajor ? (k + rhs * ldb) : (k * ldb + rhs)];
        }
        double diag = read_tri_real(A, lda, colMajor, lower, trans, unit, i, i);
        B[colMajor ? (i + rhs * ldb) : (i * ldb + rhs)] = sum / diag;
      }
    }
  }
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

__attribute__((noinline)) void
dtrmm_(const char *side, const char *uplo, const char *trans, const char *diag,
       const int *m, const int *n, const double *alpha, const double *A,
       const int *lda, double *B, const int *ldb, size_t side_len,
       size_t uplo_len, size_t trans_len, size_t diag_len) {
  (void)side_len;
  (void)uplo_len;
  (void)trans_len;
  (void)diag_len;
  ref_dtrmm_impl(/*colMajor=*/1, is_char_eq(*side, 'L'), is_char_eq(*uplo, 'L'),
                 !is_char_eq(*trans, 'N'), is_char_eq(*diag, 'U'), *m, *n,
                 *alpha, A, *lda, B, *ldb);
}

static void ref_dtrsm_impl(int colMajor, int left, int lower, int trans,
                           int unit, int m, int n, double alpha,
                           const double *A, int lda, double *B, int ldb) {
  if (m <= 0 || n <= 0)
    return;
  if (alpha == 0.0) {
    for (int i = 0; i < m; i++)
      for (int j = 0; j < n; j++)
        B[colMajor ? (i + j * ldb) : (i * ldb + j)] = 0.0;
    return;
  }
  for (int i = 0; i < m; i++)
    for (int j = 0; j < n; j++)
      B[colMajor ? (i + j * ldb) : (i * ldb + j)] *= alpha;
  int opLower = (lower != trans);
  if (left) {
    for (int j = 0; j < n; j++) {
      if (opLower) {
        for (int i = 0; i < m; i++) {
          double sum = B[colMajor ? (i + j * ldb) : (i * ldb + j)];
          for (int k = 0; k < i; k++) {
            double aik =
                read_tri_real(A, lda, colMajor, lower, trans, unit, i, k);
            sum -= aik * B[colMajor ? (k + j * ldb) : (k * ldb + j)];
          }
          double diag =
              read_tri_real(A, lda, colMajor, lower, trans, unit, i, i);
          B[colMajor ? (i + j * ldb) : (i * ldb + j)] = sum / diag;
        }
      } else {
        for (int i = m - 1; i >= 0; i--) {
          double sum = B[colMajor ? (i + j * ldb) : (i * ldb + j)];
          for (int k = i + 1; k < m; k++) {
            double aik =
                read_tri_real(A, lda, colMajor, lower, trans, unit, i, k);
            sum -= aik * B[colMajor ? (k + j * ldb) : (k * ldb + j)];
          }
          double diag =
              read_tri_real(A, lda, colMajor, lower, trans, unit, i, i);
          B[colMajor ? (i + j * ldb) : (i * ldb + j)] = sum / diag;
        }
      }
    }
  } else {
    for (int i = 0; i < m; i++) {
      if (opLower) {
        for (int j = n - 1; j >= 0; j--) {
          double sum = B[colMajor ? (i + j * ldb) : (i * ldb + j)];
          for (int k = j + 1; k < n; k++) {
            double akj =
                read_tri_real(A, lda, colMajor, lower, trans, unit, k, j);
            sum -= B[colMajor ? (i + k * ldb) : (i * ldb + k)] * akj;
          }
          double diag =
              read_tri_real(A, lda, colMajor, lower, trans, unit, j, j);
          B[colMajor ? (i + j * ldb) : (i * ldb + j)] = sum / diag;
        }
      } else {
        for (int j = 0; j < n; j++) {
          double sum = B[colMajor ? (i + j * ldb) : (i * ldb + j)];
          for (int k = 0; k < j; k++) {
            double akj =
                read_tri_real(A, lda, colMajor, lower, trans, unit, k, j);
            sum -= B[colMajor ? (i + k * ldb) : (i * ldb + k)] * akj;
          }
          double diag =
              read_tri_real(A, lda, colMajor, lower, trans, unit, j, j);
          B[colMajor ? (i + j * ldb) : (i * ldb + j)] = sum / diag;
        }
      }
    }
  }
}

__attribute__((noinline)) void
dtrsm_(const char *side, const char *uplo, const char *trans, const char *diag,
       const int *m, const int *n, const double *alpha, const double *A,
       const int *lda, double *B, const int *ldb, size_t side_len,
       size_t uplo_len, size_t trans_len, size_t diag_len) {
  (void)side_len;
  (void)uplo_len;
  (void)trans_len;
  (void)diag_len;
  ref_dtrsm_impl(/*colMajor=*/1, is_char_eq(*side, 'L'), is_char_eq(*uplo, 'L'),
                 !is_char_eq(*trans, 'N'), is_char_eq(*diag, 'U'), *m, *n,
                 *alpha, A, *lda, B, *ldb);
}

__attribute__((noinline)) void
dtrsv_(const char *uplo, const char *trans, const char *diag, const int *n,
       const double *A, const int *lda, double *x, const int *incx,
       size_t uplo_len, size_t trans_len, size_t diag_len) {
  (void)uplo_len;
  (void)trans_len;
  (void)diag_len;
  if (*n <= 0)
    return;
  double *v = (double *)malloc((size_t)(*n) * sizeof(double));
  for (int i = 0; i < *n; i++)
    v[i] = x[i * (*incx)];
  ref_dtrsm_impl(/*colMajor=*/1, /*left=*/1, is_char_eq(*uplo, 'L'),
                 !is_char_eq(*trans, 'N'), is_char_eq(*diag, 'U'), *n, 1, 1.0,
                 A, *lda, v, *n);
  for (int i = 0; i < *n; i++)
    x[i * (*incx)] = v[i];
  free(v);
}

__attribute__((noinline)) void
dtrtrs_(const char *uplo, const char *trans, const char *diag, const int *n,
        const int *nrhs, const double *A, const int *lda, double *B,
        const int *ldb, int *info, size_t uplo_len, size_t trans_len,
        size_t diag_len) {
  (void)uplo_len;
  (void)trans_len;
  (void)diag_len;
  *info = 0;
  ref_dtrtrs_impl(/*colMajor=*/1, is_char_eq(*uplo, 'L'),
                  !is_char_eq(*trans, 'N'), is_char_eq(*diag, 'U'), *n, *nrhs,
                  A, *lda, B, *ldb);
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

__attribute__((noinline)) void
ztrmm_(const char *side, const char *uplo, const char *trans, const char *diag,
       const int *m_p, const int *n_p, const zcomplex *alpha_p,
       const zcomplex *A, const int *lda_p, zcomplex *B, const int *ldb_p,
       size_t side_len, size_t uplo_len, size_t trans_len, size_t diag_len) {
  (void)side_len;
  (void)uplo_len;
  (void)trans_len;
  (void)diag_len;
  int m = *m_p, n = *n_p, lda = *lda_p, ldb = *ldb_p;
  if (m <= 0 || n <= 0)
    return;
  int left = is_char_eq(*side, 'L');
  int lower = is_char_eq(*uplo, 'L');
  int tm = decode_trans_char(*trans);
  int unit = is_char_eq(*diag, 'U');
  zcomplex alpha = *alpha_p;
  zcomplex *tmp = (zcomplex *)malloc(sizeof(zcomplex) * (size_t)(m * n));
  for (int i = 0; i < m; i++)
    for (int j = 0; j < n; j++)
      tmp[i + j * m] = B[i + j * ldb];
  for (int i = 0; i < m; i++) {
    for (int j = 0; j < n; j++) {
      zcomplex sum = zmake(0.0, 0.0);
      if (left) {
        for (int k = 0; k < m; k++) {
          int nz = 0;
          zcomplex aik = read_tri_z(A, lda, lower, tm, unit, i, k, &nz);
          if (nz)
            sum = zadd(sum, zmul(aik, tmp[k + j * m]));
        }
      } else {
        for (int k = 0; k < n; k++) {
          int nz = 0;
          zcomplex akj = read_tri_z(A, lda, lower, tm, unit, k, j, &nz);
          if (nz)
            sum = zadd(sum, zmul(tmp[i + k * m], akj));
        }
      }
      B[i + j * ldb] = zmul(alpha, sum);
    }
  }
  free(tmp);
}

__attribute__((noinline)) void
ztrsm_(const char *side, const char *uplo, const char *trans, const char *diag,
       const int *m_p, const int *n_p, const zcomplex *alpha_p,
       const zcomplex *A, const int *lda_p, zcomplex *B, const int *ldb_p,
       size_t side_len, size_t uplo_len, size_t trans_len, size_t diag_len) {
  (void)side_len;
  (void)uplo_len;
  (void)trans_len;
  (void)diag_len;
  int m = *m_p, n = *n_p, lda = *lda_p, ldb = *ldb_p;
  if (m <= 0 || n <= 0)
    return;
  int left = is_char_eq(*side, 'L');
  int lower = is_char_eq(*uplo, 'L');
  int tm = decode_trans_char(*trans);
  int unit = is_char_eq(*diag, 'U');
  zcomplex alpha = *alpha_p;
  if (alpha.r == 0.0 && alpha.i == 0.0) {
    for (int i = 0; i < m; i++)
      for (int j = 0; j < n; j++)
        B[i + j * ldb] = zmake(0.0, 0.0);
    return;
  }
  for (int i = 0; i < m; i++)
    for (int j = 0; j < n; j++)
      B[i + j * ldb] = zmul(alpha, B[i + j * ldb]);
  int opLower = (lower != (tm != 0));
  if (left) {
    for (int j = 0; j < n; j++) {
      if (opLower) {
        for (int i = 0; i < m; i++) {
          zcomplex sum = B[i + j * ldb];
          for (int k = 0; k < i; k++) {
            int nz = 0;
            zcomplex aik = read_tri_z(A, lda, lower, tm, unit, i, k, &nz);
            if (nz)
              sum = zsub(sum, zmul(aik, B[k + j * ldb]));
          }
          int nz = 0;
          zcomplex d = read_tri_z(A, lda, lower, tm, unit, i, i, &nz);
          B[i + j * ldb] = zdiv(sum, d);
        }
      } else {
        for (int i = m - 1; i >= 0; i--) {
          zcomplex sum = B[i + j * ldb];
          for (int k = i + 1; k < m; k++) {
            int nz = 0;
            zcomplex aik = read_tri_z(A, lda, lower, tm, unit, i, k, &nz);
            if (nz)
              sum = zsub(sum, zmul(aik, B[k + j * ldb]));
          }
          int nz = 0;
          zcomplex d = read_tri_z(A, lda, lower, tm, unit, i, i, &nz);
          B[i + j * ldb] = zdiv(sum, d);
        }
      }
    }
  } else {
    for (int i = 0; i < m; i++) {
      if (opLower) {
        for (int j = n - 1; j >= 0; j--) {
          zcomplex sum = B[i + j * ldb];
          for (int k = j + 1; k < n; k++) {
            int nz = 0;
            zcomplex akj = read_tri_z(A, lda, lower, tm, unit, k, j, &nz);
            if (nz)
              sum = zsub(sum, zmul(B[i + k * ldb], akj));
          }
          int nz = 0;
          zcomplex d = read_tri_z(A, lda, lower, tm, unit, j, j, &nz);
          B[i + j * ldb] = zdiv(sum, d);
        }
      } else {
        for (int j = 0; j < n; j++) {
          zcomplex sum = B[i + j * ldb];
          for (int k = 0; k < j; k++) {
            int nz = 0;
            zcomplex akj = read_tri_z(A, lda, lower, tm, unit, k, j, &nz);
            if (nz)
              sum = zsub(sum, zmul(B[i + k * ldb], akj));
          }
          int nz = 0;
          zcomplex d = read_tri_z(A, lda, lower, tm, unit, j, j, &nz);
          B[i + j * ldb] = zdiv(sum, d);
        }
      }
    }
  }
}

__attribute__((noinline)) void
ztrtrs_(const char *uplo, const char *trans, const char *diag, const int *n_p,
        const int *nrhs_p, const zcomplex *A, const int *lda_p, zcomplex *B,
        const int *ldb_p, int *info, size_t uplo_len, size_t trans_len,
        size_t diag_len) {
  (void)uplo_len;
  (void)trans_len;
  (void)diag_len;
  *info = 0;
  int n = *n_p, nrhs = *nrhs_p, lda = *lda_p, ldb = *ldb_p;
  if (n <= 0 || nrhs <= 0)
    return;
  int lower = is_char_eq(*uplo, 'L');
  int tm = decode_trans_char(*trans);
  int unit = is_char_eq(*diag, 'U');
  int opLower = (lower != (tm != 0));
  for (int rhs = 0; rhs < nrhs; rhs++) {
    if (opLower) {
      for (int i = 0; i < n; i++) {
        zcomplex sum = B[i + rhs * ldb];
        for (int k = 0; k < i; k++) {
          int nz = 0;
          zcomplex aik = read_tri_z(A, lda, lower, tm, unit, i, k, &nz);
          if (nz)
            sum = zsub(sum, zmul(aik, B[k + rhs * ldb]));
        }
        int nz = 0;
        zcomplex d = read_tri_z(A, lda, lower, tm, unit, i, i, &nz);
        B[i + rhs * ldb] = zdiv(sum, d);
      }
    } else {
      for (int i = n - 1; i >= 0; i--) {
        zcomplex sum = B[i + rhs * ldb];
        for (int k = i + 1; k < n; k++) {
          int nz = 0;
          zcomplex aik = read_tri_z(A, lda, lower, tm, unit, i, k, &nz);
          if (nz)
            sum = zsub(sum, zmul(aik, B[k + rhs * ldb]));
        }
        int nz = 0;
        zcomplex d = read_tri_z(A, lda, lower, tm, unit, i, i, &nz);
        B[i + rhs * ldb] = zdiv(sum, d);
      }
    }
  }
}

__attribute__((noinline)) void
ztrsv_(const char *uplo, const char *trans, const char *diag, const int *n_p,
       const zcomplex *A, const int *lda_p, zcomplex *x, const int *incx_p,
       size_t uplo_len, size_t trans_len, size_t diag_len) {
  int n = *n_p, incx = *incx_p, nrhs = 1, info = 0;
  if (n <= 0)
    return;
  zcomplex *v = (zcomplex *)malloc((size_t)n * sizeof(zcomplex));
  for (int i = 0; i < n; i++)
    v[i] = x[i * incx];
  ztrtrs_(uplo, trans, diag, n_p, &nrhs, A, lda_p, v, n_p, &info, uplo_len,
          trans_len, diag_len);
  for (int i = 0; i < n; i++)
    x[i * incx] = v[i];
  free(v);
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

__attribute__((noinline)) void cblas_dtrmm(int layout, int side, int uplo,
                                           int trans, int diag, int m, int n,
                                           double alpha, const double *A,
                                           int lda, double *B, int ldb) {
  assert(layout == CblasRowMajor || layout == CblasColMajor);
  assert(side == CblasLeft || side == CblasRight);
  assert(uplo == CblasUpper || uplo == CblasLower);
  assert(trans == CblasNoTrans || trans == CblasTrans ||
         trans == CblasConjTrans);
  assert(diag == CblasNonUnit || diag == CblasUnit);
  ref_dtrmm_impl(layout == CblasColMajor, side == CblasLeft, uplo == CblasLower,
                 trans != CblasNoTrans, diag == CblasUnit, m, n, alpha, A, lda,
                 B, ldb);
}

__attribute__((noinline)) void cblas_dtrsm(int layout, int side, int uplo,
                                           int trans, int diag, int m, int n,
                                           double alpha, const double *A,
                                           int lda, double *B, int ldb) {
  assert(layout == CblasRowMajor || layout == CblasColMajor);
  assert(side == CblasLeft || side == CblasRight);
  assert(uplo == CblasUpper || uplo == CblasLower);
  assert(trans == CblasNoTrans || trans == CblasTrans ||
         trans == CblasConjTrans);
  assert(diag == CblasNonUnit || diag == CblasUnit);
  ref_dtrsm_impl(layout == CblasColMajor, side == CblasLeft, uplo == CblasLower,
                 trans != CblasNoTrans, diag == CblasUnit, m, n, alpha, A, lda,
                 B, ldb);
}

__attribute__((noinline)) void cblas_dtrsv(int layout, int uplo, int trans,
                                           int diag, int n, const double *A,
                                           int lda, double *x, int incx) {
  assert(layout == CblasRowMajor || layout == CblasColMajor);
  assert(uplo == CblasUpper || uplo == CblasLower);
  assert(trans == CblasNoTrans || trans == CblasTrans ||
         trans == CblasConjTrans);
  assert(diag == CblasNonUnit || diag == CblasUnit);
  if (n <= 0)
    return;
  int cm = (layout == CblasColMajor);
  double *v = (double *)malloc((size_t)n * sizeof(double));
  for (int i = 0; i < n; i++)
    v[i] = x[i * incx];
  ref_dtrsm_impl(cm, /*left=*/1, uplo == CblasLower, trans != CblasNoTrans,
                 diag == CblasUnit, n, 1, 1.0, A, lda, v, cm ? n : 1);
  for (int i = 0; i < n; i++)
    x[i * incx] = v[i];
  free(v);
}

__attribute__((noinline)) void cblas_dtrtrs(int layout, int uplo, int trans,
                                            int diag, int n, int nrhs,
                                            const double *A, int lda, double *B,
                                            int ldb, int *info) {
  assert(layout == CblasRowMajor || layout == CblasColMajor);
  assert(uplo == CblasUpper || uplo == CblasLower);
  assert(trans == CblasNoTrans || trans == CblasTrans ||
         trans == CblasConjTrans);
  assert(diag == CblasNonUnit || diag == CblasUnit);
  *info = 0;
  ref_dtrtrs_impl(layout == CblasColMajor, uplo == CblasLower,
                  trans != CblasNoTrans, diag == CblasUnit, n, nrhs, A, lda, B,
                  ldb);
}

// ============================================================================
// Mock cuBLAS v2 and CUDA runtime implementations (with allocation tracking)
// ============================================================================

enum {
  CUBLAS_OP_N = 0,
  CUBLAS_OP_T = 1,
  CUBLAS_OP_C = 2,
  CUBLAS_FILL_MODE_LOWER = 0,
  CUBLAS_FILL_MODE_UPPER = 1,
  CUBLAS_DIAG_NON_UNIT = 0,
  CUBLAS_DIAG_UNIT = 1,
  CUBLAS_SIDE_LEFT = 0,
  CUBLAS_SIDE_RIGHT = 1
};

volatile int g_cuda_alloc_count = 0;
volatile int g_cuda_live_allocs = 0;

__attribute__((noinline)) int cudaMalloc(void **devPtr, size_t size) {
  *devPtr = malloc(size ? size : 1);
  assert(*devPtr != NULL);
  g_cuda_alloc_count++;
  g_cuda_live_allocs++;
  return 0;
}

__attribute__((noinline)) int cudaFree(void *devPtr) {
  if (devPtr) {
    free(devPtr);
    g_cuda_live_allocs--;
  }
  return 0;
}

__attribute__((noinline)) int cublasDcopy_v2(void *handle, int n,
                                             const double *x, int incx,
                                             double *y, int incy) {
  (void)handle;
  dcopy_(&n, x, &incx, y, &incy);
  return 0;
}

__attribute__((noinline)) int cublasDaxpy_v2(void *handle, int n,
                                             const double *alpha,
                                             const double *x, int incx,
                                             double *y, int incy) {
  (void)handle;
  daxpy_(&n, alpha, x, &incx, y, &incy);
  return 0;
}

__attribute__((noinline)) int cublasDgeam(void *handle, int transa, int transb,
                                          int m, int n, const double *alpha_p,
                                          const double *A, int lda,
                                          const double *beta_p, const double *B,
                                          int ldb, double *C, int ldc) {
  (void)handle;
  assert(transa == CUBLAS_OP_N || transa == CUBLAS_OP_T ||
         transa == CUBLAS_OP_C);
  assert(transb == CUBLAS_OP_N || transb == CUBLAS_OP_T ||
         transb == CUBLAS_OP_C);
  if (m <= 0 || n <= 0)
    return 0;
  double alpha = *alpha_p;
  double beta = *beta_p;
  // cuBLAS documents that A (B) need not be a valid input if alpha (beta) is
  // zero. The derivative rules rely on this to clear a matrix that may hold
  // NaNs, so a matrix whose scalar is zero is not read here either.
  double *tmp = (double *)malloc(sizeof(double) * (size_t)(m * n));
  for (int i = 0; i < m; i++) {
    for (int j = 0; j < n; j++) {
      double val = 0.0;
      if (alpha != 0.0) {
        double aij = (transa == CUBLAS_OP_N) ? A[i + j * lda] : A[j + i * lda];
        val += alpha * aij;
      }
      if (beta != 0.0) {
        double bij = (transb == CUBLAS_OP_N) ? B[i + j * ldb] : B[j + i * ldb];
        val += beta * bij;
      }
      tmp[i + j * m] = val;
    }
  }
  for (int i = 0; i < m; i++)
    for (int j = 0; j < n; j++)
      C[i + j * ldc] = tmp[i + j * m];
  free(tmp);
  return 0;
}

__attribute__((noinline)) int cublasDtrmv_v2(void *handle, int uplo, int trans,
                                             int diag, int n, const double *A,
                                             int lda, double *x, int incx) {
  (void)handle;
  assert(uplo == CUBLAS_FILL_MODE_LOWER || uplo == CUBLAS_FILL_MODE_UPPER);
  assert(trans == CUBLAS_OP_N || trans == CUBLAS_OP_T || trans == CUBLAS_OP_C);
  assert(diag == CUBLAS_DIAG_NON_UNIT || diag == CUBLAS_DIAG_UNIT);
  ref_dtrmv_impl(/*colMajor=*/1, uplo == CUBLAS_FILL_MODE_LOWER,
                 trans != CUBLAS_OP_N, diag == CUBLAS_DIAG_UNIT, n, A, lda, x,
                 incx);
  return 0;
}

__attribute__((noinline)) int
cublasDtrmm_v2(void *handle, int side, int uplo, int trans, int diag, int m,
               int n, const double *alpha_p, const double *A, int lda,
               const double *B, int ldb, double *C, int ldc) {
  (void)handle;
  assert(side == CUBLAS_SIDE_LEFT || side == CUBLAS_SIDE_RIGHT);
  assert(uplo == CUBLAS_FILL_MODE_LOWER || uplo == CUBLAS_FILL_MODE_UPPER);
  assert(trans == CUBLAS_OP_N || trans == CUBLAS_OP_T || trans == CUBLAS_OP_C);
  assert(diag == CUBLAS_DIAG_NON_UNIT || diag == CUBLAS_DIAG_UNIT);
  if (m <= 0 || n <= 0)
    return 0;
  double alpha = *alpha_p;
  if (alpha == 0.0) {
    for (int i = 0; i < m; i++)
      for (int j = 0; j < n; j++)
        C[i + j * ldc] = 0.0;
    return 0;
  }
  int left = (side == CUBLAS_SIDE_LEFT);
  int lower = (uplo == CUBLAS_FILL_MODE_LOWER);
  int tr = (trans != CUBLAS_OP_N);
  int unit = (diag == CUBLAS_DIAG_UNIT);
  double *tmp = (double *)malloc(sizeof(double) * (size_t)(m * n));
  for (int i = 0; i < m; i++)
    for (int j = 0; j < n; j++)
      tmp[i + j * m] = B[i + j * ldb];
  for (int i = 0; i < m; i++) {
    for (int j = 0; j < n; j++) {
      double sum = 0.0;
      if (left) {
        for (int k = 0; k < m; k++) {
          double aik = read_tri_real(A, lda, 1, lower, tr, unit, i, k);
          if (aik != 0.0)
            sum += aik * tmp[k + j * m];
        }
      } else {
        for (int k = 0; k < n; k++) {
          double akj = read_tri_real(A, lda, 1, lower, tr, unit, k, j);
          if (akj != 0.0)
            sum += tmp[i + k * m] * akj;
        }
      }
      C[i + j * ldc] = alpha * sum;
    }
  }
  free(tmp);
  return 0;
}

__attribute__((noinline)) int cublasDtrsm_v2(void *handle, int side, int uplo,
                                             int trans, int diag, int m, int n,
                                             const double *alpha_p,
                                             const double *A, int lda,
                                             double *B, int ldb) {
  (void)handle;
  assert(side == CUBLAS_SIDE_LEFT || side == CUBLAS_SIDE_RIGHT);
  assert(uplo == CUBLAS_FILL_MODE_LOWER || uplo == CUBLAS_FILL_MODE_UPPER);
  assert(trans == CUBLAS_OP_N || trans == CUBLAS_OP_T || trans == CUBLAS_OP_C);
  assert(diag == CUBLAS_DIAG_NON_UNIT || diag == CUBLAS_DIAG_UNIT);
  ref_dtrsm_impl(/*colMajor=*/1, side == CUBLAS_SIDE_LEFT,
                 uplo == CUBLAS_FILL_MODE_LOWER, trans != CUBLAS_OP_N,
                 diag == CUBLAS_DIAG_UNIT, m, n, *alpha_p, A, lda, B, ldb);
  return 0;
}

__attribute__((noinline)) int cublasDtrsv_v2(void *handle, int uplo, int trans,
                                             int diag, int n, const double *A,
                                             int lda, double *x, int incx) {
  (void)handle;
  assert(uplo == CUBLAS_FILL_MODE_LOWER || uplo == CUBLAS_FILL_MODE_UPPER);
  assert(trans == CUBLAS_OP_N || trans == CUBLAS_OP_T || trans == CUBLAS_OP_C);
  assert(diag == CUBLAS_DIAG_NON_UNIT || diag == CUBLAS_DIAG_UNIT);
  if (n <= 0)
    return 0;
  double *v = (double *)malloc((size_t)n * sizeof(double));
  for (int i = 0; i < n; i++)
    v[i] = x[i * incx];
  ref_dtrsm_impl(/*colMajor=*/1, /*left=*/1, uplo == CUBLAS_FILL_MODE_LOWER,
                 trans != CUBLAS_OP_N, diag == CUBLAS_DIAG_UNIT, n, 1, 1.0, A,
                 lda, v, n);
  for (int i = 0; i < n; i++)
    x[i * incx] = v[i];
  free(v);
  return 0;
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

static void fill_rect_real(double *M, int m, int n, int ld, int colMajor,
                           int seed, double sentinel) {
  int outer = colMajor ? n : m;
  for (int idx = 0; idx < ld * outer; idx++)
    M[idx] = sentinel;
  for (int i = 0; i < m; i++)
    for (int j = 0; j < n; j++)
      M[colMajor ? (i + j * ld) : (i * ld + j)] =
          deterministic_val(seed + i * 19 + j * 23);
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

static void fill_rect_z(zcomplex *M, int m, int n, int ld, int seed) {
  for (int idx = 0; idx < ld * n; idx++)
    M[idx] = zmake(-999.0, 999.0);
  for (int i = 0; i < m; i++)
    for (int j = 0; j < n; j++)
      M[i + j * ld] = zmake(deterministic_val(seed + i * 19 + j * 23),
                            deterministic_val(seed + i * 29 + j * 31 + 7));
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

static void expected_trmm_fwd(int colMajor, int left, int lower, int trans,
                              int unit, int m, int n, double alpha,
                              double dalpha, const double *A, const double *dA,
                              int lda, const double *B0, const double *dB0,
                              int ldb, double *B_exp, double *dB_exp) {
  int outer = colMajor ? n : m;
  for (int idx = 0; idx < ldb * outer; idx++) {
    B_exp[idx] = B0[idx];
    dB_exp[idx] = dB0[idx];
  }
  if (m <= 0 || n <= 0)
    return;
  for (int i = 0; i < m; i++) {
    for (int j = 0; j < n; j++) {
      double s = 0.0, ds_ab = 0.0, ds_da = 0.0;
      if (left) {
        for (int k = 0; k < m; k++) {
          double aik =
              read_tri_real(A, lda, colMajor, lower, trans, unit, i, k);
          double daik =
              dA ? read_dtri_real(dA, lda, colMajor, lower, trans, unit, i, k)
                 : 0.0;
          double bkj = B0[colMajor ? (k + j * ldb) : (k * ldb + j)];
          double dbkj = dB0[colMajor ? (k + j * ldb) : (k * ldb + j)];
          s += aik * bkj;
          ds_ab += aik * dbkj;
          ds_da += daik * bkj;
        }
      } else {
        for (int k = 0; k < n; k++) {
          double akj =
              read_tri_real(A, lda, colMajor, lower, trans, unit, k, j);
          double dakj =
              dA ? read_dtri_real(dA, lda, colMajor, lower, trans, unit, k, j)
                 : 0.0;
          double bik = B0[colMajor ? (i + k * ldb) : (i * ldb + k)];
          double dbik = dB0[colMajor ? (i + k * ldb) : (i * ldb + k)];
          s += bik * akj;
          ds_ab += dbik * akj;
          ds_da += bik * dakj;
        }
      }
      int pos = colMajor ? (i + j * ldb) : (i * ldb + j);
      B_exp[pos] = alpha * s;
      dB_exp[pos] = dalpha * s + alpha * (ds_ab + ds_da);
    }
  }
}

static void expected_trsm_fwd(int colMajor, int left, int lower, int trans,
                              int unit, int m, int n, double alpha,
                              double dalpha, const double *A, const double *dA,
                              int lda, const double *B0, const double *dB0,
                              int ldb, double *B_exp, double *dB_exp) {
  int outer = colMajor ? n : m;
  for (int idx = 0; idx < ldb * outer; idx++) {
    B_exp[idx] = B0[idx];
    dB_exp[idx] = dB0[idx];
  }
  if (m <= 0 || n <= 0)
    return;
  ref_dtrsm_impl(colMajor, left, lower, trans, unit, m, n, alpha, A, lda, B_exp,
                 ldb);
  for (int i = 0; i < m; i++) {
    for (int j = 0; j < n; j++) {
      double sub = 0.0;
      if (dA) {
        if (left) {
          for (int k = 0; k < m; k++) {
            double daik =
                read_dtri_real(dA, lda, colMajor, lower, trans, unit, i, k);
            if (daik != 0.0)
              sub += daik * B_exp[colMajor ? (k + j * ldb) : (k * ldb + j)];
          }
        } else {
          for (int k = 0; k < n; k++) {
            double dakj =
                read_dtri_real(dA, lda, colMajor, lower, trans, unit, k, j);
            if (dakj != 0.0)
              sub += B_exp[colMajor ? (i + k * ldb) : (i * ldb + k)] * dakj;
          }
        }
      }
      int pos = colMajor ? (i + j * ldb) : (i * ldb + j);
      dB_exp[pos] = alpha * dB0[pos] + dalpha * B0[pos] - sub;
    }
  }
  ref_dtrsm_impl(colMajor, left, lower, trans, unit, m, n, 1.0, A, lda, dB_exp,
                 ldb);
}

static void expected_trtrs_fwd(int colMajor, int lower, int trans, int unit,
                               int n, int nrhs, const double *A,
                               const double *dA, int lda, const double *B0,
                               const double *dB0, int ldb, double *B_exp,
                               double *dB_exp) {
  int outer = colMajor ? nrhs : n;
  for (int idx = 0; idx < ldb * outer; idx++) {
    B_exp[idx] = B0[idx];
    dB_exp[idx] = dB0[idx];
  }
  if (n <= 0 || nrhs <= 0)
    return;
  ref_dtrtrs_impl(colMajor, lower, trans, unit, n, nrhs, A, lda, B_exp, ldb);
  // rhs_d = dB0 - op(tri(dA)) * B_exp
  for (int i = 0; i < n; i++) {
    for (int j = 0; j < nrhs; j++) {
      double sub = 0.0;
      if (dA) {
        for (int k = 0; k < n; k++) {
          double daik =
              read_dtri_real(dA, lda, colMajor, lower, trans, unit, i, k);
          if (daik != 0.0)
            sub += daik * B_exp[colMajor ? (k + j * ldb) : (k * ldb + j)];
        }
      }
      int pos = colMajor ? (i + j * ldb) : (i * ldb + j);
      dB_exp[pos] = dB0[pos] - sub;
    }
  }
  ref_dtrtrs_impl(colMajor, lower, trans, unit, n, nrhs, A, lda, dB_exp, ldb);
}

// ============================================================================
// Wrapper functions differentiated by Enzyme
// ============================================================================

static void call_dtrmv_f(int uplo_i, int trans_i, int diag_i, int n, double *A,
                         int lda, double *x, int incx) {
  char uplo = (char)uplo_i, trans = (char)trans_i, diag = (char)diag_i;
  dtrmv_(&uplo, &trans, &diag, &n, A, &lda, x, &incx, 1, 1, 1);
}

static void call_dtrmm_f(int side_i, int uplo_i, int trans_i, int diag_i, int m,
                         int n, double *alpha, double *A, int lda, double *B,
                         int ldb) {
  char side = (char)side_i, uplo = (char)uplo_i, trans = (char)trans_i,
       diag = (char)diag_i;
  dtrmm_(&side, &uplo, &trans, &diag, &m, &n, alpha, A, &lda, B, &ldb, 1, 1, 1,
         1);
}

static void call_dtrsm_f(int side_i, int uplo_i, int trans_i, int diag_i, int m,
                         int n, double *alpha, double *A, int lda, double *B,
                         int ldb) {
  char side = (char)side_i, uplo = (char)uplo_i, trans = (char)trans_i,
       diag = (char)diag_i;
  dtrsm_(&side, &uplo, &trans, &diag, &m, &n, alpha, A, &lda, B, &ldb, 1, 1, 1,
         1);
}

static void call_dtrtrs_f(int uplo_i, int trans_i, int diag_i, int n, int nrhs,
                          double *A, int lda, double *B, int ldb) {
  char uplo = (char)uplo_i, trans = (char)trans_i, diag = (char)diag_i;
  int info = 0;
  dtrtrs_(&uplo, &trans, &diag, &n, &nrhs, A, &lda, B, &ldb, &info, 1, 1, 1);
}

static void call_ztrmv_f(int uplo_i, int trans_i, int diag_i, int n,
                         zcomplex *A, int lda, zcomplex *x, int incx) {
  char uplo = (char)uplo_i, trans = (char)trans_i, diag = (char)diag_i;
  ztrmv_(&uplo, &trans, &diag, &n, A, &lda, x, &incx, 1, 1, 1);
}

static void call_ztrmm_f(int side_i, int uplo_i, int trans_i, int diag_i, int m,
                         int n, zcomplex *alpha, zcomplex *A, int lda,
                         zcomplex *B, int ldb) {
  char side = (char)side_i, uplo = (char)uplo_i, trans = (char)trans_i,
       diag = (char)diag_i;
  ztrmm_(&side, &uplo, &trans, &diag, &m, &n, alpha, A, &lda, B, &ldb, 1, 1, 1,
         1);
}

static void call_ztrsm_f(int side_i, int uplo_i, int trans_i, int diag_i, int m,
                         int n, zcomplex *alpha, zcomplex *A, int lda,
                         zcomplex *B, int ldb) {
  char side = (char)side_i, uplo = (char)uplo_i, trans = (char)trans_i,
       diag = (char)diag_i;
  ztrsm_(&side, &uplo, &trans, &diag, &m, &n, alpha, A, &lda, B, &ldb, 1, 1, 1,
         1);
}

static void call_ztrtrs_f(int uplo_i, int trans_i, int diag_i, int n, int nrhs,
                          zcomplex *A, int lda, zcomplex *B, int ldb) {
  char uplo = (char)uplo_i, trans = (char)trans_i, diag = (char)diag_i;
  int info = 0;
  ztrtrs_(&uplo, &trans, &diag, &n, &nrhs, A, &lda, B, &ldb, &info, 1, 1, 1);
}

static void call_cblas_dtrmv_f(int layout, int uplo, int trans, int diag, int n,
                               double *A, int lda, double *x, int incx) {
  cblas_dtrmv(layout, uplo, trans, diag, n, A, lda, x, incx);
}

static void call_cblas_dtrmm_f(int layout, int side, int uplo, int trans,
                               int diag, int m, int n, double alpha, double *A,
                               int lda, double *B, int ldb) {
  cblas_dtrmm(layout, side, uplo, trans, diag, m, n, alpha, A, lda, B, ldb);
}

static void call_cblas_dtrsm_f(int layout, int side, int uplo, int trans,
                               int diag, int m, int n, double alpha, double *A,
                               int lda, double *B, int ldb) {
  cblas_dtrsm(layout, side, uplo, trans, diag, m, n, alpha, A, lda, B, ldb);
}

static void call_cblas_dtrtrs_f(int layout, int uplo, int trans, int diag,
                                int n, int nrhs, double *A, int lda, double *B,
                                int ldb) {
  int info = 0;
  cblas_dtrtrs(layout, uplo, trans, diag, n, nrhs, A, lda, B, ldb, &info);
}

static void call_cublas_dtrmm_f(void *handle, int side, int uplo, int trans,
                                int diag, int m, int n, double *alpha,
                                double *A, int lda, double *B, int ldb,
                                double *C, int ldc) {
  cublasDtrmm_v2(handle, side, uplo, trans, diag, m, n, alpha, A, lda, B, ldb,
                 C, ldc);
}

static void call_cublas_dtrmm_inplace_f(void *handle, int side, int uplo,
                                        int trans, int diag, int m, int n,
                                        double *alpha, double *A, int lda,
                                        double *B, int ldb) {
  cublasDtrmm_v2(handle, side, uplo, trans, diag, m, n, alpha, A, lda, B, ldb,
                 B, ldb);
}

static void call_cublas_dtrmv_f(void *handle, int uplo, int trans, int diag,
                                int n, double *A, int lda, double *x,
                                int incx) {
  cublasDtrmv_v2(handle, uplo, trans, diag, n, A, lda, x, incx);
}

static void call_cublas_dtrsm_f(void *handle, int side, int uplo, int trans,
                                int diag, int m, int n, double *alpha,
                                double *A, int lda, double *B, int ldb) {
  cublasDtrsm_v2(handle, side, uplo, trans, diag, m, n, alpha, A, lda, B, ldb);
}

// Functions whose in/out argument is a local buffer
static double local_trmm_sum(int side_i, int uplo_i, int trans_i, int diag_i,
                             double alpha, double *A) {
  char side = (char)side_i, uplo = (char)uplo_i, trans = (char)trans_i,
       diag = (char)diag_i;
  int m = 3, n = 3, lda = 3, ldb = 3;
  double B[9];
  for (int i = 0; i < 9; i++)
    B[i] = 0.0;
  B[0] = 1.0;
  B[4] = 1.0;
  B[8] = 1.0;
  dtrmm_(&side, &uplo, &trans, &diag, &m, &n, &alpha, A, &lda, B, &ldb, 1, 1, 1,
         1);
  double s = 0.0;
  for (int i = 0; i < 9; i++)
    s += B[i] * (double)(i + 1);
  return s;
}

static double local_trmv_sum(int uplo_i, int trans_i, int diag_i, double *A) {
  char uplo = (char)uplo_i, trans = (char)trans_i, diag = (char)diag_i;
  int n = 3, lda = 3, incx = 1;
  double x[3] = {1.5, -2.25, 3.75};
  dtrmv_(&uplo, &trans, &diag, &n, A, &lda, x, &incx, 1, 1, 1);
  return x[0] * 2.0 + x[1] * 3.0 + x[2] * 5.0;
}

static double local_trtrs_sum(int uplo_i, int trans_i, int diag_i, double *A) {
  char uplo = (char)uplo_i, trans = (char)trans_i, diag = (char)diag_i;
  int n = 3, nrhs = 2, lda = 3, ldb = 3, info = 0;
  double B[6] = {1.0, -2.0, 3.0, 0.5, 1.5, -0.75};
  dtrtrs_(&uplo, &trans, &diag, &n, &nrhs, A, &lda, B, &ldb, &info, 1, 1, 1);
  double s = 0.0;
  for (int i = 0; i < 6; i++)
    s += B[i] * (double)(i + 1);
  return s;
}

static double local_trsm_sum(int side_i, int uplo_i, int trans_i, int diag_i,
                             double alpha, double *A) {
  char side = (char)side_i, uplo = (char)uplo_i, trans = (char)trans_i,
       diag = (char)diag_i;
  int m = 3, n = 3, lda = 3, ldb = 3;
  double B[9] = {1.0, -2.0, 3.0, 0.5, 1.5, -0.75, 2.25, -1.25, 0.75};
  dtrsm_(&side, &uplo, &trans, &diag, &m, &n, &alpha, A, &lda, B, &ldb, 1, 1, 1,
         1);
  double s = 0.0;
  for (int i = 0; i < 9; i++)
    s += B[i] * (double)(i + 1);
  return s;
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
          memcpy(dx, dx0, sizeof(double) * (size_t)xlen);
          __enzyme_fwddiff((void *)call_dtrmv_f, enzyme_const, uplo,
                           enzyme_const, trans, enzyme_const, diag,
                           enzyme_const, n, enzyme_dup, A, dA, enzyme_const,
                           lda, enzyme_const, x, enzyme_const, incx);
          for (int k = 0; k < xlen; k++) {
            APPROX_EQ(x[k], x_exp[k], 1e-11);
            APPROX_EQ(dx[k], dx0[k], 1e-12);
          }
        }

  // Edge cases: n=0 and n=1 with diag='U' and diag='N'
  for (int n = 0; n <= 1; n++) {
    for (int id = 0; id < 2; id++) {
      char diag = diags[id];
      int lda = 2, incx = 1;
      double A[4] = {id ? NAN : 2.5, NAN, NAN, NAN};
      double dA[4] = {id ? NAN : 0.75, NAN, NAN, NAN};
      double x[2] = {3.0, -5.0}, dx[2] = {1.25, -9.0};
      double x0[2] = {3.0, -5.0}, dx0[2] = {1.25, -9.0};
      double x_exp[2] = {3.0, -5.0}, dx_exp[2] = {1.25, -9.0};
      if (n == 1) {
        x_exp[0] = (id ? 1.0 : A[0]) * x0[0];
        dx_exp[0] = (id ? 1.0 : A[0]) * dx0[0] + (id ? 0.0 : dA[0]) * x0[0];
      }
      __enzyme_fwddiff((void *)call_dtrmv_f, enzyme_const, 'U', enzyme_const,
                       'N', enzyme_const, diag, enzyme_const, n, enzyme_dup, A,
                       dA, enzyme_const, lda, enzyme_dup, x, dx, enzyme_const,
                       incx);
      for (int k = 0; k < 2; k++) {
        APPROX_EQ(x[k], x_exp[k], 1e-12);
        APPROX_EQ(dx[k], dx_exp[k], 1e-12);
      }
    }
  }
}

static void test_fortran_dtrmm(void) {
  const char sides[] = {'L', 'R'};
  const char uplos[] = {'U', 'L'};
  const char transs[] = {'N', 'T', 'C'};
  const char diags[] = {'N', 'U'};
  const double sentinel = -555.25;

  for (int is = 0; is < 2; is++)
    for (int iu = 0; iu < 2; iu++)
      for (int it = 0; it < 3; it++)
        for (int id = 0; id < 2; id++)
          for (int strided = 0; strided < 2; strided++) {
            char side = sides[is], uplo = uplos[iu], trans = transs[it],
                 diag = diags[id];
            int left = (side == 'L'), lower = (uplo == 'L'),
                tr = (trans != 'N'), unit = (diag == 'U');
            int m = 4, n = 3;
            int k = left ? m : n;
            int lda = strided ? (k + 2) : k;
            int ldb = strided ? (m + 3) : m;

            double A[64], dA[64], B0[64], dB0[64], B[64], dB[64], B_exp[64],
                dB_exp[64];
            fill_tri_real(A, k, lda, 1, lower, unit,
                          17 + is * 3 + iu * 5 + it * 7 + id, 2.0, 1.0);
            fill_tri_real(dA, k, lda, 1, lower, unit,
                          71 + is * 5 + iu * 7 + it * 11 + id, 0.5, 1.0);
            fill_rect_real(B0, m, n, ldb, 1, 131 + strided * 17, sentinel);
            fill_rect_real(dB0, m, n, ldb, 1, 211 + strided * 19, sentinel);

            double alpha = 1.75, dalpha = -0.625;
            size_t bbytes = sizeof(double) * (size_t)(ldb * n);

            // 1. Active A + B (const alpha)
            memcpy(B, B0, bbytes);
            memcpy(dB, dB0, bbytes);
            expected_trmm_fwd(1, left, lower, tr, unit, m, n, alpha, 0.0, A, dA,
                              lda, B0, dB0, ldb, B_exp, dB_exp);
            __enzyme_fwddiff(
                (void *)call_dtrmm_f, enzyme_const, side, enzyme_const, uplo,
                enzyme_const, trans, enzyme_const, diag, enzyme_const, m,
                enzyme_const, n, enzyme_const, &alpha, enzyme_dup, A, dA,
                enzyme_const, lda, enzyme_dup, B, dB, enzyme_const, ldb);
            for (int idx = 0; idx < ldb * n; idx++) {
              APPROX_EQ(B[idx], B_exp[idx], 1e-10);
              APPROX_EQ(dB[idx], dB_exp[idx], 1e-10);
            }

            // 2. Active alpha + A + B
            memcpy(B, B0, bbytes);
            memcpy(dB, dB0, bbytes);
            expected_trmm_fwd(1, left, lower, tr, unit, m, n, alpha, dalpha, A,
                              dA, lda, B0, dB0, ldb, B_exp, dB_exp);
            __enzyme_fwddiff(
                (void *)call_dtrmm_f, enzyme_const, side, enzyme_const, uplo,
                enzyme_const, trans, enzyme_const, diag, enzyme_const, m,
                enzyme_const, n, enzyme_dup, &alpha, &dalpha, enzyme_dup, A, dA,
                enzyme_const, lda, enzyme_dup, B, dB, enzyme_const, ldb);
            for (int idx = 0; idx < ldb * n; idx++) {
              APPROX_EQ(B[idx], B_exp[idx], 1e-10);
              APPROX_EQ(dB[idx], dB_exp[idx], 1e-10);
            }

            // 3. Active alpha + B (const A)
            memcpy(B, B0, bbytes);
            memcpy(dB, dB0, bbytes);
            expected_trmm_fwd(1, left, lower, tr, unit, m, n, alpha, dalpha, A,
                              NULL, lda, B0, dB0, ldb, B_exp, dB_exp);
            __enzyme_fwddiff(
                (void *)call_dtrmm_f, enzyme_const, side, enzyme_const, uplo,
                enzyme_const, trans, enzyme_const, diag, enzyme_const, m,
                enzyme_const, n, enzyme_dup, &alpha, &dalpha, enzyme_const, A,
                enzyme_const, lda, enzyme_dup, B, dB, enzyme_const, ldb);
            for (int idx = 0; idx < ldb * n; idx++) {
              APPROX_EQ(B[idx], B_exp[idx], 1e-10);
              APPROX_EQ(dB[idx], dB_exp[idx], 1e-10);
            }

            // 4. Active B only (const alpha, const A)
            memcpy(B, B0, bbytes);
            memcpy(dB, dB0, bbytes);
            expected_trmm_fwd(1, left, lower, tr, unit, m, n, alpha, 0.0, A,
                              NULL, lda, B0, dB0, ldb, B_exp, dB_exp);
            __enzyme_fwddiff(
                (void *)call_dtrmm_f, enzyme_const, side, enzyme_const, uplo,
                enzyme_const, trans, enzyme_const, diag, enzyme_const, m,
                enzyme_const, n, enzyme_const, &alpha, enzyme_const, A,
                enzyme_const, lda, enzyme_dup, B, dB, enzyme_const, ldb);
            for (int idx = 0; idx < ldb * n; idx++) {
              APPROX_EQ(B[idx], B_exp[idx], 1e-10);
              APPROX_EQ(dB[idx], dB_exp[idx], 1e-10);
            }

            // 5. Active alpha=0 + A + B (must not divide by alpha)
            double alpha0 = 0.0;
            memcpy(B, B0, bbytes);
            memcpy(dB, dB0, bbytes);
            expected_trmm_fwd(1, left, lower, tr, unit, m, n, alpha0, dalpha, A,
                              dA, lda, B0, dB0, ldb, B_exp, dB_exp);
            __enzyme_fwddiff(
                (void *)call_dtrmm_f, enzyme_const, side, enzyme_const, uplo,
                enzyme_const, trans, enzyme_const, diag, enzyme_const, m,
                enzyme_const, n, enzyme_dup, &alpha0, &dalpha, enzyme_dup, A,
                dA, enzyme_const, lda, enzyme_dup, B, dB, enzyme_const, ldb);
            for (int idx = 0; idx < ldb * n; idx++) {
              APPROX_EQ(B[idx], B_exp[idx], 1e-10);
              APPROX_EQ(dB[idx], dB_exp[idx], 1e-10);
            }
          }

  // Numerical stability check: unit diagonal with huge A and tiny dA (1e-12)
  {
    int m = 3, n = 2, lda = 3, ldb = 3;
    double A[9], dA[9], B0[6], dB0[6], B[6], dB[6], B_exp[6], dB_exp[6];
    fill_tri_real(A, 3, 3, 1, 0, 1, 5, 0.0, 1e4);
    fill_tri_real(dA, 3, 3, 1, 0, 1, 9, 0.0, 1e-12);
    fill_rect_real(B0, 3, 2, 3, 1, 13, 0.0);
    for (int i = 0; i < 6; i++)
      dB0[i] = 0.0;
    double alpha = 1.0;
    memcpy(B, B0, sizeof(B));
    memcpy(dB, dB0, sizeof(dB));
    expected_trmm_fwd(1, 1, 0, 0, 1, m, n, alpha, 0.0, A, dA, lda, B0, dB0, ldb,
                      B_exp, dB_exp);
    __enzyme_fwddiff((void *)call_dtrmm_f, enzyme_const, 'L', enzyme_const, 'U',
                     enzyme_const, 'N', enzyme_const, 'U', enzyme_const, m,
                     enzyme_const, n, enzyme_const, &alpha, enzyme_dup, A, dA,
                     enzyme_const, lda, enzyme_dup, B, dB, enzyme_const, ldb);
    for (int i = 0; i < 6; i++) {
      APPROX_EQ(dB[i], dB_exp[i], 1e-24);
    }
  }

  // Edge cases: m=0, n=0, m=1 (L, U), n=1 (R, U)
  {
    double alpha = 2.0, dalpha = 0.5;
    double A[1] = {NAN}, dA[1] = {NAN};
    double B[4] = {1.5, -2.5, 3.0, 4.0}, dB[4] = {0.25, 0.75, -0.5, 1.0};
    double B_save[4], dB_save[4];
    memcpy(B_save, B, sizeof(B));
    memcpy(dB_save, dB, sizeof(dB));

    // m = 0
    __enzyme_fwddiff((void *)call_dtrmm_f, enzyme_const, 'L', enzyme_const, 'U',
                     enzyme_const, 'N', enzyme_const, 'U', enzyme_const, 0,
                     enzyme_const, 2, enzyme_dup, &alpha, &dalpha, enzyme_dup,
                     A, dA, enzyme_const, 1, enzyme_dup, B, dB, enzyme_const,
                     2);
    for (int i = 0; i < 4; i++) {
      APPROX_EQ(B[i], B_save[i], 1e-12);
      APPROX_EQ(dB[i], dB_save[i], 1e-12);
    }

    // m = 1, n = 2, side='L', diag='U' -> B = alpha * B, dB = alpha*dB +
    // dalpha*B
    __enzyme_fwddiff((void *)call_dtrmm_f, enzyme_const, 'L', enzyme_const, 'U',
                     enzyme_const, 'N', enzyme_const, 'U', enzyme_const, 1,
                     enzyme_const, 2, enzyme_dup, &alpha, &dalpha, enzyme_dup,
                     A, dA, enzyme_const, 1, enzyme_dup, B, dB, enzyme_const,
                     2);
    for (int j = 0; j < 2; j++) {
      APPROX_EQ(B[j * 2], alpha * B_save[j * 2], 1e-12);
      APPROX_EQ(dB[j * 2], alpha * dB_save[j * 2] + dalpha * B_save[j * 2],
                1e-12);
      APPROX_EQ(B[1 + j * 2], B_save[1 + j * 2], 1e-12);
      APPROX_EQ(dB[1 + j * 2], dB_save[1 + j * 2], 1e-12);
    }
  }
}

static void test_fortran_dtrtrs(void) {
  const char uplos[] = {'U', 'L'};
  const char transs[] = {'N', 'T', 'C'};
  const char diags[] = {'N', 'U'};
  const int nrhss[] = {1, 3};
  const double sentinel = -333.5;

  for (int iu = 0; iu < 2; iu++)
    for (int it = 0; it < 3; it++)
      for (int id = 0; id < 2; id++)
        for (int ir = 0; ir < 2; ir++)
          for (int strided = 0; strided < 2; strided++) {
            char uplo = uplos[iu], trans = transs[it], diag = diags[id];
            int lower = (uplo == 'L'), tr = (trans != 'N'),
                unit = (diag == 'U');
            int n = 4, nrhs = nrhss[ir];
            int lda = strided ? (n + 2) : n;
            int ldb = strided ? (n + 3) : n;

            double A[64], dA[64], B0[64], dB0[64], B[64], dB[64], B_exp[64],
                dB_exp[64];
            fill_tri_real(A, n, lda, 1, lower, unit, 31 + iu * 3 + it * 5 + id,
                          4.0, 1.0);
            fill_tri_real(dA, n, lda, 1, lower, unit, 97 + iu * 7 + it * 9 + id,
                          0.5, 1.0);
            fill_rect_real(B0, n, nrhs, ldb, 1, 151 + ir * 11, sentinel);
            fill_rect_real(dB0, n, nrhs, ldb, 1, 251 + ir * 13, sentinel);

            size_t bbytes = sizeof(double) * (size_t)(ldb * nrhs);

            // Active A + B
            memcpy(B, B0, bbytes);
            memcpy(dB, dB0, bbytes);
            expected_trtrs_fwd(1, lower, tr, unit, n, nrhs, A, dA, lda, B0, dB0,
                               ldb, B_exp, dB_exp);
            __enzyme_fwddiff((void *)call_dtrtrs_f, enzyme_const, uplo,
                             enzyme_const, trans, enzyme_const, diag,
                             enzyme_const, n, enzyme_const, nrhs, enzyme_dup, A,
                             dA, enzyme_const, lda, enzyme_dup, B, dB,
                             enzyme_const, ldb);
            for (int idx = 0; idx < ldb * nrhs; idx++) {
              APPROX_EQ(B[idx], B_exp[idx], 1e-10);
              APPROX_EQ(dB[idx], dB_exp[idx], 1e-10);
            }

            // Active B only
            memcpy(B, B0, bbytes);
            memcpy(dB, dB0, bbytes);
            expected_trtrs_fwd(1, lower, tr, unit, n, nrhs, A, NULL, lda, B0,
                               dB0, ldb, B_exp, dB_exp);
            __enzyme_fwddiff((void *)call_dtrtrs_f, enzyme_const, uplo,
                             enzyme_const, trans, enzyme_const, diag,
                             enzyme_const, n, enzyme_const, nrhs, enzyme_const,
                             A, enzyme_const, lda, enzyme_dup, B, dB,
                             enzyme_const, ldb);
            for (int idx = 0; idx < ldb * nrhs; idx++) {
              APPROX_EQ(B[idx], B_exp[idx], 1e-10);
              APPROX_EQ(dB[idx], dB_exp[idx], 1e-10);
            }

            // Const B (active A)
            memcpy(B, B0, bbytes);
            memcpy(dB, dB0, bbytes);
            __enzyme_fwddiff((void *)call_dtrtrs_f, enzyme_const, uplo,
                             enzyme_const, trans, enzyme_const, diag,
                             enzyme_const, n, enzyme_const, nrhs, enzyme_dup, A,
                             dA, enzyme_const, lda, enzyme_const, B,
                             enzyme_const, ldb);
            for (int idx = 0; idx < ldb * nrhs; idx++) {
              APPROX_EQ(B[idx], B_exp[idx], 1e-10);
              APPROX_EQ(dB[idx], dB0[idx], 1e-12);
            }
          }

  // Edge case: n=1 with diag='U'
  {
    double A[1] = {NAN}, dA[1] = {NAN};
    double B[2] = {4.0, -3.0}, dB[2] = {1.5, 2.5};
    __enzyme_fwddiff((void *)call_dtrtrs_f, enzyme_const, 'U', enzyme_const,
                     'N', enzyme_const, 'U', enzyme_const, 1, enzyme_const, 2,
                     enzyme_dup, A, dA, enzyme_const, 1, enzyme_dup, B, dB,
                     enzyme_const, 1);
    APPROX_EQ(B[0], 4.0, 1e-12);
    APPROX_EQ(B[1], -3.0, 1e-12);
    APPROX_EQ(dB[0], 1.5, 1e-12);
    APPROX_EQ(dB[1], 2.5, 1e-12);
  }
}

static void test_fortran_complex(void) {
  const char sides[] = {'L', 'R'};
  const char uplos[] = {'U', 'L'};
  const char transs[] = {'N', 'T', 'C'};
  const char diags[] = {'N', 'U'};

  // Complex ztrmm_ (including trans='C', complex alpha & dalpha, unit diag NaN)
  for (int is = 0; is < 2; is++)
    for (int iu = 0; iu < 2; iu++)
      for (int it = 0; it < 3; it++)
        for (int id = 0; id < 2; id++) {
          char side = sides[is], uplo = uplos[iu], trans = transs[it],
               diag = diags[id];
          int left = (side == 'L'), lower = (uplo == 'L'),
              tm = decode_trans_char(trans), unit = (diag == 'U');
          int m = 3, n = 2, k = left ? m : n;
          int lda = k + 1, ldb = m + 1;

          zcomplex A[25], dA[25], B0[20], dB0[20], B[20], dB[20];
          fill_tri_z(A, k, lda, lower, unit, 13 + is * 3 + iu * 5 + it * 7,
                     3.0);
          fill_tri_z(dA, k, lda, lower, unit, 53 + is * 5 + iu * 7 + it * 11,
                     0.5);
          fill_rect_z(B0, m, n, ldb, 107);
          fill_rect_z(dB0, m, n, ldb, 197);
          zcomplex alpha = zmake(1.25, -0.75);
          zcomplex dalpha = zmake(-0.5, 0.875);

          memcpy(B, B0, sizeof(zcomplex) * (size_t)(ldb * n));
          memcpy(dB, dB0, sizeof(zcomplex) * (size_t)(ldb * n));

          __enzyme_fwddiff(
              (void *)call_ztrmm_f, enzyme_const, side, enzyme_const, uplo,
              enzyme_const, trans, enzyme_const, diag, enzyme_const, m,
              enzyme_const, n, enzyme_dup, &alpha, &dalpha, enzyme_dup, A, dA,
              enzyme_const, lda, enzyme_dup, B, dB, enzyme_const, ldb);

          // Compare with analytical complex derivative
          for (int i = 0; i < m; i++) {
            for (int j = 0; j < n; j++) {
              zcomplex s = zmake(0, 0), ds_ab = zmake(0, 0),
                       ds_da = zmake(0, 0);
              if (left) {
                for (int r = 0; r < m; r++) {
                  int nz = 0, dnz = 0;
                  zcomplex aik = read_tri_z(A, lda, lower, tm, unit, i, r, &nz);
                  zcomplex daik =
                      read_dtri_z(dA, lda, lower, tm, unit, i, r, &dnz);
                  if (nz) {
                    s = zadd(s, zmul(aik, B0[r + j * ldb]));
                    ds_ab = zadd(ds_ab, zmul(aik, dB0[r + j * ldb]));
                  }
                  if (dnz)
                    ds_da = zadd(ds_da, zmul(daik, B0[r + j * ldb]));
                }
              } else {
                for (int r = 0; r < n; r++) {
                  int nz = 0, dnz = 0;
                  zcomplex arj = read_tri_z(A, lda, lower, tm, unit, r, j, &nz);
                  zcomplex darj =
                      read_dtri_z(dA, lda, lower, tm, unit, r, j, &dnz);
                  if (nz) {
                    s = zadd(s, zmul(B0[i + r * ldb], arj));
                    ds_ab = zadd(ds_ab, zmul(dB0[i + r * ldb], arj));
                  }
                  if (dnz)
                    ds_da = zadd(ds_da, zmul(B0[i + r * ldb], darj));
                }
              }
              zcomplex expB = zmul(alpha, s);
              zcomplex expdB =
                  zadd(zmul(dalpha, s), zmul(alpha, zadd(ds_ab, ds_da)));
              APPROX_EQ(B[i + j * ldb].r, expB.r, 1e-10);
              APPROX_EQ(B[i + j * ldb].i, expB.i, 1e-10);
              APPROX_EQ(dB[i + j * ldb].r, expdB.r, 1e-10);
              APPROX_EQ(dB[i + j * ldb].i, expdB.i, 1e-10);
            }
          }
        }

  // Complex ztrmv_ and ztrtrs_ (all uplo x trans={'N','T','C'} x diag)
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

        // ztrmv_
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

        // ztrtrs_ (verify op(A) * dB + op(tri(dA)) * B == dB0)
        int nrhs = 2, ldb = 4;
        zcomplex B0[8], dB0[8], B[8], dB[8];
        fill_rect_z(B0, n, nrhs, ldb, 211);
        fill_rect_z(dB0, n, nrhs, ldb, 311);
        memcpy(B, B0, sizeof(B));
        memcpy(dB, dB0, sizeof(dB));
        __enzyme_fwddiff((void *)call_ztrtrs_f, enzyme_const, uplo,
                         enzyme_const, trans, enzyme_const, diag, enzyme_const,
                         n, enzyme_const, nrhs, enzyme_dup, A, dA, enzyme_const,
                         lda, enzyme_dup, B, dB, enzyme_const, ldb);
        for (int i = 0; i < n; i++) {
          for (int j = 0; j < nrhs; j++) {
            zcomplex lhs_p = zmake(0, 0), lhs_d = zmake(0, 0);
            for (int r = 0; r < n; r++) {
              int nz = 0, dnz = 0;
              zcomplex air = read_tri_z(A, lda, lower, tm, unit, i, r, &nz);
              zcomplex dair = read_dtri_z(dA, lda, lower, tm, unit, i, r, &dnz);
              if (nz) {
                lhs_p = zadd(lhs_p, zmul(air, B[r + j * ldb]));
                lhs_d = zadd(lhs_d, zmul(air, dB[r + j * ldb]));
              }
              if (dnz)
                lhs_d = zadd(lhs_d, zmul(dair, B[r + j * ldb]));
            }
            APPROX_EQ(lhs_p.r, B0[i + j * ldb].r, 1e-10);
            APPROX_EQ(lhs_p.i, B0[i + j * ldb].i, 1e-10);
            APPROX_EQ(lhs_d.r, dB0[i + j * ldb].r, 1e-10);
            APPROX_EQ(lhs_d.i, dB0[i + j * ldb].i, 1e-10);
          }
        }
      }

  // Complex ztrsm_ (all side x uplo x trans={'N','T','C'} x diag)
  for (int is = 0; is < 2; is++)
    for (int iu = 0; iu < 2; iu++)
      for (int it = 0; it < 3; it++)
        for (int id = 0; id < 2; id++) {
          char side = sides[is], uplo = uplos[iu], trans = transs[it],
               diag = diags[id];
          int left = (side == 'L'), lower = (uplo == 'L'),
              tm = decode_trans_char(trans), unit = (diag == 'U');
          int m = 3, n = 2, k = left ? m : n;
          int lda = k + 1, ldb = m + 1;
          zcomplex A[16], dA[16], B0[8], dB0[8], B[8], dB[8];
          fill_tri_z(A, k, lda, lower, unit, 37 + is * 5 + iu * 3 + it, 4.0);
          fill_tri_z(dA, k, lda, lower, unit, 97 + is * 7 + iu * 5 + id, 0.5);
          fill_rect_z(B0, m, n, ldb, 173 + is + it);
          fill_rect_z(dB0, m, n, ldb, 277 + iu + id);
          zcomplex alpha = zmake(1.25, -0.75), dalpha = zmake(-0.5, 0.25);
          memcpy(B, B0, sizeof(B));
          memcpy(dB, dB0, sizeof(dB));
          __enzyme_fwddiff(
              (void *)call_ztrsm_f, enzyme_const, side, enzyme_const, uplo,
              enzyme_const, trans, enzyme_const, diag, enzyme_const, m,
              enzyme_const, n, enzyme_dup, &alpha, &dalpha, enzyme_dup, A, dA,
              enzyme_const, lda, enzyme_dup, B, dB, enzyme_const, ldb);
          // Verify op(A) X == alpha B0 and op(A) dX + op(tri(dA)) X ==
          // alpha dB0 + dalpha B0 (and right-multiplied for side 'R').
          for (int i = 0; i < m; i++) {
            for (int j = 0; j < n; j++) {
              zcomplex lhs_p = zmake(0, 0), lhs_d = zmake(0, 0);
              if (left) {
                for (int r = 0; r < m; r++) {
                  int nz = 0, dnz = 0;
                  zcomplex air = read_tri_z(A, lda, lower, tm, unit, i, r, &nz);
                  zcomplex dair =
                      read_dtri_z(dA, lda, lower, tm, unit, i, r, &dnz);
                  if (nz) {
                    lhs_p = zadd(lhs_p, zmul(air, B[r + j * ldb]));
                    lhs_d = zadd(lhs_d, zmul(air, dB[r + j * ldb]));
                  }
                  if (dnz)
                    lhs_d = zadd(lhs_d, zmul(dair, B[r + j * ldb]));
                }
              } else {
                for (int r = 0; r < n; r++) {
                  int nz = 0, dnz = 0;
                  zcomplex arj = read_tri_z(A, lda, lower, tm, unit, r, j, &nz);
                  zcomplex darj =
                      read_dtri_z(dA, lda, lower, tm, unit, r, j, &dnz);
                  if (nz) {
                    lhs_p = zadd(lhs_p, zmul(B[i + r * ldb], arj));
                    lhs_d = zadd(lhs_d, zmul(dB[i + r * ldb], arj));
                  }
                  if (dnz)
                    lhs_d = zadd(lhs_d, zmul(B[i + r * ldb], darj));
                }
              }
              zcomplex rhs_p = zmul(alpha, B0[i + j * ldb]);
              zcomplex rhs_d = zadd(zmul(alpha, dB0[i + j * ldb]),
                                    zmul(dalpha, B0[i + j * ldb]));
              APPROX_EQ(lhs_p.r, rhs_p.r, 1e-10);
              APPROX_EQ(lhs_p.i, rhs_p.i, 1e-10);
              APPROX_EQ(lhs_d.r, rhs_d.r, 1e-10);
              APPROX_EQ(lhs_d.i, rhs_d.i, 1e-10);
            }
          }
        }
}

static void test_cblas_i32_enums(void) {
  const int layouts[] = {CblasColMajor, CblasRowMajor};
  const int sides[] = {CblasLeft, CblasRight};
  const int uplos[] = {CblasUpper, CblasLower};
  const int transs[] = {CblasNoTrans, CblasTrans};
  const int diags[] = {CblasNonUnit, CblasUnit};
  const double sentinel = -444.5;

  for (int il = 0; il < 2; il++) {
    int layout = layouts[il];
    int colMajor = (layout == CblasColMajor);

    // cblas_dtrmm
    for (int is = 0; is < 2; is++)
      for (int iu = 0; iu < 2; iu++)
        for (int it = 0; it < 2; it++)
          for (int id = 0; id < 2; id++)
            for (int strided = 0; strided < 2; strided++) {
              int side = sides[is], uplo = uplos[iu], trans = transs[it],
                  diag = diags[id];
              int left = (side == CblasLeft), lower = (uplo == CblasLower),
                  tr = (trans != CblasNoTrans), unit = (diag == CblasUnit);
              int m = 4, n = 3, k = left ? m : n;
              int lda = strided ? (k + 2) : k;
              int innerB = colMajor ? m : n;
              int outerB = colMajor ? n : m;
              int ldb = strided ? (innerB + 2) : innerB;

              double A[64], dA[64], B0[64], dB0[64], B[64], dB[64], B_exp[64],
                  dB_exp[64];
              fill_tri_real(A, k, lda, colMajor, lower, unit, 19 + il * 7 + is,
                            2.0, 1.0);
              fill_tri_real(dA, k, lda, colMajor, lower, unit, 61 + il * 9 + iu,
                            0.5, 1.0);
              fill_rect_real(B0, m, n, ldb, colMajor, 103 + strided, sentinel);
              fill_rect_real(dB0, m, n, ldb, colMajor, 203 + strided, sentinel);

              double alpha = -1.5, dalpha = 0.75;
              size_t bbytes = sizeof(double) * (size_t)(ldb * outerB);
              memcpy(B, B0, bbytes);
              memcpy(dB, dB0, bbytes);
              expected_trmm_fwd(colMajor, left, lower, tr, unit, m, n, alpha,
                                dalpha, A, dA, lda, B0, dB0, ldb, B_exp,
                                dB_exp);
              __enzyme_fwddiff((void *)call_cblas_dtrmm_f, enzyme_const, layout,
                               enzyme_const, side, enzyme_const, uplo,
                               enzyme_const, trans, enzyme_const, diag,
                               enzyme_const, m, enzyme_const, n, enzyme_dup,
                               alpha, dalpha, enzyme_dup, A, dA, enzyme_const,
                               lda, enzyme_dup, B, dB, enzyme_const, ldb);
              for (int idx = 0; idx < ldb * outerB; idx++) {
                APPROX_EQ(B[idx], B_exp[idx], 1e-10);
                APPROX_EQ(dB[idx], dB_exp[idx], 1e-10);
              }

              // cblas_dtrsm with same layout/side/uplo/trans/diag/stride
              fill_tri_real(A, k, lda, colMajor, lower, unit, 29 + il * 7 + is,
                            4.0, 1.0);
              memcpy(B, B0, bbytes);
              memcpy(dB, dB0, bbytes);
              expected_trsm_fwd(colMajor, left, lower, tr, unit, m, n, alpha,
                                dalpha, A, dA, lda, B0, dB0, ldb, B_exp,
                                dB_exp);
              __enzyme_fwddiff((void *)call_cblas_dtrsm_f, enzyme_const, layout,
                               enzyme_const, side, enzyme_const, uplo,
                               enzyme_const, trans, enzyme_const, diag,
                               enzyme_const, m, enzyme_const, n, enzyme_dup,
                               alpha, dalpha, enzyme_dup, A, dA, enzyme_const,
                               lda, enzyme_dup, B, dB, enzyme_const, ldb);
              for (int idx = 0; idx < ldb * outerB; idx++) {
                APPROX_EQ(B[idx], B_exp[idx], 1e-10);
                APPROX_EQ(dB[idx], dB_exp[idx], 1e-10);
              }
            }

    // cblas_dtrmv and cblas_dtrtrs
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

          // cblas_dtrmv with incx = -2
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

          // cblas_dtrtrs
          int nrhs = 3;
          int innerB = colMajor ? n : nrhs;
          int outerB = colMajor ? nrhs : n;
          int ldb = innerB + 2;
          double B0[64], dB0[64], B[64], dB[64], B_exp[64], dB_exp[64];
          fill_rect_real(B0, n, nrhs, ldb, colMajor, 141 + il, sentinel);
          fill_rect_real(dB0, n, nrhs, ldb, colMajor, 241 + il, sentinel);
          size_t bbytes = sizeof(double) * (size_t)(ldb * outerB);
          memcpy(B, B0, bbytes);
          memcpy(dB, dB0, bbytes);
          expected_trtrs_fwd(colMajor, lower, tr, unit, n, nrhs, A, dA, lda, B0,
                             dB0, ldb, B_exp, dB_exp);
          __enzyme_fwddiff((void *)call_cblas_dtrtrs_f, enzyme_const, layout,
                           enzyme_const, uplo, enzyme_const, trans,
                           enzyme_const, diag, enzyme_const, n, enzyme_const,
                           nrhs, enzyme_dup, A, dA, enzyme_const, lda,
                           enzyme_dup, B, dB, enzyme_const, ldb);
          for (int idx = 0; idx < ldb * outerB; idx++) {
            APPROX_EQ(B[idx], B_exp[idx], 1e-10);
            APPROX_EQ(dB[idx], dB_exp[idx], 1e-10);
          }
        }
  }
}

static void test_local_primal_preservation(void) {
  const double eps = 1e-6;
  const char diags[] = {'N', 'U'};
  for (int id = 0; id < 2; id++) {
    char diag = diags[id];
    int unit = (diag == 'U');
    double A[9], dA[9], Ap[9], Am[9];
    fill_tri_real(A, 3, 3, 1, 0, unit, 17 + id, 3.0, 1.0);
    fill_tri_real(dA, 3, 3, 1, 0, unit, 43 + id, 0.5, 1.0);
    for (int i = 0; i < 9; i++) {
      Ap[i] = isnan(A[i]) ? NAN : (A[i] + eps * dA[i]);
      Am[i] = isnan(A[i]) ? NAN : (A[i] - eps * dA[i]);
    }

    // 1. trmm with local B = I
    double alpha = 1.75, dalpha = -0.5;
    double fd_trmm_A = (local_trmm_sum('L', 'U', 'N', diag, alpha, Ap) -
                        local_trmm_sum('L', 'U', 'N', diag, alpha, Am)) /
                       (2.0 * eps);
    double ad_trmm_A =
        __enzyme_fwddiff_d((void *)local_trmm_sum, enzyme_const, 'L',
                           enzyme_const, 'U', enzyme_const, 'N', enzyme_const,
                           diag, enzyme_const, alpha, enzyme_dup, A, dA);
    APPROX_EQ(ad_trmm_A, fd_trmm_A, 1e-7);

    // 1b. trmm with local B = I, active alpha only
    double fd_trmm_alpha =
        (local_trmm_sum('R', 'U', 'T', diag, alpha + eps * dalpha, A) -
         local_trmm_sum('R', 'U', 'T', diag, alpha - eps * dalpha, A)) /
        (2.0 * eps);
    double ad_trmm_alpha =
        __enzyme_fwddiff_d((void *)local_trmm_sum, enzyme_const, 'R',
                           enzyme_const, 'U', enzyme_const, 'T', enzyme_const,
                           diag, enzyme_dup, alpha, dalpha, enzyme_const, A);
    APPROX_EQ(ad_trmm_alpha, fd_trmm_alpha, 1e-7);

    // 2. trmv with local x
    double fd_trmv = (local_trmv_sum('U', 'T', diag, Ap) -
                      local_trmv_sum('U', 'T', diag, Am)) /
                     (2.0 * eps);
    double ad_trmv = __enzyme_fwddiff_d((void *)local_trmv_sum, enzyme_const,
                                        'U', enzyme_const, 'T', enzyme_const,
                                        diag, enzyme_dup, A, dA);
    APPROX_EQ(ad_trmv, fd_trmv, 1e-7);

    // 3. trtrs with local B
    double fd_trtrs = (local_trtrs_sum('U', 'N', diag, Ap) -
                       local_trtrs_sum('U', 'N', diag, Am)) /
                      (2.0 * eps);
    double ad_trtrs = __enzyme_fwddiff_d((void *)local_trtrs_sum, enzyme_const,
                                         'U', enzyme_const, 'N', enzyme_const,
                                         diag, enzyme_dup, A, dA);
    APPROX_EQ(ad_trtrs, fd_trtrs, 1e-7);

    // 4. trsm with local B (const alpha, active A; and active alpha, const A)
    double fd_trsm_A = (local_trsm_sum('L', 'U', 'N', diag, alpha, Ap) -
                        local_trsm_sum('L', 'U', 'N', diag, alpha, Am)) /
                       (2.0 * eps);
    double ad_trsm_A =
        __enzyme_fwddiff_d((void *)local_trsm_sum, enzyme_const, 'L',
                           enzyme_const, 'U', enzyme_const, 'N', enzyme_const,
                           diag, enzyme_const, alpha, enzyme_dup, A, dA);
    APPROX_EQ(ad_trsm_A, fd_trsm_A, 1e-7);

    double fd_trsm_alpha =
        (local_trsm_sum('R', 'U', 'T', diag, alpha + eps * dalpha, A) -
         local_trsm_sum('R', 'U', 'T', diag, alpha - eps * dalpha, A)) /
        (2.0 * eps);
    double ad_trsm_alpha =
        __enzyme_fwddiff_d((void *)local_trsm_sum, enzyme_const, 'R',
                           enzyme_const, 'U', enzyme_const, 'T', enzyme_const,
                           diag, enzyme_dup, alpha, dalpha, enzyme_const, A);
    APPROX_EQ(ad_trsm_alpha, fd_trsm_alpha, 1e-7);
  }
}

static void test_vector_forward_mode(void) {
  const char diags[] = {'N', 'U'};
  for (int id = 0; id < 2; id++) {
    char diag = diags[id];
    int unit = (diag == 'U');

    // Width-3 forward mode for dtrmm_ (active alpha, A, B)
    {
      int m = 4, n = 3, lda = 5, ldb = 5;
      double A[20], dA[3][20], B0[15], dB0[3][15], B[15], dB[3][15];
      double B_exp[15], dB_exp[3][15];
      fill_tri_real(A, m, lda, 1, 1, unit, 11 + id, 2.0, 1.0);
      fill_rect_real(B0, m, n, ldb, 1, 31, -111.0);
      double alpha = 1.5;
      double dalpha[3] = {0.25, -0.75, 1.125};
      for (int w = 0; w < 3; w++) {
        fill_tri_real(dA[w], m, lda, 1, 1, unit, 50 + w * 19 + id, 0.5, 1.0);
        fill_rect_real(dB0[w], m, n, ldb, 1, 100 + w * 23, -111.0);
        memcpy(dB[w], dB0[w], sizeof(dB[w]));
        expected_trmm_fwd(1, 1, 1, 1, unit, m, n, alpha, dalpha[w], A, dA[w],
                          lda, B0, dB0[w], ldb, B_exp, dB_exp[w]);
      }
      memcpy(B, B0, sizeof(B));
      __enzyme_fwddiff((void *)call_dtrmm_f, enzyme_width, 3, enzyme_const, 'L',
                       enzyme_const, 'L', enzyme_const, 'T', enzyme_const, diag,
                       enzyme_const, m, enzyme_const, n, enzyme_dup, &alpha,
                       &dalpha[0], &dalpha[1], &dalpha[2], enzyme_dup, A, dA[0],
                       dA[1], dA[2], enzyme_const, lda, enzyme_dup, B, dB[0],
                       dB[1], dB[2], enzyme_const, ldb);
      for (int idx = 0; idx < ldb * n; idx++) {
        APPROX_EQ(B[idx], B_exp[idx], 1e-10);
        for (int w = 0; w < 3; w++)
          APPROX_EQ(dB[w][idx], dB_exp[w][idx], 1e-10);
      }
    }

    // Width-3 forward mode for dtrmv_ (incx = -2)
    {
      int n = 4, lda = 5, incx = -2, xlen = 7;
      double A[20], dA[3][20], x0[7], dx0[3][7], x[7], dx[3][7];
      double x_exp[7], dx_exp[3][7];
      fill_tri_real(A, n, lda, 1, 0, unit, 13 + id, 2.0, 1.0);
      for (int k = 0; k < xlen; k++)
        x0[k] = deterministic_val(40 + k);
      for (int w = 0; w < 3; w++) {
        fill_tri_real(dA[w], n, lda, 1, 0, unit, 60 + w * 17 + id, 0.5, 1.0);
        for (int k = 0; k < xlen; k++)
          dx0[w][k] = deterministic_val(90 + w * 13 + k);
        memcpy(dx[w], dx0[w], sizeof(dx[w]));
        expected_trmv_fwd(1, 0, 0, unit, n, A, dA[w], lda, x0, dx0[w], incx,
                          x_exp, dx_exp[w]);
      }
      memcpy(x, x0, sizeof(x));
      __enzyme_fwddiff((void *)call_dtrmv_f, enzyme_width, 3, enzyme_const, 'U',
                       enzyme_const, 'N', enzyme_const, diag, enzyme_const, n,
                       enzyme_dup, A, dA[0], dA[1], dA[2], enzyme_const, lda,
                       enzyme_dup, x, dx[0], dx[1], dx[2], enzyme_const, incx);
      for (int k = 0; k < xlen; k++) {
        APPROX_EQ(x[k], x_exp[k], 1e-10);
        for (int w = 0; w < 3; w++)
          APPROX_EQ(dx[w][k], dx_exp[w][k], 1e-10);
      }
    }

    // Width-3 forward mode for dtrtrs_
    {
      int n = 4, nrhs = 2, lda = 5, ldb = 5;
      double A[20], dA[3][20], B0[10], dB0[3][10], B[10], dB[3][10];
      double B_exp[10], dB_exp[3][10];
      fill_tri_real(A, n, lda, 1, 1, unit, 29 + id, 4.0, 1.0);
      fill_rect_real(B0, n, nrhs, ldb, 1, 47, -222.0);
      for (int w = 0; w < 3; w++) {
        fill_tri_real(dA[w], n, lda, 1, 1, unit, 77 + w * 13 + id, 0.5, 1.0);
        fill_rect_real(dB0[w], n, nrhs, ldb, 1, 120 + w * 17, -222.0);
        memcpy(dB[w], dB0[w], sizeof(dB[w]));
        expected_trtrs_fwd(1, 1, 0, unit, n, nrhs, A, dA[w], lda, B0, dB0[w],
                           ldb, B_exp, dB_exp[w]);
      }
      memcpy(B, B0, sizeof(B));
      __enzyme_fwddiff((void *)call_dtrtrs_f, enzyme_width, 3, enzyme_const,
                       'L', enzyme_const, 'N', enzyme_const, diag, enzyme_const,
                       n, enzyme_const, nrhs, enzyme_dup, A, dA[0], dA[1],
                       dA[2], enzyme_const, lda, enzyme_dup, B, dB[0], dB[1],
                       dB[2], enzyme_const, ldb);
      for (int idx = 0; idx < ldb * nrhs; idx++) {
        APPROX_EQ(B[idx], B_exp[idx], 1e-10);
        for (int w = 0; w < 3; w++)
          APPROX_EQ(dB[w][idx], dB_exp[w][idx], 1e-10);
      }
    }

    // Width-3 forward mode for CBLAS cblas_dtrmm (RowMajor, by-value alpha)
    {
      int m = 3, n = 4, lda = 5, ldb = 6;
      double A[25], dA[3][25], B0[18], dB0[3][18], B[18], dB[3][18];
      double B_exp[18], dB_exp[3][18];
      fill_tri_real(A, n, lda, 0, 0, unit, 37 + id, 2.0, 1.0);
      fill_rect_real(B0, m, n, ldb, 0, 53, -88.0);
      double alpha = -1.25;
      double dalpha[3] = {0.5, -1.0, 0.75};
      for (int w = 0; w < 3; w++) {
        fill_tri_real(dA[w], n, lda, 0, 0, unit, 88 + w * 11 + id, 0.5, 1.0);
        fill_rect_real(dB0[w], m, n, ldb, 0, 140 + w * 19, -88.0);
        memcpy(dB[w], dB0[w], sizeof(dB[w]));
        expected_trmm_fwd(0, 0, 0, 1, unit, m, n, alpha, dalpha[w], A, dA[w],
                          lda, B0, dB0[w], ldb, B_exp, dB_exp[w]);
      }
      memcpy(B, B0, sizeof(B));
      __enzyme_fwddiff((void *)call_cblas_dtrmm_f, enzyme_width, 3,
                       enzyme_const, CblasRowMajor, enzyme_const, CblasRight,
                       enzyme_const, CblasUpper, enzyme_const, CblasTrans,
                       enzyme_const, unit ? CblasUnit : CblasNonUnit,
                       enzyme_const, m, enzyme_const, n, enzyme_dup, alpha,
                       dalpha[0], dalpha[1], dalpha[2], enzyme_dup, A, dA[0],
                       dA[1], dA[2], enzyme_const, lda, enzyme_dup, B, dB[0],
                       dB[1], dB[2], enzyme_const, ldb);
      for (int idx = 0; idx < ldb * m; idx++) {
        APPROX_EQ(B[idx], B_exp[idx], 1e-10);
        for (int w = 0; w < 3; w++)
          APPROX_EQ(dB[w][idx], dB_exp[w][idx], 1e-10);
      }
    }

    // Width-3 forward mode for dtrsm_ (active alpha, A, B, AfterPrimal across
    // multiple lanes)
    {
      int m = 4, n = 3, lda = 5, ldb = 5;
      double A[20], dA[3][20], B0[15], dB0[3][15], B[15], dB[3][15];
      double B_exp[15], dB_exp[3][15];
      fill_tri_real(A, m, lda, 1, 1, unit, 41 + id, 4.0, 1.0);
      fill_rect_real(B0, m, n, ldb, 1, 61, -133.0);
      double alpha = 1.5;
      double dalpha[3] = {0.25, -0.75, 1.125};
      for (int w = 0; w < 3; w++) {
        fill_tri_real(dA[w], m, lda, 1, 1, unit, 91 + w * 19 + id, 0.5, 1.0);
        fill_rect_real(dB0[w], m, n, ldb, 1, 130 + w * 23, -133.0);
        memcpy(dB[w], dB0[w], sizeof(dB[w]));
        expected_trsm_fwd(1, 1, 1, 1, unit, m, n, alpha, dalpha[w], A, dA[w],
                          lda, B0, dB0[w], ldb, B_exp, dB_exp[w]);
      }
      memcpy(B, B0, sizeof(B));
      __enzyme_fwddiff((void *)call_dtrsm_f, enzyme_width, 3, enzyme_const, 'L',
                       enzyme_const, 'L', enzyme_const, 'T', enzyme_const, diag,
                       enzyme_const, m, enzyme_const, n, enzyme_dup, &alpha,
                       &dalpha[0], &dalpha[1], &dalpha[2], enzyme_dup, A, dA[0],
                       dA[1], dA[2], enzyme_const, lda, enzyme_dup, B, dB[0],
                       dB[1], dB[2], enzyme_const, ldb);
      for (int idx = 0; idx < ldb * n; idx++) {
        APPROX_EQ(B[idx], B_exp[idx], 1e-10);
        for (int w = 0; w < 3; w++)
          APPROX_EQ(dB[w][idx], dB_exp[w][idx], 1e-10);
      }
    }
  }
}

static void test_fortran_dtrsm(void) {
  const char sides[] = {'L', 'R'};
  const char uplos[] = {'U', 'L'};
  const char transs[] = {'N', 'T', 'C'};
  const char diags[] = {'N', 'U'};
  const double sentinel = -555.25;

  for (int is = 0; is < 2; is++)
    for (int iu = 0; iu < 2; iu++)
      for (int it = 0; it < 3; it++)
        for (int id = 0; id < 2; id++) {
          char side = sides[is], uplo = uplos[iu], trans = transs[it],
               diag = diags[id];
          int left = (side == 'L'), lower = (uplo == 'L'), tr = (trans != 'N'),
              unit = (diag == 'U');
          int m = 4, n = 3, k = left ? m : n;
          int lda = k + 2, ldb = m + 2;
          double A[64], dA[64], B0[36], dB0[36], B[36], dB[36], B_exp[36],
              dB_exp[36];
          fill_tri_real(A, k, lda, 1, lower, unit, 19 + is * 5 + iu * 3 + it,
                        4.0, 1.0);
          fill_tri_real(dA, k, lda, 1, lower, unit, 79 + is * 7 + iu * 11 + id,
                        0.5, 1.0);
          fill_rect_real(B0, m, n, ldb, 1, 131 + is + iu, sentinel);
          fill_rect_real(dB0, m, n, ldb, 1, 231 + it + id, sentinel);

          double alpha = 1.75, dalpha = -0.625;
          size_t bbytes = sizeof(double) * (size_t)(ldb * n);

          // 1. Active alpha, A, B
          memcpy(B, B0, bbytes);
          memcpy(dB, dB0, bbytes);
          expected_trsm_fwd(1, left, lower, tr, unit, m, n, alpha, dalpha, A,
                            dA, lda, B0, dB0, ldb, B_exp, dB_exp);
          __enzyme_fwddiff(
              (void *)call_dtrsm_f, enzyme_const, side, enzyme_const, uplo,
              enzyme_const, trans, enzyme_const, diag, enzyme_const, m,
              enzyme_const, n, enzyme_dup, &alpha, &dalpha, enzyme_dup, A, dA,
              enzyme_const, lda, enzyme_dup, B, dB, enzyme_const, ldb);
          for (int idx = 0; idx < ldb * n; idx++) {
            APPROX_EQ(B[idx], B_exp[idx], 1e-10);
            APPROX_EQ(dB[idx], dB_exp[idx], 1e-10);
          }

          // 2. Active A, B (const alpha)
          memcpy(B, B0, bbytes);
          memcpy(dB, dB0, bbytes);
          expected_trsm_fwd(1, left, lower, tr, unit, m, n, alpha, 0.0, A, dA,
                            lda, B0, dB0, ldb, B_exp, dB_exp);
          __enzyme_fwddiff(
              (void *)call_dtrsm_f, enzyme_const, side, enzyme_const, uplo,
              enzyme_const, trans, enzyme_const, diag, enzyme_const, m,
              enzyme_const, n, enzyme_const, &alpha, enzyme_dup, A, dA,
              enzyme_const, lda, enzyme_dup, B, dB, enzyme_const, ldb);
          for (int idx = 0; idx < ldb * n; idx++) {
            APPROX_EQ(B[idx], B_exp[idx], 1e-10);
            APPROX_EQ(dB[idx], dB_exp[idx], 1e-10);
          }

          // 3. Active alpha, B (const A)
          memcpy(B, B0, bbytes);
          memcpy(dB, dB0, bbytes);
          expected_trsm_fwd(1, left, lower, tr, unit, m, n, alpha, dalpha, A,
                            NULL, lda, B0, dB0, ldb, B_exp, dB_exp);
          __enzyme_fwddiff(
              (void *)call_dtrsm_f, enzyme_const, side, enzyme_const, uplo,
              enzyme_const, trans, enzyme_const, diag, enzyme_const, m,
              enzyme_const, n, enzyme_dup, &alpha, &dalpha, enzyme_const, A,
              enzyme_const, lda, enzyme_dup, B, dB, enzyme_const, ldb);
          for (int idx = 0; idx < ldb * n; idx++) {
            APPROX_EQ(B[idx], B_exp[idx], 1e-10);
            APPROX_EQ(dB[idx], dB_exp[idx], 1e-10);
          }

          // 4. Active B only (const alpha, const A)
          memcpy(B, B0, bbytes);
          memcpy(dB, dB0, bbytes);
          expected_trsm_fwd(1, left, lower, tr, unit, m, n, alpha, 0.0, A, NULL,
                            lda, B0, dB0, ldb, B_exp, dB_exp);
          __enzyme_fwddiff((void *)call_dtrsm_f, enzyme_const, side,
                           enzyme_const, uplo, enzyme_const, trans,
                           enzyme_const, diag, enzyme_const, m, enzyme_const, n,
                           enzyme_const, &alpha, enzyme_const, A, enzyme_const,
                           lda, enzyme_dup, B, dB, enzyme_const, ldb);
          for (int idx = 0; idx < ldb * n; idx++) {
            APPROX_EQ(B[idx], B_exp[idx], 1e-10);
            APPROX_EQ(dB[idx], dB_exp[idx], 1e-10);
          }

          // 5. Const B
          memcpy(B, B0, bbytes);
          expected_trsm_fwd(1, left, lower, tr, unit, m, n, alpha, dalpha, A,
                            dA, lda, B0, dB0, ldb, B_exp, dB_exp);
          __enzyme_fwddiff(
              (void *)call_dtrsm_f, enzyme_const, side, enzyme_const, uplo,
              enzyme_const, trans, enzyme_const, diag, enzyme_const, m,
              enzyme_const, n, enzyme_dup, &alpha, &dalpha, enzyme_dup, A, dA,
              enzyme_const, lda, enzyme_const, B, enzyme_const, ldb);
          for (int idx = 0; idx < ldb * n; idx++)
            APPROX_EQ(B[idx], B_exp[idx], 1e-10);
        }

  // alpha == 0.0 edge cases (const alpha=0 and active alpha=0, dalpha!=0)
  for (int is = 0; is < 2; is++)
    for (int id = 0; id < 2; id++) {
      char side = sides[is], diag = diags[id];
      int left = (side == 'L'), unit = (diag == 'U');
      int m = 3, n = 4, k = left ? m : n;
      double A[16], dA[16], B0[12], dB0[12], B[12], dB[12], B_exp[12],
          dB_exp[12];
      fill_tri_real(A, k, k, 1, 0, unit, 13 + is, 4.0, 1.0);
      fill_tri_real(dA, k, k, 1, 0, unit, 27 + id, 0.5, 1.0);
      fill_rect_real(B0, m, n, m, 1, 41, sentinel);
      fill_rect_real(dB0, m, n, m, 1, 51, sentinel);
      double alpha = 0.0, dalpha = 2.5;

      // Active alpha=0, dalpha=2.5, active A, B
      memcpy(B, B0, sizeof(B));
      memcpy(dB, dB0, sizeof(dB));
      expected_trsm_fwd(1, left, 0, 0, unit, m, n, alpha, dalpha, A, dA, k, B0,
                        dB0, m, B_exp, dB_exp);
      __enzyme_fwddiff((void *)call_dtrsm_f, enzyme_const, side, enzyme_const,
                       'U', enzyme_const, 'N', enzyme_const, diag, enzyme_const,
                       m, enzyme_const, n, enzyme_dup, &alpha, &dalpha,
                       enzyme_dup, A, dA, enzyme_const, k, enzyme_dup, B, dB,
                       enzyme_const, m);
      for (int idx = 0; idx < m * n; idx++) {
        APPROX_EQ(B[idx], B_exp[idx], 1e-10);
        APPROX_EQ(dB[idx], dB_exp[idx], 1e-10);
      }

      // Const alpha=0, active A, B
      memcpy(B, B0, sizeof(B));
      memcpy(dB, dB0, sizeof(dB));
      expected_trsm_fwd(1, left, 0, 0, unit, m, n, alpha, 0.0, A, dA, k, B0,
                        dB0, m, B_exp, dB_exp);
      __enzyme_fwddiff((void *)call_dtrsm_f, enzyme_const, side, enzyme_const,
                       'U', enzyme_const, 'N', enzyme_const, diag, enzyme_const,
                       m, enzyme_const, n, enzyme_const, &alpha, enzyme_dup, A,
                       dA, enzyme_const, k, enzyme_dup, B, dB, enzyme_const, m);
      for (int idx = 0; idx < m * n; idx++) {
        APPROX_EQ(B[idx], B_exp[idx], 1e-10);
        APPROX_EQ(dB[idx], dB_exp[idx], 1e-10);
      }
    }

  // Edge sizes m=0, n=0, m=1, n=1
  const int dims[][2] = {{0, 3}, {3, 0}, {1, 3}, {3, 1}, {1, 1}};
  for (int di = 0; di < 5; di++)
    for (int is = 0; is < 2; is++)
      for (int id = 0; id < 2; id++) {
        char side = sides[is], diag = diags[id];
        int left = (side == 'L'), unit = (diag == 'U');
        int m = dims[di][0], n = dims[di][1];
        int k = left ? m : n;
        int lda = k > 0 ? k : 1, ldb = m > 0 ? m : 1;
        double A[16], dA[16], B0[16], dB0[16], B[16], dB[16], B_exp[16],
            dB_exp[16];
        for (int i = 0; i < 16; i++) {
          A[i] = NAN;
          dA[i] = NAN;
          B0[i] = sentinel;
          dB0[i] = sentinel;
        }
        if (k > 0) {
          fill_tri_real(A, k, lda, 1, 1, unit, 7 + di, 3.0, 1.0);
          fill_tri_real(dA, k, lda, 1, 1, unit, 19 + di, 0.5, 1.0);
        }
        if (m > 0 && n > 0) {
          fill_rect_real(B0, m, n, ldb, 1, 31 + di, sentinel);
          fill_rect_real(dB0, m, n, ldb, 1, 47 + di, sentinel);
        }
        memcpy(B, B0, sizeof(B));
        memcpy(dB, dB0, sizeof(dB));
        double alpha = -1.25, dalpha = 0.5;
        expected_trsm_fwd(1, left, 1, 0, unit, m, n, alpha, dalpha, A, dA, lda,
                          B0, dB0, ldb, B_exp, dB_exp);
        __enzyme_fwddiff((void *)call_dtrsm_f, enzyme_const, side, enzyme_const,
                         'L', enzyme_const, 'N', enzyme_const, diag,
                         enzyme_const, m, enzyme_const, n, enzyme_dup, &alpha,
                         &dalpha, enzyme_dup, A, dA, enzyme_const, lda,
                         enzyme_dup, B, dB, enzyme_const, ldb);
        for (int idx = 0; idx < (n > 0 ? ldb * n : 1); idx++) {
          APPROX_EQ(B[idx], B_exp[idx], 1e-10);
          APPROX_EQ(dB[idx], dB_exp[idx], 1e-10);
        }
      }
}

static void test_large_and_zero_alpha(void) {
  const double sentinel = -888.5;

  // Large dtrmm_
  for (int is = 0; is < 2; is++)
    for (int id = 0; id < 2; id++) {
      char side = is == 0 ? 'L' : 'R';
      char diag = id == 0 ? 'N' : 'U';
      int left = (side == 'L'), unit = (diag == 'U');
      int m = 8, n = 7, k = left ? m : n;
      int lda = k + 2, ldb = m + 2;
      double A[100], dA[100], B0[70], dB0[70], B[70], dB[70], B_exp[70],
          dB_exp[70];
      fill_tri_real(A, k, lda, 1, 1, unit, 17 + is + id, 2.0, 1.0);
      fill_tri_real(dA, k, lda, 1, 1, unit, 53 + is + id, 0.5, 1.0);
      fill_rect_real(B0, m, n, ldb, 1, 101 + is, sentinel);
      fill_rect_real(dB0, m, n, ldb, 1, 201 + id, sentinel);

      // Non-zero alpha
      double alpha = 1.25, dalpha = -0.5;
      memcpy(B, B0, sizeof(B));
      memcpy(dB, dB0, sizeof(dB));
      expected_trmm_fwd(1, left, 1, 1, unit, m, n, alpha, dalpha, A, dA, lda,
                        B0, dB0, ldb, B_exp, dB_exp);
      __enzyme_fwddiff((void *)call_dtrmm_f, enzyme_const, side, enzyme_const,
                       'L', enzyme_const, 'T', enzyme_const, diag, enzyme_const,
                       m, enzyme_const, n, enzyme_dup, &alpha, &dalpha,
                       enzyme_dup, A, dA, enzyme_const, lda, enzyme_dup, B, dB,
                       enzyme_const, ldb);
      for (int idx = 0; idx < ldb * n; idx++) {
        APPROX_EQ(B[idx], B_exp[idx], 1e-9);
        APPROX_EQ(dB[idx], dB_exp[idx], 1e-9);
      }

      // alpha == 0.0
      alpha = 0.0;
      dalpha = 1.75;
      memcpy(B, B0, sizeof(B));
      memcpy(dB, dB0, sizeof(dB));
      expected_trmm_fwd(1, left, 1, 1, unit, m, n, alpha, dalpha, A, dA, lda,
                        B0, dB0, ldb, B_exp, dB_exp);
      __enzyme_fwddiff((void *)call_dtrmm_f, enzyme_const, side, enzyme_const,
                       'L', enzyme_const, 'T', enzyme_const, diag, enzyme_const,
                       m, enzyme_const, n, enzyme_dup, &alpha, &dalpha,
                       enzyme_dup, A, dA, enzyme_const, lda, enzyme_dup, B, dB,
                       enzyme_const, ldb);
      for (int idx = 0; idx < ldb * n; idx++) {
        APPROX_EQ(B[idx], B_exp[idx], 1e-9);
        APPROX_EQ(dB[idx], dB_exp[idx], 1e-9);
      }
    }

  // Large dtrsm_
  for (int is = 0; is < 2; is++) {
    char side = is == 0 ? 'L' : 'R';
    int left = (side == 'L');
    int m = 7, n = 8, k = left ? m : n;
    int lda = k + 1, ldb = m + 1;
    double A[81], dA[81], B0[64], dB0[64], B[64], dB[64], B_exp[64], dB_exp[64];
    fill_tri_real(A, k, lda, 1, 0, 0, 31 + is, 8.0, 0.25);
    fill_tri_real(dA, k, lda, 1, 0, 0, 71 + is, 0.25, 0.25);
    fill_rect_real(B0, m, n, ldb, 1, 111 + is, sentinel);
    fill_rect_real(dB0, m, n, ldb, 1, 211 + is, sentinel);
    double alpha = -1.5, dalpha = 0.75;
    memcpy(B, B0, sizeof(B));
    memcpy(dB, dB0, sizeof(dB));
    expected_trsm_fwd(1, left, 0, 0, 0, m, n, alpha, dalpha, A, dA, lda, B0,
                      dB0, ldb, B_exp, dB_exp);
    __enzyme_fwddiff((void *)call_dtrsm_f, enzyme_const, side, enzyme_const,
                     'U', enzyme_const, 'N', enzyme_const, 'N', enzyme_const, m,
                     enzyme_const, n, enzyme_dup, &alpha, &dalpha, enzyme_dup,
                     A, dA, enzyme_const, lda, enzyme_dup, B, dB, enzyme_const,
                     ldb);
    for (int idx = 0; idx < ldb * n; idx++) {
      APPROX_EQ(B[idx], B_exp[idx], 1e-9);
      APPROX_EQ(dB[idx], dB_exp[idx], 1e-9);
    }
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

  // alpha == 0.0 must not read A (singular or NaN) or dA (NaN) unless dalpha
  // != 0 (in which case only dA is skipped for both trmm and trsm).
  for (int is = 0; is < 2; is++)
    for (int id = 0; id < 2; id++)
      for (int contig = 0; contig < 2; contig++) {
        char side = is == 0 ? 'L' : 'R';
        char diag = id == 0 ? 'N' : 'U';
        int left = (side == 'L'), unit = (diag == 'U');
        int m = 4, n = 3, k = left ? m : n;
        int lda = k + 1, ldb = contig ? m : (m + 2);
        double A_nan[25], A_zero[25], dA_nan[25], A_ok[25];
        double B0[18], dB0[18], B[18], dB[18], B_exp[18], dB_exp[18];
        for (int i = 0; i < 25; i++) {
          A_nan[i] = NAN;
          A_zero[i] = 0.0;
          dA_nan[i] = NAN;
        }
        fill_tri_real(A_ok, k, lda, 1, 1, unit, 11 + is + id, 4.0, 0.25);
        fill_rect_real(B0, m, n, ldb, 1, 23 + contig, sentinel);
        fill_rect_real(dB0, m, n, ldb, 1, 41 + contig, sentinel);

        double alpha = 0.0, dalpha0 = 0.0, dalpha2 = 2.0;
        const double *badAs[2] = {A_nan, A_zero};
        for (int ba = 0; ba < 2; ba++) {
          // dtrsm_: const alpha == 0, active A (NaN) + B
          memcpy(B, B0, sizeof(double) * (size_t)(ldb * n));
          memcpy(dB, dB0, sizeof(double) * (size_t)(ldb * n));
          __enzyme_fwddiff((void *)call_dtrsm_f, enzyme_const, side,
                           enzyme_const, 'L', enzyme_const, 'N', enzyme_const,
                           diag, enzyme_const, m, enzyme_const, n, enzyme_const,
                           &alpha, enzyme_dup, badAs[ba], dA_nan, enzyme_const,
                           lda, enzyme_dup, B, dB, enzyme_const, ldb);
          for (int j = 0; j < n; j++)
            for (int i = 0; i < ldb; i++) {
              double expv = i < m ? 0.0 : sentinel;
              APPROX_EQ(B[i + j * ldb], expv, 0.0);
              APPROX_EQ(dB[i + j * ldb], expv, 0.0);
            }

          // dtrsm_: active alpha == 0, dalpha == 0, active A (NaN) + B
          memcpy(B, B0, sizeof(double) * (size_t)(ldb * n));
          memcpy(dB, dB0, sizeof(double) * (size_t)(ldb * n));
          __enzyme_fwddiff((void *)call_dtrsm_f, enzyme_const, side,
                           enzyme_const, 'L', enzyme_const, 'N', enzyme_const,
                           diag, enzyme_const, m, enzyme_const, n, enzyme_dup,
                           &alpha, &dalpha0, enzyme_dup, badAs[ba], dA_nan,
                           enzyme_const, lda, enzyme_dup, B, dB, enzyme_const,
                           ldb);
          for (int j = 0; j < n; j++)
            for (int i = 0; i < ldb; i++) {
              double expv = i < m ? 0.0 : sentinel;
              APPROX_EQ(B[i + j * ldb], expv, 0.0);
              APPROX_EQ(dB[i + j * ldb], expv, 0.0);
            }

          // dtrmm_: const alpha == 0 and active (0, 0) with NaN A and dA
          for (int act_a = 0; act_a < 2; act_a++) {
            memcpy(B, B0, sizeof(double) * (size_t)(ldb * n));
            memcpy(dB, dB0, sizeof(double) * (size_t)(ldb * n));
            if (act_a == 0)
              __enzyme_fwddiff((void *)call_dtrmm_f, enzyme_const, side,
                               enzyme_const, 'L', enzyme_const, 'N',
                               enzyme_const, diag, enzyme_const, m,
                               enzyme_const, n, enzyme_const, &alpha,
                               enzyme_dup, badAs[ba], dA_nan, enzyme_const, lda,
                               enzyme_dup, B, dB, enzyme_const, ldb);
            else
              __enzyme_fwddiff((void *)call_dtrmm_f, enzyme_const, side,
                               enzyme_const, 'L', enzyme_const, 'N',
                               enzyme_const, diag, enzyme_const, m,
                               enzyme_const, n, enzyme_dup, &alpha, &dalpha0,
                               enzyme_dup, badAs[ba], dA_nan, enzyme_const, lda,
                               enzyme_dup, B, dB, enzyme_const, ldb);
            for (int j = 0; j < n; j++)
              for (int i = 0; i < ldb; i++) {
                double expv = i < m ? 0.0 : sentinel;
                APPROX_EQ(B[i + j * ldb], expv, 0.0);
                APPROX_EQ(dB[i + j * ldb], expv, 0.0);
              }
          }
        }

        // alpha == 0, dalpha == 2 with valid A and NaN dA
        memcpy(B, B0, sizeof(double) * (size_t)(ldb * n));
        memcpy(dB, dB0, sizeof(double) * (size_t)(ldb * n));
        expected_trsm_fwd(1, left, 1, 0, unit, m, n, alpha, dalpha2, A_ok, NULL,
                          lda, B0, dB0, ldb, B_exp, dB_exp);
        __enzyme_fwddiff((void *)call_dtrsm_f, enzyme_const, side, enzyme_const,
                         'L', enzyme_const, 'N', enzyme_const, diag,
                         enzyme_const, m, enzyme_const, n, enzyme_dup, &alpha,
                         &dalpha2, enzyme_dup, A_ok, dA_nan, enzyme_const, lda,
                         enzyme_dup, B, dB, enzyme_const, ldb);
        for (int idx = 0; idx < ldb * n; idx++) {
          APPROX_EQ(B[idx], B_exp[idx], 1e-10);
          APPROX_EQ(dB[idx], dB_exp[idx], 1e-10);
        }

        memcpy(B, B0, sizeof(double) * (size_t)(ldb * n));
        memcpy(dB, dB0, sizeof(double) * (size_t)(ldb * n));
        expected_trmm_fwd(1, left, 1, 0, unit, m, n, alpha, dalpha2, A_ok, NULL,
                          lda, B0, dB0, ldb, B_exp, dB_exp);
        __enzyme_fwddiff((void *)call_dtrmm_f, enzyme_const, side, enzyme_const,
                         'L', enzyme_const, 'N', enzyme_const, diag,
                         enzyme_const, m, enzyme_const, n, enzyme_dup, &alpha,
                         &dalpha2, enzyme_dup, A_ok, dA_nan, enzyme_const, lda,
                         enzyme_dup, B, dB, enzyme_const, ldb);
        for (int idx = 0; idx < ldb * n; idx++) {
          APPROX_EQ(B[idx], B_exp[idx], 1e-10);
          APPROX_EQ(dB[idx], dB_exp[idx], 1e-10);
        }
      }
}

static void test_cublas_v2(void) {
  void *handle = (void *)0x1234;
  const int sides[] = {CUBLAS_SIDE_LEFT, CUBLAS_SIDE_RIGHT};
  const int uplos[] = {CUBLAS_FILL_MODE_LOWER, CUBLAS_FILL_MODE_UPPER};
  const int transs[] = {CUBLAS_OP_N, CUBLAS_OP_T};
  const int diags[] = {CUBLAS_DIAG_NON_UNIT, CUBLAS_DIAG_UNIT};
  const double sentinel = -666.5;

  // 1. Out-of-place cublasDtrmm_v2 (C != B): all 8 activity combinations of
  // (alpha, A, B) with active C, with NaN-initialized C/dC, checking that a
  // temporary is allocated only if A is active.
  for (int is = 0; is < 2; is++)
    for (int iu = 0; iu < 2; iu++)
      for (int it = 0; it < 2; it++)
        for (int id = 0; id < 2; id++) {
          int side = sides[is], uplo = uplos[iu], trans = transs[it],
              diag = diags[id];
          int left = (side == CUBLAS_SIDE_LEFT);
          int lower = (uplo == CUBLAS_FILL_MODE_LOWER);
          int tr = (trans != CUBLAS_OP_N);
          int unit = (diag == CUBLAS_DIAG_UNIT);
          int m = 4, n = 3, k = left ? m : n;
          int lda = k + 2, ldb = m + 1, ldc = m + 3;

          double A[64], dA[64], B[32], dB[32], B_orig[32], dB_orig[32];
          double C[32], dC[32], B_exp[32], dB_exp[32];
          fill_tri_real(A, k, lda, 1, lower, unit, 13 + is * 5 + iu * 3 + it,
                        2.0, 1.0);
          fill_tri_real(dA, k, lda, 1, lower, unit, 67 + is * 7 + iu * 9 + id,
                        0.5, 1.0);
          fill_rect_real(B_orig, m, n, ldb, 1, 101 + is, sentinel);
          fill_rect_real(dB_orig, m, n, ldb, 1, 201 + iu, sentinel);
          double alpha = 1.5, dalpha = -0.75;

    // Helper macro to reset B, dB, and fill C, dC with NAN inside active
    // region (and sentinel in padding) to catch any illegal reads of C/dC
    // or clobbering of B/dB.
#define RESET_OOP()                                                            \
  do {                                                                         \
    memcpy(B, B_orig, sizeof(double) * (size_t)(ldb * n));                     \
    memcpy(dB, dB_orig, sizeof(double) * (size_t)(ldb * n));                   \
    for (int _idx = 0; _idx < ldc * n; _idx++) {                               \
      C[_idx] = sentinel;                                                      \
      dC[_idx] = sentinel;                                                     \
    }                                                                          \
    for (int _i = 0; _i < m; _i++)                                             \
      for (int _j = 0; _j < n; _j++) {                                         \
        C[_i + _j * ldc] = NAN;                                                \
        dC[_i + _j * ldc] = NAN;                                               \
      }                                                                        \
    g_cuda_alloc_count = 0;                                                    \
    g_cuda_live_allocs = 0;                                                    \
  } while (0)

#define CHECK_OOP(exp_B_zero, exp_dB_zero)                                     \
  do {                                                                         \
    assert(g_cuda_live_allocs == 0);                                           \
    for (int _idx = 0; _idx < ldb * n; _idx++) {                               \
      APPROX_EQ(B[_idx], B_orig[_idx], 1e-12);                                 \
      APPROX_EQ(dB[_idx], dB_orig[_idx], 1e-12);                               \
    }                                                                          \
    for (int _j = 0; _j < n; _j++) {                                           \
      for (int _i = 0; _i < m; _i++) {                                         \
        APPROX_EQ(C[_i + _j * ldc], B_exp[_i + _j * ldb], 1e-10);              \
        APPROX_EQ(dC[_i + _j * ldc],                                           \
                  (exp_dB_zero) ? 0.0 : dB_exp[_i + _j * ldb], 1e-10);         \
      }                                                                        \
      for (int _i = m; _i < ldc; _i++) {                                       \
        APPROX_EQ(C[_i + _j * ldc], sentinel, 1e-12);                          \
        APPROX_EQ(dC[_i + _j * ldc], sentinel, 1e-12);                         \
      }                                                                        \
    }                                                                          \
  } while (0)

          // (1) Active alpha, A, B, C
          RESET_OOP();
          expected_trmm_fwd(1, left, lower, tr, unit, m, n, alpha, dalpha, A,
                            dA, lda, B_orig, dB_orig, ldb, B_exp, dB_exp);
          __enzyme_fwddiff(
              (void *)call_cublas_dtrmm_f, enzyme_const, handle, enzyme_const,
              side, enzyme_const, uplo, enzyme_const, trans, enzyme_const, diag,
              enzyme_const, m, enzyme_const, n, enzyme_dup, &alpha, &dalpha,
              enzyme_dup, A, dA, enzyme_const, lda, enzyme_dup, B, dB,
              enzyme_const, ldb, enzyme_dup, C, dC, enzyme_const, ldc);
          assert(g_cuda_alloc_count == 1);
          CHECK_OOP(0, 0);

          // (2) Active A, B, C (const alpha)
          RESET_OOP();
          expected_trmm_fwd(1, left, lower, tr, unit, m, n, alpha, 0.0, A, dA,
                            lda, B_orig, dB_orig, ldb, B_exp, dB_exp);
          __enzyme_fwddiff(
              (void *)call_cublas_dtrmm_f, enzyme_const, handle, enzyme_const,
              side, enzyme_const, uplo, enzyme_const, trans, enzyme_const, diag,
              enzyme_const, m, enzyme_const, n, enzyme_const, &alpha,
              enzyme_dup, A, dA, enzyme_const, lda, enzyme_dup, B, dB,
              enzyme_const, ldb, enzyme_dup, C, dC, enzyme_const, ldc);
          assert(g_cuda_alloc_count == 1);
          CHECK_OOP(0, 0);

          // (3) Active alpha, A, C (const B)
          RESET_OOP();
          double zeroB[32];
          memset(zeroB, 0, sizeof(zeroB));
          expected_trmm_fwd(1, left, lower, tr, unit, m, n, alpha, dalpha, A,
                            dA, lda, B_orig, zeroB, ldb, B_exp, dB_exp);
          __enzyme_fwddiff(
              (void *)call_cublas_dtrmm_f, enzyme_const, handle, enzyme_const,
              side, enzyme_const, uplo, enzyme_const, trans, enzyme_const, diag,
              enzyme_const, m, enzyme_const, n, enzyme_dup, &alpha, &dalpha,
              enzyme_dup, A, dA, enzyme_const, lda, enzyme_const, B,
              enzyme_const, ldb, enzyme_dup, C, dC, enzyme_const, ldc);
          assert(g_cuda_alloc_count == 1);
          CHECK_OOP(0, 0);

          // (4) Active alpha, B, C (const A)
          RESET_OOP();
          expected_trmm_fwd(1, left, lower, tr, unit, m, n, alpha, dalpha, A,
                            NULL, lda, B_orig, dB_orig, ldb, B_exp, dB_exp);
          __enzyme_fwddiff(
              (void *)call_cublas_dtrmm_f, enzyme_const, handle, enzyme_const,
              side, enzyme_const, uplo, enzyme_const, trans, enzyme_const, diag,
              enzyme_const, m, enzyme_const, n, enzyme_dup, &alpha, &dalpha,
              enzyme_const, A, enzyme_const, lda, enzyme_dup, B, dB,
              enzyme_const, ldb, enzyme_dup, C, dC, enzyme_const, ldc);
          assert(g_cuda_alloc_count == 0);
          CHECK_OOP(0, 0);

          // (5) Active A, C only (const alpha, B)
          RESET_OOP();
          expected_trmm_fwd(1, left, lower, tr, unit, m, n, alpha, 0.0, A, dA,
                            lda, B_orig, zeroB, ldb, B_exp, dB_exp);
          __enzyme_fwddiff((void *)call_cublas_dtrmm_f, enzyme_const, handle,
                           enzyme_const, side, enzyme_const, uplo, enzyme_const,
                           trans, enzyme_const, diag, enzyme_const, m,
                           enzyme_const, n, enzyme_const, &alpha, enzyme_dup, A,
                           dA, enzyme_const, lda, enzyme_const, B, enzyme_const,
                           ldb, enzyme_dup, C, dC, enzyme_const, ldc);
          assert(g_cuda_alloc_count == 1);
          CHECK_OOP(0, 0);

          // (6) Active B, C only (const alpha, A)
          RESET_OOP();
          expected_trmm_fwd(1, left, lower, tr, unit, m, n, alpha, 0.0, A, NULL,
                            lda, B_orig, dB_orig, ldb, B_exp, dB_exp);
          __enzyme_fwddiff(
              (void *)call_cublas_dtrmm_f, enzyme_const, handle, enzyme_const,
              side, enzyme_const, uplo, enzyme_const, trans, enzyme_const, diag,
              enzyme_const, m, enzyme_const, n, enzyme_const, &alpha,
              enzyme_const, A, enzyme_const, lda, enzyme_dup, B, dB,
              enzyme_const, ldb, enzyme_dup, C, dC, enzyme_const, ldc);
          assert(g_cuda_alloc_count == 0);
          CHECK_OOP(0, 0);

          // (7) Active alpha, C only (const A, B)
          RESET_OOP();
          expected_trmm_fwd(1, left, lower, tr, unit, m, n, alpha, dalpha, A,
                            NULL, lda, B_orig, zeroB, ldb, B_exp, dB_exp);
          __enzyme_fwddiff(
              (void *)call_cublas_dtrmm_f, enzyme_const, handle, enzyme_const,
              side, enzyme_const, uplo, enzyme_const, trans, enzyme_const, diag,
              enzyme_const, m, enzyme_const, n, enzyme_dup, &alpha, &dalpha,
              enzyme_const, A, enzyme_const, lda, enzyme_const, B, enzyme_const,
              ldb, enzyme_dup, C, dC, enzyme_const, ldc);
          assert(g_cuda_alloc_count == 0);
          CHECK_OOP(0, 0);

          // (8) Active C only (const alpha, A, B): zeros dC
          RESET_OOP();
          expected_trmm_fwd(1, left, lower, tr, unit, m, n, alpha, 0.0, A, NULL,
                            lda, B_orig, zeroB, ldb, B_exp, dB_exp);
          __enzyme_fwddiff((void *)call_cublas_dtrmm_f, enzyme_const, handle,
                           enzyme_const, side, enzyme_const, uplo, enzyme_const,
                           trans, enzyme_const, diag, enzyme_const, m,
                           enzyme_const, n, enzyme_const, &alpha, enzyme_const,
                           A, enzyme_const, lda, enzyme_const, B, enzyme_const,
                           ldb, enzyme_dup, C, dC, enzyme_const, ldc);
          assert(g_cuda_alloc_count == 0);
          CHECK_OOP(0, 1);

          // (9) In-place cublasDtrmm_v2 (C == B, dC == dB), active alpha, A, B
          memcpy(B, B_orig, sizeof(double) * (size_t)(ldb * n));
          memcpy(dB, dB_orig, sizeof(double) * (size_t)(ldb * n));
          g_cuda_alloc_count = 0;
          g_cuda_live_allocs = 0;
          expected_trmm_fwd(1, left, lower, tr, unit, m, n, alpha, dalpha, A,
                            dA, lda, B_orig, dB_orig, ldb, B_exp, dB_exp);
          __enzyme_fwddiff((void *)call_cublas_dtrmm_inplace_f, enzyme_const,
                           handle, enzyme_const, side, enzyme_const, uplo,
                           enzyme_const, trans, enzyme_const, diag,
                           enzyme_const, m, enzyme_const, n, enzyme_dup, &alpha,
                           &dalpha, enzyme_dup, A, dA, enzyme_const, lda,
                           enzyme_dup, B, dB, enzyme_const, ldb);
          assert(g_cuda_live_allocs == 0);
          assert(g_cuda_alloc_count == 1);
          for (int idx = 0; idx < ldb * n; idx++) {
            APPROX_EQ(B[idx], B_exp[idx], 1e-10);
            APPROX_EQ(dB[idx], dB_exp[idx], 1e-10);
          }

#undef RESET_OOP
#undef CHECK_OOP
        }

  // 1b. Out-of-place cublasDtrmm_v2 edge case: m=1 or n=1 with diag=UNIT and
  // active A only (must zero entire dC without calling 0-dim trmm).
  for (int is = 0; is < 2; is++) {
    int side = sides[is];
    int m = is == 0 ? 1 : 3;
    int n = is == 0 ? 3 : 1;
    double A[1] = {NAN}, dA[1] = {NAN};
    double B[3] = {1.5, -2.5, 3.5};
    double C[3] = {NAN, NAN, NAN}, dC[3] = {NAN, NAN, NAN};
    double alpha = 2.0;
    g_cuda_alloc_count = 0;
    g_cuda_live_allocs = 0;
    __enzyme_fwddiff((void *)call_cublas_dtrmm_f, enzyme_const, handle,
                     enzyme_const, side, enzyme_const, CUBLAS_FILL_MODE_UPPER,
                     enzyme_const, CUBLAS_OP_N, enzyme_const, CUBLAS_DIAG_UNIT,
                     enzyme_const, m, enzyme_const, n, enzyme_const, &alpha,
                     enzyme_dup, A, dA, enzyme_const, 1, enzyme_const, B,
                     enzyme_const, m, enzyme_dup, C, dC, enzyme_const, m);
    assert(g_cuda_alloc_count == 0);
    assert(g_cuda_live_allocs == 0);
    for (int i = 0; i < 3; i++) {
      APPROX_EQ(C[i], alpha * B[i], 1e-12);
      APPROX_EQ(dC[i], 0.0, 1e-12);
    }
  }

  // 2. cublasDtrmv_v2 (uplo x trans x diag x incx)
  const int incs[] = {1, 2, -1, -2};
  for (int iu = 0; iu < 2; iu++)
    for (int it = 0; it < 2; it++)
      for (int id = 0; id < 2; id++)
        for (int ii = 0; ii < 4; ii++) {
          int uplo = uplos[iu], trans = transs[it], diag = diags[id],
              incx = incs[ii];
          int lower = (uplo == CUBLAS_FILL_MODE_LOWER);
          int tr = (trans != CUBLAS_OP_N);
          int unit = (diag == CUBLAS_DIAG_UNIT);
          int n = 4, lda = 5;
          int absinc = incx > 0 ? incx : -incx;
          int xlen = 1 + (n - 1) * absinc;
          double A[25], dA[25], x0[10], dx0[10], x[10], dx[10], x_exp[10],
              dx_exp[10];
          fill_tri_real(A, n, lda, 1, lower, unit, 19 + iu + it + id, 2.0, 1.0);
          fill_tri_real(dA, n, lda, 1, lower, unit, 61 + iu + it + id, 0.5,
                        1.0);
          for (int k = 0; k < xlen; k++) {
            x0[k] = sentinel;
            dx0[k] = sentinel;
          }
          int ix0 = incx >= 0 ? 0 : (1 - n) * incx;
          for (int i = 0; i < n; i++) {
            x0[ix0 + i * incx] = deterministic_val(15 + i * 7 + ii);
            dx0[ix0 + i * incx] = deterministic_val(45 + i * 11 + ii);
          }
          memcpy(x, x0, sizeof(double) * (size_t)xlen);
          memcpy(dx, dx0, sizeof(double) * (size_t)xlen);
          g_cuda_alloc_count = 0;
          g_cuda_live_allocs = 0;
          expected_trmv_fwd(1, lower, tr, unit, n, A, dA, lda, x0, dx0, incx,
                            x_exp, dx_exp);
          __enzyme_fwddiff((void *)call_cublas_dtrmv_f, enzyme_const, handle,
                           enzyme_const, uplo, enzyme_const, trans,
                           enzyme_const, diag, enzyme_const, n, enzyme_dup, A,
                           dA, enzyme_const, lda, enzyme_dup, x, dx,
                           enzyme_const, incx);
          assert(g_cuda_alloc_count == 1);
          assert(g_cuda_live_allocs == 0);
          for (int k = 0; k < xlen; k++) {
            APPROX_EQ(x[k], x_exp[k], 1e-10);
            APPROX_EQ(dx[k], dx_exp[k], 1e-10);
          }
        }

  // 3. cublasDtrsm_v2 (side x uplo x trans x diag, including alpha == 0.0)
  for (int is = 0; is < 2; is++)
    for (int iu = 0; iu < 2; iu++)
      for (int it = 0; it < 2; it++)
        for (int id = 0; id < 2; id++) {
          int side = sides[is], uplo = uplos[iu], trans = transs[it],
              diag = diags[id];
          int left = (side == CUBLAS_SIDE_LEFT);
          int lower = (uplo == CUBLAS_FILL_MODE_LOWER);
          int tr = (trans != CUBLAS_OP_N);
          int unit = (diag == CUBLAS_DIAG_UNIT);
          int m = 4, n = 3, k = left ? m : n;
          int lda = k + 1, ldb = m + 2;
          double A[36], dA[36], B0[24], dB0[24], B[24], dB[24], B_exp[24],
              dB_exp[24];
          fill_tri_real(A, k, lda, 1, lower, unit, 23 + is + iu + it, 4.0, 1.0);
          fill_tri_real(dA, k, lda, 1, lower, unit, 71 + is + iu + id, 0.5,
                        1.0);
          fill_rect_real(B0, m, n, ldb, 1, 141 + is, sentinel);
          fill_rect_real(dB0, m, n, ldb, 1, 241 + iu, sentinel);
          double alpha = 1.25, dalpha = -0.5;
          size_t bbytes = sizeof(double) * (size_t)(ldb * n);

          // Active alpha, A, B
          memcpy(B, B0, bbytes);
          memcpy(dB, dB0, bbytes);
          g_cuda_alloc_count = 0;
          g_cuda_live_allocs = 0;
          expected_trsm_fwd(1, left, lower, tr, unit, m, n, alpha, dalpha, A,
                            dA, lda, B0, dB0, ldb, B_exp, dB_exp);
          __enzyme_fwddiff((void *)call_cublas_dtrsm_f, enzyme_const, handle,
                           enzyme_const, side, enzyme_const, uplo, enzyme_const,
                           trans, enzyme_const, diag, enzyme_const, m,
                           enzyme_const, n, enzyme_dup, &alpha, &dalpha,
                           enzyme_dup, A, dA, enzyme_const, lda, enzyme_dup, B,
                           dB, enzyme_const, ldb);
          assert(g_cuda_alloc_count == 1);
          assert(g_cuda_live_allocs == 0);
          for (int idx = 0; idx < ldb * n; idx++) {
            APPROX_EQ(B[idx], B_exp[idx], 1e-10);
            APPROX_EQ(dB[idx], dB_exp[idx], 1e-10);
          }

          // Active A, B (const alpha)
          memcpy(B, B0, bbytes);
          memcpy(dB, dB0, bbytes);
          g_cuda_alloc_count = 0;
          g_cuda_live_allocs = 0;
          expected_trsm_fwd(1, left, lower, tr, unit, m, n, alpha, 0.0, A, dA,
                            lda, B0, dB0, ldb, B_exp, dB_exp);
          __enzyme_fwddiff((void *)call_cublas_dtrsm_f, enzyme_const, handle,
                           enzyme_const, side, enzyme_const, uplo, enzyme_const,
                           trans, enzyme_const, diag, enzyme_const, m,
                           enzyme_const, n, enzyme_const, &alpha, enzyme_dup, A,
                           dA, enzyme_const, lda, enzyme_dup, B, dB,
                           enzyme_const, ldb);
          assert(g_cuda_alloc_count == 1);
          assert(g_cuda_live_allocs == 0);
          for (int idx = 0; idx < ldb * n; idx++) {
            APPROX_EQ(B[idx], B_exp[idx], 1e-10);
            APPROX_EQ(dB[idx], dB_exp[idx], 1e-10);
          }

          // Active B only
          memcpy(B, B0, bbytes);
          memcpy(dB, dB0, bbytes);
          g_cuda_alloc_count = 0;
          g_cuda_live_allocs = 0;
          expected_trsm_fwd(1, left, lower, tr, unit, m, n, alpha, 0.0, A, NULL,
                            lda, B0, dB0, ldb, B_exp, dB_exp);
          __enzyme_fwddiff((void *)call_cublas_dtrsm_f, enzyme_const, handle,
                           enzyme_const, side, enzyme_const, uplo, enzyme_const,
                           trans, enzyme_const, diag, enzyme_const, m,
                           enzyme_const, n, enzyme_const, &alpha, enzyme_const,
                           A, enzyme_const, lda, enzyme_dup, B, dB,
                           enzyme_const, ldb);
          assert(g_cuda_alloc_count == 0);
          assert(g_cuda_live_allocs == 0);
          for (int idx = 0; idx < ldb * n; idx++) {
            APPROX_EQ(B[idx], B_exp[idx], 1e-10);
            APPROX_EQ(dB[idx], dB_exp[idx], 1e-10);
          }
        }
}

int main(void) {
  test_fortran_dtrmv();
  test_fortran_dtrmm();
  test_fortran_dtrtrs();
  test_fortran_dtrsm();
  test_fortran_complex();
  test_cblas_i32_enums();
  test_local_primal_preservation();
  test_vector_forward_mode();
  test_large_and_zero_alpha();
  test_cublas_v2();
  printf("ALL PASSED\n");
  return 0;
}
