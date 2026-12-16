// RUN: if [ %llvmver -ge 12 ]; then %clang -O0 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O1 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O3 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme -mllvm -enzyme-inline=1 | %lli - ; fi

// Tests single-RHS (nrhs == 1 / m == 1) trsv/trmv fast paths in forward and
// reverse mode for trtrs, potrs, trsm (left and right), and trmm (left and
// right), across Fortran, CBLAS ColMajor, and CBLAS RowMajor, plus complex
// ztrsm right-side conjugate-transpose safety.

#define ENZ_HEADERS 1
#include "../test_utils.h"
#include <math.h>
#include <string.h>

extern int enzyme_const;
extern int enzyme_dup;
extern void __enzyme_fwddiff(void *, ...);
extern void __enzyme_autodiff(void *, ...);

enum CBLAS_ORDER { CblasRowMajor = 101, CblasColMajor = 102 };
enum CBLAS_TRANSPOSE { CblasNoTrans = 111, CblasTrans = 112, CblasConjTrans = 113 };
enum CBLAS_UPLO { CblasUpper = 121, CblasLower = 122 };
enum CBLAS_DIAG { CblasNonUnit = 131, CblasUnit = 132 };
enum CBLAS_SIDE { CblasLeft = 141, CblasRight = 142 };

static int g_trsv_calls = 0;
static int g_trmv_calls = 0;

static int idx_mat(int rowmajor, int r, int c, int ld) {
  return rowmajor ? r * ld + c : c * ld + r;
}

static void ref_dcopy(int n, const double *x, int incx, double *y, int incy) {
  for (int i = 0; i < n; i++)
    y[i * incy] = x[i * incx];
}

static void ref_daxpy(int n, double a, const double *x, int incx, double *y,
                      int incy) {
  for (int i = 0; i < n; i++)
    y[i * incy] += a * x[i * incx];
}

static void ref_dscal(int n, double a, double *x, int incx) {
  for (int i = 0; i < n; i++)
    x[i * incx] *= a;
}

static void ref_dtrmv(int rowmajor, int upper, int trans, int unit, int n,
                      const double *A, int lda, double *x, int incx) {
  double out[16];
  for (int i = 0; i < n; i++) {
    double s = 0.0;
    for (int j = 0; j < n; j++) {
      int r = trans ? j : i;
      int c = trans ? i : j;
      int in_tri = upper ? (r <= c) : (r >= c);
      if (!in_tri)
        continue;
      double a = (unit && r == c) ? 1.0 : A[idx_mat(rowmajor, r, c, lda)];
      s += a * x[j * incx];
    }
    out[i] = s;
  }
  for (int i = 0; i < n; i++)
    x[i * incx] = out[i];
}

static void ref_dtrsv(int rowmajor, int upper, int trans, int unit, int n,
                      const double *A, int lda, double *x, int incx) {
  int op_upper = upper ^ trans;
  if (!op_upper) {
    for (int i = 0; i < n; i++) {
      double s = x[i * incx];
      for (int j = 0; j < i; j++) {
        int r = trans ? j : i;
        int c = trans ? i : j;
        s -= A[idx_mat(rowmajor, r, c, lda)] * x[j * incx];
      }
      if (!unit)
        s /= A[idx_mat(rowmajor, i, i, lda)];
      x[i * incx] = s;
    }
  } else {
    for (int i = n - 1; i >= 0; i--) {
      double s = x[i * incx];
      for (int j = i + 1; j < n; j++) {
        int r = trans ? j : i;
        int c = trans ? i : j;
        s -= A[idx_mat(rowmajor, r, c, lda)] * x[j * incx];
      }
      if (!unit)
        s /= A[idx_mat(rowmajor, i, i, lda)];
      x[i * incx] = s;
    }
  }
}

static void ref_dtrmm(int rowmajor, int left, int upper, int trans, int unit,
                      int m, int n, double alpha, const double *A, int lda,
                      double *B, int ldb) {
  double out[64];
  for (int i = 0; i < m; i++) {
    for (int j = 0; j < n; j++) {
      double s = 0.0;
      int kdim = left ? m : n;
      for (int p = 0; p < kdim; p++) {
        int ai = left ? i : p;
        int aj = left ? p : j;
        int r = trans ? aj : ai;
        int c = trans ? ai : aj;
        int in_tri = upper ? (r <= c) : (r >= c);
        if (!in_tri)
          continue;
        double a = (unit && r == c) ? 1.0 : A[idx_mat(rowmajor, r, c, lda)];
        double b = left ? B[idx_mat(rowmajor, p, j, ldb)]
                        : B[idx_mat(rowmajor, i, p, ldb)];
        s += a * b;
      }
      out[i * n + j] = alpha * s;
    }
  }
  for (int i = 0; i < m; i++)
    for (int j = 0; j < n; j++)
      B[idx_mat(rowmajor, i, j, ldb)] = out[i * n + j];
}

static void ref_dtrsm(int rowmajor, int left, int upper, int trans, int unit,
                      int m, int n, double alpha, const double *A, int lda,
                      double *B, int ldb) {
  for (int i = 0; i < m; i++)
    for (int j = 0; j < n; j++)
      B[idx_mat(rowmajor, i, j, ldb)] =
          (alpha == 0.0) ? 0.0 : alpha * B[idx_mat(rowmajor, i, j, ldb)];
  if (alpha == 0.0)
    return;
  if (left) {
    int inc = rowmajor ? ldb : 1;
    for (int j = 0; j < n; j++)
      ref_dtrsv(rowmajor, upper, trans, unit, m, A, lda,
                B + idx_mat(rowmajor, 0, j, ldb), inc);
  } else {
    int inc = rowmajor ? 1 : ldb;
    for (int i = 0; i < m; i++)
      ref_dtrsv(rowmajor, upper, !trans, unit, n, A, lda,
                B + idx_mat(rowmajor, i, 0, ldb), inc);
  }
}

static void ref_dpotrs(int rowmajor, int upper, int n, int nrhs,
                       const double *A, int lda, double *B, int ldb) {
  if (!upper) {
    ref_dtrsm(rowmajor, 1, 0, 0, 0, n, nrhs, 1.0, A, lda, B, ldb);
    ref_dtrsm(rowmajor, 1, 0, 1, 0, n, nrhs, 1.0, A, lda, B, ldb);
  } else {
    ref_dtrsm(rowmajor, 1, 1, 1, 0, n, nrhs, 1.0, A, lda, B, ldb);
    ref_dtrsm(rowmajor, 1, 1, 0, 0, n, nrhs, 1.0, A, lda, B, ldb);
  }
}

// Fortran shims
__attribute__((noinline)) void dcopy_(const int *n, const double *x,
                                      const int *incx, double *y,
                                      const int *incy) {
  ref_dcopy(*n, x, *incx, y, *incy);
}
__attribute__((noinline)) void daxpy_(const int *n, const double *a,
                                      const double *x, const int *incx,
                                      double *y, const int *incy) {
  ref_daxpy(*n, *a, x, *incx, y, *incy);
}
__attribute__((noinline)) void dscal_(const int *n, const double *a, double *x,
                                      const int *incx) {
  ref_dscal(*n, *a, x, *incx);
}
__attribute__((noinline)) void dtrmv_(const char *uplo, const char *trans,
                                      const char *diag, const int *n,
                                      const double *A, const int *lda,
                                      double *x, const int *incx) {
  g_trmv_calls++;
  ref_dtrmv(0, (*uplo == 'U' || *uplo == 'u'), (*trans != 'N' && *trans != 'n'),
            (*diag == 'U' || *diag == 'u'), *n, A, *lda, x, *incx);
}
__attribute__((noinline)) void dtrsv_(const char *uplo, const char *trans,
                                      const char *diag, const int *n,
                                      const double *A, const int *lda,
                                      double *x, const int *incx) {
  g_trsv_calls++;
  ref_dtrsv(0, (*uplo == 'U' || *uplo == 'u'), (*trans != 'N' && *trans != 'n'),
            (*diag == 'U' || *diag == 'u'), *n, A, *lda, x, *incx);
}
__attribute__((noinline)) void
dtrmm_(const char *side, const char *uplo, const char *trans, const char *diag,
       const int *m, const int *n, const double *alpha, const double *A,
       const int *lda, double *B, const int *ldb) {
  ref_dtrmm(0, (*side == 'L' || *side == 'l'), (*uplo == 'U' || *uplo == 'u'),
            (*trans != 'N' && *trans != 'n'), (*diag == 'U' || *diag == 'u'),
            *m, *n, *alpha, A, *lda, B, *ldb);
}
__attribute__((noinline)) void
dtrsm_(const char *side, const char *uplo, const char *trans, const char *diag,
       const int *m, const int *n, const double *alpha, const double *A,
       const int *lda, double *B, const int *ldb) {
  ref_dtrsm(0, (*side == 'L' || *side == 'l'), (*uplo == 'U' || *uplo == 'u'),
            (*trans != 'N' && *trans != 'n'), (*diag == 'U' || *diag == 'u'),
            *m, *n, *alpha, A, *lda, B, *ldb);
}
__attribute__((noinline)) void
dtrtrs_(const char *uplo, const char *trans, const char *diag, const int *n,
        const int *nrhs, const double *A, const int *lda, double *B,
        const int *ldb, int *info) {
  *info = 0;
  ref_dtrsm(0, 1, (*uplo == 'U' || *uplo == 'u'),
            (*trans != 'N' && *trans != 'n'), (*diag == 'U' || *diag == 'u'),
            *n, *nrhs, 1.0, A, *lda, B, *ldb);
}
__attribute__((noinline)) void dpotrs_(const char *uplo, const int *n,
                                       const int *nrhs, const double *A,
                                       const int *lda, double *B,
                                       const int *ldb, int *info) {
  *info = 0;
  ref_dpotrs(0, (*uplo == 'U' || *uplo == 'u'), *n, *nrhs, A, *lda, B, *ldb);
}
__attribute__((noinline)) void dgemm_(const char *ta, const char *tb,
                                      const int *m, const int *n, const int *k,
                                      const double *alpha, const double *A,
                                      const int *lda, const double *B,
                                      const int *ldb, const double *beta,
                                      double *C, const int *ldc) {
  int tra = (*ta != 'N' && *ta != 'n'), trb = (*tb != 'N' && *tb != 'n');
  for (int i = 0; i < *m; i++)
    for (int j = 0; j < *n; j++) {
      double s = 0.0;
      for (int p = 0; p < *k; p++) {
        double a = tra ? A[p + i * (*lda)] : A[i + p * (*lda)];
        double b = trb ? B[j + p * (*ldb)] : B[p + j * (*ldb)];
        s += a * b;
      }
      int idx = i + j * (*ldc);
      C[idx] = (*beta == 0.0 ? 0.0 : (*beta) * C[idx]) + (*alpha) * s;
    }
}

// CBLAS shims
__attribute__((noinline)) void cblas_dcopy(int n, const double *x, int incx,
                                           double *y, int incy) {
  ref_dcopy(n, x, incx, y, incy);
}
__attribute__((noinline)) void cblas_daxpy(int n, double a, const double *x,
                                           int incx, double *y, int incy) {
  ref_daxpy(n, a, x, incx, y, incy);
}
__attribute__((noinline)) void cblas_dscal(int n, double a, double *x,
                                           int incx) {
  ref_dscal(n, a, x, incx);
}
__attribute__((noinline)) void cblas_dtrmv(int order, int uplo, int trans,
                                           int diag, int n, const double *A,
                                           int lda, double *x, int incx) {
  g_trmv_calls++;
  ref_dtrmv(order == CblasRowMajor, uplo == CblasUpper, trans != CblasNoTrans,
            diag == CblasUnit, n, A, lda, x, incx);
}
__attribute__((noinline)) void cblas_dtrsv(int order, int uplo, int trans,
                                           int diag, int n, const double *A,
                                           int lda, double *x, int incx) {
  g_trsv_calls++;
  ref_dtrsv(order == CblasRowMajor, uplo == CblasUpper, trans != CblasNoTrans,
            diag == CblasUnit, n, A, lda, x, incx);
}
__attribute__((noinline)) void cblas_dtrmm(int order, int side, int uplo,
                                           int trans, int diag, int m, int n,
                                           double alpha, const double *A,
                                           int lda, double *B, int ldb) {
  ref_dtrmm(order == CblasRowMajor, side == CblasLeft, uplo == CblasUpper,
            trans != CblasNoTrans, diag == CblasUnit, m, n, alpha, A, lda, B,
            ldb);
}
__attribute__((noinline)) void cblas_dtrsm(int order, int side, int uplo,
                                           int trans, int diag, int m, int n,
                                           double alpha, const double *A,
                                           int lda, double *B, int ldb) {
  ref_dtrsm(order == CblasRowMajor, side == CblasLeft, uplo == CblasUpper,
            trans != CblasNoTrans, diag == CblasUnit, m, n, alpha, A, lda, B,
            ldb);
}
__attribute__((noinline)) void cblas_dtrtrs(int order, int uplo, int trans,
                                            int diag, int n, int nrhs,
                                            const double *A, int lda, double *B,
                                            int ldb, int *info) {
  *info = 0;
  ref_dtrsm(order == CblasRowMajor, 1, uplo == CblasUpper,
            trans != CblasNoTrans, diag == CblasUnit, n, nrhs, 1.0, A, lda, B,
            ldb);
}
__attribute__((noinline)) void cblas_dpotrs(int order, int uplo, int n,
                                            int nrhs, const double *A, int lda,
                                            double *B, int ldb, int *info) {
  *info = 0;
  ref_dpotrs(order == CblasRowMajor, uplo == CblasUpper, n, nrhs, A, lda, B,
             ldb);
}
__attribute__((noinline)) void cblas_dgemm(int order, int ta, int tb, int m,
                                           int n, int k, double alpha,
                                           const double *A, int lda,
                                           const double *B, int ldb,
                                           double beta, double *C, int ldc) {
  int rm = (order == CblasRowMajor);
  int tra = (ta != CblasNoTrans), trb = (tb != CblasNoTrans);
  for (int i = 0; i < m; i++)
    for (int j = 0; j < n; j++) {
      double s = 0.0;
      for (int p = 0; p < k; p++) {
        double a = tra ? A[idx_mat(rm, p, i, lda)] : A[idx_mat(rm, i, p, lda)];
        double b = trb ? B[idx_mat(rm, j, p, ldb)] : B[idx_mat(rm, p, j, ldb)];
        s += a * b;
      }
      int idx = idx_mat(rm, i, j, ldc);
      C[idx] = (beta == 0.0 ? 0.0 : beta * C[idx]) + alpha * s;
    }
}

// Complex ztrsm/ztrmm/zcopy/zaxpy shims for right-side 'C' check.
typedef struct {
  double re, im;
} c64;
static c64 cmul(c64 a, c64 b) {
  return (c64){a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re};
}
static c64 cadd(c64 a, c64 b) { return (c64){a.re + b.re, a.im + b.im}; }
static c64 csub(c64 a, c64 b) { return (c64){a.re - b.re, a.im - b.im}; }
static c64 cdiv(c64 a, c64 b) {
  double d = b.re * b.re + b.im * b.im;
  return (c64){(a.re * b.re + a.im * b.im) / d,
               (a.im * b.re - a.re * b.im) / d};
}
static c64 cconj(c64 a) { return (c64){a.re, -a.im}; }

__attribute__((noinline)) void zcopy_(const int *n, const c64 *x,
                                      const int *incx, c64 *y,
                                      const int *incy) {
  for (int i = 0; i < *n; i++)
    y[i * (*incy)] = x[i * (*incx)];
}
__attribute__((noinline)) void zaxpy_(const int *n, const c64 *a, const c64 *x,
                                      const int *incx, c64 *y,
                                      const int *incy) {
  for (int i = 0; i < *n; i++)
    y[i * (*incy)] = cadd(y[i * (*incy)], cmul(*a, x[i * (*incx)]));
}
__attribute__((noinline)) void zscal_(const int *n, const c64 *a, c64 *x,
                                      const int *incx) {
  for (int i = 0; i < *n; i++)
    x[i * (*incx)] = cmul(*a, x[i * (*incx)]);
}
__attribute__((noinline)) void ztrmv_(const char *uplo, const char *trans,
                                      const char *diag, const int *n,
                                      const c64 *A, const int *lda, c64 *x,
                                      const int *incx) {
  (void)uplo;
  (void)trans;
  (void)diag;
  (void)n;
  (void)A;
  (void)lda;
  (void)x;
  (void)incx;
  // Right-side complex ztrsm with trans='C' must not dispatch to ztrmv_.
  abort();
}
__attribute__((noinline)) void
ztrmm_(const char *side, const char *uplo, const char *trans, const char *diag,
       const int *m, const int *n, const c64 *alpha, const c64 *A,
       const int *lda, c64 *B, const int *ldb) {
  int left = (*side == 'L' || *side == 'l');
  int upper = (*uplo == 'U' || *uplo == 'u');
  int conj = (*trans == 'C' || *trans == 'c');
  int tr = conj || (*trans == 'T' || *trans == 't');
  int unit = (*diag == 'U' || *diag == 'u');
  c64 out[64];
  for (int i = 0; i < *m; i++)
    for (int j = 0; j < *n; j++) {
      c64 s = {0.0, 0.0};
      int kdim = left ? *m : *n;
      for (int p = 0; p < kdim; p++) {
        int ai = left ? i : p, aj = left ? p : j;
        int r = tr ? aj : ai, c = tr ? ai : aj;
        int in_tri = upper ? (r <= c) : (r >= c);
        if (!in_tri)
          continue;
        c64 a = (unit && r == c) ? (c64){1.0, 0.0} : A[r + c * (*lda)];
        if (conj && !(unit && r == c))
          a = cconj(a);
        c64 b = left ? B[p + j * (*ldb)] : B[i + p * (*ldb)];
        s = cadd(s, cmul(a, b));
      }
      out[i + j * (*m)] = cmul(*alpha, s);
    }
  for (int i = 0; i < *m; i++)
    for (int j = 0; j < *n; j++)
      B[i + j * (*ldb)] = out[i + j * (*m)];
}
__attribute__((noinline)) void
ztrsm_(const char *side, const char *uplo, const char *trans, const char *diag,
       const int *m, const int *n, const c64 *alpha, const c64 *A,
       const int *lda, c64 *B, const int *ldb) {
  int left = (*side == 'L' || *side == 'l');
  int upper = (*uplo == 'U' || *uplo == 'u');
  int conj = (*trans == 'C' || *trans == 'c');
  int tr = conj || (*trans == 'T' || *trans == 't');
  int unit = (*diag == 'U' || *diag == 'u');
  for (int i = 0; i < *m; i++)
    for (int j = 0; j < *n; j++)
      B[i + j * (*ldb)] = cmul(*alpha, B[i + j * (*ldb)]);
  if (left)
    abort(); // only right-side tested here
  // Solve X * op(A) = B for each row i of X.
  int op_upper = upper ^ tr;
  for (int i = 0; i < *m; i++) {
    if (op_upper) {
      for (int j = 0; j < *n; j++) {
        c64 s = B[i + j * (*ldb)];
        for (int p = 0; p < j; p++) {
          int r = tr ? j : p, c = tr ? p : j;
          c64 a = A[r + c * (*lda)];
          if (conj)
            a = cconj(a);
          s = csub(s, cmul(B[i + p * (*ldb)], a));
        }
        if (!unit) {
          c64 d = A[j + j * (*lda)];
          if (conj)
            d = cconj(d);
          s = cdiv(s, d);
        }
        B[i + j * (*ldb)] = s;
      }
    } else {
      for (int j = *n - 1; j >= 0; j--) {
        c64 s = B[i + j * (*ldb)];
        for (int p = j + 1; p < *n; p++) {
          int r = tr ? j : p, c = tr ? p : j;
          c64 a = A[r + c * (*lda)];
          if (conj)
            a = cconj(a);
          s = csub(s, cmul(B[i + p * (*ldb)], a));
        }
        if (!unit) {
          c64 d = A[j + j * (*lda)];
          if (conj)
            d = cconj(d);
          s = cdiv(s, d);
        }
        B[i + j * (*ldb)] = s;
      }
    }
  }
}

// Differentiated wrappers
static void w_trtrs_f(int u, int t, int d, int n, int nrhs, const double *A,
                      int lda, double *B, int ldb) {
  char cu = (char)u, ct = (char)t, cd = (char)d;
  int info = 0;
  dtrtrs_(&cu, &ct, &cd, &n, &nrhs, A, &lda, B, &ldb, &info);
}
static void w_trtrs_c(int ord, int u, int t, int d, int n, int nrhs,
                      const double *A, int lda, double *B, int ldb) {
  int info = 0;
  cblas_dtrtrs(ord, u, t, d, n, nrhs, A, lda, B, ldb, &info);
}
static void w_potrs_f(int u, int n, int nrhs, const double *A, int lda,
                      double *B, int ldb) {
  char cu = (char)u;
  int info = 0;
  dpotrs_(&cu, &n, &nrhs, A, &lda, B, &ldb, &info);
}
static void w_potrs_c(int ord, int u, int n, int nrhs, const double *A, int lda,
                      double *B, int ldb) {
  int info = 0;
  cblas_dpotrs(ord, u, n, nrhs, A, lda, B, ldb, &info);
}
static void w_trsm_f(int s, int u, int t, int d, int m, int n,
                     const double *alpha, const double *A, int lda, double *B,
                     int ldb) {
  char cs = (char)s, cu = (char)u, ct = (char)t, cd = (char)d;
  dtrsm_(&cs, &cu, &ct, &cd, &m, &n, alpha, A, &lda, B, &ldb);
}
static void w_trsm_c(int ord, int s, int u, int t, int d, int m, int n,
                     double alpha, const double *A, int lda, double *B,
                     int ldb) {
  cblas_dtrsm(ord, s, u, t, d, m, n, alpha, A, lda, B, ldb);
}
static void w_trmm_f(int s, int u, int t, int d, int m, int n,
                     const double *alpha, const double *A, int lda, double *B,
                     int ldb) {
  char cs = (char)s, cu = (char)u, ct = (char)t, cd = (char)d;
  dtrmm_(&cs, &cu, &ct, &cd, &m, &n, alpha, A, &lda, B, &ldb);
}
static void w_trmm_c(int ord, int s, int u, int t, int d, int m, int n,
                     double alpha, const double *A, int lda, double *B,
                     int ldb) {
  cblas_dtrmm(ord, s, u, t, d, m, n, alpha, A, lda, B, ldb);
}
static void w_ztrsm_f(int s, int u, int t, int d, int m, int n,
                      const c64 *alpha, const c64 *A, int lda, c64 *B,
                      int ldb) {
  char cs = (char)s, cu = (char)u, ct = (char)t, cd = (char)d;
  ztrsm_(&cs, &cu, &ct, &cd, &m, &n, alpha, A, &lda, B, &ldb);
}

static void fill_tri(double *A, double *dA, int rowmajor, int n, int lda) {
  for (int i = 0; i < n * lda; i++) {
    A[i] = 0.0;
    dA[i] = 0.0;
  }
  for (int i = 0; i < n; i++) {
    for (int j = 0; j < n; j++) {
      int k = idx_mat(rowmajor, i, j, lda);
      A[k] = (i == j) ? (2.5 + 0.3 * i) : (0.15 * sin(1.3 * i + 0.7 * j));
      dA[k] = 0.2 * cos(0.9 * i + 1.1 * j + 0.3);
    }
  }
}

static void test_trtrs(int is_cblas, int rowmajor, int upper, int trans,
                       int unit) {
  const int n = 4, nrhs = 1, lda = n + 2, ldb = (rowmajor ? nrhs : n) + 2;
  const int szA = n * lda, szB = (rowmajor ? n : nrhs) * ldb;
  double A[64], dA[64], B[64], dB[64], Bp[64], Bm[64], Ap[64], Am[64];
  fill_tri(A, dA, rowmajor, n, lda);
  for (int i = 0; i < szB; i++) {
    B[i] = 0.4 * sin(0.8 * i + 0.2);
    dB[i] = 0.3 * cos(1.2 * i + 0.5);
  }
  double eps = 1e-6;
  for (int i = 0; i < szA; i++) {
    Ap[i] = A[i] + eps * dA[i];
    Am[i] = A[i] - eps * dA[i];
  }
  for (int i = 0; i < szB; i++) {
    Bp[i] = B[i] + eps * dB[i];
    Bm[i] = B[i] - eps * dB[i];
  }
  ref_dtrsm(rowmajor, 1, upper, trans, unit, n, nrhs, 1.0, Ap, lda, Bp, ldb);
  ref_dtrsm(rowmajor, 1, upper, trans, unit, n, nrhs, 1.0, Am, lda, Bm, ldb);

  int trsv0 = g_trsv_calls, trmv0 = g_trmv_calls;
  double Bf[64], dBf[64];
  memcpy(Bf, B, sizeof(double) * szB);
  memcpy(dBf, dB, sizeof(double) * szB);
  if (is_cblas) {
    int ord = rowmajor ? CblasRowMajor : CblasColMajor;
    int u = upper ? CblasUpper : CblasLower;
    int t = trans ? CblasTrans : CblasNoTrans;
    int d = unit ? CblasUnit : CblasNonUnit;
    __enzyme_fwddiff((void *)w_trtrs_c, enzyme_const, ord, enzyme_const, u,
                     enzyme_const, t, enzyme_const, d, enzyme_const, n,
                     enzyme_const, nrhs, enzyme_dup, A, dA, enzyme_const, lda,
                     enzyme_dup, Bf, dBf, enzyme_const, ldb);
  } else {
    __enzyme_fwddiff((void *)w_trtrs_f, enzyme_const, upper ? 'U' : 'L',
                     enzyme_const, trans ? 'T' : 'N', enzyme_const,
                     unit ? 'U' : 'N', enzyme_const, n, enzyme_const, nrhs,
                     enzyme_dup, A, dA, enzyme_const, lda, enzyme_dup, Bf, dBf,
                     enzyme_const, ldb);
  }
  if (g_trsv_calls <= trsv0 || g_trmv_calls <= trmv0)
    abort();
  for (int i = 0; i < n; i++) {
    int k = idx_mat(rowmajor, i, 0, ldb);
    APPROX_EQ(dBf[k], (Bp[k] - Bm[k]) / (2.0 * eps), 1e-7);
  }

  // Reverse mode dot-product check: <dB_out, dB_in> + <dA_out, dA_in> == <dX_fwd, dX_bar>
  double Br[64], dBr[64], dAr[64];
  memcpy(Br, B, sizeof(double) * szB);
  memset(dAr, 0, sizeof(double) * szA);
  for (int i = 0; i < szB; i++)
    dBr[i] = 0.5 * sin(1.7 * i + 0.1);
  double lhs = 0.0;
  for (int i = 0; i < n; i++) {
    int k = idx_mat(rowmajor, i, 0, ldb);
    lhs += dBf[k] * dBr[k];
  }
  trsv0 = g_trsv_calls;
  if (is_cblas) {
    int ord = rowmajor ? CblasRowMajor : CblasColMajor;
    int u = upper ? CblasUpper : CblasLower;
    int t = trans ? CblasTrans : CblasNoTrans;
    int d = unit ? CblasUnit : CblasNonUnit;
    __enzyme_autodiff((void *)w_trtrs_c, enzyme_const, ord, enzyme_const, u,
                      enzyme_const, t, enzyme_const, d, enzyme_const, n,
                      enzyme_const, nrhs, enzyme_dup, A, dAr, enzyme_const, lda,
                      enzyme_dup, Br, dBr, enzyme_const, ldb);
  } else {
    __enzyme_autodiff((void *)w_trtrs_f, enzyme_const, upper ? 'U' : 'L',
                      enzyme_const, trans ? 'T' : 'N', enzyme_const,
                      unit ? 'U' : 'N', enzyme_const, n, enzyme_const, nrhs,
                      enzyme_dup, A, dAr, enzyme_const, lda, enzyme_dup, Br,
                      dBr, enzyme_const, ldb);
  }
  if (g_trsv_calls <= trsv0)
    abort();
  double rhs = 0.0;
  for (int i = 0; i < n; i++) {
    int k = idx_mat(rowmajor, i, 0, ldb);
    rhs += dB[k] * dBr[k];
    for (int j = 0; j < n; j++) {
      int in_tri = upper ? (i <= j) : (i >= j);
      if (in_tri && !(unit && i == j)) {
        int ka = idx_mat(rowmajor, i, j, lda);
        rhs += dA[ka] * dAr[ka];
      }
    }
  }
  APPROX_EQ(lhs, rhs, 1e-8);
}

static void test_potrs(int is_cblas, int rowmajor, int upper) {
  const int n = 4, nrhs = 1, lda = n + 2, ldb = (rowmajor ? nrhs : n) + 2;
  const int szA = n * lda, szB = (rowmajor ? n : nrhs) * ldb;
  double A[64], dA[64], B[64], dB[64], Bp[64], Bm[64], Ap[64], Am[64];
  fill_tri(A, dA, rowmajor, n, lda);
  for (int i = 0; i < szB; i++) {
    B[i] = 0.4 * sin(0.6 * i + 0.3);
    dB[i] = 0.25 * cos(1.1 * i + 0.4);
  }
  double eps = 1e-6;
  for (int i = 0; i < szA; i++) {
    Ap[i] = A[i] + eps * dA[i];
    Am[i] = A[i] - eps * dA[i];
  }
  for (int i = 0; i < szB; i++) {
    Bp[i] = B[i] + eps * dB[i];
    Bm[i] = B[i] - eps * dB[i];
  }
  ref_dpotrs(rowmajor, upper, n, nrhs, Ap, lda, Bp, ldb);
  ref_dpotrs(rowmajor, upper, n, nrhs, Am, lda, Bm, ldb);

  int trsv0 = g_trsv_calls, trmv0 = g_trmv_calls;
  double Bf[64], dBf[64];
  memcpy(Bf, B, sizeof(double) * szB);
  memcpy(dBf, dB, sizeof(double) * szB);
  if (is_cblas) {
    int ord = rowmajor ? CblasRowMajor : CblasColMajor;
    int u = upper ? CblasUpper : CblasLower;
    __enzyme_fwddiff((void *)w_potrs_c, enzyme_const, ord, enzyme_const, u,
                     enzyme_const, n, enzyme_const, nrhs, enzyme_dup, A, dA,
                     enzyme_const, lda, enzyme_dup, Bf, dBf, enzyme_const, ldb);
  } else {
    __enzyme_fwddiff((void *)w_potrs_f, enzyme_const, upper ? 'U' : 'L',
                     enzyme_const, n, enzyme_const, nrhs, enzyme_dup, A, dA,
                     enzyme_const, lda, enzyme_dup, Bf, dBf, enzyme_const, ldb);
  }
  if (g_trsv_calls < trsv0 + 2 || g_trmv_calls < trmv0 + 3)
    abort();
  for (int i = 0; i < n; i++) {
    int k = idx_mat(rowmajor, i, 0, ldb);
    APPROX_EQ(dBf[k], (Bp[k] - Bm[k]) / (2.0 * eps), 1e-7);
  }
}

static void test_trsm_and_trmm(int is_cblas, int rowmajor, int left, int upper,
                               int trans, int unit, double alpha) {
  const int m = left ? 4 : 1;
  const int n = left ? 1 : 4;
  const int kdim = left ? m : n;
  const int lda = kdim + 2;
  const int ldb = (rowmajor ? n : m) + 2;
  const int szA = kdim * lda;
  const int szB = (rowmajor ? m : n) * ldb;

  double A[64], dA[64], B[64], dB[64], Ap[64], Am[64], Bp[64], Bm[64];
  fill_tri(A, dA, rowmajor, kdim, lda);
  for (int i = 0; i < szB; i++) {
    B[i] = 0.5 * sin(0.7 * i + 0.1);
    dB[i] = 0.3 * cos(0.9 * i + 0.6);
  }
  double eps = 1e-6;
  for (int i = 0; i < szA; i++) {
    Ap[i] = A[i] + eps * dA[i];
    Am[i] = A[i] - eps * dA[i];
  }
  for (int i = 0; i < szB; i++) {
    Bp[i] = B[i] + eps * dB[i];
    Bm[i] = B[i] - eps * dB[i];
  }

  // Forward trmm
  double Bp_mm[64], Bm_mm[64], Bf[64], dBf[64];
  memcpy(Bp_mm, Bp, sizeof(double) * szB);
  memcpy(Bm_mm, Bm, sizeof(double) * szB);
  ref_dtrmm(rowmajor, left, upper, trans, unit, m, n, alpha, Ap, lda, Bp_mm,
            ldb);
  ref_dtrmm(rowmajor, left, upper, trans, unit, m, n, alpha, Am, lda, Bm_mm,
            ldb);
  memcpy(Bf, B, sizeof(double) * szB);
  memcpy(dBf, dB, sizeof(double) * szB);
  int trmv0 = g_trmv_calls;
  if (is_cblas) {
    int ord = rowmajor ? CblasRowMajor : CblasColMajor;
    int s = left ? CblasLeft : CblasRight;
    int u = upper ? CblasUpper : CblasLower;
    int t = trans ? CblasTrans : CblasNoTrans;
    int d = unit ? CblasUnit : CblasNonUnit;
    __enzyme_fwddiff((void *)w_trmm_c, enzyme_const, ord, enzyme_const, s,
                     enzyme_const, u, enzyme_const, t, enzyme_const, d,
                     enzyme_const, m, enzyme_const, n, enzyme_const, alpha,
                     enzyme_dup, A, dA, enzyme_const, lda, enzyme_dup, Bf, dBf,
                     enzyme_const, ldb);
  } else {
    __enzyme_fwddiff((void *)w_trmm_f, enzyme_const, left ? 'L' : 'R',
                     enzyme_const, upper ? 'U' : 'L', enzyme_const,
                     trans ? 'T' : 'N', enzyme_const, unit ? 'U' : 'N',
                     enzyme_const, m, enzyme_const, n, enzyme_const, &alpha,
                     enzyme_dup, A, dA, enzyme_const, lda, enzyme_dup, Bf, dBf,
                     enzyme_const, ldb);
  }
  if (alpha != 0.0 && g_trmv_calls <= trmv0)
    abort();
  for (int i = 0; i < m; i++)
    for (int j = 0; j < n; j++) {
      int k = idx_mat(rowmajor, i, j, ldb);
      APPROX_EQ(dBf[k], (Bp_mm[k] - Bm_mm[k]) / (2.0 * eps), 1e-7);
    }

  // Forward + Reverse trsm
  double Bp_sm[64], Bm_sm[64];
  memcpy(Bp_sm, Bp, sizeof(double) * szB);
  memcpy(Bm_sm, Bm, sizeof(double) * szB);
  ref_dtrsm(rowmajor, left, upper, trans, unit, m, n, alpha, Ap, lda, Bp_sm,
            ldb);
  ref_dtrsm(rowmajor, left, upper, trans, unit, m, n, alpha, Am, lda, Bm_sm,
            ldb);
  memcpy(Bf, B, sizeof(double) * szB);
  memcpy(dBf, dB, sizeof(double) * szB);
  trmv0 = g_trmv_calls;
  if (is_cblas) {
    int ord = rowmajor ? CblasRowMajor : CblasColMajor;
    int s = left ? CblasLeft : CblasRight;
    int u = upper ? CblasUpper : CblasLower;
    int t = trans ? CblasTrans : CblasNoTrans;
    int d = unit ? CblasUnit : CblasNonUnit;
    __enzyme_fwddiff((void *)w_trsm_c, enzyme_const, ord, enzyme_const, s,
                     enzyme_const, u, enzyme_const, t, enzyme_const, d,
                     enzyme_const, m, enzyme_const, n, enzyme_const, alpha,
                     enzyme_dup, A, dA, enzyme_const, lda, enzyme_dup, Bf, dBf,
                     enzyme_const, ldb);
  } else {
    __enzyme_fwddiff((void *)w_trsm_f, enzyme_const, left ? 'L' : 'R',
                     enzyme_const, upper ? 'U' : 'L', enzyme_const,
                     trans ? 'T' : 'N', enzyme_const, unit ? 'U' : 'N',
                     enzyme_const, m, enzyme_const, n, enzyme_const, &alpha,
                     enzyme_dup, A, dA, enzyme_const, lda, enzyme_dup, Bf, dBf,
                     enzyme_const, ldb);
  }
  if (alpha != 0.0 && g_trmv_calls <= trmv0)
    abort();
  for (int i = 0; i < m; i++)
    for (int j = 0; j < n; j++) {
      int k = idx_mat(rowmajor, i, j, ldb);
      APPROX_EQ(dBf[k], (Bp_sm[k] - Bm_sm[k]) / (2.0 * eps), 1e-7);
    }

  // Reverse trsm dot-product check (verifying callTriSolveAdjA trsv path)
  double Br[64], dBr[64], dAr[64];
  memcpy(Br, B, sizeof(double) * szB);
  memset(dAr, 0, sizeof(double) * szA);
  for (int i = 0; i < szB; i++)
    dBr[i] = 0.4 * sin(1.5 * i + 0.3);
  double lhs = 0.0;
  for (int i = 0; i < m; i++)
    for (int j = 0; j < n; j++) {
      int k = idx_mat(rowmajor, i, j, ldb);
      lhs += dBf[k] * dBr[k];
    }
  int trsv0 = g_trsv_calls;
  if (is_cblas) {
    int ord = rowmajor ? CblasRowMajor : CblasColMajor;
    int s = left ? CblasLeft : CblasRight;
    int u = upper ? CblasUpper : CblasLower;
    int t = trans ? CblasTrans : CblasNoTrans;
    int d = unit ? CblasUnit : CblasNonUnit;
    __enzyme_autodiff((void *)w_trsm_c, enzyme_const, ord, enzyme_const, s,
                      enzyme_const, u, enzyme_const, t, enzyme_const, d,
                      enzyme_const, m, enzyme_const, n, enzyme_const, alpha,
                      enzyme_dup, A, dAr, enzyme_const, lda, enzyme_dup, Br,
                      dBr, enzyme_const, ldb);
  } else {
    __enzyme_autodiff((void *)w_trsm_f, enzyme_const, left ? 'L' : 'R',
                      enzyme_const, upper ? 'U' : 'L', enzyme_const,
                      trans ? 'T' : 'N', enzyme_const, unit ? 'U' : 'N',
                      enzyme_const, m, enzyme_const, n, enzyme_const, &alpha,
                      enzyme_dup, A, dAr, enzyme_const, lda, enzyme_dup, Br,
                      dBr, enzyme_const, ldb);
  }
  if (alpha != 0.0 && g_trsv_calls <= trsv0)
    abort();
  double rhs = 0.0;
  for (int i = 0; i < m; i++)
    for (int j = 0; j < n; j++) {
      int k = idx_mat(rowmajor, i, j, ldb);
      rhs += dB[k] * dBr[k];
    }
  for (int i = 0; i < kdim; i++)
    for (int j = 0; j < kdim; j++) {
      int in_tri = upper ? (i <= j) : (i >= j);
      if (in_tri && !(unit && i == j)) {
        int ka = idx_mat(rowmajor, i, j, lda);
        rhs += dA[ka] * dAr[ka];
      }
    }
  APPROX_EQ(lhs, rhs, 1e-8);
}

static void test_complex_right_conj(void) {
  const int m = 1, n = 4, lda = 4, ldb = 2;
  c64 A[16], dA[16], B[8], dB[8], Ap[16], Am[16], Bp[8], Bm[8];
  for (int i = 0; i < 16; i++) {
    int r = i % 4, c = i / 4;
    A[i] = (r == c) ? (c64){2.2 + 0.2 * r, 0.4 - 0.1 * r}
                    : (c64){0.15 * sin(i + 1.0), 0.12 * cos(i + 0.5)};
    dA[i] = (c64){0.2 * cos(0.7 * i + 0.2), -0.18 * sin(0.9 * i + 0.4)};
  }
  for (int i = 0; i < 8; i++) {
    B[i] = (c64){0.3 * sin(i + 0.4), 0.25 * cos(i + 0.8)};
    dB[i] = (c64){-0.2 * cos(i + 0.1), 0.35 * sin(i + 0.6)};
  }
  c64 alpha = {1.3, -0.4};
  double eps = 1e-6;
  for (int i = 0; i < 16; i++) {
    Ap[i] = (c64){A[i].re + eps * dA[i].re, A[i].im + eps * dA[i].im};
    Am[i] = (c64){A[i].re - eps * dA[i].re, A[i].im - eps * dA[i].im};
  }
  for (int i = 0; i < 8; i++) {
    Bp[i] = (c64){B[i].re + eps * dB[i].re, B[i].im + eps * dB[i].im};
    Bm[i] = (c64){B[i].re - eps * dB[i].re, B[i].im - eps * dB[i].im};
  }
  char s = 'R', u = 'L', t = 'C', d = 'N';
  ztrsm_(&s, &u, &t, &d, &m, &n, &alpha, Ap, &lda, Bp, &ldb);
  ztrsm_(&s, &u, &t, &d, &m, &n, &alpha, Am, &lda, Bm, &ldb);
  __enzyme_fwddiff((void *)w_ztrsm_f, enzyme_const, (int)'R', enzyme_const,
                   (int)'L', enzyme_const, (int)'C', enzyme_const, (int)'N',
                   enzyme_const, m, enzyme_const, n, enzyme_const, &alpha,
                   enzyme_dup, A, dA, enzyme_const, lda, enzyme_dup, B, dB,
                   enzyme_const, ldb);
  for (int j = 0; j < n; j++) {
    APPROX_EQ(dB[j * ldb].re, (Bp[j * ldb].re - Bm[j * ldb].re) / (2.0 * eps),
              1e-7);
    APPROX_EQ(dB[j * ldb].im, (Bp[j * ldb].im - Bm[j * ldb].im) / (2.0 * eps),
              1e-7);
  }
}

int main(void) {
  for (int upper = 0; upper <= 1; upper++) {
    test_potrs(0, 0, upper);
    test_potrs(1, 0, upper);
    test_potrs(1, 1, upper);
    for (int trans = 0; trans <= 1; trans++) {
      for (int unit = 0; unit <= 1; unit++) {
        test_trtrs(0, 0, upper, trans, unit);
        test_trtrs(1, 0, upper, trans, unit);
        test_trtrs(1, 1, upper, trans, unit);
        for (int left = 0; left <= 1; left++) {
          test_trsm_and_trmm(0, 0, left, upper, trans, unit, 2.5);
          test_trsm_and_trmm(1, 0, left, upper, trans, unit, 2.5);
          test_trsm_and_trmm(1, 1, left, upper, trans, unit, 2.5);
        }
      }
    }
  }
  test_trsm_and_trmm(1, 1, 1, 0, 0, 0, 0.0);
  test_complex_right_conj();
  return 0;
}
