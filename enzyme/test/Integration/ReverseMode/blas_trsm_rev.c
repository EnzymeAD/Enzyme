// RUN: if [ %llvmver -ge 12 ]; then %clang -O0 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O1 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O3 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme -mllvm -enzyme-inline=1 | %lli - ; fi

#define ENZ_HEADERS 1
#include "../test_utils.h"
#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern int enzyme_dup, enzyme_const, enzyme_width, enzyme_runtime_activity;
extern void __enzyme_autodiff(void *, ...);

#define CblasRowMajor 101
#define CblasColMajor 102
#define CblasNoTrans 111
#define CblasTrans 112
#define CblasUpper 121
#define CblasLower 122
#define CblasNonUnit 131
#define CblasUnit 132
#define CblasLeft 141
#define CblasRight 142

static inline int mat_idx(int colMajor, int r, int c, int ld) {
  return colMajor ? (r + c * ld) : (r * ld + c);
}

static inline int is_lower_c(char c) { return c == 'L' || c == 'l'; }
static inline int is_left_c(char c) { return c == 'L' || c == 'l'; }
static inline int is_trans_c(char c) {
  return c == 'T' || c == 't' || c == 'C' || c == 'c';
}
static inline int is_unit_c(char c) { return c == 'U' || c == 'u'; }

// --- Pure BLAS reference implementations (zero LAPACK) ---

static int dtrsm_call_count = 0;
static int dscal_call_count = 0;

__attribute__((noinline)) void cblas_dscal(int n, double a, double *x, int ix) {
  dscal_call_count++;
  if (n <= 0)
    return;
  int ox = ix < 0 ? (-n + 1) * ix : 0;
  for (int i = 0; i < n; i++)
    x[ox + i * ix] *= a;
}

__attribute__((noinline)) void dscal_(const int *n, const double *a, double *x,
                                      const int *ix) {
  cblas_dscal(*n, *a, x, *ix);
}

__attribute__((noinline)) void cblas_dcopy(int n, const double *x, int ix,
                                           double *y, int iy) {
  if (n <= 0)
    return;
  int ox = ix < 0 ? (-n + 1) * ix : 0;
  int oy = iy < 0 ? (-n + 1) * iy : 0;
  for (int i = 0; i < n; i++)
    y[oy + i * iy] = x[ox + i * ix];
}

__attribute__((noinline)) void cblas_daxpy(int n, double a, const double *x,
                                           int ix, double *y, int iy) {
  if (n <= 0 || a == 0.0)
    return;
  int ox = ix < 0 ? (-n + 1) * ix : 0;
  int oy = iy < 0 ? (-n + 1) * iy : 0;
  for (int i = 0; i < n; i++)
    y[oy + i * iy] += a * x[ox + i * ix];
}

__attribute__((noinline)) void dcopy_(const int *n, const double *x,
                                      const int *ix, double *y, const int *iy) {
  cblas_dcopy(*n, x, *ix, y, *iy);
}

__attribute__((noinline)) void daxpy_(const int *n, const double *a,
                                      const double *x, const int *ix, double *y,
                                      const int *iy) {
  cblas_daxpy(*n, *a, x, *ix, y, *iy);
}

__attribute__((noinline)) double cblas_ddot(int n, const double *x, int ix,
                                            const double *y, int iy) {
  if (n <= 0)
    return 0.0;
  int ox = ix < 0 ? (-n + 1) * ix : 0;
  int oy = iy < 0 ? (-n + 1) * iy : 0;
  double sum = 0.0;
  for (int i = 0; i < n; i++)
    sum += x[ox + i * ix] * y[oy + i * iy];
  return sum;
}

__attribute__((noinline)) double ddot_(const int *n, const double *x,
                                       const int *ix, const double *y,
                                       const int *iy) {
  return cblas_ddot(*n, x, *ix, y, *iy);
}

static void ref_dgemm_impl(int colMajor, int ta, int tb, int m, int n, int k,
                           double alpha, const double *A, int lda,
                           const double *B, int ldb, double beta, double *C,
                           int ldc) {
  if (m <= 0 || n <= 0)
    return;
  for (int i = 0; i < m; i++) {
    for (int j = 0; j < n; j++) {
      double acc = 0.0;
      if (alpha != 0.0) {
        for (int p = 0; p < k; p++) {
          double a = ta ? A[mat_idx(colMajor, p, i, lda)]
                        : A[mat_idx(colMajor, i, p, lda)];
          double b = tb ? B[mat_idx(colMajor, j, p, ldb)]
                        : B[mat_idx(colMajor, p, j, ldb)];
          acc += a * b;
        }
      }
      int idx = mat_idx(colMajor, i, j, ldc);
      C[idx] = (beta == 0.0 ? 0.0 : beta * C[idx]) + alpha * acc;
    }
  }
}

__attribute__((noinline)) void
dgemm_(const char *ta, const char *tb, const int *m, const int *n, const int *k,
       const double *al, const double *A, const int *lda, const double *B,
       const int *ldb, const double *be, double *C, const int *ldc, size_t l1,
       size_t l2) {
  (void)l1;
  (void)l2;
  ref_dgemm_impl(1, is_trans_c(*ta), is_trans_c(*tb), *m, *n, *k, *al, A, *lda,
                 B, *ldb, *be, C, *ldc);
}

__attribute__((noinline)) void
cblas_dgemm(int lay, int ta, int tb, int m, int n, int k, double al,
            const double *A, int lda, const double *B, int ldb, double be,
            double *C, int ldc) {
  ref_dgemm_impl(lay == CblasColMajor, ta == CblasTrans, tb == CblasTrans, m, n,
                 k, al, A, lda, B, ldb, be, C, ldc);
}

static void ref_dtrsm_impl(int colMajor, int left, int lower, int trans,
                           int unit, int m, int n, double alpha,
                           const double *A, int lda, double *B, int ldb) {
  if (m <= 0 || n <= 0)
    return;
  if (alpha == 0.0) {
    for (int i = 0; i < m; i++)
      for (int j = 0; j < n; j++)
        B[mat_idx(colMajor, i, j, ldb)] = 0.0;
    return;
  }
  for (int i = 0; i < m; i++)
    for (int j = 0; j < n; j++)
      B[mat_idx(colMajor, i, j, ldb)] *= alpha;
  if (left) {
    int effLower = lower ^ trans;
    for (int j = 0; j < n; j++) {
      if (effLower) {
        for (int i = 0; i < m; i++) {
          double s = B[mat_idx(colMajor, i, j, ldb)];
          for (int k = 0; k < i; k++) {
            double a = trans ? A[mat_idx(colMajor, k, i, lda)]
                             : A[mat_idx(colMajor, i, k, lda)];
            s -= a * B[mat_idx(colMajor, k, j, ldb)];
          }
          if (!unit)
            s /= A[mat_idx(colMajor, i, i, lda)];
          B[mat_idx(colMajor, i, j, ldb)] = s;
        }
      } else {
        for (int i = m - 1; i >= 0; i--) {
          double s = B[mat_idx(colMajor, i, j, ldb)];
          for (int k = i + 1; k < m; k++) {
            double a = trans ? A[mat_idx(colMajor, k, i, lda)]
                             : A[mat_idx(colMajor, i, k, lda)];
            s -= a * B[mat_idx(colMajor, k, j, ldb)];
          }
          if (!unit)
            s /= A[mat_idx(colMajor, i, i, lda)];
          B[mat_idx(colMajor, i, j, ldb)] = s;
        }
      }
    }
  } else {
    int effLower = lower ^ trans;
    for (int i = 0; i < m; i++) {
      if (effLower) {
        // X * L = B => solve from j = n-1 down to 0
        for (int j = n - 1; j >= 0; j--) {
          double s = B[mat_idx(colMajor, i, j, ldb)];
          for (int k = j + 1; k < n; k++) {
            double a = trans ? A[mat_idx(colMajor, j, k, lda)]
                             : A[mat_idx(colMajor, k, j, lda)];
            s -= B[mat_idx(colMajor, i, k, ldb)] * a;
          }
          if (!unit)
            s /= A[mat_idx(colMajor, j, j, lda)];
          B[mat_idx(colMajor, i, j, ldb)] = s;
        }
      } else {
        // X * U = B => solve from j = 0 up to n-1
        for (int j = 0; j < n; j++) {
          double s = B[mat_idx(colMajor, i, j, ldb)];
          for (int k = 0; k < j; k++) {
            double a = trans ? A[mat_idx(colMajor, j, k, lda)]
                             : A[mat_idx(colMajor, k, j, lda)];
            s -= B[mat_idx(colMajor, i, k, ldb)] * a;
          }
          if (!unit)
            s /= A[mat_idx(colMajor, j, j, lda)];
          B[mat_idx(colMajor, i, j, ldb)] = s;
        }
      }
    }
  }
}

__attribute__((noinline)) void
dtrsm_(const char *side, const char *uplo, const char *trans, const char *diag,
       const int *m, const int *n, const double *al, const double *A,
       const int *lda, double *B, const int *ldb, size_t l1, size_t l2,
       size_t l3, size_t l4) {
  (void)l1;
  (void)l2;
  (void)l3;
  (void)l4;
  dtrsm_call_count++;
  ref_dtrsm_impl(1, is_left_c(*side), is_lower_c(*uplo), is_trans_c(*trans),
                 is_unit_c(*diag), *m, *n, *al, A, *lda, B, *ldb);
}

__attribute__((noinline)) void cblas_dtrsm(int lay, int side, int uplo,
                                           int trans, int diag, int m, int n,
                                           double al, const double *A, int lda,
                                           double *B, int ldb) {
  ref_dtrsm_impl(lay == CblasColMajor, side == CblasLeft, uplo == CblasLower,
                 trans == CblasTrans, diag == CblasUnit, m, n, al, A, lda, B,
                 ldb);
}

__attribute__((noinline)) void
dtrsv_(const char *uplo, const char *trans, const char *diag, const int *n,
       const double *A, const int *lda, double *x, const int *incx, size_t l1,
       size_t l2, size_t l3) {
  (void)l1;
  (void)l2;
  (void)l3;
  if (*n <= 0)
    return;
  double *v = (double *)malloc((size_t)(*n) * sizeof(double));
  for (int i = 0; i < *n; i++)
    v[i] = x[i * (*incx)];
  ref_dtrsm_impl(1, 1, is_lower_c(*uplo), is_trans_c(*trans), is_unit_c(*diag),
                 *n, 1, 1.0, A, *lda, v, *n);
  for (int i = 0; i < *n; i++)
    x[i * (*incx)] = v[i];
  free(v);
}

__attribute__((noinline)) void cblas_dtrsv(int lay, int uplo, int trans,
                                           int diag, int n, const double *A,
                                           int lda, double *x, int incx) {
  if (n <= 0)
    return;
  int cm = (lay == CblasColMajor);
  double *v = (double *)malloc((size_t)n * sizeof(double));
  for (int i = 0; i < n; i++)
    v[i] = x[i * incx];
  ref_dtrsm_impl(cm, 1, uplo == CblasLower, trans == CblasTrans,
                 diag == CblasUnit, n, 1, 1.0, A, lda, v, cm ? n : 1);
  for (int i = 0; i < n; i++)
    x[i * incx] = v[i];
  free(v);
}

// --- Exact mathematical reverse-mode reference ---

static void expected_trsm_rev(int colMajor, int left, int lower, int trans,
                              int unit, int m, int n, double alpha,
                              const double *A, int lda, const double *B0,
                              int ldb, const double *dX, const double *dA0,
                              double *dA_exp, double *dB_exp) {
  int k = left ? m : n;
  int a_tot = lda * k;
  int b_tot = colMajor ? (ldb * n) : (ldb * m);
  memcpy(dA_exp, dA0, (size_t)a_tot * sizeof(double));
  memcpy(dB_exp, dX, (size_t)b_tot * sizeof(double));
  if (m <= 0 || n <= 0)
    return;

  double *X = (double *)malloc((size_t)b_tot * sizeof(double));
  double *W = (double *)malloc((size_t)b_tot * sizeof(double));
  memcpy(X, B0, (size_t)b_tot * sizeof(double));
  memcpy(W, dX, (size_t)b_tot * sizeof(double));
  ref_dtrsm_impl(colMajor, left, lower, trans, unit, m, n, alpha, A, lda, X,
                 ldb);
  ref_dtrsm_impl(colMajor, left, lower, !trans, unit, m, n, 1.0, A, lda, W,
                 ldb);
  ref_dtrsm_impl(colMajor, left, lower, !trans, unit, m, n, alpha, A, lda,
                 dB_exp, ldb);

  for (int r = 0; r < k; r++) {
    for (int c = 0; c < k; c++) {
      int in_tri = lower ? (unit ? r > c : r >= c) : (unit ? r < c : r <= c);
      if (!in_tri)
        continue;
      double acc = 0.0;
      if (left && !trans) {
        for (int j = 0; j < n; j++)
          acc -= W[mat_idx(colMajor, r, j, ldb)] *
                 X[mat_idx(colMajor, c, j, ldb)];
      } else if (left && trans) {
        for (int j = 0; j < n; j++)
          acc -= X[mat_idx(colMajor, r, j, ldb)] *
                 W[mat_idx(colMajor, c, j, ldb)];
      } else if (!left && !trans) {
        for (int i = 0; i < m; i++)
          acc -= X[mat_idx(colMajor, i, r, ldb)] *
                 W[mat_idx(colMajor, i, c, ldb)];
      } else {
        for (int i = 0; i < m; i++)
          acc -= W[mat_idx(colMajor, i, r, ldb)] *
                 X[mat_idx(colMajor, i, c, ldb)];
      }
      dA_exp[mat_idx(colMajor, r, c, lda)] += acc;
    }
  }
  free(X);
  free(W);
}

static void fill_nan(double *p, int n) {
  for (int i = 0; i < n; i++)
    p[i] = NAN;
}

static void fill_tri_matrix(double *A, int colMajor, int lower, int unit, int k,
                            int lda, double seed, int diag_boost) {
  fill_nan(A, lda * k);
  for (int r = 0; r < k; r++) {
    for (int c = 0; c < k; c++) {
      int in_tri = lower ? (unit ? r > c : r >= c) : (unit ? r < c : r <= c);
      if (!in_tri)
        continue;
      double v = sin(seed + 1.3 * r - 0.7 * c);
      if (diag_boost && r == c)
        v = (v >= 0.0 ? 2.5 : -2.5) + 0.3 * v;
      A[mat_idx(colMajor, r, c, lda)] = v;
    }
  }
}

static void fill_rect_matrix(double *B, int colMajor, int m, int n, int ldb,
                             double seed) {
  int tot = colMajor ? (ldb * n) : (ldb * m);
  fill_nan(B, tot);
  for (int r = 0; r < m; r++)
    for (int c = 0; c < n; c++)
      B[mat_idx(colMajor, r, c, ldb)] = cos(seed + 0.9 * r + 1.7 * c);
}

static void check_mat(const double *got, const double *exp, int tot,
                      const char *tag) {
  for (int i = 0; i < tot; i++) {
    if (isnan(exp[i])) {
      if (!isnan(got[i])) {
        fprintf(stderr, "FAIL %s[%d]: expected NaN sentinel, got %g\n", tag, i,
                got[i]);
        abort();
      }
    } else {
      APPROX_EQ(got[i], exp[i], 1e-9);
    }
  }
}

// --- Differentiated wrapper functions ---

static void w_dtrsm(int side_i, int uplo_i, int trans_i, int diag_i, int m,
                    int n, const double *__restrict__ alpha,
                    double *__restrict__ A, int lda, double *__restrict__ B,
                    int ldb) {
  char s = (char)side_i, u = (char)uplo_i, t = (char)trans_i, d = (char)diag_i;
  dtrsm_(&s, &u, &t, &d, &m, &n, alpha, A, &lda, B, &ldb, 1, 1, 1, 1);
}

static void w_cblas_dtrsm(int lay, int side, int uplo, int trans, int diag,
                          int m, int n, double alpha, double *__restrict__ A,
                          int lda, double *__restrict__ B, int ldb) {
  cblas_dtrsm(lay, side, uplo, trans, diag, m, n, alpha, A, lda, B, ldb);
}

// Overwrites side/uplo/trans/diag pointers, A, and B after dtrsm_ to test
// post-primal caching of by-ref char flags, A, and post-call X (= B).
static void w_dtrsm_ow(char *side, char *uplo, char *trans, char *diag, int m,
                       int n, const double *alpha, double *A, int lda,
                       double *B, int ldb) {
  dtrsm_(side, uplo, trans, diag, &m, &n, alpha, A, &lda, B, &ldb, 1, 1, 1, 1);
  *side = (*side == 'L') ? 'R' : 'L';
  *uplo = (*uplo == 'U') ? 'L' : 'U';
  *trans = (*trans == 'N') ? 'T' : 'N';
  *diag = (*diag == 'N') ? 'U' : 'N';
  A[0] = -999.0;
  B[0] = -888.0;
}

static void test_fortran(void) {
  const char sides[2] = {'L', 'R'};
  const char uplos[2] = {'U', 'L'};
  const char transes[2] = {'N', 'T'};
  const char diags[2] = {'N', 'U'};
  const double alphas[4] = {1.0, 2.75, -1.5, 0.0};
  const int dims[2][2] = {{3, 5}, {5, 3}};

  for (int di = 0; di < 2; di++) {
    int m = dims[di][0], n = dims[di][1];
    int ldb = m + 3;
    int b_tot = ldb * n;
    for (int si = 0; si < 2; si++) {
      int left = si == 0;
      int k = left ? m : n;
      int lda = k + 2;
      int a_tot = lda * k;
      double A[64], dA0[64], dA[64], dA_exp[64];
      double B0[64], B[64], dX[64], dB[64], dB_exp[64];
      for (int ui = 0; ui < 2; ui++) {
        for (int ti = 0; ti < 2; ti++) {
          for (int gi = 0; gi < 2; gi++) {
            fill_tri_matrix(A, 1, ui == 1, gi == 1, k, lda, 1.0 + si + 2 * ui,
                            1);
            fill_tri_matrix(dA0, 1, ui == 1, gi == 1, k, lda, 3.0 + ti, 0);
            fill_rect_matrix(B0, 1, m, n, ldb, 5.0 + gi);
            fill_rect_matrix(dX, 1, m, n, ldb, 7.0 + di);
            for (int ai = 0; ai < 4; ai++) {
              double alpha = alphas[ai];
              expected_trsm_rev(1, left, ui == 1, ti == 1, gi == 1, m, n, alpha,
                                A, lda, B0, ldb, dX, dA0, dA_exp, dB_exp);

              // Active A + B
              memcpy(B, B0, (size_t)b_tot * sizeof(double));
              memcpy(dA, dA0, (size_t)a_tot * sizeof(double));
              memcpy(dB, dX, (size_t)b_tot * sizeof(double));
              __enzyme_autodiff((void *)w_dtrsm, enzyme_const, (int)sides[si],
                                enzyme_const, (int)uplos[ui], enzyme_const,
                                (int)transes[ti], enzyme_const, (int)diags[gi],
                                enzyme_const, m, enzyme_const, n, enzyme_const,
                                &alpha, enzyme_dup, A, dA, enzyme_const, lda,
                                enzyme_dup, B, dB, enzyme_const, ldb);
              check_mat(dA, dA_exp, a_tot, "fortran dA");
              check_mat(dB, dB_exp, b_tot, "fortran dB");

              // Active B only
              if (ai == 1) {
                memcpy(B, B0, (size_t)b_tot * sizeof(double));
                memcpy(dB, dX, (size_t)b_tot * sizeof(double));
                __enzyme_autodiff((void *)w_dtrsm, enzyme_const, (int)sides[si],
                                  enzyme_const, (int)uplos[ui], enzyme_const,
                                  (int)transes[ti], enzyme_const,
                                  (int)diags[gi], enzyme_const, m, enzyme_const,
                                  n, enzyme_const, &alpha, enzyme_const, A,
                                  enzyme_const, lda, enzyme_dup, B, dB,
                                  enzyme_const, ldb);
                check_mat(dB, dB_exp, b_tot, "fortran B-only dB");
              }

              // Active A, const B: dA must stay unchanged
              if (ai == 1) {
                memcpy(B, B0, (size_t)b_tot * sizeof(double));
                memcpy(dA, dA0, (size_t)a_tot * sizeof(double));
                __enzyme_autodiff((void *)w_dtrsm, enzyme_const, (int)sides[si],
                                  enzyme_const, (int)uplos[ui], enzyme_const,
                                  (int)transes[ti], enzyme_const,
                                  (int)diags[gi], enzyme_const, m, enzyme_const,
                                  n, enzyme_const, &alpha, enzyme_dup, A, dA,
                                  enzyme_const, lda, enzyme_const, B,
                                  enzyme_const, ldb);
                check_mat(dA, dA0, a_tot, "fortran const-B dA");
              }
            }
          }
        }
      }
    }
  }
}

static void test_cblas(void) {
  const int layouts[2] = {CblasColMajor, CblasRowMajor};
  const int sides[2] = {CblasLeft, CblasRight};
  const int uplos[2] = {CblasUpper, CblasLower};
  const int transes[2] = {CblasNoTrans, CblasTrans};
  const int diags[2] = {CblasNonUnit, CblasUnit};
  const double alphas[2] = {2.75, 0.0};

  for (int li = 0; li < 2; li++) {
    int colMajor = li == 0;
    int m = 3, n = 5;
    int ldb = (colMajor ? m : n) + 2;
    int b_tot = colMajor ? (ldb * n) : (ldb * m);
    for (int si = 0; si < 2; si++) {
      int left = si == 0;
      int k = left ? m : n;
      int lda = k + 2;
      int a_tot = lda * k;
      double A[64], dA0[64], dA[64], dA_exp[64];
      double B0[64], B[64], dX[64], dB[64], dB_exp[64];
      for (int ui = 0; ui < 2; ui++) {
        for (int ti = 0; ti < 2; ti++) {
          for (int gi = 0; gi < 2; gi++) {
            fill_tri_matrix(A, colMajor, ui == 1, gi == 1, k, lda, 2.0 + li, 1);
            fill_tri_matrix(dA0, colMajor, ui == 1, gi == 1, k, lda, 4.0 + si,
                            0);
            fill_rect_matrix(B0, colMajor, m, n, ldb, 6.0 + ui);
            fill_rect_matrix(dX, colMajor, m, n, ldb, 8.0 + ti);
            for (int ai = 0; ai < 2; ai++) {
              double alpha = alphas[ai];
              expected_trsm_rev(colMajor, left, ui == 1, ti == 1, gi == 1, m, n,
                                alpha, A, lda, B0, ldb, dX, dA0, dA_exp,
                                dB_exp);
              memcpy(B, B0, (size_t)b_tot * sizeof(double));
              memcpy(dA, dA0, (size_t)a_tot * sizeof(double));
              memcpy(dB, dX, (size_t)b_tot * sizeof(double));
              __enzyme_autodiff((void *)w_cblas_dtrsm, enzyme_const,
                                layouts[li], enzyme_const, sides[si],
                                enzyme_const, uplos[ui], enzyme_const,
                                transes[ti], enzyme_const, diags[gi],
                                enzyme_const, m, enzyme_const, n, enzyme_const,
                                alpha, enzyme_dup, A, dA, enzyme_const, lda,
                                enzyme_dup, B, dB, enzyme_const, ldb);
              check_mat(dA, dA_exp, a_tot, "cblas dA");
              check_mat(dB, dB_exp, b_tot, "cblas dB");
            }
          }
        }
      }
    }
  }
}

static void test_overwrite_and_edges_and_vec(void) {
  // 1. Overwritten char flags + overwritten A and B after dtrsm_
  {
    int m = 3, n = 4;
    for (int si = 0; si < 2; si++) {
      int left = si == 0;
      int k = left ? m : n;
      int lda = k + 1, ldb = m + 2;
      int a_tot = lda * k, b_tot = ldb * n;
      double A0[32], A[32], dA0[32], dA[32], dA_exp[32];
      double B0[32], B[32], dX[32], dB[32], dB_exp[32];
      fill_tri_matrix(A0, 1, si, 0, k, lda, 1.5, 1);
      fill_tri_matrix(dA0, 1, si, 0, k, lda, 2.5, 0);
      fill_rect_matrix(B0, 1, m, n, ldb, 3.5);
      fill_rect_matrix(dX, 1, m, n, ldb, 4.5);
      double alpha = -1.25;
      // Note: w_dtrsm_ow overwrites A[0] and B[0] with constants after dtrsm_,
      // so the reverse pass zeroes dA[0] and dB[0] BEFORE the trsm adjoint!
      double dX_eff[32], dA0_eff[32];
      memcpy(dX_eff, dX, (size_t)b_tot * sizeof(double));
      memcpy(dA0_eff, dA0, (size_t)a_tot * sizeof(double));
      dX_eff[0] = 0.0;
      dA0_eff[0] = 0.0;
      expected_trsm_rev(1, left, si, 1, 0, m, n, alpha, A0, lda, B0, ldb,
                        dX_eff, dA0_eff, dA_exp, dB_exp);

      memcpy(A, A0, (size_t)a_tot * sizeof(double));
      memcpy(B, B0, (size_t)b_tot * sizeof(double));
      memcpy(dA, dA0, (size_t)a_tot * sizeof(double));
      memcpy(dB, dX, (size_t)b_tot * sizeof(double));
      char side = left ? 'L' : 'R';
      char uplo = si ? 'L' : 'U';
      char trans = 'T';
      char diag = 'N';
      __enzyme_autodiff((void *)w_dtrsm_ow, enzyme_const, &side, enzyme_const,
                        &uplo, enzyme_const, &trans, enzyme_const, &diag,
                        enzyme_const, m, enzyme_const, n, enzyme_const, &alpha,
                        enzyme_dup, A, dA, enzyme_const, lda, enzyme_dup, B, dB,
                        enzyme_const, ldb);
      check_mat(dA, dA_exp, a_tot, "ow dA");
      check_mat(dB, dB_exp, b_tot, "ow dB");
    }
  }

  // 2. Edge dims: m=0, n=0, and 1x1 unit triangular (effK == 0 -> dA untouched)
  {
    double A[4] = {NAN, NAN, NAN, NAN};
    double dA[4] = {NAN, NAN, NAN, NAN};
    double B[4] = {2.0, 3.0, 4.0, 5.0};
    double dB[4] = {1.5, -2.5, 3.5, -4.5};
    double a3 = 3.0, a2 = 2.0;
    __enzyme_autodiff((void *)w_dtrsm, enzyme_const, (int)'L', enzyme_const,
                      (int)'U', enzyme_const, (int)'N', enzyme_const, (int)'U',
                      enzyme_const, 1, enzyme_const, 2, enzyme_const, &a3,
                      enzyme_dup, A, dA, enzyme_const, 1, enzyme_dup, B, dB,
                      enzyme_const, 1);
    if (!isnan(dA[0])) {
      fprintf(stderr, "FAIL 1x1 unit dA[0] modified: %g\n", dA[0]);
      abort();
    }
    APPROX_EQ(dB[0], 4.5, 1e-12);
    APPROX_EQ(dB[1], -7.5, 1e-12);

    // m = 0 and n = 0 must be no-ops
    __enzyme_autodiff((void *)w_dtrsm, enzyme_const, (int)'L', enzyme_const,
                      (int)'U', enzyme_const, (int)'N', enzyme_const, (int)'N',
                      enzyme_const, 0, enzyme_const, 2, enzyme_const, &a2,
                      enzyme_dup, A, dA, enzyme_const, 1, enzyme_dup, B, dB,
                      enzyme_const, 1);
    __enzyme_autodiff((void *)w_dtrsm, enzyme_const, (int)'R', enzyme_const,
                      (int)'L', enzyme_const, (int)'T', enzyme_const, (int)'N',
                      enzyme_const, 2, enzyme_const, 0, enzyme_const, &a2,
                      enzyme_dup, A, dA, enzyme_const, 1, enzyme_dup, B, dB,
                      enzyme_const, 2);
  }

  // 3. Vector reverse mode (width 2)
  {
    int m = 3, n = 4, lda = 5, ldb = 5;
    int a_tot = lda * m, b_tot = ldb * n;
    double A[32], B0[32], B[32];
    double dA0[2][32], dA[2][32], dA_exp[2][32];
    double dX[2][32], dB[2][32], dB_exp[2][32];
    double a25 = 2.5;
    fill_tri_matrix(A, 1, 1, 0, m, lda, 1.1, 1);
    fill_rect_matrix(B0, 1, m, n, ldb, 2.2);
    for (int w = 0; w < 2; w++) {
      fill_tri_matrix(dA0[w], 1, 1, 0, m, lda, 3.3 + w, 0);
      fill_rect_matrix(dX[w], 1, m, n, ldb, 4.4 + w);
      expected_trsm_rev(1, 1, 1, 0, 0, m, n, a25, A, lda, B0, ldb, dX[w],
                        dA0[w], dA_exp[w], dB_exp[w]);
      memcpy(dA[w], dA0[w], (size_t)a_tot * sizeof(double));
      memcpy(dB[w], dX[w], (size_t)b_tot * sizeof(double));
    }
    memcpy(B, B0, (size_t)b_tot * sizeof(double));
    __enzyme_autodiff((void *)w_dtrsm, enzyme_width, 2, enzyme_const, (int)'L',
                      enzyme_const, (int)'L', enzyme_const, (int)'N',
                      enzyme_const, (int)'N', enzyme_const, m, enzyme_const, n,
                      enzyme_const, &a25, enzyme_dup, A, dA[0], dA[1],
                      enzyme_const, lda, enzyme_dup, B, dB[0], dB[1],
                      enzyme_const, ldb);
    for (int w = 0; w < 2; w++) {
      check_mat(dA[w], dA_exp[w], a_tot, "vec dA");
      check_mat(dB[w], dB_exp[w], b_tot, "vec dB");
    }
  }

  // 4. Runtime activity: passing A == dA skips updating A while still updating dB.
  {
    int m = 3, n = 4, lda = 5, ldb = 5;
    int a_tot = lda * m, b_tot = ldb * n;
    double A0[32], A[32], B0[32], B[32], dX[32], dB[32], dA_dummy[32],
        dA_exp[32], dB_exp[32];
    double a225 = 2.25;
    fill_tri_matrix(A0, 1, 0, 0, m, lda, 1.9, 1);
    fill_tri_matrix(dA_dummy, 1, 0, 0, m, lda, 0.0, 0);
    fill_rect_matrix(B0, 1, m, n, ldb, 2.3);
    fill_rect_matrix(dX, 1, m, n, ldb, 3.7);
    expected_trsm_rev(1, 1, 0, 0, 0, m, n, a225, A0, lda, B0, ldb, dX, dA_dummy,
                      dA_exp, dB_exp);
    memcpy(A, A0, (size_t)a_tot * sizeof(double));
    memcpy(B, B0, (size_t)b_tot * sizeof(double));
    memcpy(dB, dX, (size_t)b_tot * sizeof(double));
    __enzyme_autodiff((void *)w_dtrsm, enzyme_runtime_activity, enzyme_const,
                      (int)'L', enzyme_const, (int)'U', enzyme_const, (int)'N',
                      enzyme_const, (int)'N', enzyme_const, m, enzyme_const, n,
                      enzyme_const, &a225, enzyme_dup, A, A, enzyme_const, lda,
                      enzyme_dup, B, dB, enzyme_const, ldb);
    check_mat(A, A0, a_tot, "rtact A unchanged");
    check_mat(dB, dB_exp, b_tot, "rtact dB");

    // 5. Single reverse trsm call (1 primal + 1 reverse = 2 total), both for
    // regular autodiff and runtime-active autodiff (and 0 dscal when alpha=1).
    double a1 = 1.0, a0 = 0.0;
    double dA[32];
    memcpy(dA, dA_dummy, (size_t)a_tot * sizeof(double));
    memcpy(B, B0, (size_t)b_tot * sizeof(double));
    memcpy(dB, dX, (size_t)b_tot * sizeof(double));
    dtrsm_call_count = 0;
    dscal_call_count = 0;
    __enzyme_autodiff((void *)w_dtrsm, enzyme_const, (int)'L', enzyme_const,
                      (int)'U', enzyme_const, (int)'N', enzyme_const, (int)'N',
                      enzyme_const, m, enzyme_const, n, enzyme_const, &a1,
                      enzyme_dup, A0, dA, enzyme_const, lda, enzyme_dup, B, dB,
                      enzyme_const, ldb);
    if (dtrsm_call_count != 2 || dscal_call_count != 0)
      abort();

    memcpy(dA, dA_dummy, (size_t)a_tot * sizeof(double));
    memcpy(B, B0, (size_t)b_tot * sizeof(double));
    memcpy(dB, dX, (size_t)b_tot * sizeof(double));
    dtrsm_call_count = 0;
    __enzyme_autodiff((void *)w_dtrsm, enzyme_runtime_activity, enzyme_const,
                      (int)'L', enzyme_const, (int)'U', enzyme_const, (int)'N',
                      enzyme_const, (int)'N', enzyme_const, m, enzyme_const, n,
                      enzyme_const, &a225, enzyme_dup, A, dA, enzyme_const, lda,
                      enzyme_dup, B, dB, enzyme_const, ldb);
    if (dtrsm_call_count != 2)
      abort();
    check_mat(dA, dA_exp, a_tot, "rtact both active dA");
    check_mat(dB, dB_exp, b_tot, "rtact both active dB");

    // alpha = 0 skips reverse trsm (even on singular A) and clears NaNs in dB.
    double Asing[32];
    memset(Asing, 0, sizeof(Asing));
    memcpy(dA, dA_dummy, (size_t)a_tot * sizeof(double));
    memcpy(B, B0, (size_t)b_tot * sizeof(double));
    for (int i = 0; i < b_tot; i++)
      dB[i] = NAN;
    dtrsm_call_count = 0;
    __enzyme_autodiff((void *)w_dtrsm, enzyme_const, (int)'L', enzyme_const,
                      (int)'U', enzyme_const, (int)'N', enzyme_const, (int)'N',
                      enzyme_const, m, enzyme_const, n, enzyme_const, &a0,
                      enzyme_dup, Asing, dA, enzyme_const, lda, enzyme_dup, B,
                      dB, enzyme_const, ldb);
    if (dtrsm_call_count != 1)
      abort();
    for (int j = 0; j < n; j++)
      for (int i = 0; i < m; i++)
        APPROX_EQ(dB[i + j * ldb], 0.0, 1e-12);
    check_mat(dA, dA_dummy, a_tot, "alpha=0 dA unchanged");
  }
}

static double expected_trsm_dalpha(int colMajor, int left, int lower, int trans,
                                   int unit, int m, int n, const double *A,
                                   int lda, const double *B0, int ldb,
                                   const double *dX) {
  if (m <= 0 || n <= 0)
    return 0.0;
  int b_tot = colMajor ? (ldb * n) : (ldb * m);
  double *Y = (double *)malloc((size_t)b_tot * sizeof(double));
  memcpy(Y, B0, (size_t)b_tot * sizeof(double));
  ref_dtrsm_impl(colMajor, left, lower, trans, unit, m, n, 1.0, A, lda, Y, ldb);
  double acc = 0.0;
  for (int i = 0; i < m; i++)
    for (int j = 0; j < n; j++)
      acc += dX[mat_idx(colMajor, i, j, ldb)] * Y[mat_idx(colMajor, i, j, ldb)];
  free(Y);
  return acc;
}

static void test_active_alpha(void) {
  const char sides_c[2] = {'L', 'R'};
  const char uplos_c[2] = {'U', 'L'};
  const char transes_c[2] = {'N', 'T'};
  const char diags_c[2] = {'N', 'U'};
  const int layouts[2] = {CblasColMajor, CblasRowMajor};
  const int sides[2] = {CblasLeft, CblasRight};
  const int uplos[2] = {CblasUpper, CblasLower};
  const int transes[2] = {CblasNoTrans, CblasTrans};
  const int diags[2] = {CblasNonUnit, CblasUnit};
  const double alphas[3] = {2.75, -1.5, 0.0};

  // 1. Fortran dtrsm_ across all 16 {L,R}x{U,L}x{N,T}x{N,U}, nonzero & zero
  //    alpha, with A both active and inactive.
  {
    int m = 3, n = 5;
    int ldb = m + 3;
    int b_tot = ldb * n;
    for (int si = 0; si < 2; si++) {
      int left = si == 0;
      int k = left ? m : n;
      int lda = k + 2;
      int a_tot = lda * k;
      double A[64], dA0[64], dA[64], dA_exp[64];
      double B0[64], B[64], dX[64], dB[64], dB_exp[64];
      for (int ui = 0; ui < 2; ui++) {
        for (int ti = 0; ti < 2; ti++) {
          for (int gi = 0; gi < 2; gi++) {
            fill_tri_matrix(A, 1, ui == 1, gi == 1, k, lda, 1.2 + si + 2 * ui,
                            1);
            fill_tri_matrix(dA0, 1, ui == 1, gi == 1, k, lda, 3.1 + ti, 0);
            fill_rect_matrix(B0, 1, m, n, ldb, 5.3 + gi);
            fill_rect_matrix(dX, 1, m, n, ldb, 7.1 + si);
            double dalpha_inc = expected_trsm_dalpha(
                1, left, ui == 1, ti == 1, gi == 1, m, n, A, lda, B0, ldb, dX);
            for (int ai = 0; ai < 3; ai++) {
              double alpha = alphas[ai];
              expected_trsm_rev(1, left, ui == 1, ti == 1, gi == 1, m, n, alpha,
                                A, lda, B0, ldb, dX, dA0, dA_exp, dB_exp);

              // Active alpha + A + B
              double dalpha = 0.5;
              memcpy(B, B0, (size_t)b_tot * sizeof(double));
              memcpy(dA, dA0, (size_t)a_tot * sizeof(double));
              memcpy(dB, dX, (size_t)b_tot * sizeof(double));
              __enzyme_autodiff((void *)w_dtrsm, enzyme_const, (int)sides_c[si],
                                enzyme_const, (int)uplos_c[ui], enzyme_const,
                                (int)transes_c[ti], enzyme_const,
                                (int)diags_c[gi], enzyme_const, m, enzyme_const,
                                n, enzyme_dup, &alpha, &dalpha, enzyme_dup, A,
                                dA, enzyme_const, lda, enzyme_dup, B, dB,
                                enzyme_const, ldb);
              APPROX_EQ(dalpha, 0.5 + dalpha_inc, 1e-9);
              check_mat(dA, dA_exp, a_tot, "fortran alpha+A+B dA");
              check_mat(dB, dB_exp, b_tot, "fortran alpha+A+B dB");

              // Active alpha + B (const A)
              dalpha = -0.25;
              memcpy(B, B0, (size_t)b_tot * sizeof(double));
              memcpy(dB, dX, (size_t)b_tot * sizeof(double));
              __enzyme_autodiff((void *)w_dtrsm, enzyme_const, (int)sides_c[si],
                                enzyme_const, (int)uplos_c[ui], enzyme_const,
                                (int)transes_c[ti], enzyme_const,
                                (int)diags_c[gi], enzyme_const, m, enzyme_const,
                                n, enzyme_dup, &alpha, &dalpha, enzyme_const, A,
                                enzyme_const, lda, enzyme_dup, B, dB,
                                enzyme_const, ldb);
              APPROX_EQ(dalpha, -0.25 + dalpha_inc, 1e-9);
              check_mat(dB, dB_exp, b_tot, "fortran alpha+B dB");
            }
          }
        }
      }
    }
  }

  // 2. CBLAS ColMajor & RowMajor (alpha by value via enzyme_out) across all 16
  //    flag combinations, including alpha == 0.
  {
    extern double __enzyme_autodiff_f(void *, ...) __asm__("__enzyme_autodiff");
    for (int li = 0; li < 2; li++) {
      int colMajor = li == 0;
      int m = 3, n = 5;
      int ldb = (colMajor ? m : n) + 2;
      int b_tot = colMajor ? (ldb * n) : (ldb * m);
      for (int si = 0; si < 2; si++) {
        int left = si == 0;
        int k = left ? m : n;
        int lda = k + 2;
        int a_tot = lda * k;
        double A[64], dA0[64], dA[64], dA_exp[64];
        double B0[64], B[64], dX[64], dB[64], dB_exp[64];
        for (int ui = 0; ui < 2; ui++) {
          for (int ti = 0; ti < 2; ti++) {
            for (int gi = 0; gi < 2; gi++) {
              fill_tri_matrix(A, colMajor, ui == 1, gi == 1, k, lda, 2.3 + li,
                              1);
              fill_tri_matrix(dA0, colMajor, ui == 1, gi == 1, k, lda, 4.1 + si,
                              0);
              fill_rect_matrix(B0, colMajor, m, n, ldb, 6.2 + ui);
              fill_rect_matrix(dX, colMajor, m, n, ldb, 8.4 + ti);
              double dalpha_exp = expected_trsm_dalpha(
                  colMajor, left, ui == 1, ti == 1, gi == 1, m, n, A, lda, B0,
                  ldb, dX);
              for (int ai = 0; ai < 3; ai += 2) {
                double alpha = alphas[ai];
                expected_trsm_rev(colMajor, left, ui == 1, ti == 1, gi == 1, m,
                                  n, alpha, A, lda, B0, ldb, dX, dA0, dA_exp,
                                  dB_exp);
                memcpy(B, B0, (size_t)b_tot * sizeof(double));
                memcpy(dA, dA0, (size_t)a_tot * sizeof(double));
                memcpy(dB, dX, (size_t)b_tot * sizeof(double));
                double dalpha = __enzyme_autodiff_f(
                    (void *)w_cblas_dtrsm, enzyme_const, layouts[li],
                    enzyme_const, sides[si], enzyme_const, uplos[ui],
                    enzyme_const, transes[ti], enzyme_const, diags[gi],
                    enzyme_const, m, enzyme_const, n, alpha, enzyme_dup, A, dA,
                    enzyme_const, lda, enzyme_dup, B, dB, enzyme_const, ldb);
                APPROX_EQ(dalpha, dalpha_exp, 1e-9);
                check_mat(dA, dA_exp, a_tot, "cblas alpha+A+B dA");
                check_mat(dB, dB_exp, b_tot, "cblas alpha+A+B dB");
              }
            }
          }
        }
      }
    }
  }

  // 3. Dual pre-primal (cache.input.B) + post-primal (cache.B) caching:
  //    w_dtrsm_ow overwrites flags, A, and B after dtrsm_, while alpha, A,
  //    and B are all active.
  {
    int m = 3, n = 4;
    for (int si = 0; si < 2; si++) {
      int left = si == 0;
      int k = left ? m : n;
      int lda = k + 1, ldb = m + 2;
      int a_tot = lda * k, b_tot = ldb * n;
      double A0[32], A[32], dA0[32], dA[32], dA_exp[32];
      double B0[32], B[32], dX[32], dB[32], dB_exp[32];
      fill_tri_matrix(A0, 1, si, 0, k, lda, 1.5, 1);
      fill_tri_matrix(dA0, 1, si, 0, k, lda, 2.5, 0);
      fill_rect_matrix(B0, 1, m, n, ldb, 3.5);
      fill_rect_matrix(dX, 1, m, n, ldb, 4.5);
      double alpha = -1.25;
      double dX_eff[32], dA0_eff[32];
      memcpy(dX_eff, dX, (size_t)b_tot * sizeof(double));
      memcpy(dA0_eff, dA0, (size_t)a_tot * sizeof(double));
      dX_eff[0] = 0.0;
      dA0_eff[0] = 0.0;
      expected_trsm_rev(1, left, si, 1, 0, m, n, alpha, A0, lda, B0, ldb,
                        dX_eff, dA0_eff, dA_exp, dB_exp);
      double dalpha_inc =
          expected_trsm_dalpha(1, left, si, 1, 0, m, n, A0, lda, B0, ldb, dX_eff);

      double dalpha = 1.25;
      memcpy(A, A0, (size_t)a_tot * sizeof(double));
      memcpy(B, B0, (size_t)b_tot * sizeof(double));
      memcpy(dA, dA0, (size_t)a_tot * sizeof(double));
      memcpy(dB, dX, (size_t)b_tot * sizeof(double));
      char side = left ? 'L' : 'R';
      char uplo = si ? 'L' : 'U';
      char trans = 'T';
      char diag = 'N';
      __enzyme_autodiff((void *)w_dtrsm_ow, enzyme_const, &side, enzyme_const,
                        &uplo, enzyme_const, &trans, enzyme_const, &diag,
                        enzyme_const, m, enzyme_const, n, enzyme_dup, &alpha,
                        &dalpha, enzyme_dup, A, dA, enzyme_const, lda,
                        enzyme_dup, B, dB, enzyme_const, ldb);
      APPROX_EQ(dalpha, 1.25 + dalpha_inc, 1e-9);
      check_mat(dA, dA_exp, a_tot, "ow alpha+A+B dA");
      check_mat(dB, dB_exp, b_tot, "ow alpha+A+B dB");
    }
  }

  // 4. Runtime activity with alpha:
  //    (a) alpha == dalpha skips updating alpha while still updating dA and dB;
  //    (b) alpha != dalpha and A == dA updates dalpha and dB without touching A.
  {
    int m = 3, n = 4, lda = 5, ldb = 5;
    int a_tot = lda * m, b_tot = ldb * n;
    double A0[32], A[32], dA0[32], dA[32], dA_exp[32];
    double B0[32], B[32], dX[32], dB[32], dB_exp[32];
    fill_tri_matrix(A0, 1, 0, 0, m, lda, 1.9, 1);
    fill_tri_matrix(dA0, 1, 0, 0, m, lda, 0.7, 0);
    fill_rect_matrix(B0, 1, m, n, ldb, 2.3);
    fill_rect_matrix(dX, 1, m, n, ldb, 3.7);
    double alpha = 2.25;
    expected_trsm_rev(1, 1, 0, 0, 0, m, n, alpha, A0, lda, B0, ldb, dX, dA0,
                      dA_exp, dB_exp);
    double dalpha_inc =
        expected_trsm_dalpha(1, 1, 0, 0, 0, m, n, A0, lda, B0, ldb, dX);

    // (a) alpha runtime-inactive
    memcpy(A, A0, (size_t)a_tot * sizeof(double));
    memcpy(dA, dA0, (size_t)a_tot * sizeof(double));
    memcpy(B, B0, (size_t)b_tot * sizeof(double));
    memcpy(dB, dX, (size_t)b_tot * sizeof(double));
    __enzyme_autodiff((void *)w_dtrsm, enzyme_runtime_activity, enzyme_const,
                      (int)'L', enzyme_const, (int)'U', enzyme_const, (int)'N',
                      enzyme_const, (int)'N', enzyme_const, m, enzyme_const, n,
                      enzyme_dup, &alpha, &alpha, enzyme_dup, A, dA,
                      enzyme_const, lda, enzyme_dup, B, dB, enzyme_const, ldb);
    APPROX_EQ(alpha, 2.25, 1e-12);
    check_mat(dA, dA_exp, a_tot, "rtact inactive-alpha dA");
    check_mat(dB, dB_exp, b_tot, "rtact inactive-alpha dB");

    // (b) alpha runtime-active, A runtime-inactive
    double dalpha = 0.0;
    memcpy(A, A0, (size_t)a_tot * sizeof(double));
    memcpy(B, B0, (size_t)b_tot * sizeof(double));
    memcpy(dB, dX, (size_t)b_tot * sizeof(double));
    __enzyme_autodiff((void *)w_dtrsm, enzyme_runtime_activity, enzyme_const,
                      (int)'L', enzyme_const, (int)'U', enzyme_const, (int)'N',
                      enzyme_const, (int)'N', enzyme_const, m, enzyme_const, n,
                      enzyme_dup, &alpha, &dalpha, enzyme_dup, A, A,
                      enzyme_const, lda, enzyme_dup, B, dB, enzyme_const, ldb);
    APPROX_EQ(dalpha, dalpha_inc, 1e-9);
    check_mat(A, A0, a_tot, "rtact active-alpha A unchanged");
    check_mat(dB, dB_exp, b_tot, "rtact active-alpha dB");

    // (c) Empty dim m=0: dalpha unchanged
    double dalpha0 = 3.5;
    __enzyme_autodiff((void *)w_dtrsm, enzyme_const, (int)'L', enzyme_const,
                      (int)'U', enzyme_const, (int)'N', enzyme_const, (int)'N',
                      enzyme_const, 0, enzyme_const, n, enzyme_dup, &alpha,
                      &dalpha0, enzyme_dup, A, dA, enzyme_const, lda,
                      enzyme_dup, B, dB, enzyme_const, ldb);
    APPROX_EQ(dalpha0, 3.5, 1e-12);
  }
}

int main(void) {
  test_fortran();
  test_cblas();
  test_overwrite_and_edges_and_vec();
  test_active_alpha();
  printf("ALL PASSED\n");
  return 0;
}
