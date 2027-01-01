// RUN: if [ %llvmver -ge 12 ]; then %clang -O0 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern void __enzyme_autodiff(void *, ...);
extern int enzyme_const, enzyme_dup;

static int is_lower(char u) { return u == 'L' || u == 'l'; }
static int is_nt(char t) { return t == 'N' || t == 'n'; }
static int is_left(char s) { return s == 'L' || s == 'l'; }
static int is_unit(char d) { return d == 'U' || d == 'u'; }

static int idx2(int colMajor, int r, int c, int ld) {
  return colMajor ? (r + c * ld) : (r * ld + c);
}

static void ref_axpy(int n, double a, const double *x, int ix, double *y,
                     int iy) {
  for (int i = 0; i < n; i++)
    y[i * iy] += a * x[i * ix];
}
static void ref_gemm(int cm, int tA, int tB, int m, int n, int k, double alpha,
                     const double *A, int lda, const double *B, int ldb,
                     double beta, double *C, int ldc) {
  for (int j = 0; j < n; j++)
    for (int i = 0; i < m; i++) {
      double s = 0.0;
      for (int p = 0; p < k; p++) {
        int ar = tA ? p : i, ac = tA ? i : p;
        int br = tB ? j : p, bc = tB ? p : j;
        s += A[idx2(cm, ar, ac, lda)] * B[idx2(cm, br, bc, ldb)];
      }
      int id = idx2(cm, i, j, ldc);
      C[id] = alpha * s + (beta == 0.0 ? 0.0 : beta * C[id]);
    }
}
static double read_tri(int cm, int lo, int tr, int unit, const double *A,
                       int lda, int i, int j) {
  int r = tr ? j : i, c = tr ? i : j;
  if (r == c)
    return unit ? 1.0 : A[idx2(cm, r, c, lda)];
  if (lo ? (r < c) : (r > c))
    return 0.0;
  return A[idx2(cm, r, c, lda)];
}
static void ref_trmm(int cm, int left, int lo, int tr, int unit, int m, int n,
                     double alpha, const double *A, int lda, double *B,
                     int ldb) {
  if (m <= 0 || n <= 0)
    return;
  if (alpha == 0.0) {
    for (int j = 0; j < n; j++)
      for (int i = 0; i < m; i++)
        B[idx2(cm, i, j, ldb)] = 0.0;
    return;
  }
  double *T = malloc((size_t)(m * n) * sizeof(double));
  for (int j = 0; j < n; j++)
    for (int i = 0; i < m; i++)
      T[i + j * m] = B[idx2(cm, i, j, ldb)];
  for (int j = 0; j < n; j++)
    for (int i = 0; i < m; i++) {
      double s = 0.0;
      if (left) {
        for (int k = 0; k < m; k++)
          s += read_tri(cm, lo, tr, unit, A, lda, i, k) * T[k + j * m];
      } else {
        for (int k = 0; k < n; k++)
          s += T[i + k * m] * read_tri(cm, lo, tr, unit, A, lda, k, j);
      }
      B[idx2(cm, i, j, ldb)] = alpha * s;
    }
  free(T);
}
static void ref_trsm(int cm, int left, int lo, int tr, int unit, int m, int n,
                     double alpha, const double *A, int lda, double *B,
                     int ldb) {
  if (m <= 0 || n <= 0)
    return;
  if (alpha == 0.0) {
    for (int j = 0; j < n; j++)
      for (int i = 0; i < m; i++)
        B[idx2(cm, i, j, ldb)] = 0.0;
    return;
  }
  for (int j = 0; j < n; j++)
    for (int i = 0; i < m; i++)
      B[idx2(cm, i, j, ldb)] *= alpha;
  int opLo = (lo != tr);
  if (left) {
    for (int j = 0; j < n; j++) {
      for (int step = 0; step < m; step++) {
        int i = opLo ? step : (m - 1 - step);
        double s = B[idx2(cm, i, j, ldb)];
        int p0 = opLo ? 0 : (i + 1), p1 = opLo ? i : m;
        for (int p = p0; p < p1; p++)
          s -=
              read_tri(cm, lo, tr, unit, A, lda, i, p) * B[idx2(cm, p, j, ldb)];
        B[idx2(cm, i, j, ldb)] = unit ? s : (s / A[idx2(cm, i, i, lda)]);
      }
    }
  } else {
    for (int i = 0; i < m; i++) {
      for (int step = 0; step < n; step++) {
        int j = opLo ? (n - 1 - step) : step;
        double s = B[idx2(cm, i, j, ldb)];
        int p0 = opLo ? (j + 1) : 0, p1 = opLo ? n : j;
        for (int p = p0; p < p1; p++)
          s -=
              B[idx2(cm, i, p, ldb)] * read_tri(cm, lo, tr, unit, A, lda, p, j);
        B[idx2(cm, i, j, ldb)] = unit ? s : (s / A[idx2(cm, j, j, lda)]);
      }
    }
  }
}

__attribute__((noinline)) void daxpy_(const int *n, const double *a,
                                      const double *x, const int *ix, double *y,
                                      const int *iy) {
  ref_axpy(*n, *a, x, *ix, y, *iy);
}
__attribute__((noinline)) void dscal_(const int *n, const double *a, double *x,
                                      const int *ix) {
  for (int i = 0; i < *n; i++)
    x[i * (*ix)] *= *a;
}
__attribute__((noinline)) double ddot_(const int *n, const double *x,
                                       const int *ix, const double *y,
                                       const int *iy) {
  double s = 0.0;
  for (int i = 0; i < *n; i++)
    s += x[i * (*ix)] * y[i * (*iy)];
  return s;
}
__attribute__((noinline)) void
dgemm_(const char *ta, const char *tb, const int *m, const int *n, const int *k,
       const double *a, const double *A, const int *lda, const double *B,
       const int *ldb, const double *b, double *C, const int *ldc, int l1,
       int l2) {
  (void)l1;
  (void)l2;
  ref_gemm(1, !is_nt(*ta), !is_nt(*tb), *m, *n, *k, *a, A, *lda, B, *ldb, *b, C,
           *ldc);
}
__attribute__((noinline)) void
dtrmm_(const char *s, const char *u, const char *t, const char *d, const int *m,
       const int *n, const double *a, const double *A, const int *lda,
       double *B, const int *ldb, int l1, int l2, int l3, int l4) {
  (void)l1;
  (void)l2;
  (void)l3;
  (void)l4;
  ref_trmm(1, is_left(*s), is_lower(*u), !is_nt(*t), is_unit(*d), *m, *n, *a, A,
           *lda, B, *ldb);
}
__attribute__((noinline)) void
dtrsm_(const char *s, const char *u, const char *t, const char *d, const int *m,
       const int *n, const double *a, const double *A, const int *lda,
       double *B, const int *ldb, int l1, int l2, int l3, int l4) {
  (void)l1;
  (void)l2;
  (void)l3;
  (void)l4;
  ref_trsm(1, is_left(*s), is_lower(*u), !is_nt(*t), is_unit(*d), *m, *n, *a, A,
           *lda, B, *ldb);
}
__attribute__((noinline)) void
dtrtrs_(const char *u, const char *t, const char *d, const int *n,
        const int *nrhs, const double *A, const int *lda, double *B,
        const int *ldb, int *info, int l1, int l2, int l3) {
  (void)l1;
  (void)l2;
  (void)l3;
  *info = 0;
  ref_trsm(1, 1, is_lower(*u), !is_nt(*t), is_unit(*d), *n, *nrhs, 1.0, A, *lda,
           B, *ldb);
}
__attribute__((noinline)) void dtrmv_(const char *u, const char *t,
                                      const char *d, const int *n,
                                      const double *A, const int *lda,
                                      double *x, const int *incx, int l1,
                                      int l2, int l3) {
  (void)l1;
  (void)l2;
  (void)l3;
  if (*n <= 0)
    return;
  double *v = malloc((size_t)(*n) * sizeof(double));
  for (int i = 0; i < *n; i++)
    v[i] = x[i * (*incx)];
  ref_trmm(1, 1, is_lower(*u), !is_nt(*t), is_unit(*d), *n, 1, 1.0, A, *lda, v,
           *n);
  for (int i = 0; i < *n; i++)
    x[i * (*incx)] = v[i];
  free(v);
}
__attribute__((noinline)) void dtrsv_(const char *u, const char *t,
                                      const char *d, const int *n,
                                      const double *A, const int *lda,
                                      double *x, const int *incx, int l1,
                                      int l2, int l3) {
  (void)l1;
  (void)l2;
  (void)l3;
  if (*n <= 0)
    return;
  double *v = malloc((size_t)(*n) * sizeof(double));
  for (int i = 0; i < *n; i++)
    v[i] = x[i * (*incx)];
  ref_trsm(1, 1, is_lower(*u), !is_nt(*t), is_unit(*d), *n, 1, 1.0, A, *lda, v,
           *n);
  for (int i = 0; i < *n; i++)
    x[i * (*incx)] = v[i];
  free(v);
}
__attribute__((noinline)) void cblas_daxpy(int n, double a, const double *x,
                                           int ix, double *y, int iy) {
  ref_axpy(n, a, x, ix, y, iy);
}
__attribute__((noinline)) void cblas_dscal(int n, double a, double *x, int ix) {
  for (int i = 0; i < n; i++)
    x[i * ix] *= a;
}
__attribute__((noinline)) void cblas_dgemm(int lay, int ta, int tb, int m,
                                           int n, int k, double a,
                                           const double *A, int lda,
                                           const double *B, int ldb, double b,
                                           double *C, int ldc) {
  ref_gemm(lay == 102, ta != 111, tb != 111, m, n, k, a, A, lda, B, ldb, b, C,
           ldc);
}
__attribute__((noinline)) void cblas_dtrsm(int lay, int s, int u, int t, int d,
                                           int m, int n, double a,
                                           const double *A, int lda, double *B,
                                           int ldb) {
  ref_trsm(lay == 102, s == 141, u == 122, t != 111, d == 132, m, n, a, A, lda,
           B, ldb);
}
__attribute__((noinline)) void cblas_dtrtrs(int lay, int u, int t, int d, int n,
                                            int nrhs, const double *A, int lda,
                                            double *B, int ldb, int *info) {
  *info = 0;
  ref_trsm(lay == 102, 1, u == 122, t != 111, d == 132, n, nrhs, 1.0, A, lda, B,
           ldb);
}
__attribute__((noinline)) void cblas_dtrsv(int lay, int u, int t, int d, int n,
                                           const double *A, int lda, double *x,
                                           int incx) {
  if (n <= 0)
    return;
  int cm = (lay == 102);
  double *v = malloc((size_t)n * sizeof(double));
  for (int i = 0; i < n; i++)
    v[i] = x[i * incx];
  ref_trsm(cm, 1, u == 122, t != 111, d == 132, n, 1, 1.0, A, lda, v,
           cm ? n : 1);
  for (int i = 0; i < n; i++)
    x[i * incx] = v[i];
  free(v);
}

static void call_trmm(int s, int u, int t, int d, int m, int n, const double *a,
                      const double *A, int lda, double *B, int ldb) {
  char cs = (char)s, cu = (char)u, ct = (char)t, cd = (char)d;
  dtrmm_(&cs, &cu, &ct, &cd, &m, &n, a, A, &lda, B, &ldb, 1, 1, 1, 1);
}
static void call_trtrs(int u, int t, int d, int n, int nrhs, const double *A,
                       int lda, double *B, int ldb) {
  char cu = (char)u, ct = (char)t, cd = (char)d;
  int info = 0;
  dtrtrs_(&cu, &ct, &cd, &n, &nrhs, A, &lda, B, &ldb, &info, 1, 1, 1);
}
static void call_cblas_trtrs(int lay, int u, int t, int d, int n, int nrhs,
                             const double *A, int lda, double *B, int ldb) {
  int info = 0;
  cblas_dtrtrs(lay, u, t, d, n, nrhs, A, lda, B, ldb, &info);
}
static void call_cblas_trsm(int lay, int s, int u, int t, int d, int m, int n,
                            double a, const double *A, int lda, double *B,
                            int ldb) {
  cblas_dtrsm(lay, s, u, t, d, m, n, a, A, lda, B, ldb);
}

static double dv(int s) {
  unsigned x = (unsigned)(s * 2654435761u + 1013904223u);
  return ((double)(x % 1001) / 500.0 - 1.0) * 0.25;
}

static void check_tri_nan(int cm, int lo, int unit, int k, int lda,
                          const double *dA) {
  for (int j = 0; j < k; j++)
    for (int i = 0; i < lda; i++) {
      int r = cm ? i : j, c = cm ? j : i;
      int unused = (i >= k) || (unit && r == c) || (lo ? (r < c) : (r > c));
      if (unused)
        assert(isnan(dA[i + j * lda]));
    }
}

// With alpha_active, also checks dalpha += <op(A) B, dB>.
static void test_trmm_case(int left, int lo, int tr, int unit, int m, int n,
                           double alpha, int alpha_active) {
  int k = left ? m : n;
  int lda = k + 2, ldb = m + 3;
  size_t sza = (size_t)(lda * (k > 0 ? k : 1));
  size_t szb = (size_t)(ldb * (n > 0 ? n : 1));
  double *A = malloc(sza * sizeof(double)), *dA = malloc(sza * sizeof(double));
  double *B0 = malloc(szb * sizeof(double)), *B = malloc(szb * sizeof(double));
  double *dB0 = malloc(szb * sizeof(double)),
         *dB = malloc(szb * sizeof(double));
  double *dA_exp = calloc(sza, sizeof(double));
  double *dB_exp = malloc(szb * sizeof(double));
  for (size_t i = 0; i < sza; i++)
    A[i] = dA[i] = NAN;
  for (size_t i = 0; i < szb; i++)
    B0[i] = dB0[i] = NAN;
  for (int j = 0; j < k; j++)
    for (int i = 0; i < k; i++) {
      if ((unit && i == j) || (lo ? (i < j) : (i > j)))
        continue;
      A[i + j * lda] = (i == j) ? (2.0 + dv(i * 11)) : dv(i * 37 + j * 13);
      dA[i + j * lda] = dA_exp[i + j * lda] = dv(i * 17 + j * 53);
    }
  for (int j = 0; j < n; j++)
    for (int i = 0; i < m; i++) {
      B0[i + j * ldb] = dv(i * 29 + j * 7 + 3);
      dB0[i + j * ldb] = dv(i * 41 + j * 19 + 9);
    }
  memcpy(B, B0, szb * sizeof(double));
  memcpy(dB, dB0, szb * sizeof(double));
  const double dalpha0 = 0.375;
  double dalpha = dalpha0;
  if (alpha_active)
    __enzyme_autodiff((void *)call_trmm, enzyme_const, left ? 'L' : 'R',
                      enzyme_const, lo ? 'L' : 'U', enzyme_const,
                      tr ? 'T' : 'N', enzyme_const, unit ? 'U' : 'N',
                      enzyme_const, m, enzyme_const, n, enzyme_dup, &alpha,
                      &dalpha, enzyme_dup, A, dA, enzyme_const, lda,
                      enzyme_dup, B, dB, enzyme_const, ldb);
  else
    __enzyme_autodiff((void *)call_trmm, enzyme_const, left ? 'L' : 'R',
                      enzyme_const, lo ? 'L' : 'U', enzyme_const,
                      tr ? 'T' : 'N', enzyme_const, unit ? 'U' : 'N',
                      enzyme_const, m, enzyme_const, n, enzyme_const, &alpha,
                      enzyme_dup, A, dA, enzyme_const, lda, enzyme_dup, B, dB,
                      enzyme_const, ldb);
  check_tri_nan(1, lo, unit, k, lda, dA);
  if (alpha_active) {
    // dB_exp is free until the check of dB below: use it for op(A) B.
    memcpy(dB_exp, B0, szb * sizeof(double));
    ref_trmm(1, left, lo, tr, unit, m, n, 1.0, A, lda, dB_exp, ldb);
    double s = 0.0;
    for (int j = 0; j < n; j++)
      for (int i = 0; i < m; i++)
        s += dB_exp[i + j * ldb] * dB0[i + j * ldb];
    assert(fabs(dalpha - (dalpha0 + s)) < 1e-10);
  }
  for (int j = 0; j < k; j++)
    for (int i = 0; i < k; i++) {
      if ((unit && i == j) || (lo ? (i < j) : (i > j)))
        continue;
      double s = 0.0;
      int p = left ? n : m;
      for (int q = 0; q < p; q++) {
        if (left && !tr)
          s += dB0[i + q * ldb] * B0[j + q * ldb];
        else if (left && tr)
          s += B0[i + q * ldb] * dB0[j + q * ldb];
        else if (!left && !tr)
          s += B0[q + i * ldb] * dB0[q + j * ldb];
        else
          s += dB0[q + i * ldb] * B0[q + j * ldb];
      }
      assert(fabs(dA[i + j * lda] - (dA_exp[i + j * lda] + alpha * s)) < 1e-10);
    }
  memcpy(dB_exp, dB0, szb * sizeof(double));
  ref_trmm(1, left, lo, !tr, unit, m, n, alpha, A, lda, dB_exp, ldb);
  for (int j = 0; j < n; j++)
    for (int i = 0; i < m; i++)
      assert(fabs(dB[i + j * ldb] - dB_exp[i + j * ldb]) < 1e-10);
  free(A);
  free(dA);
  free(B0);
  free(B);
  free(dB0);
  free(dB);
  free(dA_exp);
  free(dB_exp);
}

static void test_solve_case(int kind, int cm, int left, int lo, int tr,
                            int unit, int m, int n, double alpha) {
  int k = left ? m : n;
  int lda = k + 2;
  int inner = cm ? m : n, outer = cm ? n : m;
  int ldb = inner + 2;
  size_t sza = (size_t)(lda * (k > 0 ? k : 1));
  size_t szb = (size_t)(ldb * (outer > 0 ? outer : 1));
  double *A = malloc(sza * sizeof(double)), *dA = malloc(sza * sizeof(double));
  double *B0 = malloc(szb * sizeof(double)), *B = malloc(szb * sizeof(double));
  double *dB0 = malloc(szb * sizeof(double)),
         *dB = malloc(szb * sizeof(double));
  double *W = malloc(szb * sizeof(double));
  double *dA_init = calloc(sza, sizeof(double));
  for (size_t i = 0; i < sza; i++)
    A[i] = dA[i] = NAN;
  for (size_t i = 0; i < szb; i++)
    B0[i] = dB0[i] = NAN;
  for (int j = 0; j < k; j++)
    for (int i = 0; i < k; i++) {
      if ((unit && i == j) || (lo ? (i < j) : (i > j)))
        continue;
      int id = idx2(cm, i, j, lda);
      A[id] = (i == j) ? (4.0 + dv(i * 11)) : dv(i * 37 + j * 13) * 0.1;
      dA[id] = dA_init[id] = dv(i * 17 + j * 53);
    }
  for (int j = 0; j < n; j++)
    for (int i = 0; i < m; i++) {
      int id = idx2(cm, i, j, ldb);
      B0[id] = dv(i * 29 + j * 7 + 3);
      dB0[id] = dv(i * 41 + j * 19 + 9);
    }
  memcpy(B, B0, szb * sizeof(double));
  memcpy(dB, dB0, szb * sizeof(double));
  if (kind == 0) {
    __enzyme_autodiff((void *)call_trtrs, enzyme_const, lo ? 'L' : 'U',
                      enzyme_const, tr ? 'T' : 'N', enzyme_const,
                      unit ? 'U' : 'N', enzyme_const, m, enzyme_const, n,
                      enzyme_dup, A, dA, enzyme_const, lda, enzyme_dup, B, dB,
                      enzyme_const, ldb);
  } else if (kind == 1) {
    __enzyme_autodiff((void *)call_cblas_trtrs, enzyme_const, cm ? 102 : 101,
                      enzyme_const, lo ? 122 : 121, enzyme_const,
                      tr ? 112 : 111, enzyme_const, unit ? 132 : 131,
                      enzyme_const, m, enzyme_const, n, enzyme_dup, A, dA,
                      enzyme_const, lda, enzyme_dup, B, dB, enzyme_const, ldb);
  } else {
    __enzyme_autodiff((void *)call_cblas_trsm, enzyme_const, cm ? 102 : 101,
                      enzyme_const, left ? 141 : 142, enzyme_const,
                      lo ? 122 : 121, enzyme_const, tr ? 112 : 111,
                      enzyme_const, unit ? 132 : 131, enzyme_const, m,
                      enzyme_const, n, enzyme_const, alpha, enzyme_dup, A, dA,
                      enzyme_const, lda, enzyme_dup, B, dB, enzyme_const, ldb);
  }
  check_tri_nan(cm, lo, unit, k, lda, dA);
  memcpy(W, dB0, szb * sizeof(double));
  ref_trsm(cm, left, lo, !tr, unit, m, n, 1.0, A, lda, W, ldb);
  for (int j = 0; j < n; j++)
    for (int i = 0; i < m; i++)
      assert(fabs(dB[idx2(cm, i, j, ldb)] - alpha * W[idx2(cm, i, j, ldb)]) <
             1e-10);
  int p = left ? n : m;
  for (int j = 0; j < k; j++)
    for (int i = 0; i < k; i++) {
      if ((unit && i == j) || (lo ? (i < j) : (i > j)))
        continue;
      double s = 0.0;
      for (int q = 0; q < p; q++) {
        if (left && !tr)
          s += W[idx2(cm, i, q, ldb)] * B[idx2(cm, j, q, ldb)];
        else if (left && tr)
          s += B[idx2(cm, i, q, ldb)] * W[idx2(cm, j, q, ldb)];
        else if (!left && !tr)
          s += B[idx2(cm, q, i, ldb)] * W[idx2(cm, q, j, ldb)];
        else
          s += W[idx2(cm, q, i, ldb)] * B[idx2(cm, q, j, ldb)];
      }
      int id = idx2(cm, i, j, lda);
      assert(fabs(dA[id] - (dA_init[id] - s)) < 1e-10);
    }
  free(A);
  free(dA);
  free(B0);
  free(B);
  free(dB0);
  free(dB);
  free(W);
  free(dA_init);
}

int main(void) {
  for (int left = 0; left < 2; left++)
    for (int lo = 0; lo < 2; lo++)
      for (int tr = 0; tr < 2; tr++)
        for (int unit = 0; unit < 2; unit++) {
          for (int act = 0; act < 2; act++) {
            test_trmm_case(left, lo, tr, unit, 1, 1, 1.5, act);
            test_trmm_case(left, lo, tr, unit, 4, 1, -0.75, act);
            test_trmm_case(left, lo, tr, unit, 1, 4, 2.0, act);
            test_trmm_case(left, lo, tr, unit, 4, 3, 1.25, act);
            test_trmm_case(left, lo, tr, unit, 4, 3, 0.0, act);
          }
          if (left) {
            test_solve_case(0, 1, 1, lo, tr, unit, 4, 1, 1.0);
            test_solve_case(0, 1, 1, lo, tr, unit, 4, 3, 1.0);
            test_solve_case(1, 0, 1, lo, tr, unit, 4, 1, 1.0);
            test_solve_case(1, 0, 1, lo, tr, unit, 4, 3, 1.0);
          }
          test_solve_case(2, 0, left, lo, tr, unit, 4, 1, 1.5);
          test_solve_case(2, 0, left, lo, tr, unit, 1, 4, -0.5);
          test_solve_case(2, 0, left, lo, tr, unit, 4, 3, 2.0);
        }
  // Multi-block and recursive (k = 140 > NB = 128, k = 260 > 2*NB) for trmm,
  // trtrs, and row-major cblas_dtrsm.
  for (int lo = 0; lo < 2; lo++)
    for (int unit = 0; unit < 2; unit++) {
      test_trmm_case(1, lo, 0, unit, 140, 3, 1.25, unit);
      test_trmm_case(0, lo, 1, unit, 3, 140, -0.5, !unit);
      test_solve_case(0, 1, 1, lo, 0, unit, 140, 3, 1.0);
      test_solve_case(2, 0, 1, lo, 1, unit, 140, 3, 1.5);
      test_solve_case(2, 0, 0, lo, 0, unit, 3, 140, 1.5);
    }
  test_trmm_case(1, 1, 0, 0, 260, 2, 1.25, 0);
  test_trmm_case(0, 0, 1, 1, 2, 260, -0.5, 1);
  test_solve_case(2, 0, 1, 1, 0, 0, 260, 2, 1.5);
  printf("ALL PASSED\n");
  return 0;
}
