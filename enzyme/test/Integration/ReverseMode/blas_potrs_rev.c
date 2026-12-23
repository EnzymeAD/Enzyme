// RUN: if [ %llvmver -ge 12 ]; then %clang -O0 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern void __enzyme_autodiff(void *, ...);
extern int enzyme_const, enzyme_dup, enzyme_runtime_activity;

static int g_trsm_calls = 0;
static int g_trsv_calls = 0;
static int g_trmv_calls = 0;
static int g_syr2k_calls = 0;
static int g_potrs_calls = 0;

static int is_lower(char u) { return u == 'L' || u == 'l'; }
static int is_nt(char t) { return t == 'N' || t == 'n'; }
static int is_left(char s) { return s == 'L' || s == 'l'; }
static int idx2(int cm, int r, int c, int ld) {
  return cm ? (r + c * ld) : (r * ld + c);
}

static void ref_copy(int n, const double *x, int ix, double *y, int iy) {
  for (int i = 0; i < n; i++)
    y[i * iy] = x[i * ix];
}
static void ref_axpy(int n, double a, const double *x, int ix, double *y,
                     int iy) {
  for (int i = 0; i < n; i++)
    y[i * iy] += a * x[i * ix];
}
static double read_tri(int cm, int lo, int tr, const double *A, int lda, int i,
                       int j) {
  int r = tr ? j : i, c = tr ? i : j;
  if (lo ? (r < c) : (r > c))
    return 0.0;
  return A[idx2(cm, r, c, lda)];
}
static void ref_trsv(int cm, int lo, int tr, int n, const double *A, int lda,
                     double *x, int ix) {
  g_trsv_calls++;
  int opLo = (lo != tr);
  for (int step = 0; step < n; step++) {
    int i = opLo ? step : (n - 1 - step);
    double s = x[i * ix];
    int p0 = opLo ? 0 : (i + 1), p1 = opLo ? i : n;
    for (int p = p0; p < p1; p++)
      s -= read_tri(cm, lo, tr, A, lda, i, p) * x[p * ix];
    x[i * ix] = s / A[idx2(cm, i, i, lda)];
  }
}
static void ref_trmv(int cm, int lo, int tr, int n, const double *A, int lda,
                     double *x, int ix) {
  g_trmv_calls++;
  double *t = malloc((size_t)(n > 0 ? n : 1) * sizeof(double));
  for (int i = 0; i < n; i++)
    t[i] = x[i * ix];
  for (int i = 0; i < n; i++) {
    double s = 0.0;
    for (int j = 0; j < n; j++)
      s += read_tri(cm, lo, tr, A, lda, i, j) * t[j];
    x[i * ix] = s;
  }
  free(t);
}
static void ref_trsm(int cm, int left, int lo, int tr, int m, int n,
                     double alpha, const double *A, int lda, double *B,
                     int ldb) {
  g_trsm_calls++;
  for (int j = 0; j < n; j++)
    for (int i = 0; i < m; i++)
      B[idx2(cm, i, j, ldb)] *= alpha;
  int opLo = (lo != tr);
  if (left) {
    for (int j = 0; j < n; j++)
      for (int step = 0; step < m; step++) {
        int i = opLo ? step : (m - 1 - step);
        double s = B[idx2(cm, i, j, ldb)];
        int p0 = opLo ? 0 : (i + 1), p1 = opLo ? i : m;
        for (int p = p0; p < p1; p++)
          s -= read_tri(cm, lo, tr, A, lda, i, p) * B[idx2(cm, p, j, ldb)];
        B[idx2(cm, i, j, ldb)] = s / A[idx2(cm, i, i, lda)];
      }
  } else {
    assert(0 && "not used");
  }
}
static void ref_trmm(int cm, int left, int lo, int tr, int m, int n,
                     double alpha, const double *A, int lda, double *B,
                     int ldb) {
  double *T = malloc((size_t)(m * n > 0 ? m * n : 1) * sizeof(double));
  for (int j = 0; j < n; j++)
    for (int i = 0; i < m; i++)
      T[i + j * m] = B[idx2(cm, i, j, ldb)];
  for (int j = 0; j < n; j++)
    for (int i = 0; i < m; i++) {
      double s = 0.0;
      if (left)
        for (int k = 0; k < m; k++)
          s += read_tri(cm, lo, tr, A, lda, i, k) * T[k + j * m];
      else
        for (int k = 0; k < n; k++)
          s += T[i + k * m] * read_tri(cm, lo, tr, A, lda, k, j);
      B[idx2(cm, i, j, ldb)] = alpha * s;
    }
  free(T);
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
static void ref_syr2k(int cm, int lo, int tr, int n, int k, double alpha,
                      const double *A, int lda, const double *B, int ldb,
                      double beta, double *C, int ldc) {
  g_syr2k_calls++;
  for (int j = 0; j < n; j++)
    for (int i = 0; i < n; i++) {
      if (lo ? (i < j) : (i > j))
        continue;
      double s = 0.0;
      for (int p = 0; p < k; p++) {
        double ai = A[idx2(cm, tr ? p : i, tr ? i : p, lda)];
        double aj = A[idx2(cm, tr ? p : j, tr ? j : p, lda)];
        double bi = B[idx2(cm, tr ? p : i, tr ? i : p, ldb)];
        double bj = B[idx2(cm, tr ? p : j, tr ? j : p, ldb)];
        s += ai * bj + bi * aj;
      }
      int id = idx2(cm, i, j, ldc);
      C[id] = alpha * s + (beta == 0.0 ? 0.0 : beta * C[id]);
    }
}
static void ref_potrs(int cm, int lo, int n, int nrhs, const double *A, int lda,
                      double *B, int ldb) {
  int saved = g_trsm_calls;
  ref_trsm(cm, 1, lo, lo ? 0 : 1, n, nrhs, 1.0, A, lda, B, ldb);
  ref_trsm(cm, 1, lo, lo ? 1 : 0, n, nrhs, 1.0, A, lda, B, ldb);
  g_trsm_calls = saved;
}

__attribute__((noinline)) void dcopy_(const int *n, const double *x,
                                      const int *ix, double *y, const int *iy) {
  ref_copy(*n, x, *ix, y, *iy);
}
__attribute__((noinline)) void daxpy_(const int *n, const double *a,
                                      const double *x, const int *ix, double *y,
                                      const int *iy) {
  ref_axpy(*n, *a, x, *ix, y, *iy);
}
__attribute__((noinline)) void dtrsv_(const char *u, const char *t,
                                      const char *d, const int *n,
                                      const double *A, const int *lda,
                                      double *x, const int *ix, int l1, int l2,
                                      int l3) {
  (void)d;
  (void)l1;
  (void)l2;
  (void)l3;
  ref_trsv(1, is_lower(*u), !is_nt(*t), *n, A, *lda, x, *ix);
}
__attribute__((noinline)) void dtrmv_(const char *u, const char *t,
                                      const char *d, const int *n,
                                      const double *A, const int *lda,
                                      double *x, const int *ix, int l1, int l2,
                                      int l3) {
  (void)d;
  (void)l1;
  (void)l2;
  (void)l3;
  ref_trmv(1, is_lower(*u), !is_nt(*t), *n, A, *lda, x, *ix);
}
__attribute__((noinline)) void
dtrsm_(const char *s, const char *u, const char *t, const char *d, const int *m,
       const int *n, const double *a, const double *A, const int *lda,
       double *B, const int *ldb, int l1, int l2, int l3, int l4) {
  (void)d;
  (void)l1;
  (void)l2;
  (void)l3;
  (void)l4;
  ref_trsm(1, is_left(*s), is_lower(*u), !is_nt(*t), *m, *n, *a, A, *lda, B,
           *ldb);
}
__attribute__((noinline)) void
dtrmm_(const char *s, const char *u, const char *t, const char *d, const int *m,
       const int *n, const double *a, const double *A, const int *lda,
       double *B, const int *ldb, int l1, int l2, int l3, int l4) {
  (void)d;
  (void)l1;
  (void)l2;
  (void)l3;
  (void)l4;
  ref_trmm(1, is_left(*s), is_lower(*u), !is_nt(*t), *m, *n, *a, A, *lda, B,
           *ldb);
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
dsyr2k_(const char *u, const char *t, const int *n, const int *k,
        const double *a, const double *A, const int *lda, const double *B,
        const int *ldb, const double *b, double *C, const int *ldc, int l1,
        int l2) {
  (void)l1;
  (void)l2;
  ref_syr2k(1, is_lower(*u), !is_nt(*t), *n, *k, *a, A, *lda, B, *ldb, *b, C,
            *ldc);
}
__attribute__((noinline)) void dpotrs_(const char *u, const int *n,
                                       const int *nrhs, const double *A,
                                       const int *lda, double *B,
                                       const int *ldb, int *info, int l1) {
  (void)l1;
  g_potrs_calls++;
  *info = 0;
  ref_potrs(1, is_lower(*u), *n, *nrhs, A, *lda, B, *ldb);
}
__attribute__((noinline)) void cblas_dcopy(int n, const double *x, int ix,
                                           double *y, int iy) {
  ref_copy(n, x, ix, y, iy);
}
__attribute__((noinline)) void cblas_daxpy(int n, double a, const double *x,
                                           int ix, double *y, int iy) {
  ref_axpy(n, a, x, ix, y, iy);
}
__attribute__((noinline)) void cblas_dtrsv(int lay, int u, int t, int d, int n,
                                           const double *A, int lda, double *x,
                                           int ix) {
  (void)d;
  ref_trsv(lay == 102, u == 122, t != 111, n, A, lda, x, ix);
}
__attribute__((noinline)) void cblas_dtrmv(int lay, int u, int t, int d, int n,
                                           const double *A, int lda, double *x,
                                           int ix) {
  (void)d;
  ref_trmv(lay == 102, u == 122, t != 111, n, A, lda, x, ix);
}
__attribute__((noinline)) void cblas_dtrsm(int lay, int s, int u, int t, int d,
                                           int m, int n, double a,
                                           const double *A, int lda, double *B,
                                           int ldb) {
  (void)d;
  ref_trsm(lay == 102, s == 141, u == 122, t != 111, m, n, a, A, lda, B, ldb);
}
__attribute__((noinline)) void cblas_dtrmm(int lay, int s, int u, int t, int d,
                                           int m, int n, double a,
                                           const double *A, int lda, double *B,
                                           int ldb) {
  (void)d;
  ref_trmm(lay == 102, s == 141, u == 122, t != 111, m, n, a, A, lda, B, ldb);
}
__attribute__((noinline)) void cblas_dgemm(int lay, int ta, int tb, int m,
                                           int n, int k, double a,
                                           const double *A, int lda,
                                           const double *B, int ldb, double b,
                                           double *C, int ldc) {
  ref_gemm(lay == 102, ta != 111, tb != 111, m, n, k, a, A, lda, B, ldb, b, C,
           ldc);
}
__attribute__((noinline)) void cblas_dsyr2k(int lay, int u, int t, int n, int k,
                                            double a, const double *A, int lda,
                                            const double *B, int ldb, double b,
                                            double *C, int ldc) {
  ref_syr2k(lay == 102, u == 122, t != 111, n, k, a, A, lda, B, ldb, b, C, ldc);
}
__attribute__((noinline)) void cblas_dpotrs(int lay, int u, int n, int nrhs,
                                            const double *A, int lda, double *B,
                                            int ldb, int *info) {
  g_potrs_calls++;
  *info = 0;
  ref_potrs(lay == 102, u == 122, n, nrhs, A, lda, B, ldb);
}

static void call_f(char *u, int n, int nrhs, double *A, int lda, double *B,
                   int ldb) {
  int info = 0;
  dpotrs_(u, &n, &nrhs, A, &lda, B, &ldb, &info, 1);
}
static void call_f_ow(char *u, int n, int nrhs, double *A, int lda, double *B,
                      int ldb) {
  int info = 0;
  dpotrs_(u, &n, &nrhs, A, &lda, B, &ldb, &info, 1);
  *u = (*u == 'L') ? 'U' : 'L';
  if (n > 0) {
    A[0] = -99.0;
    if (nrhs > 0)
      B[0] = -88.0;
  }
}
static void call_cblas(int lay, int u, int n, int nrhs, double *A, int lda,
                       double *B, int ldb) {
  int info = 0;
  cblas_dpotrs(lay, u, n, nrhs, A, lda, B, ldb, &info);
}

static double dv(int s) {
  unsigned x = (unsigned)(s * 2654435761u + 1013904223u);
  return ((double)(x % 1001) / 500.0 - 1.0) * 0.2;
}

static void test_case(int cm, int useCblas, int n, int nrhs, int lo, int ow) {
  int lda = n + 2;
  int inner = cm ? n : nrhs, outer = cm ? nrhs : n;
  int ldb = inner + 2;
  size_t sza = (size_t)(lda * (n > 0 ? n : 1));
  size_t szb = (size_t)(ldb * (outer > 0 ? outer : 1));
  double *A0 = malloc(sza * sizeof(double)), *A = malloc(sza * sizeof(double));
  double *dA = malloc(sza * sizeof(double)), *dA0 = calloc(sza, sizeof(double));
  double *B0 = malloc(szb * sizeof(double)), *B = malloc(szb * sizeof(double));
  double *dB = malloc(szb * sizeof(double)),
         *dB0 = malloc(szb * sizeof(double));
  double *dB_exp = malloc(szb * sizeof(double));
  for (size_t i = 0; i < sza; i++)
    A0[i] = dA[i] = NAN;
  for (size_t i = 0; i < szb; i++)
    B0[i] = dB0[i] = NAN;
  for (int j = 0; j < n; j++)
    for (int i = 0; i < n; i++) {
      if (lo ? (i < j) : (i > j))
        continue;
      int id = idx2(cm, i, j, lda);
      A0[id] = (i == j) ? (3.0 + dv(i * 13)) : dv(i * 41 + j * 17) * 0.1;
      dA[id] = dA0[id] = dv(i * 23 + j * 59);
    }
  for (int j = 0; j < nrhs; j++)
    for (int i = 0; i < n; i++) {
      int id = idx2(cm, i, j, ldb);
      B0[id] = dv(i * 31 + j * 11 + 3);
      dB0[id] = dv(i * 47 + j * 19 + 7);
    }
  memcpy(A, A0, sza * sizeof(double));
  memcpy(B, B0, szb * sizeof(double));
  memcpy(dB, dB0, szb * sizeof(double));
  g_trsm_calls = g_trsv_calls = g_trmv_calls = g_syr2k_calls = g_potrs_calls =
      0;
  char u = lo ? 'L' : 'U';
  if (useCblas) {
    __enzyme_autodiff((void *)call_cblas, enzyme_const, cm ? 102 : 101,
                      enzyme_const, lo ? 122 : 121, enzyme_const, n,
                      enzyme_const, nrhs, enzyme_dup, A, dA, enzyme_const, lda,
                      enzyme_dup, B, dB, enzyme_const, ldb);
  } else if (ow) {
    __enzyme_autodiff((void *)call_f_ow, enzyme_const, &u, enzyme_const, n,
                      enzyme_const, nrhs, enzyme_dup, A, dA, enzyme_const, lda,
                      enzyme_dup, B, dB, enzyme_const, ldb);
  } else {
    __enzyme_autodiff((void *)call_f, enzyme_const, &u, enzyme_const, n,
                      enzyme_const, nrhs, enzyme_dup, A, dA, enzyme_const, lda,
                      enzyme_dup, B, dB, enzyme_const, ldb);
  }
  assert(g_potrs_calls == 1); // no redundant trailing potrs
  if (n > 0 && nrhs > 0) {
    if (nrhs == 1) {
      assert(g_trsv_calls == 2 && g_trmv_calls == 1 && g_trsm_calls == 0);
    } else if (nrhs <= n) {
      assert(g_trsm_calls == 2 && g_syr2k_calls == 0);
    } else {
      assert(g_trsm_calls == 2 && g_syr2k_calls == 1);
    }
  }
  for (int j = 0; j < n; j++)
    for (int i = 0; i < lda; i++) {
      int r = cm ? i : j, c = cm ? j : i;
      if (i >= n || (lo ? (r < c) : (r > c)))
        assert(isnan(dA[i + j * lda]));
    }
  memcpy(dB_exp, dB0, szb * sizeof(double));
  if (ow && n > 0 && nrhs > 0)
    dB_exp[0] = 0.0;
  ref_potrs(cm, lo, n, nrhs, A0, lda, dB_exp, ldb);
  for (int j = 0; j < nrhs; j++)
    for (int i = 0; i < n; i++)
      assert(fabs(dB[idx2(cm, i, j, ldb)] - dB_exp[idx2(cm, i, j, ldb)]) <
             1e-10);

  // Verify dA via central finite differences on 2 random directions.
  double *Ap = malloc(sza * sizeof(double)), *Am = malloc(sza * sizeof(double));
  double *Bp = malloc(szb * sizeof(double)), *Bm = malloc(szb * sizeof(double));
  const double eps = 1e-6;
  for (int tr = 0; tr < 2; tr++) {
    double lhs = 0.0, fp = 0.0, fm = 0.0;
    memcpy(Ap, A0, sza * sizeof(double));
    memcpy(Am, A0, sza * sizeof(double));
    for (int j = 0; j < n; j++)
      for (int i = 0; i < n; i++) {
        if (lo ? (i < j) : (i > j))
          continue;
        int id = idx2(cm, i, j, lda);
        double dir = dv(i * 101 + j * 37 + tr * 701);
        lhs += (dA[id] - (ow && id == 0 ? 0.0 : dA0[id])) * dir;
        Ap[id] += eps * dir;
        Am[id] -= eps * dir;
      }
    memcpy(Bp, B0, szb * sizeof(double));
    memcpy(Bm, B0, szb * sizeof(double));
    ref_potrs(cm, lo, n, nrhs, Ap, lda, Bp, ldb);
    ref_potrs(cm, lo, n, nrhs, Am, lda, Bm, ldb);
    for (int j = 0; j < nrhs; j++)
      for (int i = 0; i < n; i++) {
        int id = idx2(cm, i, j, ldb);
        double w = (ow && id == 0) ? 0.0 : dB0[id];
        fp += w * Bp[id];
        fm += w * Bm[id];
      }
    double rhs = (fp - fm) / (2.0 * eps);
    assert(fabs(lhs - rhs) < 1e-7 * (1.0 + fabs(rhs)));
  }
  free(Ap);
  free(Am);
  free(Bp);
  free(Bm);
  free(A0);
  free(A);
  free(dA);
  free(dA0);
  free(B0);
  free(B);
  free(dB);
  free(dB0);
  free(dB_exp);
}

static void test_runtime_activity(void) {
  int n = 4, nrhs = 3, lda = 4, ldb = 4;
  double A[16] = {0}, dA[16] = {0}, B0[12], B[12], dB0[12], dB[12], dB_exp[12];
  for (int i = 0; i < n; i++) {
    A[i + i * lda] = 2.5 + 0.1 * i;
    for (int j = 0; j < i; j++)
      A[i + j * lda] = 0.05 * (i + j);
  }
  for (int i = 0; i < 12; i++) {
    B0[i] = dv(i * 17 + 1);
    dB0[i] = dv(i * 29 + 5);
  }
  // Runtime-inactive A (shadow == primal), runtime-active B: runs trailing
  // dpotrs_.
  double A_save[16];
  memcpy(A_save, A, sizeof(A));
  memcpy(B, B0, sizeof(B));
  memcpy(dB, dB0, sizeof(dB));
  g_potrs_calls = 0;
  char u = 'L';
  __enzyme_autodiff((void *)call_f, enzyme_runtime_activity, enzyme_const, &u,
                    enzyme_const, n, enzyme_const, nrhs, enzyme_dup, A, A,
                    enzyme_const, lda, enzyme_dup, B, dB, enzyme_const, ldb);
  assert(g_potrs_calls == 2);
  for (int i = 0; i < 16; i++)
    assert(A[i] == A_save[i]);
  memcpy(dB_exp, dB0, sizeof(dB0));
  ref_potrs(1, 1, n, nrhs, A, lda, dB_exp, ldb);
  for (int i = 0; i < 12; i++)
    assert(fabs(dB[i] - dB_exp[i]) < 1e-10);

  // Runtime-active A, runtime-inactive B: neither A nor B derivative runs.
  memcpy(B, B0, sizeof(B));
  g_potrs_calls = 0;
  memset(dA, 0, sizeof(dA));
  __enzyme_autodiff((void *)call_f, enzyme_runtime_activity, enzyme_const, &u,
                    enzyme_const, n, enzyme_const, nrhs, enzyme_dup, A, dA,
                    enzyme_const, lda, enzyme_dup, B, B, enzyme_const, ldb);
  assert(g_potrs_calls == 1);
  for (int i = 0; i < 16; i++)
    assert(dA[i] == 0.0);
}

int main(void) {
  int ns[] = {0, 1, 4, 70};
  for (int in = 0; in < 4; in++) {
    int n = ns[in];
    int rs[4] = {1, 3, n, n + 3};
    int nr = (n == 0) ? 1 : (n == 70 ? 3 : 4);
    for (int ir = 0; ir < nr; ir++) {
      int r = (n == 70) ? (ir == 0 ? 1 : (ir == 1 ? 5 : 73)) : rs[ir];
      for (int lo = 0; lo < 2; lo++) {
        test_case(1, 0, n, r, lo, 0);
        if (n <= 4) {
          test_case(1, 0, n, r, lo, 1);
          test_case(1, 1, n, r, lo, 0);
          test_case(0, 1, n, r, lo, 0);
        }
      }
    }
  }
  test_runtime_activity();
  printf("ALL PASSED\n");
  return 0;
}
