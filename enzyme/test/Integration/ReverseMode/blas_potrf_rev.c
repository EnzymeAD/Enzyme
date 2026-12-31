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

static void ref_symm(int colMajor, int left, int lo, int m, int n, double alpha,
                     const double *A, int lda, const double *B, int ldb,
                     double beta, double *C, int ldc) {
  for (int j = 0; j < n; j++)
    for (int i = 0; i < m; i++) {
      double s = 0.0;
      if (left) {
        for (int k = 0; k < m; k++) {
          int r = lo ? (i > k ? i : k) : (i < k ? i : k);
          int c = lo ? (i > k ? k : i) : (i < k ? k : i);
          double a = A[colMajor ? (r + c * lda) : (r * lda + c)];
          double b = B[colMajor ? (k + j * ldb) : (k * ldb + j)];
          s += a * b;
        }
      } else {
        for (int k = 0; k < n; k++) {
          int r = lo ? (k > j ? k : j) : (k < j ? k : j);
          int c = lo ? (k > j ? j : k) : (k < j ? j : k);
          double a = A[colMajor ? (r + c * lda) : (r * lda + c)];
          double b = B[colMajor ? (i + k * ldb) : (i * ldb + k)];
          s += b * a;
        }
      }
      int idx = colMajor ? (i + j * ldc) : (i * ldc + j);
      C[idx] = alpha * s + beta * C[idx];
    }
}

static void ref_gemm(int colMajor, int tA, int tB, int m, int n, int k,
                     double alpha, const double *A, int lda, const double *B,
                     int ldb, double beta, double *C, int ldc) {
  for (int j = 0; j < n; j++)
    for (int i = 0; i < m; i++) {
      double s = 0.0;
      for (int p = 0; p < k; p++) {
        int ar = tA ? p : i, ac = tA ? i : p;
        int br = tB ? j : p, bc = tB ? p : j;
        s += A[colMajor ? (ar + ac * lda) : (ar * lda + ac)] *
             B[colMajor ? (br + bc * ldb) : (br * ldb + bc)];
      }
      int idx = colMajor ? (i + j * ldc) : (i * ldc + j);
      C[idx] = alpha * s + (beta == 0.0 ? 0.0 : beta * C[idx]);
    }
}

static void ref_trsm(int colMajor, int left, int lo, int tr, int m, int n,
                     double alpha, const double *A, int lda, double *B,
                     int ldb) {
  for (int j = 0; j < n; j++)
    for (int i = 0; i < m; i++)
      B[colMajor ? (i + j * ldb) : (i * ldb + j)] *= alpha;
  int opLo = (lo != tr);
  if (left) {
    for (int j = 0; j < n; j++) {
      if (opLo) {
        for (int i = 0; i < m; i++) {
          double s = B[colMajor ? (i + j * ldb) : (i * ldb + j)];
          for (int p = 0; p < i; p++) {
            int ar = tr ? p : i, ac = tr ? i : p;
            s -= A[colMajor ? (ar + ac * lda) : (ar * lda + ac)] *
                 B[colMajor ? (p + j * ldb) : (p * ldb + j)];
          }
          B[colMajor ? (i + j * ldb) : (i * ldb + j)] = s / A[i + i * lda];
        }
      } else {
        for (int i = m - 1; i >= 0; i--) {
          double s = B[colMajor ? (i + j * ldb) : (i * ldb + j)];
          for (int p = i + 1; p < m; p++) {
            int ar = tr ? p : i, ac = tr ? i : p;
            s -= A[colMajor ? (ar + ac * lda) : (ar * lda + ac)] *
                 B[colMajor ? (p + j * ldb) : (p * ldb + j)];
          }
          B[colMajor ? (i + j * ldb) : (i * ldb + j)] = s / A[i + i * lda];
        }
      }
    }
  } else {
    for (int i = 0; i < m; i++) {
      if (!opLo) {
        for (int j = 0; j < n; j++) {
          double s = B[colMajor ? (i + j * ldb) : (i * ldb + j)];
          for (int p = 0; p < j; p++) {
            int ar = tr ? j : p, ac = tr ? p : j;
            s -= B[colMajor ? (i + p * ldb) : (i * ldb + p)] *
                 A[colMajor ? (ar + ac * lda) : (ar * lda + ac)];
          }
          B[colMajor ? (i + j * ldb) : (i * ldb + j)] = s / A[j + j * lda];
        }
      } else {
        for (int j = n - 1; j >= 0; j--) {
          double s = B[colMajor ? (i + j * ldb) : (i * ldb + j)];
          for (int p = j + 1; p < n; p++) {
            int ar = tr ? j : p, ac = tr ? p : j;
            s -= B[colMajor ? (i + p * ldb) : (i * ldb + p)] *
                 A[colMajor ? (ar + ac * lda) : (ar * lda + ac)];
          }
          B[colMajor ? (i + j * ldb) : (i * ldb + j)] = s / A[j + j * lda];
        }
      }
    }
  }
}

static void ref_potrf(int colMajor, int lo, int n, double *A, int lda,
                      int *info) {
  *info = 0;
  for (int j = 0; j < n; j++) {
    double s = A[j + j * lda];
    for (int k = 0; k < j; k++) {
      int r = lo ? j : k, c = lo ? k : j;
      double v = A[colMajor ? (r + c * lda) : (r * lda + c)];
      s -= v * v;
    }
    if (!(s > 0.0)) {
      *info = j + 1;
      return;
    }
    double ljj = sqrt(s);
    A[j + j * lda] = ljj;
    for (int i = j + 1; i < n; i++) {
      int r = lo ? i : j, c = lo ? j : i;
      double t = A[colMajor ? (r + c * lda) : (r * lda + c)];
      for (int k = 0; k < j; k++) {
        int ri = lo ? i : k, ci = lo ? k : i;
        int rj = lo ? j : k, cj = lo ? k : j;
        t -= A[colMajor ? (ri + ci * lda) : (ri * lda + ci)] *
             A[colMajor ? (rj + cj * lda) : (rj * lda + cj)];
      }
      A[colMajor ? (r + c * lda) : (r * lda + c)] = t / ljj;
    }
  }
}

__attribute__((noinline)) void dscal_(const int *n, const double *a, double *x,
                                      const int *ix) {
  for (int i = 0; i < *n; i++)
    x[i * (*ix)] *= *a;
}
__attribute__((noinline)) void cblas_dscal(int n, double a, double *x, int ix) {
  for (int i = 0; i < n; i++)
    x[i * ix] *= a;
}
__attribute__((noinline)) void sscal_(const int *n, const float *a, float *x,
                                      const int *ix) {
  for (int i = 0; i < *n; i++)
    x[i * (*ix)] *= *a;
}

__attribute__((noinline)) void
dsymm_(const char *s, const char *u, const int *m, const int *n,
       const double *a, const double *A, const int *lda, const double *B,
       const int *ldb, const double *b, double *C, const int *ldc, int l1,
       int l2) {
  (void)l1;
  (void)l2;
  ref_symm(1, is_left(*s), is_lower(*u), *m, *n, *a, A, *lda, B, *ldb, *b, C,
           *ldc);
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
__attribute__((noinline)) void dpotrf_(const char *u, const int *n, double *A,
                                       const int *lda, int *info, int l1) {
  (void)l1;
  ref_potrf(1, is_lower(*u), *n, A, *lda, info);
}
__attribute__((noinline)) void dlacpy_(const char *u, const int *m,
                                       const int *n, const double *A,
                                       const int *lda, double *B,
                                       const int *ldb, int l1) {
  (void)l1;
  int lo = is_lower(*u), up = (*u == 'U' || *u == 'u');
  for (int j = 0; j < *n; j++)
    for (int i = 0; i < *m; i++) {
      if (lo && i < j)
        continue;
      if (up && i > j)
        continue;
      B[i + j * (*ldb)] = A[i + j * (*lda)];
    }
}

__attribute__((noinline)) void cblas_dsymm(int lay, int s, int u, int m, int n,
                                           double a, const double *A, int lda,
                                           const double *B, int ldb, double b,
                                           double *C, int ldc) {
  ref_symm(lay == 102, s == 141, u == 122, m, n, a, A, lda, B, ldb, b, C, ldc);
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
  (void)d;
  ref_trsm(lay == 102, s == 141, u == 122, t != 111, m, n, a, A, lda, B, ldb);
}
__attribute__((noinline)) void cblas_dpotrf(int lay, int u, int n, double *A,
                                            int lda, int *info) {
  ref_potrf(lay == 102, u == 122, n, A, lda, info);
}

// Float stubs for Fortran spotrf_.
__attribute__((noinline)) void
ssymm_(const char *s, const char *u, const int *m, const int *n, const float *a,
       const float *A, const int *lda, const float *B, const int *ldb,
       const float *b, float *C, const int *ldc, int l1, int l2) {
  (void)l1;
  (void)l2;
  int left = is_left(*s), lo = is_lower(*u);
  for (int j = 0; j < *n; j++)
    for (int i = 0; i < *m; i++) {
      float sum = 0.0f;
      if (left)
        for (int k = 0; k < *m; k++) {
          int r = lo ? (i > k ? i : k) : (i < k ? i : k);
          int c = lo ? (i > k ? k : i) : (i < k ? k : i);
          sum += A[r + c * (*lda)] * B[k + j * (*ldb)];
        }
      else
        for (int k = 0; k < *n; k++) {
          int r = lo ? (k > j ? k : j) : (k < j ? k : j);
          int c = lo ? (k > j ? j : k) : (k < j ? j : k);
          sum += B[i + k * (*ldb)] * A[r + c * (*lda)];
        }
      C[i + j * (*ldc)] = (*a) * sum + (*b) * C[i + j * (*ldc)];
    }
}
__attribute__((noinline)) void sgemm_(const char *ta, const char *tb,
                                      const int *m, const int *n, const int *k,
                                      const float *a, const float *A,
                                      const int *lda, const float *B,
                                      const int *ldb, const float *b, float *C,
                                      const int *ldc, int l1, int l2) {
  (void)l1;
  (void)l2;
  int tA = !is_nt(*ta), tB = !is_nt(*tb);
  for (int j = 0; j < *n; j++)
    for (int i = 0; i < *m; i++) {
      float sum = 0.0f;
      for (int p = 0; p < *k; p++)
        sum += (tA ? A[p + i * (*lda)] : A[i + p * (*lda)]) *
               (tB ? B[j + p * (*ldb)] : B[p + j * (*ldb)]);
      C[i + j * (*ldc)] =
          (*a) * sum + ((*b) == 0.0f ? 0.0f : (*b) * C[i + j * (*ldc)]);
    }
}
__attribute__((noinline)) void
strsm_(const char *s, const char *u, const char *t, const char *d, const int *m,
       const int *n, const float *a, const float *A, const int *lda, float *B,
       const int *ldb, int l1, int l2, int l3, int l4) {
  (void)t;
  (void)d;
  (void)l1;
  (void)l2;
  (void)l3;
  (void)l4;
  int lo = is_lower(*u);
  for (int j = 0; j < *n; j++)
    for (int i = 0; i < *m; i++)
      B[i + j * (*ldb)] *= (*a);
  if (is_left(*s)) {
    for (int j = 0; j < *n; j++)
      for (int i = *m - 1; i >= 0; i--) {
        assert(!lo);
        float sum = B[i + j * (*ldb)];
        for (int p = i + 1; p < *m; p++)
          sum -= A[i + p * (*lda)] * B[p + j * (*ldb)];
        B[i + j * (*ldb)] = sum / A[i + i * (*lda)];
      }
  } else {
    for (int i = 0; i < *m; i++)
      for (int j = *n - 1; j >= 0; j--) {
        assert(lo);
        float sum = B[i + j * (*ldb)];
        for (int p = j + 1; p < *n; p++)
          sum -= B[i + p * (*ldb)] * A[p + j * (*lda)];
        B[i + j * (*ldb)] = sum / A[j + j * (*lda)];
      }
  }
}
__attribute__((noinline)) void spotrf_(const char *u, const int *n, float *A,
                                       const int *lda, int *info, int l1) {
  (void)l1;
  int lo = is_lower(*u);
  *info = 0;
  for (int j = 0; j < *n; j++) {
    float s = A[j + j * (*lda)];
    for (int k = 0; k < j; k++) {
      float v = lo ? A[j + k * (*lda)] : A[k + j * (*lda)];
      s -= v * v;
    }
    float ljj = sqrtf(s);
    A[j + j * (*lda)] = ljj;
    for (int i = j + 1; i < *n; i++) {
      float t = lo ? A[i + j * (*lda)] : A[j + i * (*lda)];
      for (int k = 0; k < j; k++)
        t -= (lo ? A[i + k * (*lda)] : A[k + i * (*lda)]) *
             (lo ? A[j + k * (*lda)] : A[k + j * (*lda)]);
      if (lo)
        A[i + j * (*lda)] = t / ljj;
      else
        A[j + i * (*lda)] = t / ljj;
    }
  }
}

static void call_d(int u, int n, double *A, int lda) {
  char cu = (char)u;
  int info = 0;
  dpotrf_(&cu, &n, A, &lda, &info, 1);
  assert(info == 0);
}
static void call_d_ow(int u, int n, double *A, int lda) {
  char cu = (char)u;
  int info = 0;
  dpotrf_(&cu, &n, A, &lda, &info, 1);
  assert(info == 0);
  if (n > 0)
    A[0] += 3.0;
}
static void call_cblas(int lay, int u, int n, double *A, int lda) {
  int info = 0;
  cblas_dpotrf(lay, u, n, A, lda, &info);
  assert(info == 0);
}
static void call_s(int u, int n, float *A, int lda) {
  char cu = (char)u;
  int info = 0;
  spotrf_(&cu, &n, A, &lda, &info, 1);
  assert(info == 0);
}

static double det_val(int s) {
  unsigned x = (unsigned)(s * 2654435761u + 1013904223u);
  return ((double)(x % 1001) / 500.0 - 1.0) * 0.15;
}

static void test_case(int colMajor, int useCblas, int n, char uplo, int ow) {
  int lo = is_lower(uplo), lda = n + 3;
  size_t sz = (size_t)(lda * (n > 0 ? n : 1));
  double *A0 = malloc(sz * sizeof(double));
  double *A = malloc(sz * sizeof(double));
  double *dA = malloc(sz * sizeof(double));
  double *W = malloc(sz * sizeof(double));
  for (size_t i = 0; i < sz; i++) {
    A0[i] = NAN;
    dA[i] = NAN;
    W[i] = NAN;
  }
  for (int j = 0; j < n; j++)
    for (int i = 0; i < n; i++) {
      if (lo ? (i < j) : (i > j))
        continue;
      int idx = colMajor ? (i + j * lda) : (i * lda + j);
      A0[idx] = (i == j) ? (n * 0.5 + 3.0 + det_val(i * 17))
                         : det_val(i * 89 + j * 29);
      dA[idx] = W[idx] = det_val(i * 43 + j * 71 + 5);
    }
  memcpy(A, A0, sz * sizeof(double));
  if (useCblas) {
    __enzyme_autodiff((void *)call_cblas, enzyme_const, colMajor ? 102 : 101,
                      enzyme_const, lo ? 122 : 121, enzyme_const, n, enzyme_dup,
                      A, dA, enzyme_const, lda);
  } else if (ow) {
    __enzyme_autodiff((void *)call_d_ow, enzyme_const, uplo, enzyme_const, n,
                      enzyme_dup, A, dA, enzyme_const, lda);
  } else {
    __enzyme_autodiff((void *)call_d, enzyme_const, uplo, enzyme_const, n,
                      enzyme_dup, A, dA, enzyme_const, lda);
  }
  // Check opposite triangle & padding remained NaN.
  for (int j = 0; j < n; j++)
    for (int i = 0; i < lda; i++) {
      int r = colMajor ? i : j, c = colMajor ? j : i;
      int idx = i + j * lda;
      if (i >= n || (lo ? (r < c) : (r > c)))
        assert(isnan(dA[idx]));
    }
  // Verify directional derivative <dA_out, dX> against central FD (or exact <W,
  // dL>) across 3 deterministic perturbations dX stored in the uplo triangle.
  double *Ap = malloc(sz * sizeof(double));
  double *Am = malloc(sz * sizeof(double));
  double *dX = malloc(sz * sizeof(double));
  const double eps = 1e-6;
  for (int trial = 0; trial < 3; trial++) {
    double lhs = 0.0, fp = 0.0, fm = 0.0;
    for (int j = 0; j < n; j++)
      for (int i = 0; i < n; i++) {
        if (lo ? (i < j) : (i > j))
          continue;
        int idx = colMajor ? (i + j * lda) : (i * lda + j);
        dX[idx] = det_val(i * 131 + j * 19 + trial * 997);
        lhs += dA[idx] * dX[idx];
      }
    memcpy(Ap, A0, sz * sizeof(double));
    memcpy(Am, A0, sz * sizeof(double));
    for (int j = 0; j < n; j++)
      for (int i = 0; i < n; i++) {
        if (lo ? (i < j) : (i > j))
          continue;
        int idx = colMajor ? (i + j * lda) : (i * lda + j);
        Ap[idx] += eps * dX[idx];
        Am[idx] -= eps * dX[idx];
      }
    int ip = 0, im = 0;
    ref_potrf(colMajor, lo, n, Ap, lda, &ip);
    ref_potrf(colMajor, lo, n, Am, lda, &im);
    assert(ip == 0 && im == 0);
    for (int j = 0; j < n; j++)
      for (int i = 0; i < n; i++) {
        if (lo ? (i < j) : (i > j))
          continue;
        int idx = colMajor ? (i + j * lda) : (i * lda + j);
        fp += W[idx] * Ap[idx];
        fm += W[idx] * Am[idx];
      }
    double rhs = (fp - fm) / (2.0 * eps);
    assert(fabs(lhs - rhs) < 1e-7 * (1.0 + fabs(rhs)));
  }
  free(Ap);
  free(Am);
  free(dX);
  free(A0);
  free(A);
  free(dA);
  free(W);
}

static void test_float(void) {
  int n = 67, lda = 69;
  for (int iu = 0; iu < 2; iu++) {
    char u = iu ? 'U' : 'L';
    int lo = is_lower(u);
    float *A = calloc((size_t)(lda * n), sizeof(float));
    float *A0 = calloc((size_t)(lda * n), sizeof(float));
    float *dA = calloc((size_t)(lda * n), sizeof(float));
    double *Ad = calloc((size_t)(lda * n), sizeof(double));
    double *dAd = calloc((size_t)(lda * n), sizeof(double));
    for (int j = 0; j < n; j++)
      for (int i = 0; i < n; i++) {
        if (lo ? (i < j) : (i > j))
          continue;
        float av = (i == j) ? 20.0f : (float)det_val(i * 19 + j * 7);
        float dv = (float)det_val(i * 11 + j * 23);
        A[i + j * lda] = A0[i + j * lda] = av;
        dA[i + j * lda] = dv;
        Ad[i + j * lda] = av;
        dAd[i + j * lda] = dv;
      }
    __enzyme_autodiff((void *)call_s, enzyme_const, u, enzyme_const, n,
                      enzyme_dup, A, dA, enzyme_const, lda);
    __enzyme_autodiff((void *)call_d, enzyme_const, u, enzyme_const, n,
                      enzyme_dup, Ad, dAd, enzyme_const, lda);
    for (int j = 0; j < n; j++)
      for (int i = 0; i < n; i++) {
        if (lo ? (i < j) : (i > j))
          continue;
        assert(fabs((double)dA[i + j * lda] - dAd[i + j * lda]) < 1e-4);
      }
    free(A);
    free(A0);
    free(dA);
    free(Ad);
    free(dAd);
  }
}

int main(void) {
  int sizes[] = {0, 1, 2, 5, 32, 33, 64, 65};
  for (int s = 0; s < 8; s++) {
    test_case(1, 0, sizes[s], 'L', 0);
    test_case(1, 0, sizes[s], 'U', 0);
  }
  // Overwritten A and CBLAS row/col-major (including > NB=64).
  test_case(1, 0, 5, 'L', 1);
  test_case(1, 0, 67, 'U', 1);
  test_case(0, 1, 5, 'L', 0);
  test_case(0, 1, 67, 'U', 0);
  test_case(1, 1, 67, 'L', 0);
  test_float();
  printf("ALL PASSED\n");
  return 0;
}
