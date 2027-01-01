// RUN: if [ %llvmver -ge 12 ]; then %clang -O0 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O1 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O3 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme -mllvm -enzyme-inline=1 | %lli - ; fi

#define ENZ_HEADERS 1
#include "../test_utils.h"
#include <math.h>
#include <string.h>

extern int enzyme_dup, enzyme_const, enzyme_width, enzyme_runtime_activity;
extern void __enzyme_fwddiff(void *, ...);

static volatile int g_ddot_calls = 0;
static volatile int g_dnrm2_calls = 0;

static inline int is_eq(char c, char ref) {
  return c == ref || c == (char)(ref + ('a' - 'A'));
}
static inline int midx(int cm, int r, int c, int ld) {
  return cm ? (r + c * ld) : (r * ld + c);
}

static void ref_scal(int n, double a, double *x, int ix) {
  for (int i = 0; i < n; i++)
    x[i * ix] *= a;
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
static void ref_axpby(int n, double a, const double *x, int ix, double b,
                      double *y, int iy) {
  for (int i = 0; i < n; i++)
    y[i * iy] = a * x[i * ix] + (b == 0.0 ? 0.0 : b * y[i * iy]);
}
static void ref_gemv(int tr, int m, int n, double al, const double *A, int lda,
                     const double *x, int ix, double be, double *y, int iy) {
  int rlen = tr ? n : m, clen = tr ? m : n;
  for (int i = 0; i < rlen; i++) {
    double s = 0.0;
    for (int j = 0; j < clen; j++)
      s += (tr ? A[j + i * lda] : A[i + j * lda]) * x[j * ix];
    y[i * iy] = al * s + (be == 0.0 ? 0.0 : be * y[i * iy]);
  }
}
static void ref_symv(int lo, int n, double al, const double *A, int lda,
                     const double *x, int ix, double be, double *y, int iy) {
  for (int i = 0; i < n; i++) {
    double s = 0.0;
    for (int j = 0; j < n; j++) {
      int r = lo ? (i >= j ? i : j) : (i <= j ? i : j);
      int c = lo ? (i >= j ? j : i) : (i <= j ? j : i);
      s += A[r + c * lda] * x[j * ix];
    }
    y[i * iy] = al * s + (be == 0.0 ? 0.0 : be * y[i * iy]);
  }
}
static void ref_gemm(int cm, int ta, int tb, int m, int n, int k, double al,
                     const double *A, int lda, const double *B, int ldb,
                     double be, double *C, int ldc) {
  for (int i = 0; i < m; i++)
    for (int j = 0; j < n; j++) {
      double s = 0.0;
      for (int p = 0; p < k; p++) {
        double a = A[ta ? midx(cm, p, i, lda) : midx(cm, i, p, lda)];
        double b = B[tb ? midx(cm, j, p, ldb) : midx(cm, p, j, ldb)];
        s += a * b;
      }
      double *cp = &C[midx(cm, i, j, ldc)];
      *cp = al * s + (be == 0.0 ? 0.0 : be * (*cp));
    }
}
static void ref_symm(int right, int lo, int m, int n, double al,
                     const double *A, int lda, const double *B, int ldb,
                     double be, double *C, int ldc) {
  int ka = right ? n : m;
  for (int i = 0; i < m; i++)
    for (int j = 0; j < n; j++) {
      double s = 0.0;
      for (int p = 0; p < ka; p++) {
        int ai = right ? p : i, aj = right ? j : p;
        int r = lo ? (ai >= aj ? ai : aj) : (ai <= aj ? ai : aj);
        int c = lo ? (ai >= aj ? aj : ai) : (ai <= aj ? aj : ai);
        double a = A[r + c * lda];
        double b = right ? B[i + p * ldb] : B[p + j * ldb];
        s += a * b;
      }
      double *cp = &C[i + j * ldc];
      *cp = al * s + (be == 0.0 ? 0.0 : be * (*cp));
    }
}
static void ref_syrk(int lo, int tr, int n, int k, double al, const double *A,
                     int lda, double be, double *C, int ldc) {
  for (int i = 0; i < n; i++)
    for (int j = 0; j < n; j++) {
      if (lo ? (i < j) : (i > j))
        continue;
      double s = 0.0;
      for (int p = 0; p < k; p++) {
        double ai = tr ? A[p + i * lda] : A[i + p * lda];
        double aj = tr ? A[p + j * lda] : A[j + p * lda];
        s += ai * aj;
      }
      double *cp = &C[i + j * ldc];
      *cp = al * s + (be == 0.0 ? 0.0 : be * (*cp));
    }
}
static void ref_syr2k(int lo, int tr, int n, int k, double al, const double *A,
                      int lda, const double *B, int ldb, double be, double *C,
                      int ldc) {
  for (int i = 0; i < n; i++)
    for (int j = 0; j < n; j++) {
      if (lo ? (i < j) : (i > j))
        continue;
      double s = 0.0;
      for (int p = 0; p < k; p++) {
        double ai = tr ? A[p + i * lda] : A[i + p * lda];
        double aj = tr ? A[p + j * lda] : A[j + p * lda];
        double bi = tr ? B[p + i * ldb] : B[i + p * ldb];
        double bj = tr ? B[p + j * ldb] : B[j + p * ldb];
        s += ai * bj + bi * aj;
      }
      double *cp = &C[i + j * ldc];
      *cp = al * s + (be == 0.0 ? 0.0 : be * (*cp));
    }
}
static double tri_get(int cm, int lo, int unit, const double *A, int lda, int r,
                      int c) {
  if (r == c)
    return unit ? 1.0 : A[midx(cm, r, c, lda)];
  if (lo ? (r < c) : (r > c))
    return 0.0;
  return A[midx(cm, r, c, lda)];
}
static void ref_trmv(int lo, int tr, int unit, int n, const double *A, int lda,
                     double *x, int ix) {
  double tmp[8];
  for (int i = 0; i < n; i++) {
    double s = 0.0;
    for (int j = 0; j < n; j++)
      s += (tr ? tri_get(1, lo, unit, A, lda, j, i)
               : tri_get(1, lo, unit, A, lda, i, j)) *
           x[j * ix];
    tmp[i] = s;
  }
  for (int i = 0; i < n; i++)
    x[i * ix] = tmp[i];
}
static void ref_trsv(int lo, int tr, int unit, int n, const double *A, int lda,
                     double *x, int ix) {
  int fwd = lo ? !tr : tr;
  for (int k = 0; k < n; k++) {
    int i = fwd ? k : (n - 1 - k);
    double s = x[i * ix];
    for (int p = 0; p < k; p++) {
      int j = fwd ? p : (n - 1 - p);
      double a = tr ? tri_get(1, lo, unit, A, lda, j, i)
                    : tri_get(1, lo, unit, A, lda, i, j);
      s -= a * x[j * ix];
    }
    double d = unit ? 1.0 : A[i + i * lda];
    x[i * ix] = s / d;
  }
}
static void ref_trmm(int cm, int right, int lo, int tr, int unit, int m, int n,
                     double al, const double *A, int lda, double *B, int ldb) {
  double out[64];
  for (int i = 0; i < m; i++)
    for (int j = 0; j < n; j++) {
      double s = 0.0;
      if (al != 0.0) {
        if (!right) {
          for (int p = 0; p < m; p++)
            s += (tr ? tri_get(cm, lo, unit, A, lda, p, i)
                     : tri_get(cm, lo, unit, A, lda, i, p)) *
                 B[midx(cm, p, j, ldb)];
        } else {
          for (int p = 0; p < n; p++)
            s += B[midx(cm, i, p, ldb)] *
                 (tr ? tri_get(cm, lo, unit, A, lda, j, p)
                     : tri_get(cm, lo, unit, A, lda, p, j));
        }
      }
      out[i * n + j] = al == 0.0 ? 0.0 : al * s;
    }
  for (int i = 0; i < m; i++)
    for (int j = 0; j < n; j++)
      B[midx(cm, i, j, ldb)] = out[i * n + j];
}
static void ref_trsm(int cm, int right, int lo, int tr, int unit, int m, int n,
                     double al, const double *A, int lda, double *B, int ldb) {
  if (al == 0.0) {
    for (int i = 0; i < m; i++)
      for (int j = 0; j < n; j++)
        B[midx(cm, i, j, ldb)] = 0.0;
    return;
  }
  if (!right) {
    int fwd = lo ? !tr : tr;
    for (int j = 0; j < n; j++)
      for (int k = 0; k < m; k++) {
        int i = fwd ? k : (m - 1 - k);
        double s = al * B[midx(cm, i, j, ldb)];
        for (int p = 0; p < k; p++) {
          int q = fwd ? p : (m - 1 - p);
          double a = tr ? tri_get(cm, lo, unit, A, lda, q, i)
                        : tri_get(cm, lo, unit, A, lda, i, q);
          s -= a * B[midx(cm, q, j, ldb)];
        }
        B[midx(cm, i, j, ldb)] = s / (unit ? 1.0 : A[midx(cm, i, i, lda)]);
      }
  } else {
    int fwd = lo ? tr : !tr;
    for (int i = 0; i < m; i++)
      for (int k = 0; k < n; k++) {
        int j = fwd ? k : (n - 1 - k);
        double s = al * B[midx(cm, i, j, ldb)];
        for (int p = 0; p < k; p++) {
          int q = fwd ? p : (n - 1 - p);
          double a = tr ? tri_get(cm, lo, unit, A, lda, j, q)
                        : tri_get(cm, lo, unit, A, lda, q, j);
          s -= B[midx(cm, i, q, ldb)] * a;
        }
        B[midx(cm, i, j, ldb)] = s / (unit ? 1.0 : A[midx(cm, j, j, lda)]);
      }
  }
}
static int ref_potrf(int lo, int n, double *A, int lda) {
  if (lo) {
    for (int j = 0; j < n; j++) {
      double s = A[j + j * lda];
      for (int k = 0; k < j; k++)
        s -= A[j + k * lda] * A[j + k * lda];
      if (s <= 0.0)
        return j + 1;
      A[j + j * lda] = sqrt(s);
      for (int i = j + 1; i < n; i++) {
        double t = A[i + j * lda];
        for (int k = 0; k < j; k++)
          t -= A[i + k * lda] * A[j + k * lda];
        A[i + j * lda] = t / A[j + j * lda];
      }
    }
  } else {
    for (int j = 0; j < n; j++) {
      for (int i = 0; i < j; i++) {
        double t = A[i + j * lda];
        for (int k = 0; k < i; k++)
          t -= A[k + i * lda] * A[k + j * lda];
        A[i + j * lda] = t / A[i + i * lda];
      }
      double s = A[j + j * lda];
      for (int k = 0; k < j; k++)
        s -= A[k + j * lda] * A[k + j * lda];
      if (s <= 0.0)
        return j + 1;
      A[j + j * lda] = sqrt(s);
    }
  }
  return 0;
}
static void ref_potrs(int lo, int n, int nrhs, const double *A, int lda,
                      double *B, int ldb) {
  if (lo) {
    ref_trsm(1, 0, 1, 0, 0, n, nrhs, 1.0, A, lda, B, ldb);
    ref_trsm(1, 0, 1, 1, 0, n, nrhs, 1.0, A, lda, B, ldb);
  } else {
    ref_trsm(1, 0, 0, 1, 0, n, nrhs, 1.0, A, lda, B, ldb);
    ref_trsm(1, 0, 0, 0, 0, n, nrhs, 1.0, A, lda, B, ldb);
  }
}

__attribute__((noinline)) double cblas_ddot(int n, const double *x, int ix,
                                            const double *y, int iy) {
  g_ddot_calls++;
  if (n <= 0)
    return 0.0;
  double s = x[0] * y[0];
  for (int i = 1; i < n; i++)
    s += x[i * ix] * y[i * iy];
  return s;
}
__attribute__((noinline)) double cblas_dnrm2(int n, const double *x, int ix) {
  g_dnrm2_calls++;
  double s = 0.0;
  for (int i = 0; i < n; i++)
    s += x[i * ix] * x[i * ix];
  return sqrt(s);
}
__attribute__((noinline)) void cblas_dcopy(int n, const double *x, int ix,
                                           double *y, int iy) {
  ref_copy(n, x, ix, y, iy);
}
__attribute__((noinline)) void cblas_dscal(int n, double a, double *x, int ix) {
  ref_scal(n, a, x, ix);
}
__attribute__((noinline)) void cblas_daxpy(int n, double a, const double *x,
                                           int ix, double *y, int iy) {
  ref_axpy(n, a, x, ix, y, iy);
}
__attribute__((noinline)) void cblas_dgemm(int lay, int ta, int tb, int m,
                                           int n, int k, double al,
                                           const double *A, int lda,
                                           const double *B, int ldb, double be,
                                           double *C, int ldc) {
  ref_gemm(lay == 102, ta == 112, tb == 112, m, n, k, al, A, lda, B, ldb, be, C,
           ldc);
}
__attribute__((noinline)) void cblas_dtrmm(int lay, int s, int u, int tr,
                                           int dg, int m, int n, double al,
                                           const double *A, int lda, double *B,
                                           int ldb) {
  ref_trmm(lay == 102, s == 142, u == 122, tr == 112, dg == 132, m, n, al, A,
           lda, B, ldb);
}
__attribute__((noinline)) void cblas_dtrsm(int lay, int s, int u, int tr,
                                           int dg, int m, int n, double al,
                                           const double *A, int lda, double *B,
                                           int ldb) {
  ref_trsm(lay == 102, s == 142, u == 122, tr == 112, dg == 132, m, n, al, A,
           lda, B, ldb);
}
__attribute__((noinline)) void dcopy_(const int *n, const double *x,
                                      const int *ix, double *y, const int *iy) {
  ref_copy(*n, x, *ix, y, *iy);
}
__attribute__((noinline)) void dscal_(const int *n, const double *a, double *x,
                                      const int *ix) {
  ref_scal(*n, *a, x, *ix);
}
__attribute__((noinline)) void daxpy_(const int *n, const double *a,
                                      const double *x, const int *ix, double *y,
                                      const int *iy) {
  ref_axpy(*n, *a, x, *ix, y, *iy);
}
__attribute__((noinline)) void daxpby_(const int *n, const double *a,
                                       const double *x, const int *ix,
                                       const double *b, double *y,
                                       const int *iy) {
  ref_axpby(*n, *a, x, *ix, *b, y, *iy);
}
__attribute__((noinline)) void dgemv_(const char *tr, const int *m,
                                      const int *n, const double *al,
                                      const double *A, const int *lda,
                                      const double *x, const int *ix,
                                      const double *be, double *y,
                                      const int *iy, size_t l1) {
  (void)l1;
  ref_gemv(is_eq(*tr, 'T'), *m, *n, *al, A, *lda, x, *ix, *be, y, *iy);
}
__attribute__((noinline)) void dsymv_(const char *u, const int *n,
                                      const double *al, const double *A,
                                      const int *lda, const double *x,
                                      const int *ix, const double *be,
                                      double *y, const int *iy, size_t l1) {
  (void)l1;
  ref_symv(is_eq(*u, 'L'), *n, *al, A, *lda, x, *ix, *be, y, *iy);
}
__attribute__((noinline)) void dgemm_(const char *ta, const char *tb,
                                      const int *m, const int *n, const int *k,
                                      const double *al, const double *A,
                                      const int *lda, const double *B,
                                      const int *ldb, const double *be,
                                      double *C, const int *ldc, size_t l1,
                                      size_t l2) {
  (void)l1;
  (void)l2;
  ref_gemm(1, is_eq(*ta, 'T'), is_eq(*tb, 'T'), *m, *n, *k, *al, A, *lda, B,
           *ldb, *be, C, *ldc);
}
__attribute__((noinline)) void dsymm_(const char *s, const char *u,
                                      const int *m, const int *n,
                                      const double *al, const double *A,
                                      const int *lda, const double *B,
                                      const int *ldb, const double *be,
                                      double *C, const int *ldc, size_t l1,
                                      size_t l2) {
  (void)l1;
  (void)l2;
  ref_symm(is_eq(*s, 'R'), is_eq(*u, 'L'), *m, *n, *al, A, *lda, B, *ldb, *be,
           C, *ldc);
}
__attribute__((noinline)) void dsyrk_(const char *u, const char *tr,
                                      const int *n, const int *k,
                                      const double *al, const double *A,
                                      const int *lda, const double *be,
                                      double *C, const int *ldc, size_t l1,
                                      size_t l2) {
  (void)l1;
  (void)l2;
  ref_syrk(is_eq(*u, 'L'), is_eq(*tr, 'T'), *n, *k, *al, A, *lda, *be, C, *ldc);
}
__attribute__((noinline)) void dsyr2k_(const char *u, const char *tr,
                                       const int *n, const int *k,
                                       const double *al, const double *A,
                                       const int *lda, const double *B,
                                       const int *ldb, const double *be,
                                       double *C, const int *ldc, size_t l1,
                                       size_t l2) {
  (void)l1;
  (void)l2;
  ref_syr2k(is_eq(*u, 'L'), is_eq(*tr, 'T'), *n, *k, *al, A, *lda, B, *ldb, *be,
            C, *ldc);
}
__attribute__((noinline)) void dlacpy_(const char *uplo, const int *m,
                                       const int *n, const double *A,
                                       const int *lda, double *B,
                                       const int *ldb, size_t l1) {
  (void)l1;
  int lo = is_eq(*uplo, 'L'), up = is_eq(*uplo, 'U');
  for (int i = 0; i < *m; i++)
    for (int j = 0; j < *n; j++) {
      if ((lo && i < j) || (up && i > j))
        continue;
      B[i + j * (*ldb)] = A[i + j * (*lda)];
    }
}
__attribute__((noinline)) void cblas_dlacpy(int lay, char uplo, int m, int n,
                                            const double *A, int lda, double *B,
                                            int ldb) {
  int cm = lay == 102;
  int lo = is_eq(uplo, 'L'), up = is_eq(uplo, 'U');
  for (int i = 0; i < m; i++)
    for (int j = 0; j < n; j++) {
      if ((lo && i < j) || (up && i > j))
        continue;
      B[midx(cm, i, j, ldb)] = A[midx(cm, i, j, lda)];
    }
}
__attribute__((noinline)) void dlascl_(const char *type, const int *kl,
                                       const int *ku, const double *cfrom,
                                       const double *cto, const int *m,
                                       const int *n, double *A, const int *lda,
                                       int *info, size_t l1) {
  (void)kl;
  (void)ku;
  (void)l1;
  int lo = is_eq(*type, 'L'), up = is_eq(*type, 'U');
  double mul = *cto / *cfrom;
  for (int i = 0; i < *m; i++)
    for (int j = 0; j < *n; j++) {
      if ((lo && i < j) || (up && i > j))
        continue;
      A[i + j * (*lda)] = *cto == 0.0 ? 0.0 : A[i + j * (*lda)] * mul;
    }
  *info = 0;
}
__attribute__((noinline)) void dtrmv_(const char *u, const char *tr,
                                      const char *dg, const int *n,
                                      const double *A, const int *lda,
                                      double *x, const int *ix, size_t l1,
                                      size_t l2, size_t l3) {
  (void)l1;
  (void)l2;
  (void)l3;
  ref_trmv(is_eq(*u, 'L'), is_eq(*tr, 'T'), is_eq(*dg, 'U'), *n, A, *lda, x,
           *ix);
}
__attribute__((noinline)) void dtrsv_(const char *u, const char *tr,
                                      const char *dg, const int *n,
                                      const double *A, const int *lda,
                                      double *x, const int *ix, size_t l1,
                                      size_t l2, size_t l3) {
  (void)l1;
  (void)l2;
  (void)l3;
  ref_trsv(is_eq(*u, 'L'), is_eq(*tr, 'T'), is_eq(*dg, 'U'), *n, A, *lda, x,
           *ix);
}
__attribute__((noinline)) void dtrtrs_(const char *u, const char *tr,
                                       const char *dg, const int *n,
                                       const int *nrhs, const double *A,
                                       const int *lda, double *B,
                                       const int *ldb, int *info, size_t l1,
                                       size_t l2, size_t l3) {
  (void)l1;
  (void)l2;
  (void)l3;
  ref_trsm(1, 0, is_eq(*u, 'L'), is_eq(*tr, 'T'), is_eq(*dg, 'U'), *n, *nrhs,
           1.0, A, *lda, B, *ldb);
  *info = 0;
}
__attribute__((noinline)) void dtrmm_(const char *s, const char *u,
                                      const char *tr, const char *dg,
                                      const int *m, const int *n,
                                      const double *al, const double *A,
                                      const int *lda, double *B, const int *ldb,
                                      size_t l1, size_t l2, size_t l3,
                                      size_t l4) {
  (void)l1;
  (void)l2;
  (void)l3;
  (void)l4;
  ref_trmm(1, is_eq(*s, 'R'), is_eq(*u, 'L'), is_eq(*tr, 'T'), is_eq(*dg, 'U'),
           *m, *n, *al, A, *lda, B, *ldb);
}
__attribute__((noinline)) void dtrsm_(const char *s, const char *u,
                                      const char *tr, const char *dg,
                                      const int *m, const int *n,
                                      const double *al, const double *A,
                                      const int *lda, double *B, const int *ldb,
                                      size_t l1, size_t l2, size_t l3,
                                      size_t l4) {
  (void)l1;
  (void)l2;
  (void)l3;
  (void)l4;
  ref_trsm(1, is_eq(*s, 'R'), is_eq(*u, 'L'), is_eq(*tr, 'T'), is_eq(*dg, 'U'),
           *m, *n, *al, A, *lda, B, *ldb);
}
__attribute__((noinline)) void dpotrf_(const char *u, const int *n, double *A,
                                       const int *lda, int *info, size_t l1) {
  (void)l1;
  *info = ref_potrf(is_eq(*u, 'L'), *n, A, *lda);
}
__attribute__((noinline)) void dpotrs_(const char *u, const int *n,
                                       const int *nrhs, const double *A,
                                       const int *lda, double *B,
                                       const int *ldb, int *info, size_t l1) {
  (void)l1;
  ref_potrs(is_eq(*u, 'L'), *n, *nrhs, A, *lda, B, *ldb);
  *info = 0;
}

static void check_arr(const char *tag, int mask, int n, const double *got,
                      const double *exp, double tol) {
  for (int i = 0; i < n; i++) {
    if (isnan(got[i]) != isnan(exp[i]) ||
        (!isnan(exp[i]) && fabs(got[i] - exp[i]) > tol)) {
      fprintf(stderr, "FAIL %s mask=0x%x idx=%d got=%.15g exp=%.15g\n", tag,
              mask, i, got[i], exp[i]);
      abort();
    }
  }
}

static void w_ddot(int n, const double *x, const double *y, double *out) {
  *out = cblas_ddot(n, x, 1, y, 1);
}
static void w_dnrm2(int n, const double *x, double *out) {
  *out = cblas_dnrm2(n, x, 1);
}
static void w_dcopy(int n, const double *x, double *y) {
  cblas_dcopy(n, x, 1, y, 1);
}
static void w_dlacpy(int ui, int m, int n, const double *A, double *B) {
  char u = (char)ui;
  dlacpy_(&u, &m, &n, A, &m, B, &m, 1);
}
static void w_cblas_dlacpy(int ui, int m, int n, const double *A, double *B) {
  cblas_dlacpy(102, (char)ui, m, n, A, m, B, m);
}
static void w_dscal(const int *n, const double *a, double *x) {
  int one = 1;
  dscal_(n, a, x, &one);
}
static void w_daxpy(const int *n, const double *a, const double *x, double *y) {
  int one = 1;
  daxpy_(n, a, x, &one, y, &one);
}
static void w_daxpby(const int *n, const double *a, const double *x,
                     const double *b, double *y) {
  int one = 1;
  daxpby_(n, a, x, &one, b, y, &one);
}
static void w_cblas_dgemm(int m, int n, int k, double al, const double *A,
                          const double *B, double be, double *C) {
  cblas_dgemm(102, 111, 111, m, n, k, al, A, m, B, k, be, C, m);
}
static void w_dgemm(int tai, int tbi, int m, int n, int k, const double *al,
                    const double *A, const double *B, const double *be,
                    double *C) {
  char ta = (char)tai, tb = (char)tbi;
  dgemm_(&ta, &tb, &m, &n, &k, al, A, &m, B, &k, be, C, &m, 1, 1);
}
static void w_dgemv(int tri, int m, int n, const double *al, const double *A,
                    const double *x, const double *be, double *y) {
  char tr = (char)tri;
  int one = 1;
  dgemv_(&tr, &m, &n, al, A, &m, x, &one, be, y, &one, 1);
}
static void w_dsymm(int si, int ui, int m, int n, const double *al,
                    const double *A, const double *B, const double *be,
                    double *C) {
  char s = (char)si, u = (char)ui;
  dsymm_(&s, &u, &m, &n, al, A, &m, B, &m, be, C, &m, 1, 1);
}
static void w_dsymv(int ui, int n, const double *al, const double *A,
                    const double *x, const double *be, double *y) {
  char u = (char)ui;
  int one = 1;
  dsymv_(&u, &n, al, A, &n, x, &one, be, y, &one, 1);
}
static void w_dsyrk(int ui, int tri, int n, int k, const double *al,
                    const double *A, const double *be, double *C) {
  char u = (char)ui, tr = (char)tri;
  dsyrk_(&u, &tr, &n, &k, al, A, &n, be, C, &n, 1, 1);
}
static void w_dtrmv(int ui, int tri, int dgi, int n, const double *A,
                    double *x) {
  char u = (char)ui, tr = (char)tri, dg = (char)dgi;
  int one = 1;
  dtrmv_(&u, &tr, &dg, &n, A, &n, x, &one, 1, 1, 1);
}
static void w_dtrsv(int ui, int tri, int dgi, int n, const double *A,
                    double *x) {
  char u = (char)ui, tr = (char)tri, dg = (char)dgi;
  int one = 1;
  dtrsv_(&u, &tr, &dg, &n, A, &n, x, &one, 1, 1, 1);
}
static void w_dtrtrs(int ui, int tri, int dgi, int n, int nrhs, const double *A,
                     double *B) {
  char u = (char)ui, tr = (char)tri, dg = (char)dgi;
  int info = 0;
  dtrtrs_(&u, &tr, &dg, &n, &nrhs, A, &n, B, &n, &info, 1, 1, 1);
}
static void w_dtrmm(int si, int ui, int tri, int dgi, int m, int n,
                    const double *al, const double *A, double *B) {
  char s = (char)si, u = (char)ui, tr = (char)tri, dg = (char)dgi;
  int lda = s == 'R' ? n : m;
  dtrmm_(&s, &u, &tr, &dg, &m, &n, al, A, &lda, B, &m, 1, 1, 1, 1);
}
static void w_cblas_dtrmm(int s, int u, int m, int n, double al,
                          const double *A, double *B) {
  cblas_dtrmm(102, s, u, 111, 131, m, n, al, A, s == 142 ? n : m, B, m);
}
static void w_dtrsm(int si, int ui, int tri, int dgi, int m, int n,
                    const double *al, const double *A, double *B) {
  char s = (char)si, u = (char)ui, tr = (char)tri, dg = (char)dgi;
  int lda = s == 'R' ? n : m;
  dtrsm_(&s, &u, &tr, &dg, &m, &n, al, A, &lda, B, &m, 1, 1, 1, 1);
}
static void w_cblas_dtrsm(int s, int u, int m, int n, double al,
                          const double *A, double *B) {
  cblas_dtrsm(102, s, u, 111, 131, m, n, al, A, s == 142 ? n : m, B, m);
}
static void w_dpotrf(int ui, int n, double *A) {
  char u = (char)ui;
  int info = 0;
  dpotrf_(&u, &n, A, &n, &info, 1);
}
static void w_dpotrs(int ui, int n, int nrhs, const double *A, double *B) {
  char u = (char)ui;
  int info = 0;
  dpotrs_(&u, &n, &nrhs, A, &n, B, &n, &info, 1);
}

static void test_dot_nrm2(void) {
  double x[3] = {1.5, -2.0, 0.5}, y[3] = {3.0, 4.0, -1.0};
  double dx[3] = {0.2, 0.7, -0.3}, dy[3] = {-0.5, 0.1, 2.0};
  double xy = 1.5 * 3.0 + (-2.0) * 4.0 + 0.5 * (-1.0);
  double dxy = 0.2 * 3.0 + 0.7 * 4.0 + (-0.3) * (-1.0);
  double xdy = 1.5 * (-0.5) + (-2.0) * 0.1 + 0.5 * 2.0;

  for (int m = 0; m < 8; m++) {
    int ax = (m >> 0) & 1, ay = (m >> 1) & 1, ao = (m >> 2) & 1;
    double out = 0.0, dout = 99.0;
    g_ddot_calls = 0;
    __enzyme_fwddiff((void *)w_ddot, enzyme_runtime_activity, enzyme_const, 3,
                     enzyme_dup, x, ax ? dx : x, enzyme_dup, y, ay ? dy : y,
                     enzyme_dup, &out, ao ? &dout : &out);
    if (ao) {
      double exp = (ax ? dxy : 0.0) + (ay ? xdy : 0.0);
      check_arr("ddot_primal", m, 1, &out, &xy, 1e-12);
      check_arr("ddot_deriv", m, 1, &dout, &exp, 1e-12);
    } else {
      double exp_p = xy;
      check_arr("ddot_const_out", m, 1, &out, &exp_p, 1e-12);
    }
    int exp_calls = 1 + ax + ay;
    if (g_ddot_calls != exp_calls) {
      fprintf(stderr, "FAIL ddot calls mask=%d got=%d exp=%d\n", m,
              (int)g_ddot_calls, exp_calls);
      abort();
    }
  }

  // Batched width=2 mixed lanes on ddot.
  double out = 0.0, dout = 0.0;
  double out2 = 0.0, dr0 = 0.0, dr1 = 0.0;
  __enzyme_fwddiff((void *)w_ddot, enzyme_runtime_activity, enzyme_width, 2,
                   enzyme_const, 3, enzyme_dup, x, x, dx, enzyme_dup, y, dy, y,
                   enzyme_dup, &out2, &dr0, &dr1);
  check_arr("ddot_b0", 0, 1, &dr0, &xdy, 1e-12);
  check_arr("ddot_b1", 1, 1, &dr1, &dxy, 1e-12);

  // dnrm2: active (the derivative reads the norm that the call returned),
  // inactive (including NaN -> skips the dot and returns 0), zero.
  double nx[2] = {3.0, 4.0}, dnx[2] = {1.0, 2.0};
  double nexp = 11.0 / 5.0;
  g_ddot_calls = g_dnrm2_calls = 0;
  __enzyme_fwddiff((void *)w_dnrm2, enzyme_runtime_activity, enzyme_const, 2,
                   enzyme_dup, nx, dnx, enzyme_dup, &out, &dout);
  check_arr("dnrm2_act", 1, 1, &dout, &nexp, 1e-12);
  if (g_ddot_calls != 1 || g_dnrm2_calls != 1) {
    fprintf(stderr, "FAIL dnrm2_act calls dot=%d nrm2=%d\n", (int)g_ddot_calls,
            (int)g_dnrm2_calls);
    abort();
  }

  double xnan[2] = {NAN, 1.0}, z = 0.0;
  dout = 7.0;
  g_ddot_calls = g_dnrm2_calls = 0;
  __enzyme_fwddiff((void *)w_dnrm2, enzyme_runtime_activity, enzyme_const, 2,
                   enzyme_dup, xnan, xnan, enzyme_dup, &out, &dout);
  check_arr("dnrm2_inact_nan", 0, 1, &dout, &z, 0.0);
  if (g_ddot_calls != 0 || g_dnrm2_calls != 1) {
    fprintf(stderr, "FAIL dnrm2_inact calls dot=%d nrm2=%d\n",
            (int)g_ddot_calls, (int)g_dnrm2_calls);
    abort();
  }

  double xzero[2] = {0.0, 0.0};
  dout = 7.0;
  __enzyme_fwddiff((void *)w_dnrm2, enzyme_runtime_activity, enzyme_const, 2,
                   enzyme_dup, xzero, dnx, enzyme_dup, &out, &dout);
  check_arr("dnrm2_zero", 2, 1, &dout, &z, 0.0);
}

static void test_vec_ops(void) {
  int n = 3;
  double x0[3] = {1.0, -2.0, 3.0}, dx0[3] = {0.5, -0.25, 1.5};
  double y0[3] = {4.0, 5.0, -6.0}, dy0[3] = {-1.0, 2.0, 0.5};
  double al = 2.5, dal = -0.5, be = -1.5, dbe = 0.75;

  // dlacpy_ and cblas_dlacpy: all 4 runtime-activity combinations x {L, U, G},
  // verifying that runtime-inactive A clears the active triangle of dB
  // (including NaN) without touching the opposite triangle.
  {
    double A[4] = {1.5, -2.5, 3.5, 4.5}, dA[4] = {0.2, 0.4, -0.6, 0.8};
    double B0[4] = {9.0, 8.0, 7.0, 6.0}, dB0[4] = {-1.0, -2.0, -3.0, -4.0};
    char uplos[3] = {'L', 'U', 'G'};
    for (int ui = 0; ui < 3; ui++) {
      char u = uplos[ui];
      for (int m = 0; m < 4; m++) {
        int aA = m & 1, aB = (m >> 1) & 1;
        for (int is_cblas = 0; is_cblas < 2; is_cblas++) {
          double B[4], dB[4], eB[4], edB[4];
          memcpy(B, B0, sizeof(B));
          memcpy(dB, dB0, sizeof(dB));
          memcpy(eB, B0, sizeof(eB));
          for (int i = 0; i < 2; i++)
            for (int j = 0; j < 2; j++) {
              int idx = i + 2 * j;
              int in_tri = (u == 'G') || (u == 'L' ? i >= j : i <= j);
              if (in_tri) {
                eB[idx] = A[idx];
                if (!aA)
                  dB[idx] = NAN;
                edB[idx] = aA ? dA[idx] : 0.0;
              } else {
                edB[idx] = dB0[idx];
              }
            }
          __enzyme_fwddiff(
              (void *)(is_cblas ? w_cblas_dlacpy : w_dlacpy),
              enzyme_runtime_activity, enzyme_const, (int)u, enzyme_const, 2,
              enzyme_const, 2, enzyme_dup, A, aA ? dA : A, enzyme_dup, B,
              aB ? dB : B);
          check_arr(is_cblas ? "cblas_dlacpy_p" : "dlacpy_p", (ui << 2) | m, 4,
                    B, eB, 1e-12);
          if (aB)
            check_arr(is_cblas ? "cblas_dlacpy_d" : "dlacpy_d", (ui << 2) | m,
                      4, dB, edB, 1e-12);
        }
      }
    }
  }

  for (int m = 0; m < 4; m++) {
    int ax = m & 1, ay = (m >> 1) & 1;
    double y[3], dy[3], ey[3], edy[3];
    memcpy(y, y0, sizeof(y));
    memcpy(dy, dy0, sizeof(dy));
    memcpy(ey, x0, sizeof(ey));
    for (int i = 0; i < 3; i++)
      edy[i] = ax ? dx0[i] : 0.0;
    __enzyme_fwddiff((void *)w_dcopy, enzyme_runtime_activity, enzyme_const, n,
                     enzyme_dup, x0, ax ? dx0 : x0, enzyme_dup, y, ay ? dy : y);
    check_arr("dcopy_p", m, 3, y, ey, 1e-12);
    if (ay)
      check_arr("dcopy_d", m, 3, dy, edy, 1e-12);
  }

  // Batched dcopy with lane 0 inactive-x, lane 1 active-x; also lane 0
  // inactive-y, lane 1 active-y.
  double yb[3], dy0b[3] = {9, 9, 9}, dy1b[3] = {9, 9, 9}, z3[3] = {0, 0, 0};
  memcpy(yb, y0, sizeof(yb));
  __enzyme_fwddiff((void *)w_dcopy, enzyme_runtime_activity, enzyme_width, 2,
                   enzyme_const, n, enzyme_dup, x0, x0, dx0, enzyme_dup, yb,
                   dy0b, dy1b);
  check_arr("dcopy_b0", 0, 3, dy0b, z3, 1e-12);
  check_arr("dcopy_b1", 1, 3, dy1b, dx0, 1e-12);
  memcpy(yb, y0, sizeof(yb));
  dy1b[0] = dy1b[1] = dy1b[2] = 9.0;
  __enzyme_fwddiff((void *)w_dcopy, enzyme_runtime_activity, enzyme_width, 2,
                   enzyme_const, n, enzyme_dup, x0, dx0, dx0, enzyme_dup, yb,
                   yb, dy1b);
  check_arr("dcopy_by_p", 0, 3, yb, x0, 1e-12);
  check_arr("dcopy_by_d1", 1, 3, dy1b, dx0, 1e-12);

  for (int m = 0; m < 4; m++) {
    int aa = m & 1, ax = (m >> 1) & 1;
    double x[3], dx[3], ex[3], edx[3];
    memcpy(x, x0, sizeof(x));
    memcpy(dx, dx0, sizeof(dx));
    for (int i = 0; i < 3; i++) {
      ex[i] = al * x0[i];
      edx[i] = al * dx0[i] + (aa ? dal * x0[i] : 0.0);
    }
    __enzyme_fwddiff((void *)w_dscal, enzyme_runtime_activity, enzyme_const, &n,
                     enzyme_dup, &al, aa ? &dal : &al, enzyme_dup, x,
                     ax ? dx : x);
    check_arr("dscal_p", m, 3, x, ex, 1e-12);
    if (ax)
      check_arr("dscal_d", m, 3, dx, edx, 1e-12);
  }

  for (int m = 0; m < 8; m++) {
    int aa = m & 1, ax = (m >> 1) & 1, ay = (m >> 2) & 1;
    double y[3], dy[3], ey[3], edy[3];
    memcpy(y, y0, sizeof(y));
    memcpy(dy, dy0, sizeof(dy));
    for (int i = 0; i < 3; i++) {
      ey[i] = al * x0[i] + y0[i];
      edy[i] = dy0[i] + (ax ? al * dx0[i] : 0.0) + (aa ? dal * x0[i] : 0.0);
    }
    __enzyme_fwddiff((void *)w_daxpy, enzyme_runtime_activity, enzyme_const, &n,
                     enzyme_dup, &al, aa ? &dal : &al, enzyme_dup, x0,
                     ax ? dx0 : x0, enzyme_dup, y, ay ? dy : y);
    check_arr("daxpy_p", m, 3, y, ey, 1e-12);
    if (ay)
      check_arr("daxpy_d", m, 3, dy, edy, 1e-12);
  }

  for (int m = 0; m < 32; m++) {
    int aa = m & 1, ax = (m >> 1) & 1, ab = (m >> 2) & 1, ay = (m >> 3) & 1;
    double bv = (m >> 4) ? be : 0.0;
    double y[3], dy[3], ey[3], edy[3];
    memcpy(y, y0, sizeof(y));
    memcpy(dy, dy0, sizeof(dy));
    for (int i = 0; i < 3; i++) {
      ey[i] = al * x0[i] + bv * y0[i];
      edy[i] = (bv * dy0[i]) + (ab ? dbe * y0[i] : 0.0) +
               (ax ? al * dx0[i] : 0.0) + (aa ? dal * x0[i] : 0.0);
    }
    __enzyme_fwddiff((void *)w_daxpby, enzyme_runtime_activity, enzyme_const,
                     &n, enzyme_dup, &al, aa ? &dal : &al, enzyme_dup, x0,
                     ax ? dx0 : x0, enzyme_dup, &bv, ab ? &dbe : &bv,
                     enzyme_dup, y, ay ? dy : y);
    check_arr("daxpby_p", m, 3, y, ey, 1e-12);
    if (ay)
      check_arr("daxpby_d", m, 3, dy, edy, 1e-12);
  }
}

static void test_gemm_gemv_sym_syrk(void) {
  const int M = 2, N = 2, K = 3;
  double A[6] = {1.1, -0.4, 2.0, 0.7, -1.3, 0.9};
  double dA[6] = {0.2, 0.5, -0.3, 0.1, 0.4, -0.6};
  double B[6] = {-0.8, 1.5, 0.3, 2.2, -0.5, 1.1};
  double dB[6] = {0.7, -0.2, 0.4, -0.1, 0.3, 0.8};
  double C0[4] = {0.5, -1.2, 2.3, 0.8}, dC0[4] = {0.9, -0.3, 0.2, 1.4};
  double al = 1.7, dal = -0.4, dbe = 0.6;
  double betas[3] = {2.0, 1.0, 0.0};

  // Fortran dgemm_: all 32 bitmasks x beta in {2, 1, 0}.
  for (int bi = 0; bi < 3; bi++) {
    double be = betas[bi];
    for (int m = 0; m < 32; m++) {
      int aa = m & 1, aA = (m >> 1) & 1, aB = (m >> 2) & 1, ab = (m >> 3) & 1,
          aC = (m >> 4) & 1;
      double C[4], dC[4], eC[4], edC[4];
      memcpy(C, C0, sizeof(C));
      memcpy(dC, dC0, sizeof(dC));
      if (be == 0.0)
        for (int i = 0; i < 4; i++)
          dC[i] = NAN;
      memcpy(eC, C0, sizeof(eC));
      ref_gemm(1, 0, 0, M, N, K, al, A, M, B, K, be, eC, M);
      double ab_prod[4] = {0}, dab[4] = {0}, adb[4] = {0};
      ref_gemm(1, 0, 0, M, N, K, 1.0, A, M, B, K, 0.0, ab_prod, M);
      ref_gemm(1, 0, 0, M, N, K, 1.0, dA, M, B, K, 0.0, dab, M);
      ref_gemm(1, 0, 0, M, N, K, 1.0, A, M, dB, K, 0.0, adb, M);
      for (int i = 0; i < 4; i++)
        edC[i] = (be == 0.0 ? 0.0 : be * dC0[i]) + (ab ? dbe * C0[i] : 0.0) +
                 (aa ? dal * ab_prod[i] : 0.0) + (aA ? al * dab[i] : 0.0) +
                 (aB ? al * adb[i] : 0.0);
      __enzyme_fwddiff((void *)w_dgemm, enzyme_runtime_activity, enzyme_const,
                       'N', enzyme_const, 'N', enzyme_const, M, enzyme_const, N,
                       enzyme_const, K, enzyme_dup, &al, aa ? &dal : &al,
                       enzyme_dup, A, aA ? dA : A, enzyme_dup, B, aB ? dB : B,
                       enzyme_dup, &be, ab ? &dbe : &be, enzyme_dup, C,
                       aC ? dC : C);
      check_arr("dgemm_p", (bi << 5) | m, 4, C, eC, 1e-12);
      if (aC)
        check_arr("dgemm_d", (bi << 5) | m, 4, dC, edC, 1e-12);
    }
  }

  // cblas_dgemm (exercises MatAxpby scaling when alpha/beta are const and A/B
  // are runtime-inactive).
  {
    double C[4], dC[4], eC[4], edC[4], be = 2.0;
    memcpy(C, C0, sizeof(C));
    memcpy(dC, dC0, sizeof(dC));
    memcpy(eC, C0, sizeof(eC));
    ref_gemm(1, 0, 0, M, N, K, al, A, M, B, K, be, eC, M);
    for (int i = 0; i < 4; i++)
      edC[i] = be * dC0[i];
    __enzyme_fwddiff((void *)w_cblas_dgemm, enzyme_runtime_activity,
                     enzyme_const, M, enzyme_const, N, enzyme_const, K,
                     enzyme_const, al, enzyme_dup, A, A, enzyme_dup, B, B,
                     enzyme_const, be, enzyme_dup, C, dC);
    check_arr("cblas_dgemm_lascl_p", 0, 4, C, eC, 1e-12);
    check_arr("cblas_dgemm_lascl_d", 0, 4, dC, edC, 1e-12);
  }

  // Batched dgemm_ (width=2) with mixed per-lane FirstUse transitions.
  {
    double C[4], dC1[4], dC2[4], e1[4], e2[4], be = 2.0;
    memcpy(C, C0, sizeof(C));
    memcpy(dC1, dC0, sizeof(dC1));
    memcpy(dC2, dC0, sizeof(dC2));
    double dab[4] = {0};
    ref_gemm(1, 0, 0, M, N, K, 1.0, dA, M, B, K, 0.0, dab, M);
    for (int i = 0; i < 4; i++) {
      e1[i] = be * dC0[i] + dbe * C0[i]; // lane 0: only beta, C active
      e2[i] = be * dC0[i] + al * dab[i]; // lane 1: only A, C active
    }
    __enzyme_fwddiff((void *)w_dgemm, enzyme_runtime_activity, enzyme_width, 2,
                     enzyme_const, 'N', enzyme_const, 'N', enzyme_const, M,
                     enzyme_const, N, enzyme_const, K, enzyme_dup, &al, &al,
                     &al, enzyme_dup, A, A, dA, enzyme_dup, B, B, B, enzyme_dup,
                     &be, &dbe, &be, enzyme_dup, C, dC1, dC2);
    check_arr("dgemm_b0", 0, 4, dC1, e1, 1e-12);
    check_arr("dgemm_b1", 1, 4, dC2, e2, 1e-12);
  }

  // Fortran dgemv_: all 32 bitmasks.
  double xv[3] = {1.0, -0.5, 2.0}, dxv[3] = {-0.3, 0.8, 0.1};
  double yv0[2] = {0.4, -1.1}, dyv0[2] = {0.6, 0.2};
  for (int m = 0; m < 32; m++) {
    int aa = m & 1, aA = (m >> 1) & 1, ax = (m >> 2) & 1, ab = (m >> 3) & 1,
        ay = (m >> 4) & 1;
    double be = 1.5, y[2], dy[2], ey[2], edy[2];
    memcpy(y, yv0, sizeof(y));
    memcpy(dy, dyv0, sizeof(dy));
    memcpy(ey, yv0, sizeof(ey));
    ref_gemv(0, M, K, al, A, M, xv, 1, be, ey, 1);
    double ax0[2] = {0}, dax[2] = {0}, adx[2] = {0};
    ref_gemv(0, M, K, 1.0, A, M, xv, 1, 0.0, ax0, 1);
    ref_gemv(0, M, K, 1.0, dA, M, xv, 1, 0.0, dax, 1);
    ref_gemv(0, M, K, 1.0, A, M, dxv, 1, 0.0, adx, 1);
    for (int i = 0; i < 2; i++)
      edy[i] = be * dyv0[i] + (ab ? dbe * yv0[i] : 0.0) +
               (aa ? dal * ax0[i] : 0.0) + (aA ? al * dax[i] : 0.0) +
               (ax ? al * adx[i] : 0.0);
    __enzyme_fwddiff((void *)w_dgemv, enzyme_runtime_activity, enzyme_const,
                     'N', enzyme_const, M, enzyme_const, K, enzyme_dup, &al,
                     aa ? &dal : &al, enzyme_dup, A, aA ? dA : A, enzyme_dup,
                     xv, ax ? dxv : xv, enzyme_dup, &be, ab ? &dbe : &be,
                     enzyme_dup, y, ay ? dy : y);
    check_arr("dgemv_p", m, 2, y, ey, 1e-12);
    if (ay)
      check_arr("dgemv_d", m, 2, dy, edy, 1e-12);
  }

  // Fortran dsymm_: all 32 bitmasks.
  double S[4] = {2.0, 0.3, 99.0, 1.5}, dS[4] = {0.4, -0.2, -99.0, 0.7};
  double BS[4] = {1.0, -0.5, 0.2, 1.3}, dBS[4] = {-0.1, 0.6, 0.8, -0.4};
  for (int m = 0; m < 32; m++) {
    int aa = m & 1, aA = (m >> 1) & 1, aB = (m >> 2) & 1, ab = (m >> 3) & 1,
        aC = (m >> 4) & 1;
    double be = 1.25, C[4], dC[4], eC[4], edC[4];
    memcpy(C, C0, sizeof(C));
    memcpy(dC, dC0, sizeof(dC));
    memcpy(eC, C0, sizeof(eC));
    ref_symm(0, 1, 2, 2, al, S, 2, BS, 2, be, eC, 2);
    double sb[4] = {0}, dsb[4] = {0}, sdb[4] = {0};
    ref_symm(0, 1, 2, 2, 1.0, S, 2, BS, 2, 0.0, sb, 2);
    ref_symm(0, 1, 2, 2, 1.0, dS, 2, BS, 2, 0.0, dsb, 2);
    ref_symm(0, 1, 2, 2, 1.0, S, 2, dBS, 2, 0.0, sdb, 2);
    for (int i = 0; i < 4; i++)
      edC[i] = be * dC0[i] + (ab ? dbe * C0[i] : 0.0) +
               (aa ? dal * sb[i] : 0.0) + (aA ? al * dsb[i] : 0.0) +
               (aB ? al * sdb[i] : 0.0);
    __enzyme_fwddiff((void *)w_dsymm, enzyme_runtime_activity, enzyme_const,
                     'L', enzyme_const, 'L', enzyme_const, 2, enzyme_const, 2,
                     enzyme_dup, &al, aa ? &dal : &al, enzyme_dup, S,
                     aA ? dS : S, enzyme_dup, BS, aB ? dBS : BS, enzyme_dup,
                     &be, ab ? &dbe : &be, enzyme_dup, C, aC ? dC : C);
    check_arr("dsymm_p", m, 4, C, eC, 1e-12);
    if (aC)
      check_arr("dsymm_d", m, 4, dC, edC, 1e-12);
  }

  // Fortran dsymv_: all 32 bitmasks.
  double sx[2] = {1.2, -0.7}, dsx[2] = {0.3, 0.5};
  for (int m = 0; m < 32; m++) {
    int aa = m & 1, aA = (m >> 1) & 1, ax = (m >> 2) & 1, ab = (m >> 3) & 1,
        ay = (m >> 4) & 1;
    double be = 0.8, y[2], dy[2], ey[2], edy[2];
    memcpy(y, yv0, sizeof(y));
    memcpy(dy, dyv0, sizeof(dy));
    memcpy(ey, yv0, sizeof(ey));
    ref_symv(1, 2, al, S, 2, sx, 1, be, ey, 1);
    double s0[2] = {0}, ds0[2] = {0}, sd0[2] = {0};
    ref_symv(1, 2, 1.0, S, 2, sx, 1, 0.0, s0, 1);
    ref_symv(1, 2, 1.0, dS, 2, sx, 1, 0.0, ds0, 1);
    ref_symv(1, 2, 1.0, S, 2, dsx, 1, 0.0, sd0, 1);
    for (int i = 0; i < 2; i++)
      edy[i] = be * dyv0[i] + (ab ? dbe * yv0[i] : 0.0) +
               (aa ? dal * s0[i] : 0.0) + (aA ? al * ds0[i] : 0.0) +
               (ax ? al * sd0[i] : 0.0);
    __enzyme_fwddiff((void *)w_dsymv, enzyme_runtime_activity, enzyme_const,
                     'L', enzyme_const, 2, enzyme_dup, &al, aa ? &dal : &al,
                     enzyme_dup, S, aA ? dS : S, enzyme_dup, sx,
                     ax ? dsx : sx, enzyme_dup, &be, ab ? &dbe : &be,
                     enzyme_dup, y, ay ? dy : y);
    check_arr("dsymv_p", m, 2, y, ey, 1e-12);
    if (ay)
      check_arr("dsymv_d", m, 2, dy, edy, 1e-12);
  }

  // Fortran dsyrk_: all 16 bitmasks x U/L.
  for (int ui = 0; ui < 2; ui++) {
    char u = ui ? 'U' : 'L';
    for (int m = 0; m < 16; m++) {
      int aa = m & 1, aA = (m >> 1) & 1, ab = (m >> 2) & 1, aC = (m >> 3) & 1;
      double be = 1.5, C[4], dC[4], eC[4], edC[4];
      memcpy(C, C0, sizeof(C));
      memcpy(dC, dC0, sizeof(dC));
      memcpy(eC, C0, sizeof(eC));
      ref_syrk(!ui, 0, M, K, al, A, M, be, eC, M);
      double aat[4] = {0}, daat[4] = {0};
      ref_syrk(!ui, 0, M, K, 1.0, A, M, 0.0, aat, M);
      ref_syr2k(!ui, 0, M, K, 1.0, A, M, dA, M, 0.0, daat, M);
      for (int i = 0; i < 2; i++)
        for (int j = 0; j < 2; j++) {
          int idx = i + 2 * j;
          if ((!ui && i < j) || (ui && i > j))
            edC[idx] = dC0[idx];
          else
            edC[idx] = be * dC0[idx] + (ab ? dbe * C0[idx] : 0.0) +
                       (aa ? dal * aat[idx] : 0.0) +
                       (aA ? al * daat[idx] : 0.0);
        }
      __enzyme_fwddiff((void *)w_dsyrk, enzyme_runtime_activity, enzyme_const,
                       u, enzyme_const, 'N', enzyme_const, M, enzyme_const, K,
                       enzyme_dup, &al, aa ? &dal : &al, enzyme_dup, A,
                       aA ? dA : A, enzyme_dup, &be, ab ? &dbe : &be,
                       enzyme_dup, C, aC ? dC : C);
      check_arr("dsyrk_p", (ui << 4) | m, 4, C, eC, 1e-12);
      if (aC)
        check_arr("dsyrk_d", (ui << 4) | m, 4, dC, edC, 1e-12);
    }
  }
}

static void test_tri_and_chol(void) {
  double L[4] = {2.0, 0.6, 77.0, 1.8}, dL[4] = {0.3, -0.4, -77.0, 0.5};
  double B0[4] = {1.0, -0.5, 0.8, 1.4}, dB0[4] = {0.2, 0.7, -0.3, 0.4};
  double x0[2] = {1.2, -0.9}, dx0[2] = {0.4, -0.2};
  double eps = 1e-6;

  // dtrmv_, dtrsv_, dtrtrs_.
  for (int m = 0; m < 4; m++) {
    int aA = m & 1, ax = (m >> 1) & 1;
    double x[2], dx[2], ex[2], xp[2], xm[2], edx[2];
    memcpy(x, x0, sizeof(x));
    memcpy(dx, dx0, sizeof(dx));
    memcpy(ex, x0, sizeof(ex));
    ref_trmv(1, 0, 0, 2, L, 2, ex, 1);
    double Lp[4], Lm[4];
    for (int i = 0; i < 4; i++) {
      Lp[i] = L[i] + eps * (aA ? dL[i] : 0.0);
      Lm[i] = L[i] - eps * (aA ? dL[i] : 0.0);
    }
    for (int i = 0; i < 2; i++) {
      xp[i] = x0[i] + eps * dx0[i];
      xm[i] = x0[i] - eps * dx0[i];
    }
    ref_trmv(1, 0, 0, 2, Lp, 2, xp, 1);
    ref_trmv(1, 0, 0, 2, Lm, 2, xm, 1);
    for (int i = 0; i < 2; i++)
      edx[i] = (xp[i] - xm[i]) / (2 * eps);
    __enzyme_fwddiff((void *)w_dtrmv, enzyme_runtime_activity, enzyme_const,
                     'L', enzyme_const, 'N', enzyme_const, 'N', enzyme_const, 2,
                     enzyme_dup, L, aA ? dL : L, enzyme_dup, x, ax ? dx : x);
    check_arr("dtrmv_p", m, 2, x, ex, 1e-12);
    if (ax)
      check_arr("dtrmv_d", m, 2, dx, edx, 1e-8);

    memcpy(x, x0, sizeof(x));
    memcpy(dx, dx0, sizeof(dx));
    memcpy(ex, x0, sizeof(ex));
    ref_trsv(1, 0, 0, 2, L, 2, ex, 1);
    for (int i = 0; i < 2; i++) {
      xp[i] = x0[i] + eps * dx0[i];
      xm[i] = x0[i] - eps * dx0[i];
    }
    ref_trsv(1, 0, 0, 2, Lp, 2, xp, 1);
    ref_trsv(1, 0, 0, 2, Lm, 2, xm, 1);
    for (int i = 0; i < 2; i++)
      edx[i] = (xp[i] - xm[i]) / (2 * eps);
    __enzyme_fwddiff((void *)w_dtrsv, enzyme_runtime_activity, enzyme_const,
                     'L', enzyme_const, 'N', enzyme_const, 'N', enzyme_const, 2,
                     enzyme_dup, L, aA ? dL : L, enzyme_dup, x, ax ? dx : x);
    check_arr("dtrsv_p", m, 2, x, ex, 1e-12);
    if (ax)
      check_arr("dtrsv_d", m, 2, dx, edx, 1e-8);

    double B[4], dB[4], eB[4], Bp[4], Bm[4], edB[4];
    memcpy(B, B0, sizeof(B));
    memcpy(dB, dB0, sizeof(dB));
    memcpy(eB, B0, sizeof(eB));
    ref_trsm(1, 0, 1, 0, 0, 2, 2, 1.0, L, 2, eB, 2);
    for (int i = 0; i < 4; i++) {
      Bp[i] = B0[i] + eps * dB0[i];
      Bm[i] = B0[i] - eps * dB0[i];
    }
    ref_trsm(1, 0, 1, 0, 0, 2, 2, 1.0, Lp, 2, Bp, 2);
    ref_trsm(1, 0, 1, 0, 0, 2, 2, 1.0, Lm, 2, Bm, 2);
    for (int i = 0; i < 4; i++)
      edB[i] = (Bp[i] - Bm[i]) / (2 * eps);
    __enzyme_fwddiff((void *)w_dtrtrs, enzyme_runtime_activity, enzyme_const,
                     'L', enzyme_const, 'N', enzyme_const, 'N', enzyme_const, 2,
                     enzyme_const, 2, enzyme_dup, L, aA ? dL : L, enzyme_dup, B,
                     ax ? dB : B);
    check_arr("dtrtrs_p", m, 4, B, eB, 1e-12);
    if (ax)
      check_arr("dtrtrs_d", m, 4, dB, edB, 1e-8);
  }

  // dtrmm_ & dtrsm_: all 8 bitmasks x alpha in {2.0, 0.0} x dalpha in {1.5, 0}.
  double als[2] = {2.0, 0.0}, dals[2] = {1.5, 0.0};
  for (int ai = 0; ai < 2; ai++) {
    for (int di = 0; di < 2; di++) {
      double al = als[ai], dal = dals[di];
      for (int m = 0; m < 8; m++) {
        int aa = m & 1, aA = (m >> 1) & 1, aB = (m >> 2) & 1;
        double B[4], dB[4], eB[4], Bp[4], Bm[4], edB[4], Lp[4], Lm[4];
        double da = aa ? dal : 0.0;
        for (int i = 0; i < 4; i++) {
          Lp[i] = L[i] + eps * (aA ? dL[i] : 0.0);
          Lm[i] = L[i] - eps * (aA ? dL[i] : 0.0);
          Bp[i] = B0[i] + eps * dB0[i];
          Bm[i] = B0[i] - eps * dB0[i];
        }
        memcpy(B, B0, sizeof(B));
        memcpy(dB, dB0, sizeof(dB));
        memcpy(eB, B0, sizeof(eB));
        ref_trmm(1, 0, 1, 0, 0, 2, 2, al, L, 2, eB, 2);
        ref_trmm(1, 0, 1, 0, 0, 2, 2, al + eps * da, Lp, 2, Bp, 2);
        ref_trmm(1, 0, 1, 0, 0, 2, 2, al - eps * da, Lm, 2, Bm, 2);
        for (int i = 0; i < 4; i++)
          edB[i] = (Bp[i] - Bm[i]) / (2 * eps);
        __enzyme_fwddiff((void *)w_dtrmm, enzyme_runtime_activity, enzyme_const,
                         'L', enzyme_const, 'L', enzyme_const, 'N',
                         enzyme_const, 'N', enzyme_const, 2, enzyme_const, 2,
                         enzyme_dup, &al, aa ? &dal : &al, enzyme_dup, L,
                         aA ? dL : L, enzyme_dup, B, aB ? dB : B);
        check_arr("dtrmm_p", (ai << 4) | (di << 3) | m, 4, B, eB, 1e-12);
        if (aB)
          check_arr("dtrmm_d", (ai << 4) | (di << 3) | m, 4, dB, edB, 1e-8);

        for (int i = 0; i < 4; i++) {
          Bp[i] = B0[i] + eps * dB0[i];
          Bm[i] = B0[i] - eps * dB0[i];
        }
        memcpy(B, B0, sizeof(B));
        memcpy(dB, dB0, sizeof(dB));
        memcpy(eB, B0, sizeof(eB));
        ref_trsm(1, 0, 1, 0, 0, 2, 2, al, L, 2, eB, 2);
        ref_trsm(1, 0, 1, 0, 0, 2, 2, al + eps * da, Lp, 2, Bp, 2);
        ref_trsm(1, 0, 1, 0, 0, 2, 2, al - eps * da, Lm, 2, Bm, 2);
        for (int i = 0; i < 4; i++)
          edB[i] = (Bp[i] - Bm[i]) / (2 * eps);
        __enzyme_fwddiff((void *)w_dtrsm, enzyme_runtime_activity, enzyme_const,
                         'L', enzyme_const, 'L', enzyme_const, 'N',
                         enzyme_const, 'N', enzyme_const, 2, enzyme_const, 2,
                         enzyme_dup, &al, aa ? &dal : &al, enzyme_dup, L,
                         aA ? dL : L, enzyme_dup, B, aB ? dB : B);
        check_arr("dtrsm_p", (ai << 4) | (di << 3) | m, 4, B, eB, 1e-12);
        if (aB)
          check_arr("dtrsm_d", (ai << 4) | (di << 3) | m, 4, dB, edB, 1e-8);
      }
    }
  }

  // Batched dtrsm_ (width=2) mixing AfterPrimal + FirstUse + guardNZ lanes.
  {
    double al = 2.0, dal = 1.5, B[4], dB0b[4], dB1b[4], eB[4], e0[4], e1[4];
    memcpy(B, B0, sizeof(B));
    memcpy(dB0b, dB0, sizeof(dB0b));
    memcpy(dB1b, dB0, sizeof(dB1b));
    memcpy(eB, B0, sizeof(eB));
    ref_trsm(1, 0, 1, 0, 0, 2, 2, al, L, 2, eB, 2);
    double Bp[4], Bm[4], Lp[4], Lm[4];
    for (int i = 0; i < 4; i++) {
      Bp[i] = B0[i] + eps * dB0[i];
      Bm[i] = B0[i] - eps * dB0[i];
    }
    ref_trsm(1, 0, 1, 0, 0, 2, 2, al + eps * dal, L, 2, Bp, 2);
    ref_trsm(1, 0, 1, 0, 0, 2, 2, al - eps * dal, L, 2, Bm, 2);
    for (int i = 0; i < 4; i++)
      e0[i] = (Bp[i] - Bm[i]) / (2 * eps); // lane 0: alpha, B active
    for (int i = 0; i < 4; i++) {
      Lp[i] = L[i] + eps * dL[i];
      Lm[i] = L[i] - eps * dL[i];
      Bp[i] = B0[i] + eps * dB0[i];
      Bm[i] = B0[i] - eps * dB0[i];
    }
    ref_trsm(1, 0, 1, 0, 0, 2, 2, al, Lp, 2, Bp, 2);
    ref_trsm(1, 0, 1, 0, 0, 2, 2, al, Lm, 2, Bm, 2);
    for (int i = 0; i < 4; i++)
      e1[i] = (Bp[i] - Bm[i]) / (2 * eps); // lane 1: A, B active
    __enzyme_fwddiff((void *)w_dtrsm, enzyme_runtime_activity, enzyme_width, 2,
                     enzyme_const, 'L', enzyme_const, 'L', enzyme_const, 'N',
                     enzyme_const, 'N', enzyme_const, 2, enzyme_const, 2,
                     enzyme_dup, &al, &dal, &al, enzyme_dup, L, L, dL,
                     enzyme_dup, B, dB0b, dB1b);
    check_arr("dtrsm_bp", 0, 4, B, eB, 1e-12);
    check_arr("dtrsm_b0", 0, 4, dB0b, e0, 1e-8);
    check_arr("dtrsm_b1", 1, 4, dB1b, e1, 1e-8);
  }

  // cblas_dtrmm / cblas_dtrsm with by-value alpha and runtime-inactive B.
  {
    double B[4], eB[4];
    memcpy(B, B0, sizeof(B));
    memcpy(eB, B0, sizeof(eB));
    ref_trmm(1, 1, 0, 0, 0, 2, 2, 2.0, L, 2, eB, 2);
    __enzyme_fwddiff((void *)w_cblas_dtrmm, enzyme_runtime_activity,
                     enzyme_const, 142, enzyme_const, 121, enzyme_const, 2,
                     enzyme_const, 2, enzyme_dup, 2.0, 1.5, enzyme_dup, L, dL,
                     enzyme_dup, B, B);
    check_arr("cblas_dtrmm_inact_B", 0, 4, B, eB, 1e-12);

    memcpy(B, B0, sizeof(B));
    memcpy(eB, B0, sizeof(eB));
    ref_trsm(1, 1, 0, 0, 0, 2, 2, 2.0, L, 2, eB, 2);
    __enzyme_fwddiff((void *)w_cblas_dtrsm, enzyme_runtime_activity,
                     enzyme_const, 142, enzyme_const, 121, enzyme_const, 2,
                     enzyme_const, 2, enzyme_dup, 2.0, 1.5, enzyme_dup, L, dL,
                     enzyme_dup, B, B);
    check_arr("cblas_dtrsm_inact_B", 0, 4, B, eB, 1e-12);
  }

  // dpotrf_: active and runtime-inactive (must not corrupt primal).
  double P0[4] = {4.0, 1.2, 88.0, 3.5}, dP0[4] = {0.2, -0.3, -88.0, 0.4};
  for (int act = 0; act < 2; act++) {
    double P[4], dP[4], eP[4];
    memcpy(P, P0, sizeof(P));
    memcpy(dP, dP0, sizeof(dP));
    memcpy(eP, P0, sizeof(eP));
    ref_potrf(1, 2, eP, 2);
    __enzyme_fwddiff((void *)w_dpotrf, enzyme_runtime_activity, enzyme_const,
                     'L', enzyme_const, 2, enzyme_dup, P, act ? dP : P);
    check_arr("dpotrf_p", act, 4, P, eP, 1e-12);
    if (act) {
      double Pp[4], Pm[4], edP[4];
      for (int i = 0; i < 4; i++) {
        Pp[i] = P0[i] + eps * dP0[i];
        Pm[i] = P0[i] - eps * dP0[i];
      }
      ref_potrf(1, 2, Pp, 2);
      ref_potrf(1, 2, Pm, 2);
      for (int i = 0; i < 4; i++)
        edP[i] = (i == 2) ? dP0[i] : (Pp[i] - Pm[i]) / (2 * eps);
      check_arr("dpotrf_d", act, 4, dP, edP, 1e-8);
    }
  }

  // dpotrs_: all 4 bitmasks + batched width=2.
  for (int m = 0; m < 4; m++) {
    int aA = m & 1, aB = (m >> 1) & 1;
    double B[4], dB[4], eB[4], Bp[4], Bm[4], Lp[4], Lm[4], edB[4];
    memcpy(B, B0, sizeof(B));
    memcpy(dB, dB0, sizeof(dB));
    memcpy(eB, B0, sizeof(eB));
    ref_potrs(1, 2, 2, L, 2, eB, 2);
    for (int i = 0; i < 4; i++) {
      Lp[i] = L[i] + eps * (aA ? dL[i] : 0.0);
      Lm[i] = L[i] - eps * (aA ? dL[i] : 0.0);
      Bp[i] = B0[i] + eps * dB0[i];
      Bm[i] = B0[i] - eps * dB0[i];
    }
    ref_potrs(1, 2, 2, Lp, 2, Bp, 2);
    ref_potrs(1, 2, 2, Lm, 2, Bm, 2);
    for (int i = 0; i < 4; i++)
      edB[i] = (Bp[i] - Bm[i]) / (2 * eps);
    __enzyme_fwddiff((void *)w_dpotrs, enzyme_runtime_activity, enzyme_const,
                     'L', enzyme_const, 2, enzyme_const, 2, enzyme_dup, L,
                     aA ? dL : L, enzyme_dup, B, aB ? dB : B);
    check_arr("dpotrs_p", m, 4, B, eB, 1e-12);
    if (aB)
      check_arr("dpotrs_d", m, 4, dB, edB, 1e-8);
  }
  {
    double B[4], dB1[4], eB[4], e1[4], Bp[4], Bm[4], Lp[4], Lm[4];
    memcpy(B, B0, sizeof(B));
    memcpy(dB1, dB0, sizeof(dB1));
    memcpy(eB, B0, sizeof(eB));
    ref_potrs(1, 2, 2, L, 2, eB, 2);
    for (int i = 0; i < 4; i++) {
      Lp[i] = L[i] + eps * dL[i];
      Lm[i] = L[i] - eps * dL[i];
      Bp[i] = B0[i] + eps * dB0[i];
      Bm[i] = B0[i] - eps * dB0[i];
    }
    ref_potrs(1, 2, 2, Lp, 2, Bp, 2);
    ref_potrs(1, 2, 2, Lm, 2, Bm, 2);
    for (int i = 0; i < 4; i++)
      e1[i] = (Bp[i] - Bm[i]) / (2 * eps);
    // Lane 0: dB == B (inactive out); Lane 1: A, B both active.
    __enzyme_fwddiff((void *)w_dpotrs, enzyme_runtime_activity, enzyme_width, 2,
                     enzyme_const, 'L', enzyme_const, 2, enzyme_const, 2,
                     enzyme_dup, L, dL, dL, enzyme_dup, B, B, dB1);
    check_arr("dpotrs_bp", 0, 4, B, eB, 1e-12);
    check_arr("dpotrs_b1", 1, 4, dB1, e1, 1e-8);
  }
}

int main(void) {
  test_dot_nrm2();
  test_vec_ops();
  test_gemm_gemv_sym_syrk();
  test_tri_and_chol();
  return 0;
}
