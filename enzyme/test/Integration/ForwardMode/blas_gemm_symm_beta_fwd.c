// clang-format off
// RUN: if [ %llvmver -ge 12 ]; then %clang -O0 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O1 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O3 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme -mllvm -enzyme-inline=1 | %lli - ; fi
// clang-format on

#define ENZ_HEADERS 1
#include "../test_utils.h"
#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern int enzyme_dup, enzyme_const, enzyme_width;
void __enzyme_fwddiff(void *, ...);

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

typedef struct {
  double r, i;
} zcomplex;
static inline zcomplex zmake(double r, double i) {
  zcomplex z = {r, i};
  return z;
}
static inline zcomplex zadd(zcomplex a, zcomplex b) {
  return zmake(a.r + b.r, a.i + b.i);
}
static inline zcomplex zmul(zcomplex a, zcomplex b) {
  return zmake(a.r * b.r - a.i * b.i, a.r * b.i + a.i * b.r);
}
static inline int is_eq(char c, char u) { return c == u || c == (char)(u + 32); }
static inline double *mptr(double *A, int ld, int cm, int r, int c) {
  return &A[cm ? (r + c * ld) : (r * ld + c)];
}
static inline double mget(const double *A, int ld, int cm, int r, int c) {
  return A[cm ? (r + c * ld) : (r * ld + c)];
}
static inline double sget(const double *A, int ld, int cm, int lo, int r,
                          int c) {
  return (lo ? (r >= c) : (r <= c)) ? mget(A, ld, cm, r, c)
                                    : mget(A, ld, cm, c, r);
}

// Self-contained Fortran & CBLAS reference implementations
__attribute__((noinline)) void dscal_(const int *n, const double *a, double *x,
                                      const int *ix) {
  if (*n <= 0 || *ix <= 0)
    return;
  for (int i = 0; i < *n; i++)
    x[i * *ix] *= *a;
}
static int daxpy_calls = 0;
__attribute__((noinline)) void daxpy_(const int *n, const double *a,
                                      const double *x, const int *ix, double *y,
                                      const int *iy) {
  daxpy_calls++;
  if (*n <= 0 || *a == 0.0)
    return;
  for (int i = 0; i < *n; i++)
    y[i * *iy] += *a * x[i * *ix];
}
__attribute__((noinline)) void cblas_dscal(int n, double a, double *x, int ix) {
  if (n <= 0 || ix <= 0)
    return;
  for (int i = 0; i < n; i++)
    x[i * ix] *= a;
}
__attribute__((noinline)) void cblas_daxpy(int n, double a, const double *x,
                                           int ix, double *y, int iy) {
  if (n <= 0 || a == 0.0)
    return;
  for (int i = 0; i < n; i++)
    y[i * iy] += a * x[i * ix];
}
static void gemm_ref(int cm, int ta, int tb, int m, int n, int k, double al,
                     const double *A, int lda, const double *B, int ldb,
                     double be, double *C, int ldc) {
  for (int j = 0; j < n; j++)
    for (int i = 0; i < m; i++) {
      double s = 0.0;
      for (int p = 0; p < k; p++)
        s += (ta ? mget(A, lda, cm, p, i) : mget(A, lda, cm, i, p)) *
             (tb ? mget(B, ldb, cm, j, p) : mget(B, ldb, cm, p, j));
      double *cp = mptr(C, ldc, cm, i, j);
      *cp = al * s + (be == 0.0 ? 0.0 : be * (*cp));
    }
}
static void symm_ref(int cm, int left, int lo, int m, int n, double al,
                     const double *A, int lda, const double *B, int ldb,
                     double be, double *C, int ldc) {
  for (int j = 0; j < n; j++)
    for (int i = 0; i < m; i++) {
      double s = 0.0;
      if (left)
        for (int p = 0; p < m; p++)
          s += sget(A, lda, cm, lo, i, p) * mget(B, ldb, cm, p, j);
      else
        for (int p = 0; p < n; p++)
          s += mget(B, ldb, cm, i, p) * sget(A, lda, cm, lo, p, j);
      double *cp = mptr(C, ldc, cm, i, j);
      *cp = al * s + (be == 0.0 ? 0.0 : be * (*cp));
    }
}
__attribute__((noinline)) void
dgemm_(const char *ta, const char *tb, const int *m, const int *n, const int *k,
       const double *al, const double *A, const int *lda, const double *B,
       const int *ldb, const double *be, double *C, const int *ldc, size_t l1,
       size_t l2) {
  (void)l1;
  (void)l2;
  gemm_ref(1, is_eq(*ta, 'T'), is_eq(*tb, 'T'), *m, *n, *k, *al, A, *lda, B,
           *ldb, *be, C, *ldc);
}
__attribute__((noinline)) void
dsymm_(const char *s, const char *u, const int *m, const int *n,
       const double *al, const double *A, const int *lda, const double *B,
       const int *ldb, const double *be, double *C, const int *ldc, size_t l1,
       size_t l2) {
  (void)l1;
  (void)l2;
  symm_ref(1, is_eq(*s, 'L'), is_eq(*u, 'L'), *m, *n, *al, A, *lda, B, *ldb,
           *be, C, *ldc);
}
__attribute__((noinline)) void cblas_dgemm(int lay, int ta, int tb, int m,
                                           int n, int k, double al,
                                           const double *A, int lda,
                                           const double *B, int ldb, double be,
                                           double *C, int ldc) {
  gemm_ref(lay == CblasColMajor, ta == CblasTrans, tb == CblasTrans, m, n, k,
           al, A, lda, B, ldb, be, C, ldc);
}
__attribute__((noinline)) void cblas_dsymm(int lay, int s, int u, int m, int n,
                                           double al, const double *A, int lda,
                                           const double *B, int ldb, double be,
                                           double *C, int ldc) {
  symm_ref(lay == CblasColMajor, s == CblasLeft, u == CblasLower, m, n, al, A,
           lda, B, ldb, be, C, ldc);
}
__attribute__((noinline)) void zscal_(const int *n, const zcomplex *a,
                                      zcomplex *x, const int *ix) {
  for (int i = 0; i < *n; i++)
    x[i * *ix] = zmul(*a, x[i * *ix]);
}
__attribute__((noinline)) void zaxpy_(const int *n, const zcomplex *a,
                                      const zcomplex *x, const int *ix,
                                      zcomplex *y, const int *iy) {
  for (int i = 0; i < *n; i++)
    y[i * *iy] = zadd(y[i * *iy], zmul(*a, x[i * *ix]));
}
__attribute__((noinline)) void
zgemm_(const char *ta, const char *tb, const int *m, const int *n, const int *k,
       const zcomplex *al, const zcomplex *A, const int *lda, const zcomplex *B,
       const int *ldb, const zcomplex *be, zcomplex *C, const int *ldc,
       size_t l1, size_t l2) {
  (void)l1;
  (void)l2;
  int tA = is_eq(*ta, 'T'), tB = is_eq(*tb, 'T');
  for (int j = 0; j < *n; j++)
    for (int i = 0; i < *m; i++) {
      zcomplex s = zmake(0, 0);
      for (int p = 0; p < *k; p++)
        s = zadd(s, zmul(A[tA ? (p + i * *lda) : (i + p * *lda)],
                         B[tB ? (j + p * *ldb) : (p + j * *ldb)]));
      C[i + j * *ldc] = zadd(zmul(*al, s), zmul(*be, C[i + j * *ldc]));
    }
}
__attribute__((noinline)) void
zsymm_(const char *side, const char *u, const int *m, const int *n,
       const zcomplex *al, const zcomplex *A, const int *lda, const zcomplex *B,
       const int *ldb, const zcomplex *be, zcomplex *C, const int *ldc,
       size_t l1, size_t l2) {
  (void)l1;
  (void)l2;
  int left = is_eq(*side, 'L'), lo = is_eq(*u, 'L');
  for (int j = 0; j < *n; j++)
    for (int i = 0; i < *m; i++) {
      zcomplex s = zmake(0, 0);
      int dim = left ? *m : *n;
      for (int p = 0; p < dim; p++) {
        int r = left ? i : p, c = left ? p : j;
        zcomplex a = (lo ? (r >= c) : (r <= c)) ? A[r + c * *lda]
                                                : A[c + r * *lda];
        zcomplex b = left ? B[p + j * *ldb] : B[i + p * *ldb];
        s = zadd(s, zmul(a, b));
      }
      C[i + j * *ldc] = zadd(zmul(*al, s), zmul(*be, C[i + j * *ldc]));
    }
}

static void w_dgemm(int ta, int tb, int m, int n, int k, double *al, double *A,
                    int lda, double *B, int ldb, double *be, double *C,
                    int ldc) {
  char ca = (char)ta, cb = (char)tb;
  dgemm_(&ca, &cb, &m, &n, &k, al, A, &lda, B, &ldb, be, C, &ldc, 1, 1);
}
static void w_dsymm(int s, int u, int m, int n, double *al, double *A, int lda,
                    double *B, int ldb, double *be, double *C, int ldc) {
  char cs = (char)s, cu = (char)u;
  dsymm_(&cs, &cu, &m, &n, al, A, &lda, B, &ldb, be, C, &ldc, 1, 1);
}
static void w_cblas_dgemm(int lay, int ta, int tb, int m, int n, int k,
                          double al, double *A, int lda, double *B, int ldb,
                          double be, double *C, int ldc) {
  cblas_dgemm(lay, ta, tb, m, n, k, al, A, lda, B, ldb, be, C, ldc);
}
static void w_cblas_dsymm(int lay, int s, int u, int m, int n, double al,
                          double *A, int lda, double *B, int ldb, double be,
                          double *C, int ldc) {
  cblas_dsymm(lay, s, u, m, n, al, A, lda, B, ldb, be, C, ldc);
}
static void w_zgemm(int ta, int tb, int m, int n, int k, zcomplex *al,
                    zcomplex *A, int lda, zcomplex *B, int ldb, zcomplex *be,
                    zcomplex *C, int ldc) {
  char ca = (char)ta, cb = (char)tb;
  zgemm_(&ca, &cb, &m, &n, &k, al, A, &lda, B, &ldb, be, C, &ldc, 1, 1);
}
static void w_zsymm(int s, int u, int m, int n, zcomplex *al, zcomplex *A,
                    int lda, zcomplex *B, int ldb, zcomplex *be, zcomplex *C,
                    int ldc) {
  char cs = (char)s, cu = (char)u;
  zsymm_(&cs, &cu, &m, &n, al, A, &lda, B, &ldb, be, C, &ldc, 1, 1);
}

static double val(int s) { return sin(1.3 + 0.91 * s) + 0.3; }
static zcomplex zval(int s) {
  return zmake(sin(1.1 + 0.73 * s) + 0.25, cos(0.7 + 1.19 * s) - 0.15);
}
static void check_buf(const char *tag, const double *g, const double *r,
                      int n) {
  for (int i = 0; i < n; i++) {
    if (isnan(r[i])) {
      if (!isnan(g[i])) {
        fprintf(stderr, "FAIL %s[%d]: expected NaN, got %.15g\n", tag, i, g[i]);
        abort();
      }
      continue;
    }
    if (isnan(g[i]) || fabs(g[i] - r[i]) > 1e-10 * (1.0 + fabs(r[i]))) {
      fprintf(stderr, "FAIL %s[%d]: got %.15g expected %.15g\n", tag, i, g[i],
              r[i]);
      abort();
    }
  }
}
static void check_zbuf(const char *tag, const zcomplex *g, const zcomplex *r,
                       int n) {
  for (int i = 0; i < n; i++) {
    if (isnan(r[i].r)) {
      if (!isnan(g[i].r) || !isnan(g[i].i))
        abort();
      continue;
    }
    double tol = 1e-10 * (1.0 + fabs(r[i].r) + fabs(r[i].i));
    if (isnan(g[i].r) || isnan(g[i].i) || fabs(g[i].r - r[i].r) > tol ||
        fabs(g[i].i - r[i].i) > tol)
      abort();
  }
}
static void fill_mat(double *M, int rows, int cols, int ld, int cm, int tri,
                     int lo, int seed) {
  int tot = (cm ? cols : rows) * ld;
  for (int i = 0; i < tot; i++)
    M[i] = NAN;
  for (int c = 0; c < cols; c++)
    for (int r = 0; r < rows; r++)
      if (!tri || (lo ? (r >= c) : (r <= c)))
        *mptr(M, ld, cm, r, c) = val(seed + r * 17 + c * 31);
}
static void fill_zmat(zcomplex *M, int rows, int cols, int ld, int tri, int lo,
                      int seed) {
  for (int i = 0; i < cols * ld; i++)
    M[i] = zmake(NAN, NAN);
  for (int c = 0; c < cols; c++)
    for (int r = 0; r < rows; r++)
      if (!tri || (lo ? (r >= c) : (r <= c)))
        M[r + c * ld] = zval(seed + r * 17 + c * 31);
}

#define DUP(x, dx) enzyme_dup, x, dx
#define CST(x, dx) enzyme_const, x

#define RUN_GEMM_F(MAL, MA, MB, MBE, MC, fal, fa, fb, fbe, fc)                 \
  do {                                                                         \
    double A[36], dA[36], B[36], dB[36], C[25], dC[25], Cr[25], dCr[25];       \
    fill_mat(A, ta ? k : m, ta ? m : k, lda, 1, 0, 0, 1);                      \
    fill_mat(dA, ta ? k : m, ta ? m : k, lda, 1, 0, 0, 41);                    \
    fill_mat(B, tb ? n : k, tb ? k : n, ldb, 1, 0, 0, 81);                     \
    fill_mat(dB, tb ? n : k, tb ? k : n, ldb, 1, 0, 0, 121);                   \
    fill_mat(C, m, n, ldc, 1, 0, 0, 161);                                      \
    fill_mat(dC, m, n, ldc, 1, 0, 0, 201);                                     \
    int clen = n * ldc;                                                        \
    if (be0 == 0.0)                                                            \
      for (int i = 0; i < clen; i++)                                           \
        dC[i] = NAN;                                                           \
    memcpy(Cr, C, clen * sizeof(double));                                      \
    memcpy(dCr, dC, clen * sizeof(double));                                    \
    gemm_ref(1, ta, tb, m, n, k, al0, A, lda, B, ldb, be0, Cr, ldc);           \
    if (fc) {                                                                  \
      for (int j = 0; j < n; j++)                                              \
        for (int i = 0; i < m; i++)                                            \
          *mptr(dCr, ldc, 1, i, j) =                                           \
              (be0 == 0.0 ? 0.0 : be0 * mget(dCr, ldc, 1, i, j)) +             \
              (fbe ? dbe0 * mget(C, ldc, 1, i, j) : 0.0);                      \
      if (fb)                                                                  \
        gemm_ref(1, ta, tb, m, n, k, al0, A, lda, dB, ldb, 1.0, dCr, ldc);     \
      if (fa)                                                                  \
        gemm_ref(1, ta, tb, m, n, k, al0, dA, lda, B, ldb, 1.0, dCr, ldc);     \
      if (fal)                                                                 \
        gemm_ref(1, ta, tb, m, n, k, dal0, A, lda, B, ldb, 1.0, dCr, ldc);     \
    }                                                                          \
    double al = al0, dal = dal0, be = be0, dbe = dbe0;                         \
    (void)dal;                                                                 \
    (void)dbe;                                                                 \
    __enzyme_fwddiff((void *)w_dgemm, enzyme_const, (int)tchs[ta],             \
                     enzyme_const, (int)tchs[tb], enzyme_const, m,             \
                     enzyme_const, n, enzyme_const, k, MAL(&al, &dal),         \
                     MA(A, dA), enzyme_const, lda, MB(B, dB), enzyme_const,    \
                     ldb, MBE(&be, &dbe), MC(C, dC), enzyme_const, ldc);       \
    check_buf("dgemm primal", C, Cr, clen);                                    \
    check_buf("dgemm deriv", dC, dCr, clen);                                   \
  } while (0)

#define RUN_SYMM_F(MAL, MA, MB, MBE, MC, fal, fa, fb, fbe, fc)                 \
  do {                                                                         \
    double A[25], dA[25], B[25], dB[25], C[25], dC[25], Cr[25], dCr[25];       \
    fill_mat(A, adim, adim, lda, 1, 1, lo, 3 + si + ui);                       \
    fill_mat(dA, adim, adim, lda, 1, 1, lo, 43 + si + ui);                     \
    fill_mat(B, m, n, ldb, 1, 0, 0, 83);                                       \
    fill_mat(dB, m, n, ldb, 1, 0, 0, 123);                                     \
    fill_mat(C, m, n, ldc, 1, 0, 0, 163);                                      \
    fill_mat(dC, m, n, ldc, 1, 0, 0, 203);                                     \
    int clen = n * ldc;                                                        \
    if (be0 == 0.0)                                                            \
      for (int i = 0; i < clen; i++)                                           \
        dC[i] = NAN;                                                           \
    memcpy(Cr, C, clen * sizeof(double));                                      \
    memcpy(dCr, dC, clen * sizeof(double));                                    \
    symm_ref(1, left, lo, m, n, al0, A, lda, B, ldb, be0, Cr, ldc);            \
    if (fc) {                                                                  \
      for (int j = 0; j < n; j++)                                              \
        for (int i = 0; i < m; i++)                                            \
          *mptr(dCr, ldc, 1, i, j) =                                           \
              (be0 == 0.0 ? 0.0 : be0 * mget(dCr, ldc, 1, i, j)) +             \
              (fbe ? dbe0 * mget(C, ldc, 1, i, j) : 0.0);                      \
      if (fb)                                                                  \
        symm_ref(1, left, lo, m, n, al0, A, lda, dB, ldb, 1.0, dCr, ldc);      \
      if (fa)                                                                  \
        symm_ref(1, left, lo, m, n, al0, dA, lda, B, ldb, 1.0, dCr, ldc);      \
      if (fal)                                                                 \
        symm_ref(1, left, lo, m, n, dal0, A, lda, B, ldb, 1.0, dCr, ldc);      \
    }                                                                          \
    double al = al0, dal = dal0, be = be0, dbe = dbe0;                         \
    (void)dal;                                                                 \
    (void)dbe;                                                                 \
    __enzyme_fwddiff((void *)w_dsymm, enzyme_const, (int)schs[si],             \
                     enzyme_const, (int)uchs[ui], enzyme_const, m,             \
                     enzyme_const, n, MAL(&al, &dal), MA(A, dA), enzyme_const, \
                     lda, MB(B, dB), enzyme_const, ldb, MBE(&be, &dbe),        \
                     MC(C, dC), enzyme_const, ldc);                            \
    check_buf("dsymm primal", C, Cr, clen);                                    \
    check_buf("dsymm deriv", dC, dCr, clen);                                   \
  } while (0)

int main(void) {
  const int m = 3, n = 2, k = 4, lda = 6, ldb = 6, ldc = 5;
  const double betas[] = {2.75, -1.5, 0.0};
  const double al0 = 0.7, dal0 = -0.4, dbe0 = 1.3;
  const char tchs[] = {'N', 'T'}, schs[] = {'L', 'R'}, uchs[] = {'U', 'L'};
  const int cts[] = {CblasNoTrans, CblasTrans};
  const int csd[] = {CblasLeft, CblasRight}, cus[] = {CblasUpper, CblasLower};
  const int lays[] = {CblasColMajor, CblasRowMajor};

  for (int bi = 0; bi < 3; bi++) {
    double be0 = betas[bi];
    for (int ta = 0; ta < 2; ta++)
      for (int tb = 0; tb < 2; tb++) {
        RUN_GEMM_F(CST, CST, CST, DUP, DUP, 0, 0, 0, 1, 1);
        RUN_GEMM_F(CST, DUP, CST, DUP, DUP, 0, 1, 0, 1, 1);
        RUN_GEMM_F(CST, CST, DUP, DUP, DUP, 0, 0, 1, 1, 1);
        RUN_GEMM_F(DUP, DUP, DUP, DUP, DUP, 1, 1, 1, 1, 1);
        RUN_GEMM_F(CST, DUP, CST, CST, DUP, 0, 1, 0, 0, 1);
        RUN_GEMM_F(CST, CST, CST, DUP, CST, 0, 0, 0, 1, 0);
        RUN_GEMM_F(CST, CST, CST, CST, DUP, 0, 0, 0, 0, 1);

        for (int li = 0; li < 2; li++) {
          int cm = (lays[li] == CblasColMajor), clen = (cm ? n : m) * ldc;
          for (int all = 0; all < 2; all++) {
            double A[36], dA[36], B[36], dB[36], C[25], dC[25], Cr[25], dCr[25];
            fill_mat(A, ta ? k : m, ta ? m : k, lda, cm, 0, 0, 5 + li);
            fill_mat(dA, ta ? k : m, ta ? m : k, lda, cm, 0, 0, 45 + li);
            fill_mat(B, tb ? n : k, tb ? k : n, ldb, cm, 0, 0, 85 + li);
            fill_mat(dB, tb ? n : k, tb ? k : n, ldb, cm, 0, 0, 125 + li);
            fill_mat(C, m, n, ldc, cm, 0, 0, 165 + li);
            fill_mat(dC, m, n, ldc, cm, 0, 0, 205 + li);
            if (be0 == 0.0)
              for (int i = 0; i < clen; i++)
                dC[i] = NAN;
            memcpy(Cr, C, clen * sizeof(double));
            memcpy(dCr, dC, clen * sizeof(double));
            gemm_ref(cm, ta, tb, m, n, k, al0, A, lda, B, ldb, be0, Cr, ldc);
            for (int j = 0; j < n; j++)
              for (int i = 0; i < m; i++)
                *mptr(dCr, ldc, cm, i, j) =
                    (be0 == 0.0 ? 0.0 : be0 * mget(dCr, ldc, cm, i, j)) +
                    dbe0 * mget(C, ldc, cm, i, j);
            if (all) {
              gemm_ref(cm, ta, tb, m, n, k, al0, A, lda, dB, ldb, 1.0, dCr,
                       ldc);
              gemm_ref(cm, ta, tb, m, n, k, al0, dA, lda, B, ldb, 1.0, dCr,
                       ldc);
              gemm_ref(cm, ta, tb, m, n, k, dal0, A, lda, B, ldb, 1.0, dCr,
                       ldc);
              __enzyme_fwddiff((void *)w_cblas_dgemm, enzyme_const, lays[li],
                               enzyme_const, cts[ta], enzyme_const, cts[tb],
                               enzyme_const, m, enzyme_const, n, enzyme_const,
                               k, DUP(al0, dal0), DUP(A, dA), enzyme_const, lda,
                               DUP(B, dB), enzyme_const, ldb, DUP(be0, dbe0),
                               DUP(C, dC), enzyme_const, ldc);
            } else {
              __enzyme_fwddiff((void *)w_cblas_dgemm, enzyme_const, lays[li],
                               enzyme_const, cts[ta], enzyme_const, cts[tb],
                               enzyme_const, m, enzyme_const, n, enzyme_const,
                               k, enzyme_const, al0, enzyme_const, A,
                               enzyme_const, lda, enzyme_const, B, enzyme_const,
                               ldb, DUP(be0, dbe0), DUP(C, dC), enzyme_const,
                               ldc);
            }
            check_buf("cblas_dgemm primal", C, Cr, clen);
            check_buf("cblas_dgemm deriv", dC, dCr, clen);
          }
        }
      }

    for (int si = 0; si < 2; si++) {
      int left = (si == 0), adim = left ? m : n;
      for (int ui = 0; ui < 2; ui++) {
        int lo = (ui == 1);
        RUN_SYMM_F(CST, CST, CST, DUP, DUP, 0, 0, 0, 1, 1);
        RUN_SYMM_F(CST, DUP, CST, DUP, DUP, 0, 1, 0, 1, 1);
        RUN_SYMM_F(DUP, DUP, DUP, DUP, DUP, 1, 1, 1, 1, 1);
        RUN_SYMM_F(CST, CST, CST, DUP, CST, 0, 0, 0, 1, 0);
        RUN_SYMM_F(CST, CST, CST, CST, DUP, 0, 0, 0, 0, 1);

        for (int li = 0; li < 2; li++) {
          int cm = (lays[li] == CblasColMajor), clen = (cm ? n : m) * ldc;
          for (int all = 0; all < 2; all++) {
            double A[25], dA[25], B[25], dB[25], C[25], dC[25], Cr[25], dCr[25];
            fill_mat(A, adim, adim, 5, cm, 1, lo, 9 + li + si + ui);
            fill_mat(dA, adim, adim, 5, cm, 1, lo, 49 + li + si + ui);
            fill_mat(B, m, n, 5, cm, 0, 0, 89 + li);
            fill_mat(dB, m, n, 5, cm, 0, 0, 129 + li);
            fill_mat(C, m, n, ldc, cm, 0, 0, 169 + li);
            fill_mat(dC, m, n, ldc, cm, 0, 0, 209 + li);
            if (be0 == 0.0)
              for (int i = 0; i < clen; i++)
                dC[i] = NAN;
            memcpy(Cr, C, clen * sizeof(double));
            memcpy(dCr, dC, clen * sizeof(double));
            symm_ref(cm, left, lo, m, n, al0, A, 5, B, 5, be0, Cr, ldc);
            for (int j = 0; j < n; j++)
              for (int i = 0; i < m; i++)
                *mptr(dCr, ldc, cm, i, j) =
                    (be0 == 0.0 ? 0.0 : be0 * mget(dCr, ldc, cm, i, j)) +
                    dbe0 * mget(C, ldc, cm, i, j);
            if (all) {
              symm_ref(cm, left, lo, m, n, al0, A, 5, dB, 5, 1.0, dCr, ldc);
              symm_ref(cm, left, lo, m, n, al0, dA, 5, B, 5, 1.0, dCr, ldc);
              symm_ref(cm, left, lo, m, n, dal0, A, 5, B, 5, 1.0, dCr, ldc);
              __enzyme_fwddiff((void *)w_cblas_dsymm, enzyme_const, lays[li],
                               enzyme_const, csd[si], enzyme_const, cus[ui],
                               enzyme_const, m, enzyme_const, n, DUP(al0, dal0),
                               DUP(A, dA), enzyme_const, 5, DUP(B, dB),
                               enzyme_const, 5, DUP(be0, dbe0), DUP(C, dC),
                               enzyme_const, ldc);
            } else {
              __enzyme_fwddiff((void *)w_cblas_dsymm, enzyme_const, lays[li],
                               enzyme_const, csd[si], enzyme_const, cus[ui],
                               enzyme_const, m, enzyme_const, n, enzyme_const,
                               al0, enzyme_const, A, enzyme_const, 5,
                               enzyme_const, B, enzyme_const, 5, DUP(be0, dbe0),
                               DUP(C, dC), enzyme_const, ldc);
            }
            check_buf("cblas_dsymm primal", C, Cr, clen);
            check_buf("cblas_dsymm deriv", dC, dCr, clen);
          }
        }
      }
    }
  }

  // Vector mode (width 2) + m = 0 edge case
  {
    double A[36], dA0[36], dA1[36], B[36], C[25], dC0[25], dC1[25];
    double Cr[25], dC0r[25], dC1r[25];
    fill_mat(A, m, k, lda, 1, 0, 0, 2);
    fill_mat(dA0, m, k, lda, 1, 0, 0, 42);
    fill_mat(dA1, m, k, lda, 1, 0, 0, 82);
    fill_mat(B, k, n, ldb, 1, 0, 0, 122);
    fill_mat(C, m, n, ldc, 1, 0, 0, 162);
    fill_mat(dC0, m, n, ldc, 1, 0, 0, 202);
    fill_mat(dC1, m, n, ldc, 1, 0, 0, 242);
    int clen = n * ldc;
    memcpy(Cr, C, clen * sizeof(double));
    memcpy(dC0r, dC0, clen * sizeof(double));
    memcpy(dC1r, dC1, clen * sizeof(double));
    double al = 0.7, be = 2.5, dbe0 = 1.2, dbe1 = -0.9;
    gemm_ref(1, 0, 0, m, n, k, al, A, lda, B, ldb, be, Cr, ldc);
    for (int j = 0; j < n; j++)
      for (int i = 0; i < m; i++) {
        *mptr(dC0r, ldc, 1, i, j) =
            be * mget(dC0r, ldc, 1, i, j) + dbe0 * mget(C, ldc, 1, i, j);
        *mptr(dC1r, ldc, 1, i, j) =
            be * mget(dC1r, ldc, 1, i, j) + dbe1 * mget(C, ldc, 1, i, j);
      }
    gemm_ref(1, 0, 0, m, n, k, al, dA0, lda, B, ldb, 1.0, dC0r, ldc);
    gemm_ref(1, 0, 0, m, n, k, al, dA1, lda, B, ldb, 1.0, dC1r, ldc);
    __enzyme_fwddiff((void *)w_dgemm, enzyme_width, 2, enzyme_const, (int)'N',
                     enzyme_const, (int)'N', enzyme_const, m, enzyme_const, n,
                     enzyme_const, k, enzyme_const, &al, enzyme_dup, A, dA0,
                     dA1, enzyme_const, lda, enzyme_const, B, enzyme_const, ldb,
                     enzyme_dup, &be, &dbe0, &dbe1, enzyme_dup, C, dC0, dC1,
                     enzyme_const, ldc);
    check_buf("dgemm vec primal", C, Cr, clen);
    check_buf("dgemm vec d0", dC0, dC0r, clen);
    check_buf("dgemm vec d1", dC1, dC1r, clen);

    double C0[4] = {42, 43, 44, 45}, dC0z[4] = {52, 53, 54, 55};
    double C0r[4] = {42, 43, 44, 45}, dC0zr[4] = {52, 53, 54, 55};
    __enzyme_fwddiff((void *)w_dgemm, enzyme_const, (int)'N', enzyme_const,
                     (int)'N', enzyme_const, 0, enzyme_const, n, enzyme_const,
                     k, enzyme_const, &al, enzyme_const, A, enzyme_const, lda,
                     enzyme_const, B, enzyme_const, ldb, DUP(&be, &dbe0),
                     DUP(C0, dC0z), enzyme_const, 1);
    check_buf("dgemm m=0 primal", C0, C0r, 4);
    check_buf("dgemm m=0 deriv", dC0z, dC0zr, 4);
  }

  // Complex zgemm_ & zsymm_ (beta only + all active, complex beta & dbeta)
  {
    zcomplex al = zmake(0.6, -0.35), dal = zmake(-0.25, 0.45);
    zcomplex be = zmake(1.75, -0.85), dbe = zmake(0.9, 1.15), one = zmake(1, 0);
    int clen = n * ldc;
    for (int all = 0; all < 2; all++) {
      zcomplex A[25], dA[25], B[25], dB[25], C[25], dC[25], Cr[25], dCr[25];
      fill_zmat(A, m, 3, 5, 0, 0, 3);
      fill_zmat(dA, m, 3, 5, 0, 0, 33);
      fill_zmat(B, 3, n, 5, 0, 0, 63);
      fill_zmat(dB, 3, n, 5, 0, 0, 93);
      fill_zmat(C, m, n, ldc, 0, 0, 123);
      fill_zmat(dC, m, n, ldc, 0, 0, 153);
      memcpy(Cr, C, clen * sizeof(zcomplex));
      memcpy(dCr, dC, clen * sizeof(zcomplex));
      char ta = 'N', tb = 'N';
      int kk = 3, ld5 = 5;
      zgemm_(&ta, &tb, &m, &n, &kk, &al, A, &ld5, B, &ld5, &be, Cr, &ldc, 1, 1);
      for (int j = 0; j < n; j++)
        for (int i = 0; i < m; i++)
          dCr[i + j * ldc] =
              zadd(zmul(be, dCr[i + j * ldc]), zmul(dbe, C[i + j * ldc]));
      if (all) {
        zgemm_(&ta, &tb, &m, &n, &kk, &al, A, &ld5, dB, &ld5, &one, dCr, &ldc,
               1, 1);
        zgemm_(&ta, &tb, &m, &n, &kk, &al, dA, &ld5, B, &ld5, &one, dCr, &ldc,
               1, 1);
        zgemm_(&ta, &tb, &m, &n, &kk, &dal, A, &ld5, B, &ld5, &one, dCr, &ldc,
               1, 1);
        __enzyme_fwddiff((void *)w_zgemm, enzyme_const, (int)'N', enzyme_const,
                         (int)'N', enzyme_const, m, enzyme_const, n,
                         enzyme_const, kk, DUP(&al, &dal), DUP(A, dA),
                         enzyme_const, ld5, DUP(B, dB), enzyme_const, ld5,
                         DUP(&be, &dbe), DUP(C, dC), enzyme_const, ldc);
      } else {
        __enzyme_fwddiff((void *)w_zgemm, enzyme_const, (int)'N', enzyme_const,
                         (int)'N', enzyme_const, m, enzyme_const, n,
                         enzyme_const, kk, enzyme_const, &al, enzyme_const, A,
                         enzyme_const, ld5, enzyme_const, B, enzyme_const, ld5,
                         DUP(&be, &dbe), DUP(C, dC), enzyme_const, ldc);
      }
      check_zbuf("zgemm primal", C, Cr, clen);
      check_zbuf("zgemm deriv", dC, dCr, clen);

      fill_zmat(A, m, m, 5, 1, 0, 4);
      fill_zmat(dA, m, m, 5, 1, 0, 34);
      fill_zmat(B, m, n, 5, 0, 0, 64);
      fill_zmat(dB, m, n, 5, 0, 0, 94);
      fill_zmat(C, m, n, ldc, 0, 0, 124);
      fill_zmat(dC, m, n, ldc, 0, 0, 154);
      memcpy(Cr, C, clen * sizeof(zcomplex));
      memcpy(dCr, dC, clen * sizeof(zcomplex));
      char side = 'L', uplo = 'U';
      zsymm_(&side, &uplo, &m, &n, &al, A, &ld5, B, &ld5, &be, Cr, &ldc, 1, 1);
      for (int j = 0; j < n; j++)
        for (int i = 0; i < m; i++)
          dCr[i + j * ldc] =
              zadd(zmul(be, dCr[i + j * ldc]), zmul(dbe, C[i + j * ldc]));
      if (all) {
        zsymm_(&side, &uplo, &m, &n, &al, A, &ld5, dB, &ld5, &one, dCr, &ldc, 1,
               1);
        zsymm_(&side, &uplo, &m, &n, &al, dA, &ld5, B, &ld5, &one, dCr, &ldc, 1,
               1);
        zsymm_(&side, &uplo, &m, &n, &dal, A, &ld5, B, &ld5, &one, dCr, &ldc, 1,
               1);
        __enzyme_fwddiff((void *)w_zsymm, enzyme_const, (int)'L', enzyme_const,
                         (int)'U', enzyme_const, m, enzyme_const, n,
                         DUP(&al, &dal), DUP(A, dA), enzyme_const, ld5,
                         DUP(B, dB), enzyme_const, ld5, DUP(&be, &dbe),
                         DUP(C, dC), enzyme_const, ldc);
      } else {
        __enzyme_fwddiff((void *)w_zsymm, enzyme_const, (int)'L', enzyme_const,
                         (int)'U', enzyme_const, m, enzyme_const, n,
                         enzyme_const, &al, enzyme_const, A, enzyme_const, ld5,
                         enzyme_const, B, enzyme_const, ld5, DUP(&be, &dbe),
                         DUP(C, dC), enzyme_const, ldc);
      }
      check_zbuf("zsymm primal", C, Cr, clen);
      check_zbuf("zsymm deriv", dC, dCr, clen);
    }
  }

  // When beta != 0, 1 and dbeta == 0, MatAxpby must skip daxpy_ completely.
  {
    int m = 3, n = 4, k = 2, ld = 5;
    double A[25], B[25], C[25], dC[25], dCr[25];
    fill_mat(A, m, k, ld, 1, 0, 0, 1);
    fill_mat(B, k, n, ld, 1, 0, 0, 10);
    fill_mat(C, m, n, ld, 1, 0, 0, 20);
    fill_mat(dC, m, n, ld, 1, 0, 0, 30);
    memcpy(dCr, dC, sizeof(dC));
    double al = 1.2, be = 2.5, dbe = 0.0;
    for (int j = 0; j < n; j++)
      for (int i = 0; i < m; i++)
        dCr[i + j * ld] *= be;
    daxpy_calls = 0;
    __enzyme_fwddiff((void *)w_dgemm, enzyme_const, (int)'N', enzyme_const,
                     (int)'N', enzyme_const, m, enzyme_const, n, enzyme_const,
                     k, enzyme_const, &al, enzyme_const, A, enzyme_const, ld,
                     enzyme_const, B, enzyme_const, ld, DUP(&be, &dbe),
                     DUP(C, dC), enzyme_const, ld);
    if (daxpy_calls != 0) {
      fprintf(stderr, "FAIL dgemm dbeta=0 called daxpy_ %d times\n",
              daxpy_calls);
      abort();
    }
    check_buf("dgemm dbeta=0 deriv", dC, dCr, 25);
  }
  return 0;
}
