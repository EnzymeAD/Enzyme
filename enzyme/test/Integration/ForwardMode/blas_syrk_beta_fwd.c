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
  CblasLower = 122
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
static void syrk_ref(int cm, int lo, int tr, int n, int k, double al,
                     const double *A, int lda, double be, double *C, int ldc) {
  for (int j = 0; j < n; j++) {
    int i0 = lo ? j : 0, i1 = lo ? n : j + 1;
    for (int i = i0; i < i1; i++) {
      double s = 0.0;
      for (int p = 0; p < k; p++) {
        double ai = tr ? mget(A, lda, cm, p, i) : mget(A, lda, cm, i, p);
        double aj = tr ? mget(A, lda, cm, p, j) : mget(A, lda, cm, j, p);
        s += ai * aj;
      }
      double *cp = mptr(C, ldc, cm, i, j);
      *cp = al * s + (be == 0.0 ? 0.0 : be * (*cp));
    }
  }
}
static void syr2k_ref(int cm, int lo, int tr, int n, int k, double al,
                      const double *A, int lda, const double *B, int ldb,
                      double be, double *C, int ldc) {
  for (int j = 0; j < n; j++) {
    int i0 = lo ? j : 0, i1 = lo ? n : j + 1;
    for (int i = i0; i < i1; i++) {
      double s = 0.0;
      for (int p = 0; p < k; p++) {
        double ai = tr ? mget(A, lda, cm, p, i) : mget(A, lda, cm, i, p);
        double aj = tr ? mget(A, lda, cm, p, j) : mget(A, lda, cm, j, p);
        double bi = tr ? mget(B, ldb, cm, p, i) : mget(B, ldb, cm, i, p);
        double bj = tr ? mget(B, ldb, cm, p, j) : mget(B, ldb, cm, j, p);
        s += ai * bj + bi * aj;
      }
      double *cp = mptr(C, ldc, cm, i, j);
      *cp = al * s + (be == 0.0 ? 0.0 : be * (*cp));
    }
  }
}
__attribute__((noinline)) void
dsyrk_(const char *u, const char *tr, const int *n, const int *k,
       const double *al, const double *A, const int *lda, const double *be,
       double *C, const int *ldc, size_t l1, size_t l2) {
  (void)l1;
  (void)l2;
  syrk_ref(1, is_eq(*u, 'L'), is_eq(*tr, 'T'), *n, *k, *al, A, *lda, *be, C,
           *ldc);
}
__attribute__((noinline)) void
dsyr2k_(const char *u, const char *tr, const int *n, const int *k,
        const double *al, const double *A, const int *lda, const double *B,
        const int *ldb, const double *be, double *C, const int *ldc, size_t l1,
        size_t l2) {
  (void)l1;
  (void)l2;
  syr2k_ref(1, is_eq(*u, 'L'), is_eq(*tr, 'T'), *n, *k, *al, A, *lda, B, *ldb,
            *be, C, *ldc);
}
__attribute__((noinline)) void cblas_dsyrk(int lay, int u, int tr, int n, int k,
                                           double al, const double *A, int lda,
                                           double be, double *C, int ldc) {
  syrk_ref(lay == CblasColMajor, u == CblasLower, tr == CblasTrans, n, k, al, A,
           lda, be, C, ldc);
}
__attribute__((noinline)) void cblas_dsyr2k(int lay, int u, int tr, int n,
                                            int k, double al, const double *A,
                                            int lda, const double *B, int ldb,
                                            double be, double *C, int ldc) {
  syr2k_ref(lay == CblasColMajor, u == CblasLower, tr == CblasTrans, n, k, al,
            A, lda, B, ldb, be, C, ldc);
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
zsyrk_(const char *u, const char *tr, const int *n, const int *k,
       const zcomplex *al, const zcomplex *A, const int *lda,
       const zcomplex *be, zcomplex *C, const int *ldc, size_t l1, size_t l2) {
  (void)l1;
  (void)l2;
  int lo = is_eq(*u, 'L'), t = is_eq(*tr, 'T');
  for (int j = 0; j < *n; j++) {
    int i0 = lo ? j : 0, i1 = lo ? *n : j + 1;
    for (int i = i0; i < i1; i++) {
      zcomplex s = zmake(0, 0);
      for (int p = 0; p < *k; p++)
        s = zadd(s, zmul(A[t ? (p + i * *lda) : (i + p * *lda)],
                         A[t ? (p + j * *lda) : (j + p * *lda)]));
      zcomplex prod = zmul(*al, s);
      C[i + j * *ldc] = (be->r == 0.0 && be->i == 0.0)
                            ? prod
                            : zadd(prod, zmul(*be, C[i + j * *ldc]));
    }
  }
}
__attribute__((noinline)) void
zsyr2k_(const char *u, const char *tr, const int *n, const int *k,
        const zcomplex *al, const zcomplex *A, const int *lda,
        const zcomplex *B, const int *ldb, const zcomplex *be, zcomplex *C,
        const int *ldc, size_t l1, size_t l2) {
  (void)l1;
  (void)l2;
  int lo = is_eq(*u, 'L'), t = is_eq(*tr, 'T');
  for (int j = 0; j < *n; j++) {
    int i0 = lo ? j : 0, i1 = lo ? *n : j + 1;
    for (int i = i0; i < i1; i++) {
      zcomplex s = zmake(0, 0);
      for (int p = 0; p < *k; p++) {
        zcomplex ai = A[t ? (p + i * *lda) : (i + p * *lda)];
        zcomplex aj = A[t ? (p + j * *lda) : (j + p * *lda)];
        zcomplex bi = B[t ? (p + i * *ldb) : (i + p * *ldb)];
        zcomplex bj = B[t ? (p + j * *ldb) : (j + p * *ldb)];
        s = zadd(s, zadd(zmul(ai, bj), zmul(bi, aj)));
      }
      zcomplex prod = zmul(*al, s);
      C[i + j * *ldc] = (be->r == 0.0 && be->i == 0.0)
                            ? prod
                            : zadd(prod, zmul(*be, C[i + j * *ldc]));
    }
  }
}

static void w_dsyrk(int u, int tr, int n, int k, double *al, double *A, int lda,
                    double *be, double *C, int ldc) {
  char cu = (char)u, ct = (char)tr;
  dsyrk_(&cu, &ct, &n, &k, al, A, &lda, be, C, &ldc, 1, 1);
}
static void w_cblas_dsyrk(int lay, int u, int tr, int n, int k, double al,
                          double *A, int lda, double be, double *C, int ldc) {
  cblas_dsyrk(lay, u, tr, n, k, al, A, lda, be, C, ldc);
}
static void w_zsyrk(int u, int tr, int n, int k, zcomplex *al, zcomplex *A,
                    int lda, zcomplex *be, zcomplex *C, int ldc) {
  char cu = (char)u, ct = (char)tr;
  zsyrk_(&cu, &ct, &n, &k, al, A, &lda, be, C, &ldc, 1, 1);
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

#define RUN_SYRK_F(MAL, MA, MBE, MC, fal, fa, fbe, fc)                         \
  do {                                                                         \
    double A[36], dA[36], C[36], dC[36], Cr[36], dCr[36];                      \
    fill_mat(A, ti ? k : n, ti ? n : k, lda, 1, 0, 0, 1 + ui + ti);            \
    fill_mat(dA, ti ? k : n, ti ? n : k, lda, 1, 0, 0, 41 + ui + ti);          \
    fill_mat(C, n, n, ldc, 1, 1, lo, 81 + ui);                                 \
    fill_mat(dC, n, n, ldc, 1, 1, lo, 121 + ui);                               \
    int clen = n * ldc;                                                        \
    if (be0 == 0.0)                                                            \
      for (int i = 0; i < clen; i++)                                           \
        dC[i] = NAN;                                                           \
    memcpy(Cr, C, clen * sizeof(double));                                      \
    memcpy(dCr, dC, clen * sizeof(double));                                    \
    syrk_ref(1, lo, ti, n, k, al0, A, lda, be0, Cr, ldc);                      \
    if (fc) {                                                                  \
      for (int j = 0; j < n; j++) {                                            \
        int i0 = lo ? j : 0, i1 = lo ? n : j + 1;                              \
        for (int i = i0; i < i1; i++)                                          \
          *mptr(dCr, ldc, 1, i, j) =                                           \
              (be0 == 0.0 ? 0.0 : be0 * mget(dCr, ldc, 1, i, j)) +             \
              (fbe ? dbe0 * mget(C, ldc, 1, i, j) : 0.0);                      \
      }                                                                        \
      if (fa)                                                                  \
        syr2k_ref(1, lo, ti, n, k, al0, A, lda, dA, lda, 1.0, dCr, ldc);       \
      if (fal)                                                                 \
        syrk_ref(1, lo, ti, n, k, dal0, A, lda, 1.0, dCr, ldc);                \
    }                                                                          \
    double al = al0, dal = dal0, be = be0, dbe = dbe0;                         \
    (void)dal;                                                                 \
    (void)dbe;                                                                 \
    __enzyme_fwddiff((void *)w_dsyrk, enzyme_const, (int)uchs[ui],             \
                     enzyme_const, (int)tchs[ti], enzyme_const, n,             \
                     enzyme_const, k, MAL(&al, &dal), MA(A, dA), enzyme_const, \
                     lda, MBE(&be, &dbe), MC(C, dC), enzyme_const, ldc);       \
    check_buf("dsyrk primal", C, Cr, clen);                                    \
    check_buf("dsyrk deriv", dC, dCr, clen);                                   \
  } while (0)

int main(void) {
  const int n = 4, k = 3, lda = 6, ldc = 6;
  const double betas[] = {2.75, -1.5, 0.0};
  const double al0 = 0.7, dal0 = -0.4, dbe0 = 1.3;
  const char uchs[] = {'U', 'L'}, tchs[] = {'N', 'T'};
  const int cus[] = {CblasUpper, CblasLower}, cts[] = {CblasNoTrans, CblasTrans};
  const int lays[] = {CblasColMajor, CblasRowMajor};

  for (int bi = 0; bi < 3; bi++) {
    double be0 = betas[bi];
    for (int ui = 0; ui < 2; ui++) {
      int lo = (ui == 1);
      for (int ti = 0; ti < 2; ti++) {
        RUN_SYRK_F(CST, CST, DUP, DUP, 0, 0, 1, 1);
        RUN_SYRK_F(CST, DUP, DUP, DUP, 0, 1, 1, 1);
        RUN_SYRK_F(DUP, CST, DUP, DUP, 1, 0, 1, 1);
        RUN_SYRK_F(DUP, DUP, DUP, DUP, 1, 1, 1, 1);
        RUN_SYRK_F(CST, DUP, CST, DUP, 0, 1, 0, 1);
        RUN_SYRK_F(CST, CST, DUP, CST, 0, 0, 1, 0);
        RUN_SYRK_F(CST, CST, CST, DUP, 0, 0, 0, 1);

        for (int li = 0; li < 2; li++) {
          int cm = (lays[li] == CblasColMajor), clen = n * ldc;
          for (int all = 0; all < 2; all++) {
            double A[36], dA[36], C[36], dC[36], Cr[36], dCr[36];
            fill_mat(A, ti ? k : n, ti ? n : k, lda, cm, 0, 0, 7 + li + ui);
            fill_mat(dA, ti ? k : n, ti ? n : k, lda, cm, 0, 0, 47 + li + ui);
            fill_mat(C, n, n, ldc, cm, 1, lo, 87 + li + ui);
            fill_mat(dC, n, n, ldc, cm, 1, lo, 127 + li + ui);
            if (be0 == 0.0)
              for (int i = 0; i < clen; i++)
                dC[i] = NAN;
            memcpy(Cr, C, clen * sizeof(double));
            memcpy(dCr, dC, clen * sizeof(double));
            syrk_ref(cm, lo, ti, n, k, al0, A, lda, be0, Cr, ldc);
            for (int j = 0; j < n; j++) {
              int i0 = lo ? j : 0, i1 = lo ? n : j + 1;
              for (int i = i0; i < i1; i++)
                *mptr(dCr, ldc, cm, i, j) =
                    (be0 == 0.0 ? 0.0 : be0 * mget(dCr, ldc, cm, i, j)) +
                    dbe0 * mget(C, ldc, cm, i, j);
            }
            if (all) {
              syr2k_ref(cm, lo, ti, n, k, al0, A, lda, dA, lda, 1.0, dCr, ldc);
              syrk_ref(cm, lo, ti, n, k, dal0, A, lda, 1.0, dCr, ldc);
              __enzyme_fwddiff((void *)w_cblas_dsyrk, enzyme_const, lays[li],
                               enzyme_const, cus[ui], enzyme_const, cts[ti],
                               enzyme_const, n, enzyme_const, k, DUP(al0, dal0),
                               DUP(A, dA), enzyme_const, lda, DUP(be0, dbe0),
                               DUP(C, dC), enzyme_const, ldc);
            } else {
              __enzyme_fwddiff((void *)w_cblas_dsyrk, enzyme_const, lays[li],
                               enzyme_const, cus[ui], enzyme_const, cts[ti],
                               enzyme_const, n, enzyme_const, k, enzyme_const,
                               al0, enzyme_const, A, enzyme_const, lda,
                               DUP(be0, dbe0), DUP(C, dC), enzyme_const, ldc);
            }
            check_buf("cblas_dsyrk primal", C, Cr, clen);
            check_buf("cblas_dsyrk deriv", dC, dCr, clen);
          }
        }
      }
    }
  }

  // Vector mode (width 2) + n = 0 edge case
  {
    double A[36], dA0[36], dA1[36], C[36], dC0[36], dC1[36];
    double Cr[36], dC0r[36], dC1r[36];
    fill_mat(A, n, k, lda, 1, 0, 0, 2);
    fill_mat(dA0, n, k, lda, 1, 0, 0, 42);
    fill_mat(dA1, n, k, lda, 1, 0, 0, 82);
    fill_mat(C, n, n, ldc, 1, 1, 1, 122);
    fill_mat(dC0, n, n, ldc, 1, 1, 1, 162);
    fill_mat(dC1, n, n, ldc, 1, 1, 1, 202);
    int clen = n * ldc;
    memcpy(Cr, C, clen * sizeof(double));
    memcpy(dC0r, dC0, clen * sizeof(double));
    memcpy(dC1r, dC1, clen * sizeof(double));
    double al = 0.7, be = 2.5, dbe0 = 1.2, dbe1 = -0.9;
    syrk_ref(1, 1, 0, n, k, al, A, lda, be, Cr, ldc);
    for (int j = 0; j < n; j++)
      for (int i = j; i < n; i++) {
        *mptr(dC0r, ldc, 1, i, j) =
            be * mget(dC0r, ldc, 1, i, j) + dbe0 * mget(C, ldc, 1, i, j);
        *mptr(dC1r, ldc, 1, i, j) =
            be * mget(dC1r, ldc, 1, i, j) + dbe1 * mget(C, ldc, 1, i, j);
      }
    syr2k_ref(1, 1, 0, n, k, al, A, lda, dA0, lda, 1.0, dC0r, ldc);
    syr2k_ref(1, 1, 0, n, k, al, A, lda, dA1, lda, 1.0, dC1r, ldc);
    __enzyme_fwddiff((void *)w_dsyrk, enzyme_width, 2, enzyme_const, (int)'L',
                     enzyme_const, (int)'N', enzyme_const, n, enzyme_const, k,
                     enzyme_const, &al, enzyme_dup, A, dA0, dA1, enzyme_const,
                     lda, enzyme_dup, &be, &dbe0, &dbe1, enzyme_dup, C, dC0,
                     dC1, enzyme_const, ldc);
    check_buf("dsyrk vec primal", C, Cr, clen);
    check_buf("dsyrk vec d0", dC0, dC0r, clen);
    check_buf("dsyrk vec d1", dC1, dC1r, clen);

    double C0[4] = {42, 43, 44, 45}, dC0z[4] = {52, 53, 54, 55};
    double C0r[4] = {42, 43, 44, 45}, dC0zr[4] = {52, 53, 54, 55};
    __enzyme_fwddiff((void *)w_dsyrk, enzyme_const, (int)'U', enzyme_const,
                     (int)'N', enzyme_const, 0, enzyme_const, k, enzyme_const,
                     &al, enzyme_const, A, enzyme_const, lda, DUP(&be, &dbe0),
                     DUP(C0, dC0z), enzyme_const, 1);
    check_buf("dsyrk n=0 primal", C0, C0r, 4);
    check_buf("dsyrk n=0 deriv", dC0z, dC0zr, 4);
  }

  // Complex zsyrk_ (upper & lower; beta only, all active, and C only).
  // With a zero beta, dC is not read and may hold NaNs.
  for (int bz = 0; bz < 2; bz++) {
    zcomplex al = zmake(0.6, -0.35), dal = zmake(-0.25, 0.45);
    zcomplex be = bz ? zmake(0, 0) : zmake(1.75, -0.85);
    zcomplex dbe = zmake(0.9, 1.15), one = zmake(1, 0);
    int m = 3, ld5 = 5, clen = m * ld5;
    for (int ui = 0; ui < 2; ui++) {
      int lo = (ui == 1);
      char u = lo ? 'L' : 'U', tr = 'N';
      for (int mode = 0; mode < 3; mode++) {
        zcomplex A[25], dA[25], C[25], dC[25], Cr[25], dCr[25];
        fill_zmat(A, m, k, ld5, 0, 0, 5 + ui);
        fill_zmat(dA, m, k, ld5, 0, 0, 35 + ui);
        fill_zmat(C, m, m, ld5, 1, lo, 125 + ui);
        fill_zmat(dC, m, m, ld5, 1, lo, 155 + ui);
        if (bz)
          for (int i = 0; i < clen; i++)
            dC[i] = zmake(NAN, NAN);
        memcpy(Cr, C, clen * sizeof(zcomplex));
        memcpy(dCr, dC, clen * sizeof(zcomplex));
        zsyrk_(&u, &tr, &m, &k, &al, A, &ld5, &be, Cr, &ld5, 1, 1);
        for (int j = 0; j < m; j++) {
          int i0 = lo ? j : 0, i1 = lo ? m : j + 1;
          for (int i = i0; i < i1; i++) {
            zcomplex scaled = bz ? zmake(0, 0) : zmul(be, dCr[i + j * ld5]);
            dCr[i + j * ld5] =
                mode == 2 ? scaled : zadd(scaled, zmul(dbe, C[i + j * ld5]));
          }
        }
        if (mode == 1) {
          zsyr2k_(&u, &tr, &m, &k, &al, A, &ld5, dA, &ld5, &one, dCr, &ld5, 1,
                  1);
          zsyrk_(&u, &tr, &m, &k, &dal, A, &ld5, &one, dCr, &ld5, 1, 1);
          __enzyme_fwddiff((void *)w_zsyrk, enzyme_const, (int)u, enzyme_const,
                           (int)tr, enzyme_const, m, enzyme_const, k,
                           DUP(&al, &dal), DUP(A, dA), enzyme_const, ld5,
                           DUP(&be, &dbe), DUP(C, dC), enzyme_const, ld5);
        } else if (mode == 0) {
          __enzyme_fwddiff((void *)w_zsyrk, enzyme_const, (int)u, enzyme_const,
                           (int)tr, enzyme_const, m, enzyme_const, k,
                           enzyme_const, &al, enzyme_const, A, enzyme_const,
                           ld5, DUP(&be, &dbe), DUP(C, dC), enzyme_const, ld5);
        } else {
          __enzyme_fwddiff((void *)w_zsyrk, enzyme_const, (int)u, enzyme_const,
                           (int)tr, enzyme_const, m, enzyme_const, k,
                           enzyme_const, &al, enzyme_const, A, enzyme_const,
                           ld5, enzyme_const, &be, DUP(C, dC), enzyme_const,
                           ld5);
        }
        check_zbuf("zsyrk primal", C, Cr, clen);
        check_zbuf("zsyrk deriv", dC, dCr, clen);
      }
    }
  }

  // When beta != 0, 1 and dbeta == 0, TriMatAxpby must skip daxpy_ completely.
  {
    int m = 4, k = 3, ld = 5;
    double A[25], C[25], dC[25], dCr[25];
    fill_mat(A, m, k, ld, 1, 0, 0, 1);
    fill_mat(C, m, m, ld, 1, 1, 1, 20);
    fill_mat(dC, m, m, ld, 1, 1, 1, 30);
    memcpy(dCr, dC, sizeof(dC));
    double al = 1.2, be = 2.5, dbe = 0.0;
    for (int j = 0; j < m; j++)
      for (int i = j; i < m; i++)
        dCr[i + j * ld] *= be;
    daxpy_calls = 0;
    __enzyme_fwddiff((void *)w_dsyrk, enzyme_const, (int)'L', enzyme_const,
                     (int)'N', enzyme_const, m, enzyme_const, k, enzyme_const,
                     &al, enzyme_const, A, enzyme_const, ld, DUP(&be, &dbe),
                     DUP(C, dC), enzyme_const, ld);
    if (daxpy_calls != 0) {
      fprintf(stderr, "FAIL dsyrk dbeta=0 called daxpy_ %d times\n",
              daxpy_calls);
      abort();
    }
    check_buf("dsyrk dbeta=0 deriv", dC, dCr, 25);
  }
  return 0;
}
