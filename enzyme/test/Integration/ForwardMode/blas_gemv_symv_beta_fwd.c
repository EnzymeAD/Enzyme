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
__attribute__((noinline)) void daxpy_(const int *n, const double *a,
                                      const double *x, const int *ix, double *y,
                                      const int *iy) {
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
static void gemv_ref(int cm, int tr, int m, int n, double al, const double *A,
                     int lda, const double *x, int ix, double be, double *y,
                     int iy) {
  int ly = tr ? n : m, lx = tr ? m : n;
  for (int i = 0; i < ly; i++) {
    double s = 0.0;
    for (int j = 0; j < lx; j++)
      s += (tr ? mget(A, lda, cm, j, i) : mget(A, lda, cm, i, j)) * x[j * ix];
    y[i * iy] = al * s + (be == 0.0 ? 0.0 : be * y[i * iy]);
  }
}
static void symv_ref(int cm, int lo, int n, double al, const double *A, int lda,
                     const double *x, int ix, double be, double *y, int iy) {
  for (int i = 0; i < n; i++) {
    double s = 0.0;
    for (int j = 0; j < n; j++)
      s += sget(A, lda, cm, lo, i, j) * x[j * ix];
    y[i * iy] = al * s + (be == 0.0 ? 0.0 : be * y[i * iy]);
  }
}
__attribute__((noinline)) void
dgemv_(const char *ta, const int *m, const int *n, const double *al,
       const double *A, const int *lda, const double *x, const int *ix,
       const double *be, double *y, const int *iy, size_t l1) {
  (void)l1;
  gemv_ref(1, is_eq(*ta, 'T'), *m, *n, *al, A, *lda, x, *ix, *be, y, *iy);
}
__attribute__((noinline)) void
dsymv_(const char *u, const int *n, const double *al, const double *A,
       const int *lda, const double *x, const int *ix, const double *be,
       double *y, const int *iy, size_t l1) {
  (void)l1;
  symv_ref(1, is_eq(*u, 'L'), *n, *al, A, *lda, x, *ix, *be, y, *iy);
}
__attribute__((noinline)) void cblas_dgemv(int lay, int ta, int m, int n,
                                           double al, const double *A, int lda,
                                           const double *x, int ix, double be,
                                           double *y, int iy) {
  gemv_ref(lay == CblasColMajor, ta == CblasTrans, m, n, al, A, lda, x, ix, be,
           y, iy);
}
__attribute__((noinline)) void cblas_dsymv(int lay, int u, int n, double al,
                                           const double *A, int lda,
                                           const double *x, int ix, double be,
                                           double *y, int iy) {
  symv_ref(lay == CblasColMajor, u == CblasLower, n, al, A, lda, x, ix, be, y,
           iy);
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
zgemv_(const char *ta, const int *m, const int *n, const zcomplex *al,
       const zcomplex *A, const int *lda, const zcomplex *x, const int *ix,
       const zcomplex *be, zcomplex *y, const int *iy, size_t l1) {
  (void)l1;
  int tr = is_eq(*ta, 'T'), ly = tr ? *n : *m, lx = tr ? *m : *n;
  for (int i = 0; i < ly; i++) {
    zcomplex s = zmake(0, 0);
    for (int j = 0; j < lx; j++)
      s = zadd(s, zmul(A[tr ? (j + i * *lda) : (i + j * *lda)], x[j * *ix]));
    y[i * *iy] = zadd(zmul(*al, s), zmul(*be, y[i * *iy]));
  }
}
__attribute__((noinline)) void
zsymv_(const char *u, const int *n, const zcomplex *al, const zcomplex *A,
       const int *lda, const zcomplex *x, const int *ix, const zcomplex *be,
       zcomplex *y, const int *iy, size_t l1) {
  (void)l1;
  int lo = is_eq(*u, 'L');
  for (int i = 0; i < *n; i++) {
    zcomplex s = zmake(0, 0);
    for (int j = 0; j < *n; j++) {
      zcomplex aij =
          (lo ? (i >= j) : (i <= j)) ? A[i + j * *lda] : A[j + i * *lda];
      s = zadd(s, zmul(aij, x[j * *ix]));
    }
    y[i * *iy] = zadd(zmul(*al, s), zmul(*be, y[i * *iy]));
  }
}

static void w_dgemv(int ta, int m, int n, double *al, double *A, int lda,
                    double *x, int ix, double *be, double *y, int iy) {
  char c = (char)ta;
  dgemv_(&c, &m, &n, al, A, &lda, x, &ix, be, y, &iy, 1);
}
static void w_dsymv(int u, int n, double *al, double *A, int lda, double *x,
                    int ix, double *be, double *y, int iy) {
  char c = (char)u;
  dsymv_(&c, &n, al, A, &lda, x, &ix, be, y, &iy, 1);
}
static void w_cblas_dgemv(int lay, int ta, int m, int n, double al, double *A,
                          int lda, double *x, int ix, double be, double *y,
                          int iy) {
  cblas_dgemv(lay, ta, m, n, al, A, lda, x, ix, be, y, iy);
}
static void w_cblas_dsymv(int lay, int u, int n, double al, double *A, int lda,
                          double *x, int ix, double be, double *y, int iy) {
  cblas_dsymv(lay, u, n, al, A, lda, x, ix, be, y, iy);
}
static void w_zgemv(int ta, int m, int n, zcomplex *al, zcomplex *A, int lda,
                    zcomplex *x, int ix, zcomplex *be, zcomplex *y, int iy) {
  char c = (char)ta;
  zgemv_(&c, &m, &n, al, A, &lda, x, &ix, be, y, &iy, 1);
}
static void w_zsymv(int u, int n, zcomplex *al, zcomplex *A, int lda,
                    zcomplex *x, int ix, zcomplex *be, zcomplex *y, int iy) {
  char c = (char)u;
  zsymv_(&c, &n, al, A, &lda, x, &ix, be, y, &iy, 1);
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
        M[cm ? (r + c * ld) : (r * ld + c)] = val(seed + r * 17 + c * 31);
}

#define DUP(x, dx) enzyme_dup, x, dx
#define CST(x, dx) enzyme_const, x

#define RUN_GEMV_F(MAL, MA, MX, MBE, MY, fal, fa, fx, fbe, fy)                 \
  do {                                                                         \
    double A[36], dA[36], x[16], dx[16], y[16], dy[16], yr[16], dyr[16];       \
    fill_mat(A, m, n, lda, 1, 0, 0, 1);                                        \
    fill_mat(dA, m, n, lda, 1, 0, 0, 50);                                      \
    for (int i = 0; i < 16; i++)                                               \
      x[i] = dx[i] = y[i] = dy[i] = NAN;                                       \
    for (int i = 0; i < lx; i++) {                                             \
      x[i * ix] = val(100 + i);                                                \
      dx[i * ix] = val(150 + i);                                               \
    }                                                                          \
    for (int i = 0; i < ly; i++) {                                             \
      y[i * iy] = val(200 + i);                                                \
      dy[i * iy] = (be0 == 0.0 && (fa || fx || fal)) ? NAN : val(250 + i);     \
    }                                                                          \
    memcpy(yr, y, sizeof(y));                                                  \
    memcpy(dyr, dy, sizeof(dy));                                               \
    gemv_ref(1, ti, m, n, al0, A, lda, x, ix, be0, yr, iy);                    \
    if (fy) {                                                                  \
      for (int i = 0; i < ly; i++)                                             \
        dyr[i * iy] = (be0 == 0.0 ? 0.0 : be0 * dyr[i * iy]) +                 \
                      (fbe ? dbe0 * y[i * iy] : 0.0);                          \
      if (fx)                                                                  \
        gemv_ref(1, ti, m, n, al0, A, lda, dx, ix, 1.0, dyr, iy);              \
      if (fa)                                                                  \
        gemv_ref(1, ti, m, n, al0, dA, lda, x, ix, 1.0, dyr, iy);              \
      if (fal)                                                                 \
        gemv_ref(1, ti, m, n, dal0, A, lda, x, ix, 1.0, dyr, iy);              \
    }                                                                          \
    double al = al0, dal = dal0, be = be0, dbe = dbe0;                         \
    (void)dal;                                                                 \
    (void)dbe;                                                                 \
    __enzyme_fwddiff((void *)w_dgemv, enzyme_const, (int)tchs[ti],             \
                     enzyme_const, m, enzyme_const, n, MAL(&al, &dal),         \
                     MA(A, dA), enzyme_const, lda, MX(x, dx), enzyme_const,    \
                     ix, MBE(&be, &dbe), MY(y, dy), enzyme_const, iy);         \
    check_buf("dgemv primal", y, yr, 16);                                      \
    check_buf("dgemv deriv", dy, dyr, 16);                                     \
  } while (0)

#define RUN_SYMV_F(MAL, MA, MX, MBE, MY, fal, fa, fx, fbe, fy)                 \
  do {                                                                         \
    double A[36], dA[36], x[16], dx[16], y[16], dy[16], yr[16], dyr[16];       \
    fill_mat(A, n, n, lda, 1, 1, lo, 3 + ui);                                  \
    fill_mat(dA, n, n, lda, 1, 1, lo, 53 + ui);                                \
    for (int i = 0; i < 16; i++)                                               \
      x[i] = dx[i] = y[i] = dy[i] = NAN;                                       \
    for (int i = 0; i < n; i++) {                                              \
      x[i * ix] = val(100 + i);                                                \
      dx[i * ix] = val(150 + i);                                               \
      y[i * iy] = val(200 + i);                                                \
      dy[i * iy] = (be0 == 0.0 && (fa || fx || fal)) ? NAN : val(250 + i);     \
    }                                                                          \
    memcpy(yr, y, sizeof(y));                                                  \
    memcpy(dyr, dy, sizeof(dy));                                               \
    symv_ref(1, lo, n, al0, A, lda, x, ix, be0, yr, iy);                       \
    if (fy) {                                                                  \
      for (int i = 0; i < n; i++)                                              \
        dyr[i * iy] = (be0 == 0.0 ? 0.0 : be0 * dyr[i * iy]) +                 \
                      (fbe ? dbe0 * y[i * iy] : 0.0);                          \
      if (fx)                                                                  \
        symv_ref(1, lo, n, al0, A, lda, dx, ix, 1.0, dyr, iy);                 \
      if (fa)                                                                  \
        symv_ref(1, lo, n, al0, dA, lda, x, ix, 1.0, dyr, iy);                 \
      if (fal)                                                                 \
        symv_ref(1, lo, n, dal0, A, lda, x, ix, 1.0, dyr, iy);                 \
    }                                                                          \
    double al = al0, dal = dal0, be = be0, dbe = dbe0;                         \
    (void)dal;                                                                 \
    (void)dbe;                                                                 \
    __enzyme_fwddiff((void *)w_dsymv, enzyme_const, (int)uchs[ui],             \
                     enzyme_const, n, MAL(&al, &dal), MA(A, dA), enzyme_const, \
                     lda, MX(x, dx), enzyme_const, ix, MBE(&be, &dbe),         \
                     MY(y, dy), enzyme_const, iy);                             \
    check_buf("dsymv primal", y, yr, 16);                                      \
    check_buf("dsymv deriv", dy, dyr, 16);                                     \
  } while (0)

int main(void) {
  const int m = 3, n = 4, lda = 6, ix = 2, iy = 3;
  const double betas[] = {2.75, -1.5, 0.0};
  const double al0 = 0.7, dal0 = -0.4, dbe0 = 1.3;
  const char tchs[] = {'N', 'T'}, uchs[] = {'U', 'L'};
  const int cts[] = {CblasNoTrans, CblasTrans};
  const int cus[] = {CblasUpper, CblasLower};
  const int lays[] = {CblasColMajor, CblasRowMajor};

  for (int bi = 0; bi < 3; bi++) {
    double be0 = betas[bi];
    for (int ti = 0; ti < 2; ti++) {
      int ly = ti ? n : m, lx = ti ? m : n;
      RUN_GEMV_F(CST, CST, CST, DUP, DUP, 0, 0, 0, 1, 1);
      RUN_GEMV_F(CST, CST, DUP, DUP, DUP, 0, 0, 1, 1, 1);
      RUN_GEMV_F(CST, DUP, CST, DUP, DUP, 0, 1, 0, 1, 1);
      RUN_GEMV_F(DUP, DUP, DUP, DUP, DUP, 1, 1, 1, 1, 1);
      RUN_GEMV_F(CST, DUP, CST, CST, DUP, 0, 1, 0, 0, 1);
      RUN_GEMV_F(CST, CST, CST, DUP, CST, 0, 0, 0, 1, 0);

      for (int li = 0; li < 2; li++) {
        int cm = (lays[li] == CblasColMajor);
        for (int all = 0; all < 2; all++) {
          double A[36], dA[36], x[16], dx[16], y[16], dy[16], yr[16], dyr[16];
          fill_mat(A, m, n, lda, cm, 0, 0, 7 + li);
          fill_mat(dA, m, n, lda, cm, 0, 0, 67 + li);
          for (int i = 0; i < 16; i++)
            x[i] = dx[i] = y[i] = dy[i] = NAN;
          for (int i = 0; i < lx; i++) {
            x[i * ix] = val(110 + i);
            dx[i * ix] = val(160 + i);
          }
          for (int i = 0; i < ly; i++) {
            y[i * iy] = val(210 + i);
            dy[i * iy] = (be0 == 0.0 && all) ? NAN : val(260 + i);
          }
          memcpy(yr, y, sizeof(y));
          memcpy(dyr, dy, sizeof(dy));
          gemv_ref(cm, ti, m, n, al0, A, lda, x, ix, be0, yr, iy);
          for (int i = 0; i < ly; i++)
            dyr[i * iy] =
                (be0 == 0.0 ? 0.0 : be0 * dyr[i * iy]) + dbe0 * y[i * iy];
          if (all) {
            gemv_ref(cm, ti, m, n, al0, A, lda, dx, ix, 1.0, dyr, iy);
            gemv_ref(cm, ti, m, n, al0, dA, lda, x, ix, 1.0, dyr, iy);
            gemv_ref(cm, ti, m, n, dal0, A, lda, x, ix, 1.0, dyr, iy);
            __enzyme_fwddiff((void *)w_cblas_dgemv, enzyme_const, lays[li],
                             enzyme_const, cts[ti], enzyme_const, m,
                             enzyme_const, n, DUP(al0, dal0), DUP(A, dA),
                             enzyme_const, lda, DUP(x, dx), enzyme_const, ix,
                             DUP(be0, dbe0), DUP(y, dy), enzyme_const, iy);
          } else {
            __enzyme_fwddiff((void *)w_cblas_dgemv, enzyme_const, lays[li],
                             enzyme_const, cts[ti], enzyme_const, m,
                             enzyme_const, n, enzyme_const, al0, enzyme_const,
                             A, enzyme_const, lda, enzyme_const, x,
                             enzyme_const, ix, DUP(be0, dbe0), DUP(y, dy),
                             enzyme_const, iy);
          }
          check_buf("cblas_dgemv primal", y, yr, 16);
          check_buf("cblas_dgemv deriv", dy, dyr, 16);
        }
      }
    }

    for (int ui = 0; ui < 2; ui++) {
      int lo = (ui == 1);
      RUN_SYMV_F(CST, CST, CST, DUP, DUP, 0, 0, 0, 1, 1);
      RUN_SYMV_F(CST, CST, DUP, DUP, DUP, 0, 0, 1, 1, 1);
      RUN_SYMV_F(DUP, DUP, DUP, DUP, DUP, 1, 1, 1, 1, 1);
      RUN_SYMV_F(CST, CST, CST, DUP, CST, 0, 0, 0, 1, 0);

      for (int li = 0; li < 2; li++) {
        int cm = (lays[li] == CblasColMajor);
        for (int all = 0; all < 2; all++) {
          double A[36], dA[36], x[16], dx[16], y[16], dy[16], yr[16], dyr[16];
          fill_mat(A, n, n, lda, cm, 1, lo, 13 + li + ui);
          fill_mat(dA, n, n, lda, cm, 1, lo, 63 + li + ui);
          for (int i = 0; i < 16; i++)
            x[i] = dx[i] = y[i] = dy[i] = NAN;
          for (int i = 0; i < n; i++) {
            x[i * ix] = val(120 + i);
            dx[i * ix] = val(170 + i);
            y[i * iy] = val(220 + i);
            dy[i * iy] = (be0 == 0.0 && all) ? NAN : val(270 + i);
          }
          memcpy(yr, y, sizeof(y));
          memcpy(dyr, dy, sizeof(dy));
          symv_ref(cm, lo, n, al0, A, lda, x, ix, be0, yr, iy);
          for (int i = 0; i < n; i++)
            dyr[i * iy] =
                (be0 == 0.0 ? 0.0 : be0 * dyr[i * iy]) + dbe0 * y[i * iy];
          if (all) {
            symv_ref(cm, lo, n, al0, A, lda, dx, ix, 1.0, dyr, iy);
            symv_ref(cm, lo, n, al0, dA, lda, x, ix, 1.0, dyr, iy);
            symv_ref(cm, lo, n, dal0, A, lda, x, ix, 1.0, dyr, iy);
            __enzyme_fwddiff((void *)w_cblas_dsymv, enzyme_const, lays[li],
                             enzyme_const, cus[ui], enzyme_const, n,
                             DUP(al0, dal0), DUP(A, dA), enzyme_const, lda,
                             DUP(x, dx), enzyme_const, ix, DUP(be0, dbe0),
                             DUP(y, dy), enzyme_const, iy);
          } else {
            __enzyme_fwddiff((void *)w_cblas_dsymv, enzyme_const, lays[li],
                             enzyme_const, cus[ui], enzyme_const, n,
                             enzyme_const, al0, enzyme_const, A, enzyme_const,
                             lda, enzyme_const, x, enzyme_const, ix,
                             DUP(be0, dbe0), DUP(y, dy), enzyme_const, iy);
          }
          check_buf("cblas_dsymv primal", y, yr, 16);
          check_buf("cblas_dsymv deriv", dy, dyr, 16);
        }
      }
    }
  }

  // Vector forward mode (width 2) on dgemv_
  {
    double A[36], x[16], dx0[16], dx1[16], y[16], dy0[16], dy1[16];
    double yr[16], dy0r[16], dy1r[16];
    fill_mat(A, m, n, lda, 1, 0, 0, 11);
    for (int i = 0; i < 16; i++)
      x[i] = dx0[i] = dx1[i] = y[i] = dy0[i] = dy1[i] = NAN;
    for (int i = 0; i < n; i++) {
      x[i * ix] = val(20 + i);
      dx0[i * ix] = val(30 + i);
      dx1[i * ix] = val(40 + i);
    }
    for (int i = 0; i < m; i++) {
      y[i * iy] = val(50 + i);
      dy0[i * iy] = val(60 + i);
      dy1[i * iy] = val(70 + i);
    }
    memcpy(yr, y, sizeof(y));
    memcpy(dy0r, dy0, sizeof(dy0));
    memcpy(dy1r, dy1, sizeof(dy1));
    double al = 0.7, be = 2.5, dbe0 = 1.2, dbe1 = -0.8;
    gemv_ref(1, 0, m, n, al, A, lda, x, ix, be, yr, iy);
    for (int i = 0; i < m; i++) {
      dy0r[i * iy] = be * dy0r[i * iy] + dbe0 * y[i * iy];
      dy1r[i * iy] = be * dy1r[i * iy] + dbe1 * y[i * iy];
    }
    gemv_ref(1, 0, m, n, al, A, lda, dx0, ix, 1.0, dy0r, iy);
    gemv_ref(1, 0, m, n, al, A, lda, dx1, ix, 1.0, dy1r, iy);
    __enzyme_fwddiff((void *)w_dgemv, enzyme_width, 2, enzyme_const, (int)'N',
                     enzyme_const, m, enzyme_const, n, enzyme_const, &al,
                     enzyme_const, A, enzyme_const, lda, enzyme_dup, x, dx0,
                     dx1, enzyme_const, ix, enzyme_dup, &be, &dbe0, &dbe1,
                     enzyme_dup, y, dy0, dy1, enzyme_const, iy);
    check_buf("dgemv vec primal", y, yr, 16);
    check_buf("dgemv vec d0", dy0, dy0r, 16);
    check_buf("dgemv vec d1", dy1, dy1r, 16);
  }

  // Complex zgemv_ and zsymv_ with complex beta & dbeta
  {
    zcomplex al = zmake(0.6, -0.35), dal = zmake(-0.25, 0.45);
    zcomplex be = zmake(1.75, -0.85), dbe = zmake(0.9, 1.15), one = zmake(1, 0);
    zcomplex A[36], dA[36], x[16], dx[16], y[16], dy[16], yr[16], dyr[16];
    for (int i = 0; i < 36; i++)
      A[i] = dA[i] = zmake(NAN, NAN);
    for (int c = 0; c < n; c++)
      for (int r = 0; r < m; r++) {
        A[r + c * lda] = zval(1 + r * 7 + c * 13);
        dA[r + c * lda] = zval(31 + r * 7 + c * 13);
      }
    for (int i = 0; i < 16; i++)
      x[i] = dx[i] = y[i] = dy[i] = zmake(NAN, NAN);
    for (int i = 0; i < n; i++) {
      x[i * ix] = zval(60 + i);
      dx[i * ix] = zval(70 + i);
    }
    for (int i = 0; i < m; i++) {
      y[i * iy] = zval(80 + i);
      dy[i * iy] = zval(90 + i);
    }
    memcpy(yr, y, sizeof(y));
    memcpy(dyr, dy, sizeof(dy));
    char ta = 'N';
    zgemv_(&ta, &m, &n, &al, A, &lda, x, &ix, &be, yr, &iy, 1);
    for (int i = 0; i < m; i++)
      dyr[i * iy] = zadd(zmul(be, dyr[i * iy]), zmul(dbe, y[i * iy]));
    zgemv_(&ta, &m, &n, &al, A, &lda, dx, &ix, &one, dyr, &iy, 1);
    zgemv_(&ta, &m, &n, &al, dA, &lda, x, &ix, &one, dyr, &iy, 1);
    zgemv_(&ta, &m, &n, &dal, A, &lda, x, &ix, &one, dyr, &iy, 1);
    __enzyme_fwddiff((void *)w_zgemv, enzyme_const, (int)'N', enzyme_const, m,
                     enzyme_const, n, DUP(&al, &dal), DUP(A, dA), enzyme_const,
                     lda, DUP(x, dx), enzyme_const, ix, DUP(&be, &dbe),
                     DUP(y, dy), enzyme_const, iy);
    check_zbuf("zgemv primal", y, yr, 16);
    check_zbuf("zgemv deriv", dy, dyr, 16);

    for (int i = 0; i < 36; i++)
      A[i] = dA[i] = zmake(NAN, NAN);
    for (int c = 0; c < m; c++)
      for (int r = c; r < m; r++) {
        A[r + c * lda] = zval(5 + r * 7 + c * 13);
        dA[r + c * lda] = zval(35 + r * 7 + c * 13);
      }
    for (int i = 0; i < 16; i++)
      x[i] = dx[i] = y[i] = dy[i] = zmake(NAN, NAN);
    for (int i = 0; i < m; i++) {
      x[i * ix] = zval(65 + i);
      dx[i * ix] = zval(75 + i);
      y[i * iy] = zval(85 + i);
      dy[i * iy] = zval(95 + i);
    }
    memcpy(yr, y, sizeof(y));
    memcpy(dyr, dy, sizeof(dy));
    char u = 'L';
    zsymv_(&u, &m, &al, A, &lda, x, &ix, &be, yr, &iy, 1);
    for (int i = 0; i < m; i++)
      dyr[i * iy] = zadd(zmul(be, dyr[i * iy]), zmul(dbe, y[i * iy]));
    zsymv_(&u, &m, &al, A, &lda, dx, &ix, &one, dyr, &iy, 1);
    zsymv_(&u, &m, &al, dA, &lda, x, &ix, &one, dyr, &iy, 1);
    zsymv_(&u, &m, &dal, A, &lda, x, &ix, &one, dyr, &iy, 1);
    __enzyme_fwddiff((void *)w_zsymv, enzyme_const, (int)'L', enzyme_const, m,
                     DUP(&al, &dal), DUP(A, dA), enzyme_const, lda, DUP(x, dx),
                     enzyme_const, ix, DUP(&be, &dbe), DUP(y, dy), enzyme_const,
                     iy);
    check_zbuf("zsymv primal", y, yr, 16);
    check_zbuf("zsymv deriv", dy, dyr, 16);
  }
  return 0;
}
