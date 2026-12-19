// RUN: if [ %llvmver -ge 12 ]; then %clang -O0 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O1 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O3 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme -mllvm -enzyme-inline=1 | %lli - ; fi

#define ENZ_HEADERS 1
#include "../test_utils.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

extern int enzyme_dup, enzyme_const, enzyme_width;
extern void __enzyme_fwddiff(void *, ...);

typedef struct {
  double r, i;
} zc;
static inline zc zadd(zc a, zc b) { return (zc){a.r + b.r, a.i + b.i}; }
static inline zc zsub(zc a, zc b) { return (zc){a.r - b.r, a.i - b.i}; }
static inline zc zmul(zc a, zc b) {
  return (zc){a.r * b.r - a.i * b.i, a.r * b.i + a.i * b.r};
}
static inline zc zconj(zc a) { return (zc){a.r, -a.i}; }
static inline zc zdiv(zc a, zc b) {
  double d = b.r * b.r + b.i * b.i;
  return (zc){(a.r * b.r + a.i * b.i) / d, (a.i * b.r - a.r * b.i) / d};
}
static inline int midx(int cm, int r, int c, int ld) {
  return cm ? (r + c * ld) : (r * ld + c);
}
static inline int vidx(int k, int n, int inc) {
  return (inc >= 0) ? (k * inc) : ((n - 1 - k) * (-inc));
}

static void ref_dtrmv(int cm, int lo, int tr, int unit, int n, const double *A,
                      int lda, double *x, int ix) {
  double tmp[16];
  for (int i = 0; i < n; i++) {
    double s = 0.0;
    for (int j = 0; j < n; j++) {
      int r = tr ? j : i, c = tr ? i : j;
      if ((lo && r < c) || (!lo && r > c))
        continue;
      double a = (unit && r == c) ? 1.0 : A[midx(cm, r, c, lda)];
      s += a * x[vidx(j, n, ix)];
    }
    tmp[i] = s;
  }
  for (int i = 0; i < n; i++)
    x[vidx(i, n, ix)] = tmp[i];
}

static void ref_dtrsv(int cm, int lo, int tr, int unit, int n, const double *A,
                      int lda, double *x, int ix) {
  int effLo = (lo != tr);
  for (int t = 0; t < n; t++) {
    int i = effLo ? t : (n - 1 - t);
    double s = x[vidx(i, n, ix)];
    for (int p = 0; p < t; p++) {
      int j = effLo ? p : (n - 1 - p);
      int r = tr ? j : i, c = tr ? i : j;
      s -= A[midx(cm, r, c, lda)] * x[vidx(j, n, ix)];
    }
    if (!unit)
      s /= A[midx(cm, i, i, lda)];
    x[vidx(i, n, ix)] = s;
  }
}

__attribute__((noinline)) void dcopy_(const int *n, const double *x,
                                      const int *ix, double *y, const int *iy) {
  for (int i = 0; i < *n; i++)
    y[vidx(i, *n, *iy)] = x[vidx(i, *n, *ix)];
}
__attribute__((noinline)) void daxpy_(const int *n, const double *a,
                                      const double *x, const int *ix, double *y,
                                      const int *iy) {
  for (int i = 0; i < *n; i++)
    y[vidx(i, *n, *iy)] += (*a) * x[vidx(i, *n, *ix)];
}
__attribute__((noinline)) void dtrmv_(const char *u, const char *t,
                                      const char *d, const int *n,
                                      const double *A, const int *lda,
                                      double *x, const int *ix, int l1, int l2,
                                      int l3) {
  (void)l1;
  (void)l2;
  (void)l3;
  ref_dtrmv(1, *u == 'L', *t != 'N', *d == 'U', *n, A, *lda, x, *ix);
}
__attribute__((noinline)) void dtrsv_(const char *u, const char *t,
                                      const char *d, const int *n,
                                      const double *A, const int *lda,
                                      double *x, const int *ix, int l1, int l2,
                                      int l3) {
  (void)l1;
  (void)l2;
  (void)l3;
  ref_dtrsv(1, *u == 'L', *t != 'N', *d == 'U', *n, A, *lda, x, *ix);
}

__attribute__((noinline)) void cblas_dcopy(int n, const double *x, int ix,
                                           double *y, int iy) {
  for (int i = 0; i < n; i++)
    y[vidx(i, n, iy)] = x[vidx(i, n, ix)];
}
__attribute__((noinline)) void cblas_daxpy(int n, double a, const double *x,
                                           int ix, double *y, int iy) {
  for (int i = 0; i < n; i++)
    y[vidx(i, n, iy)] += a * x[vidx(i, n, ix)];
}
__attribute__((noinline)) void cblas_dtrmv(int lay, int u, int t, int d, int n,
                                           const double *A, int lda, double *x,
                                           int ix) {
  ref_dtrmv(lay == 102, u == 122, t != 111, d == 132, n, A, lda, x, ix);
}
__attribute__((noinline)) void cblas_dtrsv(int lay, int u, int t, int d, int n,
                                           const double *A, int lda, double *x,
                                           int ix) {
  ref_dtrsv(lay == 102, u == 122, t != 111, d == 132, n, A, lda, x, ix);
}

__attribute__((noinline)) void zcopy_(const int *n, const zc *x, const int *ix,
                                      zc *y, const int *iy) {
  for (int i = 0; i < *n; i++)
    y[vidx(i, *n, *iy)] = x[vidx(i, *n, *ix)];
}
__attribute__((noinline)) void zaxpy_(const int *n, const zc *a, const zc *x,
                                      const int *ix, zc *y, const int *iy) {
  for (int i = 0; i < *n; i++)
    y[vidx(i, *n, *iy)] = zadd(y[vidx(i, *n, *iy)], zmul(*a, x[vidx(i, *n, *ix)]));
}
__attribute__((noinline)) void ztrmv_(const char *u, const char *t,
                                      const char *d, const int *n, const zc *A,
                                      const int *lda, zc *x, const int *ix,
                                      int l1, int l2, int l3) {
  (void)l1;
  (void)l2;
  (void)l3;
  int lo = (*u == 'L'), tr = (*t != 'N'), cj = (*t == 'C'), unit = (*d == 'U');
  zc tmp[16];
  for (int i = 0; i < *n; i++) {
    zc s = {0, 0};
    for (int j = 0; j < *n; j++) {
      int r = tr ? j : i, c = tr ? i : j;
      if ((lo && r < c) || (!lo && r > c))
        continue;
      zc a = (unit && r == c) ? (zc){1, 0} : A[r + c * (*lda)];
      if (cj)
        a = zconj(a);
      s = zadd(s, zmul(a, x[vidx(j, *n, *ix)]));
    }
    tmp[i] = s;
  }
  for (int i = 0; i < *n; i++)
    x[vidx(i, *n, *ix)] = tmp[i];
}
__attribute__((noinline)) void ztrsv_(const char *u, const char *t,
                                      const char *d, const int *n, const zc *A,
                                      const int *lda, zc *x, const int *ix,
                                      int l1, int l2, int l3) {
  (void)l1;
  (void)l2;
  (void)l3;
  int lo = (*u == 'L'), tr = (*t != 'N'), cj = (*t == 'C'), unit = (*d == 'U');
  int effLo = (lo != tr);
  for (int s0 = 0; s0 < *n; s0++) {
    int i = effLo ? s0 : (*n - 1 - s0);
    zc s = x[vidx(i, *n, *ix)];
    for (int p = 0; p < s0; p++) {
      int j = effLo ? p : (*n - 1 - p);
      int r = tr ? j : i, c = tr ? i : j;
      zc a = cj ? zconj(A[r + c * (*lda)]) : A[r + c * (*lda)];
      s = zsub(s, zmul(a, x[vidx(j, *n, *ix)]));
    }
    if (!unit) {
      zc a = cj ? zconj(A[i + i * (*lda)]) : A[i + i * (*lda)];
      s = zdiv(s, a);
    }
    x[vidx(i, *n, *ix)] = s;
  }
}

static void w_dtrsv(int ui, int ti, int di, int n, const double *A, int lda,
                    double *x, int ix) {
  char u = (char)ui, t = (char)ti, d = (char)di;
  dtrsv_(&u, &t, &d, &n, A, &lda, x, &ix, 1, 1, 1);
}
static void w_cblas(int lay, int u, int t, int d, int n, const double *A,
                    int lda, double *x, int ix) {
  cblas_dtrsv(lay, u, t, d, n, A, lda, x, ix);
}
static void w_ztrsv(int ui, int ti, int di, int n, const zc *A, int lda, zc *x,
                    int ix) {
  char u = (char)ui, t = (char)ti, d = (char)di;
  ztrsv_(&u, &t, &d, &n, A, &lda, x, &ix, 1, 1, 1);
}

int main(void) {
  const double eps = 1e-6, tol = 1e-6;
  const int ns[3] = {0, 1, 4}, incs[4] = {1, 2, -1, -2};
  for (int mode = 0; mode < 3; mode++)
    for (int iu = 0; iu < 2; iu++)
      for (int it = 0; it < 2; it++)
        for (int id = 0; id < 2; id++)
          for (int in = 0; in < 3; in++)
            for (int ii = 0; ii < 4; ii++) {
              int cm = (mode != 2), lo = iu, tr = it, unit = id;
              int n = ns[in], inc = incs[ii], lda = (n ? n : 1) + 2;
              double A[40], dA[40], x0[16], dx0[16], x[16], dx[16];
              double Ap[40], Am[40], xp[16], xm[16];
              for (int i = 0; i < 40; i++)
                A[i] = dA[i] = NAN;
              for (int i = 0; i < 16; i++)
                x0[i] = dx0[i] = 99.0;
              for (int r = 0; r < n; r++)
                for (int c = 0; c < n; c++) {
                  if ((lo && r < c) || (!lo && r > c) || (unit && r == c))
                    continue;
                  A[midx(cm, r, c, lda)] =
                      (r == c) ? (2.1 + 0.3 * r) : (0.15 * (r - c) + 0.04 * c);
                  dA[midx(cm, r, c, lda)] = -0.2 * (r + 1) + 0.17 * (c + 1);
                }
              for (int k = 0; k < n; k++) {
                x0[vidx(k, n, inc)] = 0.5 * (k + 1) - 0.8;
                dx0[vidx(k, n, inc)] = -0.3 * k + 0.45;
              }
              memcpy(x, x0, sizeof(x));
              memcpy(dx, dx0, sizeof(dx));
              if (mode == 0)
                __enzyme_fwddiff((void *)w_dtrsv, enzyme_const,
                                 lo ? (int)'L' : (int)'U', enzyme_const,
                                 tr ? (int)'T' : (int)'N', enzyme_const,
                                 unit ? (int)'U' : (int)'N', enzyme_const, n,
                                 enzyme_dup, A, dA, enzyme_const, lda,
                                 enzyme_dup, x, dx, enzyme_const, inc);
              else
                __enzyme_fwddiff((void *)w_cblas, enzyme_const, cm ? 102 : 101,
                                 enzyme_const, lo ? 122 : 121, enzyme_const,
                                 tr ? 112 : 111, enzyme_const, unit ? 132 : 131,
                                 enzyme_const, n, enzyme_dup, A, dA,
                                 enzyme_const, lda, enzyme_dup, x, dx,
                                 enzyme_const, inc);
              for (int i = 0; i < 40; i++) {
                Ap[i] = isnan(A[i]) ? NAN : A[i] + eps * dA[i];
                Am[i] = isnan(A[i]) ? NAN : A[i] - eps * dA[i];
              }
              for (int i = 0; i < 16; i++) {
                xp[i] = x0[i] + eps * dx0[i];
                xm[i] = x0[i] - eps * dx0[i];
              }
              ref_dtrsv(cm, lo, tr, unit, n, Ap, lda, xp, inc);
              ref_dtrsv(cm, lo, tr, unit, n, Am, lda, xm, inc);
              for (int i = 0; i < 16; i++)
                if (x0[i] == 99.0) {
                  APPROX_EQ(dx[i], 99.0, 0.0);
                } else {
                  APPROX_EQ(dx[i], (xp[i] - xm[i]) / (2 * eps), tol);
                }
            }

  // Complex ztrsv_ (N, T, C; L/U; N/U; inc = -2)
  const char zts[3] = {'N', 'T', 'C'};
  for (int iu = 0; iu < 2; iu++)
    for (int it = 0; it < 3; it++)
      for (int id = 0; id < 2; id++) {
        int lo = iu, unit = id, n = 3, lda = 5, inc = -2;
        zc A[30], dA[30], x0[10], dx0[10], x[10], dx[10], Ap[30], Am[30],
            xp[10], xm[10];
        for (int i = 0; i < 30; i++)
          A[i] = dA[i] = (zc){NAN, NAN};
        for (int i = 0; i < 10; i++)
          x0[i] = dx0[i] = (zc){0, 0};
        for (int r = 0; r < n; r++)
          for (int c = 0; c < n; c++) {
            if ((lo && r < c) || (!lo && r > c) || (unit && r == c))
              continue;
            A[r + c * lda] = (r == c) ? (zc){2.2 + 0.2 * r, -0.3}
                                      : (zc){0.15 * (r + 1), 0.1 * (c - 1)};
            dA[r + c * lda] = (zc){-0.1 * (r + 1), 0.13 * (c + 1)};
          }
        for (int k = 0; k < n; k++) {
          x0[vidx(k, n, inc)] = (zc){0.3 * (k + 1), -0.4 * k};
          dx0[vidx(k, n, inc)] = (zc){-0.2 * k + 0.1, 0.25 * (k + 1)};
        }
        memcpy(x, x0, sizeof(x));
        memcpy(dx, dx0, sizeof(dx));
        __enzyme_fwddiff((void *)w_ztrsv, enzyme_const,
                         lo ? (int)'L' : (int)'U', enzyme_const, (int)zts[it],
                         enzyme_const, unit ? (int)'U' : (int)'N', enzyme_const,
                         n, enzyme_dup, A, dA, enzyme_const, lda, enzyme_dup, x,
                         dx, enzyme_const, inc);
        for (int i = 0; i < 30; i++) {
          Ap[i] = isnan(A[i].r) ? A[i]
                                : (zc){A[i].r + eps * dA[i].r,
                                       A[i].i + eps * dA[i].i};
          Am[i] = isnan(A[i].r) ? A[i]
                                : (zc){A[i].r - eps * dA[i].r,
                                       A[i].i - eps * dA[i].i};
        }
        for (int i = 0; i < 10; i++) {
          xp[i] = (zc){x0[i].r + eps * dx0[i].r, x0[i].i + eps * dx0[i].i};
          xm[i] = (zc){x0[i].r - eps * dx0[i].r, x0[i].i - eps * dx0[i].i};
        }
        char uc = lo ? 'L' : 'U', dc = unit ? 'U' : 'N';
        ztrsv_(&uc, &zts[it], &dc, &n, Ap, &lda, xp, &inc, 1, 1, 1);
        ztrsv_(&uc, &zts[it], &dc, &n, Am, &lda, xm, &inc, 1, 1, 1);
        for (int k = 0; k < n; k++) {
          int idx = vidx(k, n, inc);
          APPROX_EQ(dx[idx].r, (xp[idx].r - xm[idx].r) / (2 * eps), tol);
          APPROX_EQ(dx[idx].i, (xp[idx].i - xm[idx].i) / (2 * eps), tol);
        }
      }

  printf("ALL PASSED\n");
  return 0;
}
