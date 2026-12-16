// clang-format off
// RUN: if [ %llvmver -ge 12 ]; then %clang -O0 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O1 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// clang-format on

#include "../test_utils.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

extern int enzyme_const, enzyme_dup, enzyme_runtime_activity;
void __enzyme_autodiff(void *, ...);

static int vidx(int i, int n, int inc) {
  return (inc >= 0) ? i * inc : (n - 1 - i) * (-inc);
}
static int midx(int cm, int r, int c, int lda) {
  return cm ? (r + c * lda) : (r * lda + c);
}

static void ref_dtrmv(int cm, int lo, int tr, int unit, int n, const double *A,
                      int lda, double *x, int inc) {
  double y[16] = {0};
  for (int i = 0; i < n; i++) {
    double s = 0.0;
    for (int j = 0; j < n; j++) {
      int r = tr ? j : i, c = tr ? i : j;
      if ((lo && r < c) || (!lo && r > c))
        continue;
      double a = (unit && r == c) ? 1.0 : A[midx(cm, r, c, lda)];
      s += a * x[vidx(j, n, inc)];
    }
    y[i] = s;
  }
  for (int i = 0; i < n; i++)
    x[vidx(i, n, inc)] = y[i];
}

__attribute__((noinline)) void dcopy_(const int *n, const double *x,
                                      const int *ix, double *y, const int *iy) {
  double t[16];
  for (int i = 0; i < *n; i++)
    t[i] = x[vidx(i, *n, *ix)];
  for (int i = 0; i < *n; i++)
    y[vidx(i, *n, *iy)] = t[i];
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
                                      double *x, const int *ix, int ul, int tl,
                                      int dl) {
  (void)ul;
  (void)tl;
  (void)dl;
  ref_dtrmv(1, *u == 'L' || *u == 'l', *t != 'N' && *t != 'n',
            *d == 'U' || *d == 'u', *n, A, *lda, x, *ix);
}
__attribute__((noinline)) void cblas_dcopy(int n, const double *x, int ix,
                                           double *y, int iy) {
  dcopy_(&n, x, &ix, y, &iy);
}
__attribute__((noinline)) void cblas_daxpy(int n, double a, const double *x,
                                           int ix, double *y, int iy) {
  daxpy_(&n, &a, x, &ix, y, &iy);
}
__attribute__((noinline)) void cblas_dtrmv(int lay, int u, int t, int d, int n,
                                           const double *A, int lda, double *x,
                                           int ix) {
  ref_dtrmv(lay == 102, u == 122, t != 111, d == 132, n, A, lda, x, ix);
}

static void w_dtrmv(int ui, int ti, int di, int n, const double *__restrict__ A,
                    int lda, double *__restrict__ x, int ix) {
  char u = (char)ui, t = (char)ti, d = (char)di;
  dtrmv_(&u, &t, &d, &n, A, &lda, x, &ix, 1, 1, 1);
}
static void w_cblas(int lay, int u, int t, int d, int n,
                    const double *__restrict__ A, int lda,
                    double *__restrict__ x, int ix) {
  cblas_dtrmv(lay, u, t, d, n, A, lda, x, ix);
}

int main(void) {
  const double tol = 1e-10;
  const int ns[3] = {0, 1, 4}, incs[4] = {1, 2, -1, -2};
  for (int mode = 0; mode < 3; mode++)
    for (int lo = 0; lo < 2; lo++)
      for (int tr = 0; tr < 2; tr++)
        for (int unit = 0; unit < 2; unit++)
          for (int in = 0; in < 3; in++)
            for (int ii = 0; ii < 4; ii++) {
              int cm = (mode != 2), n = ns[in], inc = incs[ii];
              int lda = (n ? n : 1) + 2;
              double A[40], dA[40], dA_exp[40], x0[16], w[16], x[16], dx[16],
                  dx_exp[16];
              for (int i = 0; i < 40; i++) {
                A[i] = NAN;
                dA[i] = dA_exp[i] = 55.0;
              }
              for (int i = 0; i < 16; i++)
                x0[i] = w[i] = 88.0;
              for (int r = 0; r < n; r++)
                for (int c = 0; c < n; c++) {
                  if ((lo && r < c) || (!lo && r > c) || (unit && r == c))
                    continue;
                  A[midx(cm, r, c, lda)] =
                      (r == c) ? (2.1 + 0.3 * r) : (0.15 * (r - c) + 0.04 * c);
                  dA[midx(cm, r, c, lda)] = 0.0;
                }
              for (int k = 0; k < n; k++) {
                x0[vidx(k, n, inc)] = 0.5 * (k + 1) - 0.8;
                w[vidx(k, n, inc)] = -0.3 * k + 0.45;
              }
              for (int r = 0; r < n; r++)
                for (int c = 0; c < n; c++) {
                  if ((lo && r < c) || (!lo && r > c) || (unit && r == c))
                    continue;
                  int i = tr ? c : r, j = tr ? r : c;
                  dA_exp[midx(cm, r, c, lda)] =
                      w[vidx(i, n, inc)] * x0[vidx(j, n, inc)];
                }
              memcpy(dx_exp, w, sizeof(w));
              ref_dtrmv(cm, lo, !tr, unit, n, A, lda, dx_exp, inc);
              memcpy(x, x0, sizeof(x0));
              memcpy(dx, w, sizeof(w));
              if (mode == 0)
                __enzyme_autodiff((void *)w_dtrmv, enzyme_const,
                                  lo ? (int)'L' : (int)'U', enzyme_const,
                                  tr ? (int)'T' : (int)'N', enzyme_const,
                                  unit ? (int)'U' : (int)'N', enzyme_const, n,
                                  enzyme_dup, A, dA, enzyme_const, lda,
                                  enzyme_dup, x, dx, enzyme_const, inc);
              else
                __enzyme_autodiff(
                    (void *)w_cblas, enzyme_const, cm ? 102 : 101, enzyme_const,
                    lo ? 122 : 121, enzyme_const, tr ? 112 : 111, enzyme_const,
                    unit ? 132 : 131, enzyme_const, n, enzyme_dup, A, dA,
                    enzyme_const, lda, enzyme_dup, x, dx, enzyme_const, inc);
              for (int i = 0; i < 40; i++)
                APPROX_EQ(dA[i], isnan(A[i]) ? 55.0 : dA_exp[i], tol);
              for (int i = 0; i < 16; i++)
                APPROX_EQ(dx[i], (w[i] == 88.0) ? 88.0 : dx_exp[i], tol);
            }
  printf("ALL PASSED\n");
  return 0;
}
