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
extern void __enzyme_autodiff(void *, ...);

static inline int midx(int cm, int r, int c, int ld) {
  return cm ? (r + c * ld) : (r * ld + c);
}
static inline int vidx(int k, int n, int inc) {
  return (inc >= 0) ? (k * inc) : ((n - 1 - k) * (-inc));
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
__attribute__((noinline)) void dtrsv_(const char *u, const char *t,
                                      const char *d, const int *n,
                                      const double *A, const int *lda,
                                      double *x, const int *ix, int l1, int l2,
                                      int l3) {
  (void)l1;
  (void)l2;
  (void)l3;
  ref_dtrsv(1, *u == 'L' || *u == 'l', *t != 'N' && *t != 'n',
            *d == 'U' || *d == 'u', *n, A, *lda, x, *ix);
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
__attribute__((noinline)) void cblas_dtrsv(int lay, int u, int t, int d, int n,
                                           const double *A, int lda, double *x,
                                           int ix) {
  ref_dtrsv(lay == 102, u == 122, t != 111, d == 132, n, A, lda, x, ix);
}

static void w_dtrsv(int ui, int ti, int di, int n, const double *__restrict__ A,
                    int lda, double *__restrict__ x, int ix) {
  char u = (char)ui, t = (char)ti, d = (char)di;
  dtrsv_(&u, &t, &d, &n, A, &lda, x, &ix, 1, 1, 1);
}
static void w_dtrsv_ow(char *u, char *t, char *d, int n, double *A, int lda,
                       double *x, int ix) {
  dtrsv_(u, t, d, &n, A, &lda, x, &ix, 1, 1, 1);
  *u = (*u == 'L') ? 'U' : 'L';
  *t = (*t == 'N') ? 'T' : 'N';
  *d = (*d == 'N') ? 'U' : 'N';
  if (n > 0) {
    A[0] = -123.0;
    x[0] = -456.0;
  }
}
static void w_cblas(int lay, int u, int t, int d, int n,
                    const double *__restrict__ A, int lda,
                    double *__restrict__ x, int ix) {
  cblas_dtrsv(lay, u, t, d, n, A, lda, x, ix);
}

static void expected_rev(int cm, int lo, int tr, int unit, int n,
                         const double *A, int lda, const double *x0, int inc,
                         const double *w, double *dA_exp, double *dx_exp) {
  double xsol[16], adj[16];
  memcpy(xsol, x0, sizeof(xsol));
  memcpy(adj, w, sizeof(adj));
  ref_dtrsv(cm, lo, tr, unit, n, A, lda, xsol, inc);
  ref_dtrsv(cm, lo, !tr, unit, n, A, lda, adj, inc);
  for (int i = 0; i < 40; i++)
    dA_exp[i] = 0.0;
  for (int r = 0; r < n; r++)
    for (int c = 0; c < n; c++) {
      if ((lo && r < c) || (!lo && r > c) || (unit && r == c))
        continue;
      double pr = tr ? xsol[vidx(r, n, inc)] : adj[vidx(r, n, inc)];
      double qc = tr ? adj[vidx(c, n, inc)] : xsol[vidx(c, n, inc)];
      dA_exp[midx(cm, r, c, lda)] = -pr * qc;
    }
  memcpy(dx_exp, adj, sizeof(adj));
}

int main(void) {
  const double tol = 1e-10;
  const int ns[3] = {0, 1, 4}, incs[4] = {1, 2, -1, -2};
  for (int mode = 0; mode < 3; mode++)
    for (int iu = 0; iu < 2; iu++)
      for (int it = 0; it < 2; it++)
        for (int id = 0; id < 2; id++)
          for (int in = 0; in < 3; in++)
            for (int ii = 0; ii < 4; ii++) {
              int cm = (mode != 2), lo = iu, tr = it, unit = id;
              int n = ns[in], inc = incs[ii], lda = (n ? n : 1) + 2;
              double A[40], dA[40], dA_exp[40], x0[16], w[16], x[16], dx[16],
                  dx_exp[16];
              for (int i = 0; i < 40; i++) {
                A[i] = NAN;
                dA[i] = 55.0;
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
              expected_rev(cm, lo, tr, unit, n, A, lda, x0, inc, w, dA_exp,
                           dx_exp);
              memcpy(x, x0, sizeof(x));
              memcpy(dx, w, sizeof(dx));
              if (mode == 0)
                __enzyme_autodiff((void *)w_dtrsv, enzyme_const,
                                  lo ? (int)'L' : (int)'U', enzyme_const,
                                  tr ? (int)'T' : (int)'N', enzyme_const,
                                  unit ? (int)'U' : (int)'N', enzyme_const, n,
                                  enzyme_dup, A, dA, enzyme_const, lda,
                                  enzyme_dup, x, dx, enzyme_const, inc);
              else
                __enzyme_autodiff((void *)w_cblas, enzyme_const, cm ? 102 : 101,
                                  enzyme_const, lo ? 122 : 121, enzyme_const,
                                  tr ? 112 : 111, enzyme_const,
                                  unit ? 132 : 131, enzyme_const, n, enzyme_dup,
                                  A, dA, enzyme_const, lda, enzyme_dup, x, dx,
                                  enzyme_const, inc);
              for (int i = 0; i < 40; i++)
                APPROX_EQ(dA[i], isnan(A[i]) ? 55.0 : dA_exp[i], tol);
              for (int i = 0; i < 16; i++)
                APPROX_EQ(dx[i], (w[i] == 88.0) ? 88.0 : dx_exp[i], tol);
            }

  // Overwritten A, x, and flags with negative stride inc = -2.
  {
    int n = 4, lda = 6, inc = -2;
    char u = 'L', t = 'T', d = 'N';
    double A0[40], A[40], dA[40] = {0}, dA_exp[40], x0[16] = {0}, x[16],
                          w[16] = {0}, dx[16], dx_exp[16];
    for (int i = 0; i < 40; i++)
      A0[i] = 0.0;
    for (int r = 0; r < n; r++)
      for (int c = 0; c <= r; c++)
        A0[r + c * lda] = (r == c) ? (2.3 + 0.2 * r) : (0.2 * (r - c));
    for (int k = 0; k < n; k++) {
      x0[vidx(k, n, inc)] = 0.4 * (k + 1) - 0.5;
      w[vidx(k, n, inc)] = 0.7 - 0.25 * k;
    }
    // x[0] is overwritten after dtrsv_, so its incoming adjoint dx[0] is zeroed
    // before differentiating dtrsv_.
    w[0] = 0.0;
    expected_rev(1, 1, 1, 0, n, A0, lda, x0, inc, w, dA_exp, dx_exp);
    memcpy(A, A0, sizeof(A));
    memcpy(x, x0, sizeof(x));
    memcpy(dx, w, sizeof(dx));
    dx[0] = 999.0; // must be cleared by reverse of x[0] = -456.0
    __enzyme_autodiff((void *)w_dtrsv_ow, enzyme_const, &u, enzyme_const, &t,
                      enzyme_const, &d, enzyme_const, n, enzyme_dup, A, dA,
                      enzyme_const, lda, enzyme_dup, x, dx, enzyme_const, inc);
    for (int r = 0; r < n; r++)
      for (int c = 0; c <= r; c++)
        APPROX_EQ(dA[r + c * lda], dA_exp[r + c * lda], tol);
    for (int k = 0; k < n; k++)
      APPROX_EQ(dx[vidx(k, n, inc)], dx_exp[vidx(k, n, inc)], tol);
  }

  // Runtime activity: A == dA leaves A untouched while updating dx.
  {
    int n = 3, lda = 3, inc = 1;
    double A0[9] = {2.0, 0.0, 0.0, 0.5, 3.0, 0.0, -0.2, 0.4, 1.5};
    double A[40] = {0}, x0[16] = {0}, w[16] = {0}, x[16], dx[16], dA_exp[40],
           dx_exp[16];
    memcpy(A, A0, sizeof(A0));
    x0[0] = 1.0;
    x0[1] = -2.0;
    x0[2] = 0.5;
    w[0] = 0.3;
    w[1] = 0.7;
    w[2] = -0.4;
    expected_rev(1, 0, 0, 0, n, A, lda, x0, inc, w, dA_exp, dx_exp);
    memcpy(x, x0, sizeof(x));
    memcpy(dx, w, sizeof(dx));
    __enzyme_autodiff((void *)w_dtrsv, enzyme_runtime_activity, enzyme_const,
                      (int)'U', enzyme_const, (int)'N', enzyme_const, (int)'N',
                      enzyme_const, n, enzyme_dup, A, A, enzyme_const, lda,
                      enzyme_dup, x, dx, enzyme_const, inc);
    for (int i = 0; i < 9; i++)
      APPROX_EQ(A[i], A0[i], 0.0);
    for (int i = 0; i < n; i++)
      APPROX_EQ(dx[i], dx_exp[i], tol);
  }

  printf("ALL PASSED\n");
  return 0;
}
