// RUN: if [ %llvmver -ge 12 ]; then %clang -O0 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O1 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O3 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme -mllvm -enzyme-inline=1 | %lli - ; fi

// Forward and reverse mode of spmv (packed symmetric matrix-vector multiply):
//   y := alpha * A * x + beta * y
// Tests Fortran, CBLAS ColMajor, and CBLAS RowMajor, upper and lower storage,
// positive and negative increments, overwritten AP caching, and runtime
// activity.

#include "../test_utils.h"

extern int enzyme_runtime_activity;
void __enzyme_autodiff(void *, ...);
void __enzyme_fwddiff(void *, ...);

enum { N = 4, AP_LEN = N * (N + 1) / 2, MAXINC = 2, LEN = N * MAXINC };

static int at(int i, int n, int inc) {
  return inc >= 0 ? i * inc : (n - 1 - i) * -inc;
}
static int lower(char uplo) { return uplo == 'L' || uplo == 'l'; }

// Packed index of symmetric entry (r, c) for layout (101=RowMajor, 102=ColMajor).
static int ap_idx(int layout, char uplo, int n, int r, int c) {
  int lo = lower(uplo);
  if (layout == 101) {
    // RowMajor: upper stores row i cols i..n-1; lower stores row i cols 0..i.
    if (lo ? r < c : r > c) {
      int t = r;
      r = c;
      c = t;
    }
    if (lo)
      return r * (r + 1) / 2 + c;
    return r * n - r * (r - 1) / 2 + (c - r);
  }
  // ColMajor: upper stores col j rows 0..j; lower stores col j rows j..n-1.
  if (lo ? r < c : r > c) {
    int t = r;
    r = c;
    c = t;
  }
  if (lo)
    return c * n - c * (c - 1) / 2 + (r - c);
  return c * (c + 1) / 2 + r;
}

static void ref_spmv(int layout, char uplo, int n, double alpha,
                     const double *ap, const double *x, int incx, double beta,
                     double *y, int incy) {
  double tmp[N];
  for (int i = 0; i < n; i++) {
    tmp[i] = 0.0;
    for (int j = 0; j < n; j++)
      tmp[i] += ap[ap_idx(layout, uplo, n, i, j)] * x[at(j, n, incx)];
  }
  for (int i = 0; i < n; i++) {
    double prev = beta == 0.0 ? 0.0 : beta * y[at(i, n, incy)];
    y[at(i, n, incy)] = alpha * tmp[i] + prev;
  }
}
static void ref_spr2(int layout, char uplo, int n, double alpha,
                     const double *x, int incx, const double *y, int incy,
                     double *ap) {
  int lo = lower(uplo);
  for (int i = 0; i < n; i++)
    for (int j = 0; j < n; j++)
      if (lo ? i >= j : i <= j)
        ap[ap_idx(layout, uplo, n, i, j)] +=
            alpha * (x[at(i, n, incx)] * y[at(j, n, incy)] +
                     y[at(i, n, incy)] * x[at(j, n, incx)]);
}
static void ref_axpy(int n, double a, const double *x, int incx, double *y,
                     int incy) {
  for (int i = 0; i < n; i++)
    y[at(i, n, incy)] += a * x[at(i, n, incx)];
}
static void ref_scal(int n, double a, double *x, int incx) {
  if (n <= 0 || incx <= 0)
    return;
  for (int i = 0; i < n; i++)
    x[i * incx] *= a;
}
static void ref_copy(int n, const double *x, int incx, double *y, int incy) {
  for (int i = 0; i < n; i++)
    y[at(i, n, incy)] = x[at(i, n, incx)];
}
static double ref_dot(int n, const double *x, int incx, const double *y,
                      int incy) {
  double s = 0.0;
  for (int i = 0; i < n; i++)
    s += x[at(i, n, incx)] * y[at(i, n, incy)];
  return s;
}

__attribute__((noinline)) void dspmv_(const char *uplo, const int *n,
                                      const double *alpha, const double *ap,
                                      const double *x, const int *incx,
                                      const double *beta, double *y,
                                      const int *incy, int len) {
  if (len != 1)
    abort();
  ref_spmv(102, *uplo, *n, *alpha, ap, x, *incx, *beta, y, *incy);
}
__attribute__((noinline)) void dspr2_(const char *uplo, const int *n,
                                      const double *alpha, const double *x,
                                      const int *incx, const double *y,
                                      const int *incy, double *ap, int len) {
  if (len != 1)
    abort();
  ref_spr2(102, *uplo, *n, *alpha, x, *incx, y, *incy, ap);
}
__attribute__((noinline)) void daxpy_(const int *n, const double *a,
                                      const double *x, const int *incx,
                                      double *y, const int *incy) {
  ref_axpy(*n, *a, x, *incx, y, *incy);
}
__attribute__((noinline)) void dscal_(const int *n, const double *a, double *x,
                                      const int *incx) {
  ref_scal(*n, *a, x, *incx);
}
__attribute__((noinline)) void dcopy_(const int *n, const double *x,
                                      const int *incx, double *y,
                                      const int *incy) {
  ref_copy(*n, x, *incx, y, *incy);
}
__attribute__((noinline)) double ddot_(const int *n, const double *x,
                                       const int *incx, const double *y,
                                       const int *incy) {
  return ref_dot(*n, x, *incx, y, *incy);
}

__attribute__((noinline)) void cblas_dspmv(int layout, int uplo, int n,
                                           double alpha, const double *ap,
                                           const double *x, int incx,
                                           double beta, double *y, int incy) {
  ref_spmv(layout, uplo == 122 ? 'L' : 'U', n, alpha, ap, x, incx, beta, y,
           incy);
}
__attribute__((noinline)) void cblas_dspr2(int layout, int uplo, int n,
                                           double alpha, const double *x,
                                           int incx, const double *y, int incy,
                                           double *ap) {
  ref_spr2(layout, uplo == 122 ? 'L' : 'U', n, alpha, x, incx, y, incy, ap);
}
__attribute__((noinline)) void cblas_daxpy(int n, double a, const double *x,
                                           int incx, double *y, int incy) {
  ref_axpy(n, a, x, incx, y, incy);
}
__attribute__((noinline)) void cblas_dscal(int n, double a, double *x,
                                           int incx) {
  ref_scal(n, a, x, incx);
}
__attribute__((noinline)) void cblas_dcopy(int n, const double *x, int incx,
                                           double *y, int incy) {
  ref_copy(n, x, incx, y, incy);
}
__attribute__((noinline)) double cblas_ddot(int n, const double *x, int incx,
                                            const double *y, int incy) {
  return ref_dot(n, x, incx, y, incy);
}

enum Mode { FORTRAN_U, FORTRAN_L, CBLAS_CM_U, CBLAS_CM_L, CBLAS_RM_U, CBLAS_RM_L, NMODES };

static void call_spmv(int mode, const double *alpha, double *ap,
                      const double *x, int incx, const double *beta, double *y,
                      int incy, int overwrite_ap) {
  int n = N;
  char u;
  switch (mode) {
  case FORTRAN_U:
  case FORTRAN_L:
    u = mode == FORTRAN_U ? 'U' : 'L';
    dspmv_(&u, &n, alpha, ap, x, &incx, beta, y, &incy, 1);
    break;
  case CBLAS_CM_U:
    cblas_dspmv(102, 121, N, *alpha, ap, x, incx, *beta, y, incy);
    break;
  case CBLAS_CM_L:
    cblas_dspmv(102, 122, N, *alpha, ap, x, incx, *beta, y, incy);
    break;
  case CBLAS_RM_U:
    cblas_dspmv(101, 121, N, *alpha, ap, x, incx, *beta, y, incy);
    break;
  case CBLAS_RM_L:
    cblas_dspmv(101, 122, N, *alpha, ap, x, incx, *beta, y, incy);
    break;
  }
  if (overwrite_ap)
    for (int i = 0; i < AP_LEN; i++)
      ap[i] = -99.0;
}

typedef struct {
  double alpha, beta;
  double ap[AP_LEN];
  double x[LEN];
  double y[LEN];
} Args;
enum { NARGS = sizeof(Args) / sizeof(double) };

static void f_rev(int mode, const double *alpha, double *ap, const double *x,
                  int incx, const double *beta, double *y, int incy,
                  int overwrite_ap, double *out) {
  call_spmv(mode, alpha, ap, x, incx, beta, y, incy, overwrite_ap);
  double s = 0.0;
  for (int i = 0; i < LEN; i++)
    s += (0.5 + 0.3 * i) * y[i];
  *out = s;
}

static void f_fwd(int mode, const double *alpha, double *ap, const double *x,
                  int incx, const double *beta, double *y, int incy) {
  call_spmv(mode, alpha, ap, x, incx, beta, y, incy, 0);
}

static double eval_rev(int mode, Args a, int incx, int incy, int overwrite_ap) {
  double out = 0.0;
  f_rev(mode, &a.alpha, a.ap, a.x, incx, &a.beta, a.y, incy, overwrite_ap, &out);
  return out;
}

static void init_args(Args *a, double beta) {
  double *v = (double *)a;
  for (int i = 0; i < NARGS; i++)
    v[i] = 0.25 + 0.19 * ((i * 5) % 13) - 0.04 * i;
  a->alpha = 1.4;
  a->beta = beta;
}

static void check_reverse(int mode, double beta, int incx, int incy,
                          int overwrite_ap) {
  Args a, d;
  init_args(&a, beta);
  double *dv = (double *)&d;
  for (int i = 0; i < NARGS; i++)
    dv[i] = 0.0;

  Args p = a;
  double out = 0.0, dout = 1.0;
  __enzyme_autodiff((void *)f_rev, enzyme_const, mode, enzyme_dup, &p.alpha,
                    &d.alpha, enzyme_dup, p.ap, d.ap, enzyme_dup, p.x, d.x,
                    enzyme_const, incx, enzyme_dup, &p.beta, &d.beta,
                    enzyme_dup, p.y, d.y, enzyme_const, incy, enzyme_const,
                    overwrite_ap, enzyme_dup, &out, &dout);

  const double h = 1e-6;
  for (int i = 0; i < NARGS; i++) {
    Args ap = a, am = a;
    ((double *)&ap)[i] += h;
    ((double *)&am)[i] -= h;
    double fd = (eval_rev(mode, ap, incx, incy, overwrite_ap) -
                 eval_rev(mode, am, incx, incy, overwrite_ap)) /
                (2 * h);
    if (!(__builtin_fabs(dv[i] - fd) <= 1e-6)) {
      fprintf(stderr,
              "rev mode=%d beta=%g incx=%d incy=%d ov=%d idx=%d got=%.10g "
              "want=%.10g\n",
              mode, beta, incx, incy, overwrite_ap, i, dv[i], fd);
      abort();
    }
  }
}

static void check_forward(int mode, double beta, int incx, int incy, int mask) {
  Args a, da;
  init_args(&a, beta);
  double *dav = (double *)&da;
  for (int i = 0; i < NARGS; i++)
    dav[i] = -0.3 + 0.13 * ((i * 7) % 11);
  da.alpha = 0.6;
  da.beta = -0.45;

  // Finite difference along active directions (bits: 0=alpha, 1=ap, 2=x, 3=beta).
  const double h = 1e-6;
  Args ap = a, am = a;
  if (mask & 1) { ap.alpha += h * da.alpha; am.alpha -= h * da.alpha; }
  if (mask & 2) for (int i = 0; i < AP_LEN; i++) { ap.ap[i] += h * da.ap[i]; am.ap[i] -= h * da.ap[i]; }
  if (mask & 4) for (int i = 0; i < LEN; i++) { ap.x[i] += h * da.x[i]; am.x[i] -= h * da.x[i]; }
  if (mask & 8) { ap.beta += h * da.beta; am.beta -= h * da.beta; }
  for (int i = 0; i < LEN; i++) { ap.y[i] += h * da.y[i]; am.y[i] -= h * da.y[i]; }
  f_fwd(mode, &ap.alpha, ap.ap, ap.x, incx, &ap.beta, ap.y, incy);
  f_fwd(mode, &am.alpha, am.ap, am.x, incx, &am.beta, am.y, incy);

  Args p = a, dp = da;
  if (beta == 0.0)
    for (int i = 0; i < N; i++)
      dp.y[at(i, N, incy)] = __builtin_nan("");

  // Fortran passes alpha/beta by pointer (test pointer aliasing); CBLAS loads
  // them by value (inactive scalar tangent is 0.0).
  double zero = 0.0;
  double *inact_alpha = (mode < CBLAS_CM_U) ? &p.alpha : &zero;
  double *inact_beta = (mode < CBLAS_CM_U) ? &p.beta : &zero;

  __enzyme_fwddiff((void *)f_fwd, enzyme_runtime_activity, enzyme_const, mode,
                   enzyme_dup, &p.alpha, (mask & 1) ? &dp.alpha : inact_alpha,
                   enzyme_dup, p.ap, (mask & 2) ? dp.ap : p.ap,
                   enzyme_dup, p.x, (mask & 4) ? dp.x : p.x,
                   enzyme_const, incx,
                   enzyme_dup, &p.beta, (mask & 8) ? &dp.beta : inact_beta,
                   enzyme_dup, p.y, dp.y, enzyme_const, incy);

  for (int i = 0; i < LEN; i++) {
    double want = (ap.y[i] - am.y[i]) / (2 * h);
    if (!(__builtin_fabs(dp.y[i] - want) <= 1e-6)) {
      fprintf(stderr,
              "fwd mode=%d beta=%g incx=%d incy=%d mask=%d y[%d] got=%.10g "
              "want=%.10g\n",
              mode, beta, incx, incy, mask, i, dp.y[i], want);
      abort();
    }
  }
}

int main() {
  const double betas[] = {0.7, 0.0, 1.0};
  const int incs[] = {1, -2};
  for (int mode = 0; mode < NMODES; mode++) {
    for (int bi = 0; bi < 3; bi++) {
      for (int xi = 0; xi < 2; xi++) {
        for (int yi = 0; yi < 2; yi++) {
          check_reverse(mode, betas[bi], incs[xi], incs[yi], 0);
          check_reverse(mode, betas[bi], incs[xi], incs[yi], 1);
        }
      }
    }
    for (int bi = 0; bi < 3; bi++) {
      check_forward(mode, betas[bi], 1, -2, 0);
      check_forward(mode, betas[bi], -2, 1, 15);
      check_forward(mode, betas[bi], 2, -1, 2);
      check_forward(mode, betas[bi], -1, 2, 5);
    }
  }
  return 0;
}
