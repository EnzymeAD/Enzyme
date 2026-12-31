// clang-format off
// RUN: if [ %llvmver -ge 12 ]; then %clang -O0 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O1 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O3 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme -mllvm -enzyme-inline=1 | %lli - ; fi
// clang-format on

// Forward and reverse mode of complex gemm, gemv, and real/complex
// ger/geru/gerc across Fortran and CBLAS (ColMajor & RowMajor), all transpose
// combinations, negative increments, padded leading dimensions, and beta == 0.

#include "../blas_complex_inline.h"
#include <math.h>
#include <string.h>

void __enzyme_autodiff(void *, ...);
double __enzyme_autodiff_d(void *, ...) __asm__("__enzyme_autodiff");
void __enzyme_fwddiff(void *, ...);

static int start_idx(int n, int inc) { return inc >= 0 ? 0 : (1 - n) * inc; }

static int is_t_char(char c) { return c == 'T' || c == 't'; }
static int is_c_char(char c) { return c == 'C' || c == 'c'; }
static int is_n_char(char c) { return c == 'N' || c == 'n'; }

static char cblas_trans_char(int t) {
  if (t == 111)
    return 'N';
  if (t == 112)
    return 'T';
  return 'C';
}

static c64 mat_get_z(int layout, const c64 *A, int lda, int r, int c) {
  return layout == 101 ? A[r * lda + c] : A[c * lda + r];
}
static void mat_set_z(int layout, c64 *A, int lda, int r, int c, c64 v) {
  if (layout == 101)
    A[r * lda + c] = v;
  else
    A[c * lda + r] = v;
}
static c64 mat_op_z(int layout, char tr, const c64 *A, int lda, int r, int c) {
  if (is_n_char(tr))
    return mat_get_z(layout, A, lda, r, c);
  c64 v = mat_get_z(layout, A, lda, c, r);
  return is_c_char(tr) ? c64_conj(v) : v;
}

static c32 mat_get_c(int layout, const c32 *A, int lda, int r, int c) {
  return layout == 101 ? A[r * lda + c] : A[c * lda + r];
}
static void mat_set_c(int layout, c32 *A, int lda, int r, int c, c32 v) {
  if (layout == 101)
    A[r * lda + c] = v;
  else
    A[c * lda + r] = v;
}
static c32 mat_op_c(int layout, char tr, const c32 *A, int lda, int r, int c) {
  if (is_n_char(tr))
    return mat_get_c(layout, A, lda, r, c);
  c32 v = mat_get_c(layout, A, lda, c, r);
  return is_c_char(tr) ? c32_conj(v) : v;
}

// Reference Level-2/3 BLAS implementations (Level-1 comes from
// blas_complex_inline.h).
__attribute__((noinline)) void cblas_dgemv(int layout, int trans, int m, int n,
                                           double alpha, const double *A,
                                           int lda, const double *x, int incx,
                                           double beta, double *y, int incy) {
  char tr = cblas_trans_char(trans);
  int leny = is_n_char(tr) ? m : n;
  int lenx = is_n_char(tr) ? n : m;
  int ix = start_idx(lenx, incx), iy = start_idx(leny, incy);
  for (int i = 0; i < leny; ++i) {
    double sum = 0.0;
    for (int j = 0; j < lenx; ++j) {
      int r = is_n_char(tr) ? i : j;
      int c = is_n_char(tr) ? j : i;
      double aij = layout == 101 ? A[r * lda + c] : A[c * lda + r];
      sum += aij * x[ix + j * incx];
    }
    double yi = (beta == 0.0) ? 0.0 : beta * y[iy + i * incy];
    y[iy + i * incy] = alpha * sum + yi;
  }
}

__attribute__((noinline)) void
dgemv_(const char *trans, const int *m, const int *n, const double *alpha,
       const double *A, const int *lda, const double *x, const int *incx,
       const double *beta, double *y, const int *incy, long tr_len) {
  (void)tr_len;
  int ct = is_n_char(*trans) ? 111 : (is_t_char(*trans) ? 112 : 113);
  cblas_dgemv(102, ct, *m, *n, *alpha, A, *lda, x, *incx, *beta, y, *incy);
}

__attribute__((noinline)) void cblas_dger(int layout, int m, int n,
                                          double alpha, const double *x,
                                          int incx, const double *y, int incy,
                                          double *A, int lda) {
  int ix = start_idx(m, incx), iy = start_idx(n, incy);
  for (int i = 0; i < m; ++i)
    for (int j = 0; j < n; ++j) {
      double add = alpha * x[ix + i * incx] * y[iy + j * incy];
      if (layout == 101)
        A[i * lda + j] += add;
      else
        A[j * lda + i] += add;
    }
}

__attribute__((noinline)) void dger_(const int *m, const int *n,
                                     const double *alpha, const double *x,
                                     const int *incx, const double *y,
                                     const int *incy, double *A,
                                     const int *lda) {
  cblas_dger(102, *m, *n, *alpha, x, *incx, y, *incy, A, *lda);
}

__attribute__((noinline)) void cblas_zgeru(int layout, int m, int n,
                                           const void *alpha, const void *x,
                                           int incx, const void *y, int incy,
                                           void *A, int lda) {
  c64 a = *(const c64 *)alpha;
  const c64 *xv = (const c64 *)x;
  const c64 *yv = (const c64 *)y;
  c64 *Av = (c64 *)A;
  int ix = start_idx(m, incx), iy = start_idx(n, incy);
  for (int i = 0; i < m; ++i)
    for (int j = 0; j < n; ++j) {
      c64 cur = mat_get_z(layout, Av, lda, i, j);
      c64 add = c64_mul(a, c64_mul(xv[ix + i * incx], yv[iy + j * incy]));
      mat_set_z(layout, Av, lda, i, j, c64_add(cur, add));
    }
}

__attribute__((noinline)) void zgeru_(const int *m, const int *n,
                                      const c64 *alpha, const c64 *x,
                                      const int *incx, const c64 *y,
                                      const int *incy, c64 *A, const int *lda) {
  cblas_zgeru(102, *m, *n, alpha, x, *incx, y, *incy, A, *lda);
}

__attribute__((noinline)) void cblas_cgeru(int layout, int m, int n,
                                           const void *alpha, const void *x,
                                           int incx, const void *y, int incy,
                                           void *A, int lda) {
  c32 a = *(const c32 *)alpha;
  const c32 *xv = (const c32 *)x;
  const c32 *yv = (const c32 *)y;
  c32 *Av = (c32 *)A;
  int ix = start_idx(m, incx), iy = start_idx(n, incy);
  for (int i = 0; i < m; ++i)
    for (int j = 0; j < n; ++j) {
      c32 cur = mat_get_c(layout, Av, lda, i, j);
      c32 add = c32_mul(a, c32_mul(xv[ix + i * incx], yv[iy + j * incy]));
      mat_set_c(layout, Av, lda, i, j, c32_add(cur, add));
    }
}

__attribute__((noinline)) void cblas_zgerc(int layout, int m, int n,
                                           const void *alpha, const void *x,
                                           int incx, const void *y, int incy,
                                           void *A, int lda) {
  c64 a = *(const c64 *)alpha;
  const c64 *xv = (const c64 *)x;
  const c64 *yv = (const c64 *)y;
  c64 *Av = (c64 *)A;
  int ix = start_idx(m, incx), iy = start_idx(n, incy);
  for (int i = 0; i < m; ++i)
    for (int j = 0; j < n; ++j) {
      c64 cur = mat_get_z(layout, Av, lda, i, j);
      c64 add =
          c64_mul(a, c64_mul(xv[ix + i * incx], c64_conj(yv[iy + j * incy])));
      mat_set_z(layout, Av, lda, i, j, c64_add(cur, add));
    }
}

__attribute__((noinline)) void zgerc_(const int *m, const int *n,
                                      const c64 *alpha, const c64 *x,
                                      const int *incx, const c64 *y,
                                      const int *incy, c64 *A, const int *lda) {
  cblas_zgerc(102, *m, *n, alpha, x, *incx, y, *incy, A, *lda);
}

__attribute__((noinline)) void cblas_cgerc(int layout, int m, int n,
                                           const void *alpha, const void *x,
                                           int incx, const void *y, int incy,
                                           void *A, int lda) {
  c32 a = *(const c32 *)alpha;
  const c32 *xv = (const c32 *)x;
  const c32 *yv = (const c32 *)y;
  c32 *Av = (c32 *)A;
  int ix = start_idx(m, incx), iy = start_idx(n, incy);
  for (int i = 0; i < m; ++i)
    for (int j = 0; j < n; ++j) {
      c32 cur = mat_get_c(layout, Av, lda, i, j);
      c32 add =
          c32_mul(a, c32_mul(xv[ix + i * incx], c32_conj(yv[iy + j * incy])));
      mat_set_c(layout, Av, lda, i, j, c32_add(cur, add));
    }
}

__attribute__((noinline)) void cblas_zgemv(int layout, int trans, int m, int n,
                                           const void *alpha, const void *A,
                                           int lda, const void *x, int incx,
                                           const void *beta, void *y,
                                           int incy) {
  char tr = cblas_trans_char(trans);
  c64 a = *(const c64 *)alpha;
  c64 b = *(const c64 *)beta;
  const c64 *Av = (const c64 *)A;
  const c64 *xv = (const c64 *)x;
  c64 *yv = (c64 *)y;
  int leny = is_n_char(tr) ? m : n;
  int lenx = is_n_char(tr) ? n : m;
  int ix = start_idx(lenx, incx), iy = start_idx(leny, incy);
  for (int i = 0; i < leny; ++i) {
    c64 sum = {0.0, 0.0};
    for (int j = 0; j < lenx; ++j)
      sum = c64_add(
          sum, c64_mul(mat_op_z(layout, tr, Av, lda, i, j), xv[ix + j * incx]));
    c64 yi = (b.re == 0.0 && b.im == 0.0) ? (c64){0.0, 0.0}
                                          : c64_mul(b, yv[iy + i * incy]);
    yv[iy + i * incy] = c64_add(c64_mul(a, sum), yi);
  }
}

__attribute__((noinline)) void
zgemv_(const char *trans, const int *m, const int *n, const c64 *alpha,
       const c64 *A, const int *lda, const c64 *x, const int *incx,
       const c64 *beta, c64 *y, const int *incy, long tr_len) {
  (void)tr_len;
  int ct = is_n_char(*trans) ? 111 : (is_t_char(*trans) ? 112 : 113);
  cblas_zgemv(102, ct, *m, *n, alpha, A, *lda, x, *incx, beta, y, *incy);
}

__attribute__((noinline)) void cblas_cgemv(int layout, int trans, int m, int n,
                                           const void *alpha, const void *A,
                                           int lda, const void *x, int incx,
                                           const void *beta, void *y,
                                           int incy) {
  char tr = cblas_trans_char(trans);
  c32 a = *(const c32 *)alpha;
  c32 b = *(const c32 *)beta;
  const c32 *Av = (const c32 *)A;
  const c32 *xv = (const c32 *)x;
  c32 *yv = (c32 *)y;
  int leny = is_n_char(tr) ? m : n;
  int lenx = is_n_char(tr) ? n : m;
  int ix = start_idx(lenx, incx), iy = start_idx(leny, incy);
  for (int i = 0; i < leny; ++i) {
    c32 sum = {0.0f, 0.0f};
    for (int j = 0; j < lenx; ++j)
      sum = c32_add(
          sum, c32_mul(mat_op_c(layout, tr, Av, lda, i, j), xv[ix + j * incx]));
    c32 yi = (b.re == 0.0f && b.im == 0.0f) ? (c32){0.0f, 0.0f}
                                            : c32_mul(b, yv[iy + i * incy]);
    yv[iy + i * incy] = c32_add(c32_mul(a, sum), yi);
  }
}

__attribute__((noinline)) void cblas_zgemm(int layout, int transa, int transb,
                                           int m, int n, int k,
                                           const void *alpha, const void *A,
                                           int lda, const void *B, int ldb,
                                           const void *beta, void *C, int ldc) {
  char ta = cblas_trans_char(transa);
  char tb = cblas_trans_char(transb);
  c64 a = *(const c64 *)alpha;
  c64 b = *(const c64 *)beta;
  const c64 *Av = (const c64 *)A;
  const c64 *Bv = (const c64 *)B;
  c64 *Cv = (c64 *)C;
  for (int i = 0; i < m; ++i)
    for (int j = 0; j < n; ++j) {
      c64 sum = {0.0, 0.0};
      for (int p = 0; p < k; ++p)
        sum = c64_add(sum, c64_mul(mat_op_z(layout, ta, Av, lda, i, p),
                                   mat_op_z(layout, tb, Bv, ldb, p, j)));
      c64 cij = (b.re == 0.0 && b.im == 0.0)
                    ? (c64){0.0, 0.0}
                    : c64_mul(b, mat_get_z(layout, Cv, ldc, i, j));
      mat_set_z(layout, Cv, ldc, i, j, c64_add(c64_mul(a, sum), cij));
    }
}

__attribute__((noinline)) void
zgemm_(const char *ta, const char *tb, const int *m, const int *n, const int *k,
       const c64 *alpha, const c64 *A, const int *lda, const c64 *B,
       const int *ldb, const c64 *beta, c64 *C, const int *ldc, long ta_len,
       long tb_len) {
  (void)ta_len;
  (void)tb_len;
  int cta = is_n_char(*ta) ? 111 : (is_t_char(*ta) ? 112 : 113);
  int ctb = is_n_char(*tb) ? 111 : (is_t_char(*tb) ? 112 : 113);
  cblas_zgemm(102, cta, ctb, *m, *n, *k, alpha, A, *lda, B, *ldb, beta, C,
              *ldc);
}

__attribute__((noinline)) void cblas_cgemm(int layout, int transa, int transb,
                                           int m, int n, int k,
                                           const void *alpha, const void *A,
                                           int lda, const void *B, int ldb,
                                           const void *beta, void *C, int ldc) {
  char ta = cblas_trans_char(transa);
  char tb = cblas_trans_char(transb);
  c32 a = *(const c32 *)alpha;
  c32 b = *(const c32 *)beta;
  const c32 *Av = (const c32 *)A;
  const c32 *Bv = (const c32 *)B;
  c32 *Cv = (c32 *)C;
  for (int i = 0; i < m; ++i)
    for (int j = 0; j < n; ++j) {
      c32 sum = {0.0f, 0.0f};
      for (int p = 0; p < k; ++p)
        sum = c32_add(sum, c32_mul(mat_op_c(layout, ta, Av, lda, i, p),
                                   mat_op_c(layout, tb, Bv, ldb, p, j)));
      c32 cij = (b.re == 0.0f && b.im == 0.0f)
                    ? (c32){0.0f, 0.0f}
                    : c32_mul(b, mat_get_c(layout, Cv, ldc, i, j));
      mat_set_c(layout, Cv, ldc, i, j, c32_add(c32_mul(a, sum), cij));
    }
}

// Differentiated wrappers.
static void f_zgemm_f(int ta, int tb, int m, int n, int k, const c64 *alpha,
                      const c64 *A, int lda, const c64 *B, int ldb,
                      const c64 *beta, c64 *C, int ldc) {
  char cta = (char)ta, ctb = (char)tb;
  zgemm_(&cta, &ctb, &m, &n, &k, alpha, A, &lda, B, &ldb, beta, C, &ldc, 1, 1);
}

static void f_zgemm_c(int layout, int ta, int tb, int m, int n, int k,
                      const c64 *alpha, const c64 *A, int lda, const c64 *B,
                      int ldb, const c64 *beta, c64 *C, int ldc) {
  cblas_zgemm(layout, ta, tb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

static void f_zgemm_over(int ta, int tb, int m, int n, int k, const c64 *alpha,
                         c64 *A, int lda, c64 *B, int ldb, const c64 *beta,
                         c64 *C, int ldc) {
  char cta = (char)ta, ctb = (char)tb;
  zgemm_(&cta, &ctb, &m, &n, &k, alpha, A, &lda, B, &ldb, beta, C, &ldc, 1, 1);
  // Clobber A[0] and B[0] to exercise complex matrix caching.
  A[0] = (c64){99.0, -77.0};
  B[0] = (c64){-55.0, 44.0};
}

static void f_zgemm_c_over(int layout, int ta, int tb, int m, int n, int k,
                           const c64 *alpha, c64 *A, int lda, c64 *B, int ldb,
                           const c64 *beta, c64 *C, int ldc) {
  cblas_zgemm(layout, ta, tb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
  // Clobber A[0] and B[0] to exercise CBLAS (including RowMajor) matrix
  // caching.
  A[0] = (c64){99.0, -77.0};
  B[0] = (c64){-55.0, 44.0};
}

static void f_cgemm_c(int layout, int ta, int tb, int m, int n, int k,
                      const c32 *alpha, const c32 *A, int lda, const c32 *B,
                      int ldb, const c32 *beta, c32 *C, int ldc) {
  cblas_cgemm(layout, ta, tb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

static void f_zgemv_f(int tr, int m, int n, const c64 *alpha, const c64 *A,
                      int lda, const c64 *x, int incx, const c64 *beta, c64 *y,
                      int incy) {
  char ctr = (char)tr;
  zgemv_(&ctr, &m, &n, alpha, A, &lda, x, &incx, beta, y, &incy, 1);
}

static void f_zgemv_c(int layout, int tr, int m, int n, const c64 *alpha,
                      const c64 *A, int lda, const c64 *x, int incx,
                      const c64 *beta, c64 *y, int incy) {
  cblas_zgemv(layout, tr, m, n, alpha, A, lda, x, incx, beta, y, incy);
}

static void f_cgemv_c(int layout, int tr, int m, int n, const c32 *alpha,
                      const c32 *A, int lda, const c32 *x, int incx,
                      const c32 *beta, c32 *y, int incy) {
  cblas_cgemv(layout, tr, m, n, alpha, A, lda, x, incx, beta, y, incy);
}

static void f_dger_c(int layout, int m, int n, double alpha, const double *x,
                     int incx, const double *y, int incy, double *A, int lda) {
  cblas_dger(layout, m, n, alpha, x, incx, y, incy, A, lda);
}

static void f_zgeru_f(int m, int n, const c64 *alpha, const c64 *x, int incx,
                      const c64 *y, int incy, c64 *A, int lda) {
  zgeru_(&m, &n, alpha, x, &incx, y, &incy, A, &lda);
}

static void f_zgeru_c(int layout, int m, int n, const c64 *alpha, const c64 *x,
                      int incx, const c64 *y, int incy, c64 *A, int lda) {
  cblas_zgeru(layout, m, n, alpha, x, incx, y, incy, A, lda);
}

static void f_zgerc_f(int m, int n, const c64 *alpha, const c64 *x, int incx,
                      const c64 *y, int incy, c64 *A, int lda) {
  zgerc_(&m, &n, alpha, x, &incx, y, &incy, A, &lda);
}

static void f_zgerc_c(int layout, int m, int n, const c64 *alpha, const c64 *x,
                      int incx, const c64 *y, int incy, c64 *A, int lda) {
  cblas_zgerc(layout, m, n, alpha, x, incx, y, incy, A, lda);
}

static void f_cgeru_c(int layout, int m, int n, const c32 *alpha, const c32 *x,
                      int incx, const c32 *y, int incy, c32 *A, int lda) {
  cblas_cgeru(layout, m, n, alpha, x, incx, y, incy, A, lda);
}

static void f_cgerc_c(int layout, int m, int n, const c32 *alpha, const c32 *x,
                      int incx, const c32 *y, int incy, c32 *A, int lda) {
  cblas_cgerc(layout, m, n, alpha, x, incx, y, incy, A, lda);
}

// Helpers to fill deterministic non-trivial complex data and compute
// real inner products <U, V>_R = sum (U.re*V.re + U.im*V.im).
static void fill_z(c64 *buf, int n, int seed) {
  for (int i = 0; i < n; ++i) {
    buf[i].re = 0.37 * ((i * 7 + seed * 3) % 11 - 5) + 0.13;
    buf[i].im = -0.29 * ((i * 5 + seed * 11) % 9 - 4) + 0.19;
  }
}

static void fill_c(c32 *buf, int n, int seed) {
  for (int i = 0; i < n; ++i) {
    buf[i].re = 0.37f * ((i * 7 + seed * 3) % 11 - 5) + 0.13f;
    buf[i].im = -0.29f * ((i * 5 + seed * 11) % 9 - 4) + 0.19f;
  }
}

static double real_inner_z(const c64 *a, const c64 *b, int n) {
  double s = 0.0;
  for (int i = 0; i < n; ++i)
    s += a[i].re * b[i].re + a[i].im * b[i].im;
  return s;
}

static double real_inner_c(const c32 *a, const c32 *b, int n) {
  double s = 0.0;
  for (int i = 0; i < n; ++i)
    s += (double)a[i].re * b[i].re + (double)a[i].im * b[i].im;
  return s;
}

// Rows of padding in the leading dimensions of the gemm matrices. With none,
// the matrices are contiguous, which conjugating a shadow in place treats
// separately.
static int gemm_ld_pad = 1;

static void test_gemm_case(int is_fortran, int layout, int ta, int tb,
                           int beta_zero, int clobber) {
  const int m = 3, n = 4, k = 2;
  const int a_rows = (ta == 111) ? m : k;
  const int a_cols = (ta == 111) ? k : m;
  const int b_rows = (tb == 111) ? k : n;
  const int b_cols = (tb == 111) ? n : k;
  const int lda = (layout == 101 ? a_cols : a_rows) + 2 * gemm_ld_pad;
  const int ldb = (layout == 101 ? b_cols : b_rows) + 1 * gemm_ld_pad;
  const int ldc = (layout == 101 ? n : m) + 2 * gemm_ld_pad;
  const int a_sz = lda * (layout == 101 ? a_rows : a_cols);
  const int b_sz = ldb * (layout == 101 ? b_rows : b_cols);
  const int c_sz = ldc * (layout == 101 ? m : n);

  c64 alpha = {1.3, -0.7};
  c64 beta = beta_zero ? (c64){0.0, 0.0} : (c64){-0.4, 0.9};
  c64 A0[64], B0[64], C0[64], A[64], B[64], C[64];
  c64 dA[64], dB[64], dC[64], dC_seed[64];
  c64 tA[64], tB[64], tC[64], tC_out[64];
  c64 dalpha = {0.2, -0.1}, dbeta = {-0.3, 0.5};
  c64 dalpha0 = dalpha, dbeta0 = dbeta;
  c64 talpha = {0.6, -0.4}, tbeta = {0.3, 0.8};

  fill_z(A0, a_sz, 1 + ta);
  fill_z(B0, b_sz, 3 + tb);
  fill_z(C0, c_sz, 5 + layout);
  fill_z(dA, a_sz, 7);
  fill_z(dB, b_sz, 9);
  fill_z(dC_seed, c_sz, 11);
  fill_z(tA, a_sz, 13);
  fill_z(tB, b_sz, 15);
  fill_z(tC, c_sz, 17);
  if (beta_zero) {
    for (int i = 0; i < c_sz; ++i)
      C0[i] = (c64){NAN, NAN};
  }
  if (clobber) {
    // Clobbering A[0] and B[0] with constants zeroes dA[0] and dB[0] before
    // the zgemm adjoint runs; zero dA0/dB0 so dA/dB hold pure zgemm adjoints.
    memset(dA, 0, sizeof(dA));
    memset(dB, 0, sizeof(dB));
  }
  c64 dA0[64], dB0[64];
  memcpy(dA0, dA, sizeof(dA));
  memcpy(dB0, dB, sizeof(dB));
  memcpy(A, A0, sizeof(A));
  memcpy(B, B0, sizeof(B));
  memcpy(C, C0, sizeof(C));
  memcpy(dC, dC_seed, sizeof(dC));
  // Zero padding in dC_seed so reverse-mode dot product only checks active
  // entries of C.
  memset(dC_seed, 0, sizeof(dC_seed));
  for (int i = 0; i < m; ++i)
    for (int j = 0; j < n; ++j)
      mat_set_z(layout, dC_seed, ldc, i, j, mat_get_z(layout, dC, ldc, i, j));
  memcpy(dC, dC_seed, sizeof(dC));

  int cta = (int)cblas_trans_char(ta);
  int ctb = (int)cblas_trans_char(tb);

  if (clobber && is_fortran) {
    __enzyme_autodiff((void *)f_zgemm_over, enzyme_const, cta, enzyme_const,
                      ctb, enzyme_const, m, enzyme_const, n, enzyme_const, k,
                      enzyme_dup, &alpha, &dalpha, enzyme_dup, A, dA,
                      enzyme_const, lda, enzyme_dup, B, dB, enzyme_const, ldb,
                      enzyme_dup, &beta, &dbeta, enzyme_dup, C, dC,
                      enzyme_const, ldc);
  } else if (clobber) {
    __enzyme_autodiff((void *)f_zgemm_c_over, enzyme_const, layout,
                      enzyme_const, ta, enzyme_const, tb, enzyme_const, m,
                      enzyme_const, n, enzyme_const, k, enzyme_dup, &alpha,
                      &dalpha, enzyme_dup, A, dA, enzyme_const, lda, enzyme_dup,
                      B, dB, enzyme_const, ldb, enzyme_dup, &beta, &dbeta,
                      enzyme_dup, C, dC, enzyme_const, ldc);
  } else if (is_fortran) {
    __enzyme_autodiff(
        (void *)f_zgemm_f, enzyme_const, cta, enzyme_const, ctb, enzyme_const,
        m, enzyme_const, n, enzyme_const, k, enzyme_dup, &alpha, &dalpha,
        enzyme_dup, A, dA, enzyme_const, lda, enzyme_dup, B, dB, enzyme_const,
        ldb, enzyme_dup, &beta, &dbeta, enzyme_dup, C, dC, enzyme_const, ldc);
  } else {
    __enzyme_autodiff((void *)f_zgemm_c, enzyme_const, layout, enzyme_const, ta,
                      enzyme_const, tb, enzyme_const, m, enzyme_const, n,
                      enzyme_const, k, enzyme_dup, &alpha, &dalpha, enzyme_dup,
                      A, dA, enzyme_const, lda, enzyme_dup, B, dB, enzyme_const,
                      ldb, enzyme_dup, &beta, &dbeta, enzyme_dup, C, dC,
                      enzyme_const, ldc);
  }

  // Verify adjoint identity <dC_seed, J*t> == <d_in - d_in0, t_in> via forward
  // mode (and finite differences for beta != 0).
  c64 C_fwd[64], A_fwd[64], B_fwd[64];
  memcpy(A_fwd, A0, sizeof(A_fwd));
  memcpy(B_fwd, B0, sizeof(B_fwd));
  memcpy(C_fwd, C0, sizeof(C_fwd));
  memcpy(tC_out, tC, sizeof(tC_out));
  if (beta_zero) {
    // Pass beta as const (tbeta = 0) so beta == 0 avoids reading NaN C0 in
    // both forward and reverse mode, and verify tC_out, dA, dB, dalpha, dC.
    tbeta = (c64){0.0, 0.0};
    for (int i = 0; i < c_sz; ++i)
      tC_out[i] = (c64){NAN, NAN};
    if (is_fortran) {
      __enzyme_fwddiff((void *)f_zgemm_f, enzyme_const, cta, enzyme_const, ctb,
                       enzyme_const, m, enzyme_const, n, enzyme_const, k,
                       enzyme_dup, &alpha, &talpha, enzyme_dup, A_fwd, tA,
                       enzyme_const, lda, enzyme_dup, B_fwd, tB, enzyme_const,
                       ldb, enzyme_const, &beta, enzyme_dup, C_fwd, tC_out,
                       enzyme_const, ldc);
    } else {
      __enzyme_fwddiff((void *)f_zgemm_c, enzyme_const, layout, enzyme_const,
                       ta, enzyme_const, tb, enzyme_const, m, enzyme_const, n,
                       enzyme_const, k, enzyme_dup, &alpha, &talpha, enzyme_dup,
                       A_fwd, tA, enzyme_const, lda, enzyme_dup, B_fwd, tB,
                       enzyme_const, ldb, enzyme_const, &beta, enzyme_dup,
                       C_fwd, tC_out, enzyme_const, ldc);
    }
  } else if (is_fortran) {
    __enzyme_fwddiff((void *)f_zgemm_f, enzyme_const, cta, enzyme_const, ctb,
                     enzyme_const, m, enzyme_const, n, enzyme_const, k,
                     enzyme_dup, &alpha, &talpha, enzyme_dup, A_fwd, tA,
                     enzyme_const, lda, enzyme_dup, B_fwd, tB, enzyme_const,
                     ldb, enzyme_dup, &beta, &tbeta, enzyme_dup, C_fwd, tC_out,
                     enzyme_const, ldc);
  } else {
    __enzyme_fwddiff((void *)f_zgemm_c, enzyme_const, layout, enzyme_const, ta,
                     enzyme_const, tb, enzyme_const, m, enzyme_const, n,
                     enzyme_const, k, enzyme_dup, &alpha, &talpha, enzyme_dup,
                     A_fwd, tA, enzyme_const, lda, enzyme_dup, B_fwd, tB,
                     enzyme_const, ldb, enzyme_dup, &beta, &tbeta, enzyme_dup,
                     C_fwd, tC_out, enzyme_const, ldc);
  }

  // Forward vs finite difference (for beta == 0, set C0 = 0 in FD since beta*C
  // is ignored).
  double eps = 1e-6;
  c64 Ap[64], Bp[64], Cp[64], Am[64], Bm[64], Cm[64];
  for (int i = 0; i < a_sz; ++i) {
    Ap[i] = (c64){A0[i].re + eps * tA[i].re, A0[i].im + eps * tA[i].im};
    Am[i] = (c64){A0[i].re - eps * tA[i].re, A0[i].im - eps * tA[i].im};
  }
  for (int i = 0; i < b_sz; ++i) {
    Bp[i] = (c64){B0[i].re + eps * tB[i].re, B0[i].im + eps * tB[i].im};
    Bm[i] = (c64){B0[i].re - eps * tB[i].re, B0[i].im - eps * tB[i].im};
  }
  for (int i = 0; i < c_sz; ++i) {
    c64 base = beta_zero ? (c64){0.0, 0.0} : C0[i];
    c64 tc_i = beta_zero ? (c64){0.0, 0.0} : tC[i];
    Cp[i] = (c64){base.re + eps * tc_i.re, base.im + eps * tc_i.im};
    Cm[i] = (c64){base.re - eps * tc_i.re, base.im - eps * tc_i.im};
  }
  c64 alp = {alpha.re + eps * talpha.re, alpha.im + eps * talpha.im};
  c64 alm = {alpha.re - eps * talpha.re, alpha.im - eps * talpha.im};
  c64 bep = {beta.re + eps * tbeta.re, beta.im + eps * tbeta.im};
  c64 bem = {beta.re - eps * tbeta.re, beta.im - eps * tbeta.im};
  cblas_zgemm(layout, ta, tb, m, n, k, &alp, Ap, lda, Bp, ldb, &bep, Cp, ldc);
  cblas_zgemm(layout, ta, tb, m, n, k, &alm, Am, lda, Bm, ldb, &bem, Cm, ldc);

  for (int i = 0; i < m; ++i)
    for (int j = 0; j < n; ++j) {
      c64 fd = {(mat_get_z(layout, Cp, ldc, i, j).re -
                 mat_get_z(layout, Cm, ldc, i, j).re) /
                    (2 * eps),
                (mat_get_z(layout, Cp, ldc, i, j).im -
                 mat_get_z(layout, Cm, ldc, i, j).im) /
                    (2 * eps)};
      c64 got = mat_get_z(layout, tC_out, ldc, i, j);
      APPROX_EQ(got.re, fd.re, 1e-6);
      APPROX_EQ(got.im, fd.im, 1e-6);
    }

  // Check adjoint dot-product identity (for beta == 0, tbeta == 0 and dC == 0
  // so only dalpha, dA, dB participate, and verify dC is zeroed without NaNs).
  double lhs = 0.0;
  for (int i = 0; i < m; ++i)
    for (int j = 0; j < n; ++j) {
      c64 ds = mat_get_z(layout, dC_seed, ldc, i, j);
      c64 tc = mat_get_z(layout, tC_out, ldc, i, j);
      lhs += ds.re * tc.re + ds.im * tc.im;
    }
  double rhs = (dalpha.re - dalpha0.re) * talpha.re +
               (dalpha.im - dalpha0.im) * talpha.im;
  if (!beta_zero) {
    rhs += (dbeta.re - dbeta0.re) * tbeta.re +
           (dbeta.im - dbeta0.im) * tbeta.im + real_inner_z(dC, tC, c_sz);
  } else {
    for (int i = 0; i < m; ++i)
      for (int j = 0; j < n; ++j) {
        c64 dc_ij = mat_get_z(layout, dC, ldc, i, j);
        APPROX_EQ(dc_ij.re, 0.0, 1e-12);
        APPROX_EQ(dc_ij.im, 0.0, 1e-12);
      }
  }
  for (int i = 0; i < a_sz; ++i)
    rhs +=
        (dA[i].re - dA0[i].re) * tA[i].re + (dA[i].im - dA0[i].im) * tA[i].im;
  for (int i = 0; i < b_sz; ++i)
    rhs +=
        (dB[i].re - dB0[i].re) * tB[i].re + (dB[i].im - dB0[i].im) * tB[i].im;
  APPROX_EQ(lhs, rhs, 1e-8);
}

static void test_cgemm_case(int layout, int ta, int tb) {
  const int m = 3, n = 4, k = 2;
  const int a_rows = (ta == 111) ? m : k;
  const int a_cols = (ta == 111) ? k : m;
  const int b_rows = (tb == 111) ? k : n;
  const int b_cols = (tb == 111) ? n : k;
  const int lda = (layout == 101 ? a_cols : a_rows) + 1;
  const int ldb = (layout == 101 ? b_cols : b_rows) + 1;
  const int ldc = (layout == 101 ? n : m) + 1;
  const int a_sz = lda * (layout == 101 ? a_rows : a_cols);
  const int b_sz = ldb * (layout == 101 ? b_rows : b_cols);
  const int c_sz = ldc * (layout == 101 ? m : n);

  c32 alpha = {1.1f, -0.6f}, beta = {-0.5f, 0.8f};
  c32 A[64], B[64], C[64], C_fwd[64], dA[64], dB[64], dC[64], dC_seed[64];
  c32 tA[64], tB[64], tC[64], tC_out[64];
  c32 dalpha = {0.0f, 0.0f}, dbeta = {0.0f, 0.0f};
  c32 talpha = {0.5f, -0.3f}, tbeta = {0.2f, 0.7f};

  fill_c(A, a_sz, 2 + ta);
  fill_c(B, b_sz, 4 + tb);
  fill_c(C, c_sz, 6 + layout);
  memcpy(C_fwd, C, sizeof(C));
  memset(dA, 0, sizeof(dA));
  memset(dB, 0, sizeof(dB));
  fill_c(tA, a_sz, 10);
  fill_c(tB, b_sz, 12);
  fill_c(tC, c_sz, 14);
  memcpy(tC_out, tC, sizeof(tC));
  memset(dC_seed, 0, sizeof(dC_seed));
  c32 tmp_seed[64];
  fill_c(tmp_seed, c_sz, 8);
  for (int i = 0; i < m; ++i)
    for (int j = 0; j < n; ++j)
      mat_set_c(layout, dC_seed, ldc, i, j,
                mat_get_c(layout, tmp_seed, ldc, i, j));
  memcpy(dC, dC_seed, sizeof(dC));

  __enzyme_autodiff((void *)f_cgemm_c, enzyme_const, layout, enzyme_const, ta,
                    enzyme_const, tb, enzyme_const, m, enzyme_const, n,
                    enzyme_const, k, enzyme_dup, &alpha, &dalpha, enzyme_dup, A,
                    dA, enzyme_const, lda, enzyme_dup, B, dB, enzyme_const, ldb,
                    enzyme_dup, &beta, &dbeta, enzyme_dup, C, dC, enzyme_const,
                    ldc);
  __enzyme_fwddiff((void *)f_cgemm_c, enzyme_const, layout, enzyme_const, ta,
                   enzyme_const, tb, enzyme_const, m, enzyme_const, n,
                   enzyme_const, k, enzyme_dup, &alpha, &talpha, enzyme_dup, A,
                   tA, enzyme_const, lda, enzyme_dup, B, tB, enzyme_const, ldb,
                   enzyme_dup, &beta, &tbeta, enzyme_dup, C_fwd, tC_out,
                   enzyme_const, ldc);

  double lhs = real_inner_c(dC_seed, tC_out, c_sz);
  double rhs = (double)dalpha.re * talpha.re + (double)dalpha.im * talpha.im +
               (double)dbeta.re * tbeta.re + (double)dbeta.im * tbeta.im +
               real_inner_c(dA, tA, a_sz) + real_inner_c(dB, tB, b_sz) +
               real_inner_c(dC, tC, c_sz);
  APPROX_EQ(lhs, rhs, 1e-4);
}

static void test_gemv_case(int is_fortran, int layout, int tr, int incx,
                           int incy, int beta_zero) {
  const int m = 3, n = 4;
  const int lda = (layout == 101 ? n : m) + 2;
  const int a_sz = lda * (layout == 101 ? m : n);
  const int lenx = (tr == 111) ? n : m;
  const int leny = (tr == 111) ? m : n;
  const int ax = (incx < 0 ? -incx : incx);
  const int ay = (incy < 0 ? -incy : incy);
  const int x_sz = 1 + (lenx - 1) * ax;
  const int y_sz = 1 + (leny - 1) * ay;

  c64 alpha = {0.8, -1.2};
  c64 beta = beta_zero ? (c64){0.0, 0.0} : (c64){-0.5, 0.7};
  c64 A[64], x[32], y0[32], y[32], y_fwd[32];
  c64 dA[64], dA0[64], dx[32], dx0[32], dy[32], dy_seed[32];
  c64 tA[64], tx[32], ty[32], ty_out[32];
  c64 dalpha = {0.1, 0.2}, dbeta = {-0.2, 0.3};
  c64 dalpha0 = dalpha, dbeta0 = dbeta;
  c64 talpha = {-0.7, 0.4}, tbeta = {0.5, -0.6};

  fill_z(A, a_sz, 2 + tr);
  fill_z(x, x_sz, 4 + tr);
  fill_z(y0, y_sz, 6 + layout);
  fill_z(dA, a_sz, 8);
  fill_z(dx, x_sz, 10);
  fill_z(tA, a_sz, 12);
  fill_z(tx, x_sz, 14);
  fill_z(ty, y_sz, 16);
  if (beta_zero) {
    for (int i = 0; i < y_sz; ++i)
      y0[i] = (c64){NAN, NAN};
  }
  memcpy(dA0, dA, sizeof(dA));
  memcpy(dx0, dx, sizeof(dx));
  memcpy(y, y0, sizeof(y));
  memcpy(y_fwd, y0, sizeof(y_fwd));
  memcpy(ty_out, ty, sizeof(ty));
  memset(dy_seed, 0, sizeof(dy_seed));
  c64 tmp_y[32];
  fill_z(tmp_y, y_sz, 18);
  int iy0 = start_idx(leny, incy);
  for (int i = 0; i < leny; ++i)
    dy_seed[iy0 + i * incy] = tmp_y[iy0 + i * incy];
  memcpy(dy, dy_seed, sizeof(dy));

  int ctr = (int)cblas_trans_char(tr);
  if (is_fortran) {
    __enzyme_autodiff((void *)f_zgemv_f, enzyme_const, ctr, enzyme_const, m,
                      enzyme_const, n, enzyme_dup, &alpha, &dalpha, enzyme_dup,
                      A, dA, enzyme_const, lda, enzyme_dup, x, dx, enzyme_const,
                      incx, enzyme_dup, &beta, &dbeta, enzyme_dup, y, dy,
                      enzyme_const, incy);
  } else {
    __enzyme_autodiff((void *)f_zgemv_c, enzyme_const, layout, enzyme_const, tr,
                      enzyme_const, m, enzyme_const, n, enzyme_dup, &alpha,
                      &dalpha, enzyme_dup, A, dA, enzyme_const, lda, enzyme_dup,
                      x, dx, enzyme_const, incx, enzyme_dup, &beta, &dbeta,
                      enzyme_dup, y, dy, enzyme_const, incy);
  }

  if (beta_zero) {
    for (int i = 0; i < leny; ++i) {
      APPROX_EQ(dy[iy0 + i * incy].re, 0.0, 1e-12);
      APPROX_EQ(dy[iy0 + i * incy].im, 0.0, 1e-12);
    }
    for (int i = 0; i < y_sz; ++i)
      ty_out[i] = (c64){NAN, NAN};
    if (is_fortran) {
      __enzyme_fwddiff((void *)f_zgemv_f, enzyme_const, ctr, enzyme_const, m,
                       enzyme_const, n, enzyme_dup, &alpha, &talpha, enzyme_dup,
                       A, tA, enzyme_const, lda, enzyme_dup, x, tx,
                       enzyme_const, incx, enzyme_const, &beta, enzyme_dup,
                       y_fwd, ty_out, enzyme_const, incy);
    } else {
      __enzyme_fwddiff((void *)f_zgemv_c, enzyme_const, layout, enzyme_const,
                       tr, enzyme_const, m, enzyme_const, n, enzyme_dup, &alpha,
                       &talpha, enzyme_dup, A, tA, enzyme_const, lda,
                       enzyme_dup, x, tx, enzyme_const, incx, enzyme_const,
                       &beta, enzyme_dup, y_fwd, ty_out, enzyme_const, incy);
    }
    double lhs = 0.0;
    for (int i = 0; i < leny; ++i) {
      int k_idx = iy0 + i * incy;
      lhs += dy_seed[k_idx].re * ty_out[k_idx].re +
             dy_seed[k_idx].im * ty_out[k_idx].im;
    }
    double rhs = (dalpha.re - dalpha0.re) * talpha.re +
                 (dalpha.im - dalpha0.im) * talpha.im;
    for (int i = 0; i < a_sz; ++i)
      rhs +=
          (dA[i].re - dA0[i].re) * tA[i].re + (dA[i].im - dA0[i].im) * tA[i].im;
    for (int i = 0; i < x_sz; ++i)
      rhs +=
          (dx[i].re - dx0[i].re) * tx[i].re + (dx[i].im - dx0[i].im) * tx[i].im;
    APPROX_EQ(lhs, rhs, 1e-8);
    return;
  }

  if (is_fortran) {
    __enzyme_fwddiff((void *)f_zgemv_f, enzyme_const, ctr, enzyme_const, m,
                     enzyme_const, n, enzyme_dup, &alpha, &talpha, enzyme_dup,
                     A, tA, enzyme_const, lda, enzyme_dup, x, tx, enzyme_const,
                     incx, enzyme_dup, &beta, &tbeta, enzyme_dup, y_fwd, ty_out,
                     enzyme_const, incy);
  } else {
    __enzyme_fwddiff((void *)f_zgemv_c, enzyme_const, layout, enzyme_const, tr,
                     enzyme_const, m, enzyme_const, n, enzyme_dup, &alpha,
                     &talpha, enzyme_dup, A, tA, enzyme_const, lda, enzyme_dup,
                     x, tx, enzyme_const, incx, enzyme_dup, &beta, &tbeta,
                     enzyme_dup, y_fwd, ty_out, enzyme_const, incy);
  }

  // Forward vs FD.
  double eps = 1e-6;
  c64 Ap[64], Am[64], xp[32], xm[32], yp[32], ym[32];
  for (int i = 0; i < a_sz; ++i) {
    Ap[i] = (c64){A[i].re + eps * tA[i].re, A[i].im + eps * tA[i].im};
    Am[i] = (c64){A[i].re - eps * tA[i].re, A[i].im - eps * tA[i].im};
  }
  for (int i = 0; i < x_sz; ++i) {
    xp[i] = (c64){x[i].re + eps * tx[i].re, x[i].im + eps * tx[i].im};
    xm[i] = (c64){x[i].re - eps * tx[i].re, x[i].im - eps * tx[i].im};
  }
  for (int i = 0; i < y_sz; ++i) {
    yp[i] = (c64){y0[i].re + eps * ty[i].re, y0[i].im + eps * ty[i].im};
    ym[i] = (c64){y0[i].re - eps * ty[i].re, y0[i].im - eps * ty[i].im};
  }
  c64 alp = {alpha.re + eps * talpha.re, alpha.im + eps * talpha.im};
  c64 alm = {alpha.re - eps * talpha.re, alpha.im - eps * talpha.im};
  c64 bep = {beta.re + eps * tbeta.re, beta.im + eps * tbeta.im};
  c64 bem = {beta.re - eps * tbeta.re, beta.im - eps * tbeta.im};
  cblas_zgemv(layout, tr, m, n, &alp, Ap, lda, xp, incx, &bep, yp, incy);
  cblas_zgemv(layout, tr, m, n, &alm, Am, lda, xm, incx, &bem, ym, incy);
  for (int i = 0; i < leny; ++i) {
    int k = iy0 + i * incy;
    APPROX_EQ(ty_out[k].re, (yp[k].re - ym[k].re) / (2 * eps), 1e-6);
    APPROX_EQ(ty_out[k].im, (yp[k].im - ym[k].im) / (2 * eps), 1e-6);
  }

  // Adjoint identity.
  double lhs = real_inner_z(dy_seed, ty_out, y_sz);
  double rhs = (dalpha.re - dalpha0.re) * talpha.re +
               (dalpha.im - dalpha0.im) * talpha.im +
               (dbeta.re - dbeta0.re) * tbeta.re +
               (dbeta.im - dbeta0.im) * tbeta.im + real_inner_z(dy, ty, y_sz);
  for (int i = 0; i < a_sz; ++i)
    rhs +=
        (dA[i].re - dA0[i].re) * tA[i].re + (dA[i].im - dA0[i].im) * tA[i].im;
  for (int i = 0; i < x_sz; ++i)
    rhs +=
        (dx[i].re - dx0[i].re) * tx[i].re + (dx[i].im - dx0[i].im) * tx[i].im;
  APPROX_EQ(lhs, rhs, 1e-8);
}

static void test_cgemv_case(int layout, int tr) {
  const int m = 3, n = 4;
  const int lda = (layout == 101 ? n : m) + 1;
  const int a_sz = lda * (layout == 101 ? m : n);
  const int lenx = (tr == 111) ? n : m;
  const int leny = (tr == 111) ? m : n;

  c32 alpha = {0.9f, -1.1f}, beta = {-0.3f, 0.6f};
  c32 A[64], x[16], y[16], y_fwd[16], dA[64], dx[16], dy[16], dy_seed[16];
  c32 tA[64], tx[16], ty[16], ty_out[16];
  c32 dalpha = {0.0f, 0.0f}, dbeta = {0.0f, 0.0f};
  c32 talpha = {0.4f, -0.5f}, tbeta = {-0.2f, 0.8f};

  fill_c(A, a_sz, 3 + tr);
  fill_c(x, lenx, 5 + tr);
  fill_c(y, leny, 7 + layout);
  memcpy(y_fwd, y, sizeof(y));
  memset(dA, 0, sizeof(dA));
  memset(dx, 0, sizeof(dx));
  fill_c(dy_seed, leny, 9);
  memcpy(dy, dy_seed, sizeof(dy));
  fill_c(tA, a_sz, 11);
  fill_c(tx, lenx, 13);
  fill_c(ty, leny, 15);
  memcpy(ty_out, ty, sizeof(ty));

  __enzyme_autodiff((void *)f_cgemv_c, enzyme_const, layout, enzyme_const, tr,
                    enzyme_const, m, enzyme_const, n, enzyme_dup, &alpha,
                    &dalpha, enzyme_dup, A, dA, enzyme_const, lda, enzyme_dup,
                    x, dx, enzyme_const, 1, enzyme_dup, &beta, &dbeta,
                    enzyme_dup, y, dy, enzyme_const, 1);
  __enzyme_fwddiff((void *)f_cgemv_c, enzyme_const, layout, enzyme_const, tr,
                   enzyme_const, m, enzyme_const, n, enzyme_dup, &alpha,
                   &talpha, enzyme_dup, A, tA, enzyme_const, lda, enzyme_dup, x,
                   tx, enzyme_const, 1, enzyme_dup, &beta, &tbeta, enzyme_dup,
                   y_fwd, ty_out, enzyme_const, 1);

  double lhs = real_inner_c(dy_seed, ty_out, leny);
  double rhs = (double)dalpha.re * talpha.re + (double)dalpha.im * talpha.im +
               (double)dbeta.re * tbeta.re + (double)dbeta.im * tbeta.im +
               real_inner_c(dA, tA, a_sz) + real_inner_c(dx, tx, lenx) +
               real_inner_c(dy, ty, leny);
  APPROX_EQ(lhs, rhs, 1e-4);
}

static void test_dger_case(int layout, int incx, int incy) {
  const int m = 3, n = 4;
  const int lda = (layout == 101 ? n : m) + 2;
  const int a_sz = lda * (layout == 101 ? m : n);
  const int ax = incx < 0 ? -incx : incx;
  const int ay = incy < 0 ? -incy : incy;
  const int x_sz = 1 + (m - 1) * ax;
  const int y_sz = 1 + (n - 1) * ay;

  double alpha = 1.4, talpha = -0.6;
  double x[16], y[16], A0[64], A[64], A_fwd[64];
  double dx[16], dy[16], dA[64], dA_seed[64], tx[16], ty[16], tA[64],
      tA_out[64];
  for (int i = 0; i < x_sz; ++i) {
    x[i] = 0.5 * (i + 1);
    tx[i] = -0.3 * (i + 2);
    dx[i] = 0.0;
  }
  for (int i = 0; i < y_sz; ++i) {
    y[i] = -0.4 * (i + 1);
    ty[i] = 0.7 * (i + 1);
    dy[i] = 0.0;
  }
  memset(dA_seed, 0, sizeof(dA_seed));
  for (int i = 0; i < a_sz; ++i) {
    A0[i] = 0.2 * (i + 1);
    tA[i] = 0.1 * (i + 3);
  }
  for (int i = 0; i < m; ++i)
    for (int j = 0; j < n; ++j) {
      int idx = layout == 101 ? i * lda + j : j * lda + i;
      dA_seed[idx] = 0.3 * (i + 1) - 0.2 * (j + 1);
    }
  memcpy(A, A0, sizeof(A));
  memcpy(A_fwd, A0, sizeof(A));
  memcpy(dA, dA_seed, sizeof(dA));
  memcpy(tA_out, tA, sizeof(tA));

  double dalpha = __enzyme_autodiff_d(
      (void *)f_dger_c, enzyme_const, layout, enzyme_const, m, enzyme_const, n,
      enzyme_out, alpha, enzyme_dup, x, dx, enzyme_const, incx, enzyme_dup, y,
      dy, enzyme_const, incy, enzyme_dup, A, dA, enzyme_const, lda);
  __enzyme_fwddiff((void *)f_dger_c, enzyme_const, layout, enzyme_const, m,
                   enzyme_const, n, enzyme_dup, alpha, talpha, enzyme_dup, x,
                   tx, enzyme_const, incx, enzyme_dup, y, ty, enzyme_const,
                   incy, enzyme_dup, A_fwd, tA_out, enzyme_const, lda);

  double lhs = 0.0, rhs = dalpha * talpha;
  for (int i = 0; i < a_sz; ++i) {
    lhs += dA_seed[i] * tA_out[i];
    rhs += dA[i] * tA[i];
  }
  for (int i = 0; i < x_sz; ++i)
    rhs += dx[i] * tx[i];
  for (int i = 0; i < y_sz; ++i)
    rhs += dy[i] * ty[i];
  APPROX_EQ(lhs, rhs, 1e-8);
}

static void test_zger_case(int is_conj, int is_fortran, int layout, int incx,
                           int incy, int alpha_zero) {
  const int m = 3, n = 4;
  const int lda = (layout == 101 ? n : m) + 2;
  const int a_sz = lda * (layout == 101 ? m : n);
  const int ax = incx < 0 ? -incx : incx;
  const int ay = incy < 0 ? -incy : incy;
  const int x_sz = 1 + (m - 1) * ax;
  const int y_sz = 1 + (n - 1) * ay;

  c64 alpha = alpha_zero ? (c64){0.0, 0.0} : (c64){1.2, -0.8};
  c64 talpha = {-0.5, 0.9}, dalpha = {0.3, -0.1}, dalpha0 = dalpha;
  c64 x[16], y[16], A0[64], A[64], A_fwd[64];
  c64 dx[16], dx0[16], dy[16], dy0[16], dA[64], dA_seed[64];
  c64 tx[16], ty[16], tA[64], tA_out[64];

  fill_z(x, x_sz, 2 + is_conj);
  fill_z(y, y_sz, 4 + layout);
  fill_z(A0, a_sz, 6);
  fill_z(dx, x_sz, 8);
  fill_z(dy, y_sz, 10);
  fill_z(tx, x_sz, 12);
  fill_z(ty, y_sz, 14);
  fill_z(tA, a_sz, 16);
  memcpy(dx0, dx, sizeof(dx));
  memcpy(dy0, dy, sizeof(dy));
  memcpy(A, A0, sizeof(A));
  memcpy(A_fwd, A0, sizeof(A));
  memcpy(tA_out, tA, sizeof(tA));

  c64 tmp_seed[64];
  fill_z(tmp_seed, a_sz, 18);
  memset(dA_seed, 0, sizeof(dA_seed));
  for (int i = 0; i < m; ++i)
    for (int j = 0; j < n; ++j)
      mat_set_z(layout, dA_seed, lda, i, j,
                mat_get_z(layout, tmp_seed, lda, i, j));
  memcpy(dA, dA_seed, sizeof(dA));

  if (is_conj) {
    if (is_fortran) {
      __enzyme_autodiff((void *)f_zgerc_f, enzyme_const, m, enzyme_const, n,
                        enzyme_dup, &alpha, &dalpha, enzyme_dup, x, dx,
                        enzyme_const, incx, enzyme_dup, y, dy, enzyme_const,
                        incy, enzyme_dup, A, dA, enzyme_const, lda);
      __enzyme_fwddiff((void *)f_zgerc_f, enzyme_const, m, enzyme_const, n,
                       enzyme_dup, &alpha, &talpha, enzyme_dup, x, tx,
                       enzyme_const, incx, enzyme_dup, y, ty, enzyme_const,
                       incy, enzyme_dup, A_fwd, tA_out, enzyme_const, lda);
    } else {
      __enzyme_autodiff((void *)f_zgerc_c, enzyme_const, layout, enzyme_const,
                        m, enzyme_const, n, enzyme_dup, &alpha, &dalpha,
                        enzyme_dup, x, dx, enzyme_const, incx, enzyme_dup, y,
                        dy, enzyme_const, incy, enzyme_dup, A, dA, enzyme_const,
                        lda);
      __enzyme_fwddiff((void *)f_zgerc_c, enzyme_const, layout, enzyme_const, m,
                       enzyme_const, n, enzyme_dup, &alpha, &talpha, enzyme_dup,
                       x, tx, enzyme_const, incx, enzyme_dup, y, ty,
                       enzyme_const, incy, enzyme_dup, A_fwd, tA_out,
                       enzyme_const, lda);
    }
  } else {
    if (is_fortran) {
      __enzyme_autodiff((void *)f_zgeru_f, enzyme_const, m, enzyme_const, n,
                        enzyme_dup, &alpha, &dalpha, enzyme_dup, x, dx,
                        enzyme_const, incx, enzyme_dup, y, dy, enzyme_const,
                        incy, enzyme_dup, A, dA, enzyme_const, lda);
      __enzyme_fwddiff((void *)f_zgeru_f, enzyme_const, m, enzyme_const, n,
                       enzyme_dup, &alpha, &talpha, enzyme_dup, x, tx,
                       enzyme_const, incx, enzyme_dup, y, ty, enzyme_const,
                       incy, enzyme_dup, A_fwd, tA_out, enzyme_const, lda);
    } else {
      __enzyme_autodiff((void *)f_zgeru_c, enzyme_const, layout, enzyme_const,
                        m, enzyme_const, n, enzyme_dup, &alpha, &dalpha,
                        enzyme_dup, x, dx, enzyme_const, incx, enzyme_dup, y,
                        dy, enzyme_const, incy, enzyme_dup, A, dA, enzyme_const,
                        lda);
      __enzyme_fwddiff((void *)f_zgeru_c, enzyme_const, layout, enzyme_const, m,
                       enzyme_const, n, enzyme_dup, &alpha, &talpha, enzyme_dup,
                       x, tx, enzyme_const, incx, enzyme_dup, y, ty,
                       enzyme_const, incy, enzyme_dup, A_fwd, tA_out,
                       enzyme_const, lda);
    }
  }

  // Forward vs FD.
  double eps = 1e-6;
  c64 xp[16], xm[16], yp[16], ym[16], Ap[64], Am[64];
  for (int i = 0; i < x_sz; ++i) {
    xp[i] = (c64){x[i].re + eps * tx[i].re, x[i].im + eps * tx[i].im};
    xm[i] = (c64){x[i].re - eps * tx[i].re, x[i].im - eps * tx[i].im};
  }
  for (int i = 0; i < y_sz; ++i) {
    yp[i] = (c64){y[i].re + eps * ty[i].re, y[i].im + eps * ty[i].im};
    ym[i] = (c64){y[i].re - eps * ty[i].re, y[i].im - eps * ty[i].im};
  }
  for (int i = 0; i < a_sz; ++i) {
    Ap[i] = (c64){A0[i].re + eps * tA[i].re, A0[i].im + eps * tA[i].im};
    Am[i] = (c64){A0[i].re - eps * tA[i].re, A0[i].im - eps * tA[i].im};
  }
  c64 alp = {alpha.re + eps * talpha.re, alpha.im + eps * talpha.im};
  c64 alm = {alpha.re - eps * talpha.re, alpha.im - eps * talpha.im};
  if (is_conj) {
    cblas_zgerc(layout, m, n, &alp, xp, incx, yp, incy, Ap, lda);
    cblas_zgerc(layout, m, n, &alm, xm, incx, ym, incy, Am, lda);
  } else {
    cblas_zgeru(layout, m, n, &alp, xp, incx, yp, incy, Ap, lda);
    cblas_zgeru(layout, m, n, &alm, xm, incx, ym, incy, Am, lda);
  }
  for (int i = 0; i < m; ++i)
    for (int j = 0; j < n; ++j) {
      c64 got = mat_get_z(layout, tA_out, lda, i, j);
      c64 p = mat_get_z(layout, Ap, lda, i, j);
      c64 q = mat_get_z(layout, Am, lda, i, j);
      APPROX_EQ(got.re, (p.re - q.re) / (2 * eps), 1e-6);
      APPROX_EQ(got.im, (p.im - q.im) / (2 * eps), 1e-6);
    }

  // Adjoint identity.
  double lhs = real_inner_z(dA_seed, tA_out, a_sz);
  double rhs = (dalpha.re - dalpha0.re) * talpha.re +
               (dalpha.im - dalpha0.im) * talpha.im +
               real_inner_z(dA, tA, a_sz);
  for (int i = 0; i < x_sz; ++i)
    rhs +=
        (dx[i].re - dx0[i].re) * tx[i].re + (dx[i].im - dx0[i].im) * tx[i].im;
  for (int i = 0; i < y_sz; ++i)
    rhs +=
        (dy[i].re - dy0[i].re) * ty[i].re + (dy[i].im - dy0[i].im) * ty[i].im;
  APPROX_EQ(lhs, rhs, 1e-8);
}

static void test_cger_case(int is_conj, int layout) {
  const int m = 3, n = 4;
  const int lda = (layout == 101 ? n : m) + 1;
  const int a_sz = lda * (layout == 101 ? m : n);
  c32 alpha = {0.7f, -1.1f}, talpha = {-0.4f, 0.5f}, dalpha = {0.0f, 0.0f};
  c32 x[8], y[8], A[64], A_fwd[64], dx[8], dy[8], dA[64], dA_seed[64];
  c32 tx[8], ty[8], tA[64], tA_out[64];
  fill_c(x, m, 3);
  fill_c(y, n, 5);
  fill_c(A, a_sz, 7);
  memcpy(A_fwd, A, sizeof(A));
  memset(dx, 0, sizeof(dx));
  memset(dy, 0, sizeof(dy));
  fill_c(tx, m, 9);
  fill_c(ty, n, 11);
  fill_c(tA, a_sz, 13);
  memcpy(tA_out, tA, sizeof(tA));
  c32 tmp_seed[64];
  fill_c(tmp_seed, a_sz, 15);
  memset(dA_seed, 0, sizeof(dA_seed));
  for (int i = 0; i < m; ++i)
    for (int j = 0; j < n; ++j)
      mat_set_c(layout, dA_seed, lda, i, j,
                mat_get_c(layout, tmp_seed, lda, i, j));
  memcpy(dA, dA_seed, sizeof(dA));

  if (is_conj) {
    __enzyme_autodiff((void *)f_cgerc_c, enzyme_const, layout, enzyme_const, m,
                      enzyme_const, n, enzyme_dup, &alpha, &dalpha, enzyme_dup,
                      x, dx, enzyme_const, 1, enzyme_dup, y, dy, enzyme_const,
                      1, enzyme_dup, A, dA, enzyme_const, lda);
    __enzyme_fwddiff((void *)f_cgerc_c, enzyme_const, layout, enzyme_const, m,
                     enzyme_const, n, enzyme_dup, &alpha, &talpha, enzyme_dup,
                     x, tx, enzyme_const, 1, enzyme_dup, y, ty, enzyme_const, 1,
                     enzyme_dup, A_fwd, tA_out, enzyme_const, lda);
  } else {
    __enzyme_autodiff((void *)f_cgeru_c, enzyme_const, layout, enzyme_const, m,
                      enzyme_const, n, enzyme_dup, &alpha, &dalpha, enzyme_dup,
                      x, dx, enzyme_const, 1, enzyme_dup, y, dy, enzyme_const,
                      1, enzyme_dup, A, dA, enzyme_const, lda);
    __enzyme_fwddiff((void *)f_cgeru_c, enzyme_const, layout, enzyme_const, m,
                     enzyme_const, n, enzyme_dup, &alpha, &talpha, enzyme_dup,
                     x, tx, enzyme_const, 1, enzyme_dup, y, ty, enzyme_const, 1,
                     enzyme_dup, A_fwd, tA_out, enzyme_const, lda);
  }

  double lhs = real_inner_c(dA_seed, tA_out, a_sz);
  double rhs = (double)dalpha.re * talpha.re + (double)dalpha.im * talpha.im +
               real_inner_c(dx, tx, m) + real_inner_c(dy, ty, n) +
               real_inner_c(dA, tA, a_sz);
  APPROX_EQ(lhs, rhs, 1e-4);
}

int main() {
  const int trans_vals[3] = {111, 112, 113}; // N, T, C
  const int layouts[2] = {102, 101};         // ColMajor, RowMajor

  // 1. zgemm: all 9 (ta, tb) x Fortran + CBLAS ColMajor/RowMajor + clobber +
  // beta == 0.
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      test_gemm_case(/*is_fortran=*/1, 102, trans_vals[i], trans_vals[j], 0, 0);
      test_gemm_case(/*is_fortran=*/0, 102, trans_vals[i], trans_vals[j], 0, 0);
      test_gemm_case(/*is_fortran=*/0, 101, trans_vals[i], trans_vals[j], 0, 0);
    }
  }
  // The same with contiguous matrices.
  gemm_ld_pad = 0;
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      test_gemm_case(/*is_fortran=*/1, 102, trans_vals[i], trans_vals[j], 0, 0);
      test_gemm_case(/*is_fortran=*/0, 101, trans_vals[i], trans_vals[j], 0, 0);
    }
  }
  gemm_ld_pad = 1;
  test_gemm_case(1, 102, 111, 112, 0, 1);
  test_gemm_case(1, 102, 112, 111, 0, 1);
  test_gemm_case(0, 101, 111, 112, 0, 1);
  test_gemm_case(0, 101, 112, 111, 0, 1);
  test_gemm_case(0, 102, 111, 111, 1, 0);
  test_gemm_case(0, 101, 113, 112, 1, 0);

  // 2. cgemm (float complex).
  for (int l = 0; l < 2; ++l) {
    test_cgemm_case(layouts[l], 111, 111);
    test_cgemm_case(layouts[l], 111, 112);
    test_cgemm_case(layouts[l], 112, 111);
    test_cgemm_case(layouts[l], 113, 112);
  }

  // 3. zgemv + cgemv: all 3 trans x Fortran/ColMajor/RowMajor x strides +
  // beta == 0.
  for (int i = 0; i < 3; ++i) {
    test_gemv_case(1, 102, trans_vals[i], 1, 1, 0);
    test_gemv_case(1, 102, trans_vals[i], -2, 2, 0);
    test_gemv_case(0, 102, trans_vals[i], 2, -1, 0);
    test_gemv_case(0, 101, trans_vals[i], -1, 2, 0);
    test_cgemv_case(102, trans_vals[i]);
    test_cgemv_case(101, trans_vals[i]);
  }
  test_gemv_case(1, 102, 111, 1, 1, 1);
  test_gemv_case(0, 101, 112, 1, 1, 1);

  // 4. Real dger + complex zgeru/zgerc/cgeru/cgerc.
  for (int l = 0; l < 2; ++l) {
    test_dger_case(layouts[l], 1, 1);
    test_dger_case(layouts[l], -2, 2);
    for (int conj = 0; conj < 2; ++conj) {
      test_zger_case(conj, 0, layouts[l], 1, 1, 0);
      test_zger_case(conj, 0, layouts[l], -2, 2, 0);
      test_cger_case(conj, layouts[l]);
    }
  }
  test_zger_case(0, 1, 102, 1, -2, 0);
  test_zger_case(1, 1, 102, -2, 1, 0);
  test_zger_case(0, 0, 102, 1, 1, 1);
  test_zger_case(1, 0, 101, 1, 1, 1);

  return 0;
}
