// RUN: if [ %llvmver -ge 12 ]; then %clang -O0 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O1 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O3 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme -mllvm -enzyme-inline=1 | %lli - ; fi

// Reverse mode of complex copy and lacpy (Fortran + CBLAS, single + double,
// negative increments, upper/lower/general trapezoids, runtime activity).

#include "../test_utils.h"

extern int enzyme_runtime_activity;
void __enzyme_autodiff(void *, ...);

typedef struct {
  double re, im;
} c64;

typedef struct {
  float re, im;
} c32;

static int at(int i, int n, int inc) {
  return inc >= 0 ? i * inc : (n - 1 - i) * -inc;
}

static c64 c64_mul(c64 a, c64 b) {
  return (c64){a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re};
}

static c32 c32_mul(c32 a, c32 b) {
  return (c32){a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re};
}

static void ref_zcopy(int n, const c64 *x, int incx, c64 *y, int incy) {
  for (int i = 0; i < n; i++)
    y[at(i, n, incy)] = x[at(i, n, incx)];
}
static void ref_zaxpy(int n, c64 a, const c64 *x, int incx, c64 *y, int incy) {
  for (int i = 0; i < n; i++) {
    c64 p = c64_mul(a, x[at(i, n, incx)]);
    int iy = at(i, n, incy);
    y[iy].re += p.re;
    y[iy].im += p.im;
  }
}
static void ref_zscal(int n, c64 a, c64 *x, int incx) {
  if (n <= 0 || incx <= 0)
    return;
  for (int i = 0; i < n; i++)
    x[i * incx] = c64_mul(a, x[i * incx]);
}

static void ref_ccopy(int n, const c32 *x, int incx, c32 *y, int incy) {
  for (int i = 0; i < n; i++)
    y[at(i, n, incy)] = x[at(i, n, incx)];
}
static void ref_caxpy(int n, c32 a, const c32 *x, int incx, c32 *y, int incy) {
  for (int i = 0; i < n; i++) {
    c32 p = c32_mul(a, x[at(i, n, incx)]);
    int iy = at(i, n, incy);
    y[iy].re += p.re;
    y[iy].im += p.im;
  }
}
static void ref_cscal(int n, c32 a, c32 *x, int incx) {
  if (n <= 0 || incx <= 0)
    return;
  for (int i = 0; i < n; i++)
    x[i * incx] = c32_mul(a, x[i * incx]);
}

static int in_uplo(int uplo, int r, int c) {
  if (uplo == 'U' || uplo == 'u' || uplo == 121)
    return r <= c;
  if (uplo == 'L' || uplo == 'l' || uplo == 122)
    return r >= c;
  return 1;
}

static void ref_zlacpy(int layout, int uplo, int m, int n, const c64 *A,
                       int lda, c64 *B, int ldb) {
  for (int i = 0; i < m; i++) {
    for (int j = 0; j < n; j++) {
      if (!in_uplo(uplo, i, j))
        continue;
      int ia = (layout == 101) ? (i * lda + j) : (i + j * lda);
      int ib = (layout == 101) ? (i * ldb + j) : (i + j * ldb);
      B[ib] = A[ia];
    }
  }
}

static void ref_clacpy(int layout, int uplo, int m, int n, const c32 *A,
                       int lda, c32 *B, int ldb) {
  for (int i = 0; i < m; i++) {
    for (int j = 0; j < n; j++) {
      if (!in_uplo(uplo, i, j))
        continue;
      int ia = (layout == 101) ? (i * lda + j) : (i + j * lda);
      int ib = (layout == 101) ? (i * ldb + j) : (i + j * ldb);
      B[ib] = A[ia];
    }
  }
}

__attribute__((noinline)) void zcopy_(const int *n, const c64 *x,
                                      const int *incx, c64 *y,
                                      const int *incy) {
  ref_zcopy(*n, x, *incx, y, *incy);
}
__attribute__((noinline)) void zaxpy_(const int *n, const c64 *a, const c64 *x,
                                      const int *incx, c64 *y,
                                      const int *incy) {
  ref_zaxpy(*n, *a, x, *incx, y, *incy);
}
__attribute__((noinline)) void zscal_(const int *n, const c64 *a, c64 *x,
                                      const int *incx) {
  ref_zscal(*n, *a, x, *incx);
}
__attribute__((noinline)) void cblas_zcopy(int n, const void *x, int incx,
                                           void *y, int incy) {
  ref_zcopy(n, (const c64 *)x, incx, (c64 *)y, incy);
}
__attribute__((noinline)) void cblas_zaxpy(int n, const void *a, const void *x,
                                           int incx, void *y, int incy) {
  ref_zaxpy(n, *(const c64 *)a, (const c64 *)x, incx, (c64 *)y, incy);
}
__attribute__((noinline)) void cblas_zscal(int n, const void *a, void *x,
                                           int incx) {
  ref_zscal(n, *(const c64 *)a, (c64 *)x, incx);
}

__attribute__((noinline)) void ccopy_(const int *n, const c32 *x,
                                      const int *incx, c32 *y,
                                      const int *incy) {
  ref_ccopy(*n, x, *incx, y, *incy);
}
__attribute__((noinline)) void caxpy_(const int *n, const c32 *a, const c32 *x,
                                      const int *incx, c32 *y,
                                      const int *incy) {
  ref_caxpy(*n, *a, x, *incx, y, *incy);
}
__attribute__((noinline)) void cscal_(const int *n, const c32 *a, c32 *x,
                                      const int *incx) {
  ref_cscal(*n, *a, x, *incx);
}
__attribute__((noinline)) void cblas_ccopy(int n, const void *x, int incx,
                                           void *y, int incy) {
  ref_ccopy(n, (const c32 *)x, incx, (c32 *)y, incy);
}
__attribute__((noinline)) void cblas_caxpy(int n, const void *a, const void *x,
                                           int incx, void *y, int incy) {
  ref_caxpy(n, *(const c32 *)a, (const c32 *)x, incx, (c32 *)y, incy);
}
__attribute__((noinline)) void cblas_cscal(int n, const void *a, void *x,
                                           int incx) {
  ref_cscal(n, *(const c32 *)a, (c32 *)x, incx);
}

__attribute__((noinline)) void zlacpy_(const char *uplo, const int *m,
                                       const int *n, const c64 *A,
                                       const int *lda, c64 *B, const int *ldb) {
  ref_zlacpy(102, *uplo, *m, *n, A, *lda, B, *ldb);
}
__attribute__((noinline)) void cblas_zlacpy(int layout, int uplo, int m, int n,
                                            const void *A, int lda, void *B,
                                            int ldb) {
  ref_zlacpy(layout, uplo, m, n, (const c64 *)A, lda, (c64 *)B, ldb);
}
__attribute__((noinline)) void clacpy_(const char *uplo, const int *m,
                                       const int *n, const c32 *A,
                                       const int *lda, c32 *B, const int *ldb) {
  ref_clacpy(102, *uplo, *m, *n, A, *lda, B, *ldb);
}
__attribute__((noinline)) void cblas_clacpy(int layout, int uplo, int m, int n,
                                            const void *A, int lda, void *B,
                                            int ldb) {
  ref_clacpy(layout, uplo, m, n, (const c32 *)A, lda, (c32 *)B, ldb);
}

static void f_zcopy_f(int n, const c64 *x, int incx, c64 *y, int incy) {
  zcopy_(&n, x, &incx, y, &incy);
}
static void f_zcopy_c(int n, const c64 *x, int incx, c64 *y, int incy) {
  cblas_zcopy(n, x, incx, y, incy);
}
static void f_ccopy_c(int n, const c32 *x, int incx, c32 *y, int incy) {
  cblas_ccopy(n, x, incx, y, incy);
}
static void f_zlacpy_f(int uplo, int m, int n, const c64 *A, int lda, c64 *B,
                       int ldb) {
  char u = (char)uplo;
  zlacpy_(&u, &m, &n, A, &lda, B, &ldb);
}
static void f_zlacpy_c(int layout, int uplo, int m, int n, const c64 *A,
                       int lda, c64 *B, int ldb) {
  cblas_zlacpy(layout, uplo, m, n, A, lda, B, ldb);
}
static void f_clacpy_c(int layout, int uplo, int m, int n, const c32 *A,
                       int lda, c32 *B, int ldb) {
  cblas_clacpy(layout, uplo, m, n, A, lda, B, ldb);
}

static void test_zcopy(int use_cblas, int incx, int incy, int rt_x, int rt_y) {
  int n = 4;
  c64 x[8], dx[8], y[8], dy[8], dx_exp[8], dy_exp[8];
  for (int i = 0; i < 8; i++) {
    x[i] = (c64){0.5 * (i + 1), -0.3 * (i + 1)};
    dx[i] = (c64){0.1 * i, 0.2 * i};
    y[i] = (c64){-0.4 * i, 0.7 * i};
    dy[i] = (c64){1.0 + 0.3 * i, -0.5 + 0.2 * i};
    dx_exp[i] = dx[i];
    dy_exp[i] = dy[i];
  }
  if (rt_y) {
    for (int i = 0; i < n; i++) {
      int ix = at(i, n, incx), iy = at(i, n, incy);
      if (rt_x) {
        dx_exp[ix].re += dy[iy].re;
        dx_exp[ix].im += dy[iy].im;
      }
      dy_exp[iy] = (c64){0.0, 0.0};
    }
  }
  if (use_cblas)
    __enzyme_autodiff((void *)f_zcopy_c, enzyme_runtime_activity, enzyme_const,
                      n, enzyme_dup, x, rt_x ? dx : x, enzyme_const, incx,
                      enzyme_dup, y, rt_y ? dy : y, enzyme_const, incy);
  else
    __enzyme_autodiff((void *)f_zcopy_f, enzyme_runtime_activity, enzyme_const,
                      n, enzyme_dup, x, rt_x ? dx : x, enzyme_const, incx,
                      enzyme_dup, y, rt_y ? dy : y, enzyme_const, incy);
  for (int i = 0; i < 8; i++) {
    if (rt_x) {
      APPROX_EQ(dx[i].re, dx_exp[i].re, 1e-12);
      APPROX_EQ(dx[i].im, dx_exp[i].im, 1e-12);
    }
    if (rt_y) {
      APPROX_EQ(dy[i].re, dy_exp[i].re, 1e-12);
      APPROX_EQ(dy[i].im, dy_exp[i].im, 1e-12);
    }
  }
}

static void test_zlacpy(int use_cblas, int layout, int uplo, int m, int n,
                        int rt_A, int rt_B) {
  int lda = (layout == 101) ? (n + 1) : (m + 1);
  int ldb = (layout == 101) ? (n + 2) : (m + 2);
  c64 A[36], dA[36], B[36], dB[36], dA_exp[36], dB_exp[36];
  for (int i = 0; i < 36; i++) {
    A[i] = (c64){0.2 * i, -0.1 * i};
    dA[i] = (c64){0.3 + 0.05 * i, -0.2 + 0.04 * i};
    B[i] = (c64){-0.5 + 0.1 * i, 0.4 - 0.07 * i};
    dB[i] = (c64){0.8 - 0.06 * i, 0.1 + 0.09 * i};
    dA_exp[i] = dA[i];
    dB_exp[i] = dB[i];
  }
  if (rt_B) {
    for (int i = 0; i < m; i++) {
      for (int j = 0; j < n; j++) {
        if (!in_uplo(uplo, i, j))
          continue;
        int ia = (layout == 101) ? (i * lda + j) : (i + j * lda);
        int ib = (layout == 101) ? (i * ldb + j) : (i + j * ldb);
        if (rt_A) {
          dA_exp[ia].re += dB[ib].re;
          dA_exp[ia].im += dB[ib].im;
        }
        dB_exp[ib] = (c64){0.0, 0.0};
      }
    }
  }
  if (use_cblas) {
    __enzyme_autodiff((void *)f_zlacpy_c, enzyme_runtime_activity, enzyme_const,
                      layout, enzyme_const, uplo, enzyme_const, m, enzyme_const,
                      n, enzyme_dup, A, rt_A ? dA : A, enzyme_const, lda,
                      enzyme_dup, B, rt_B ? dB : B, enzyme_const, ldb);
  } else {
    __enzyme_autodiff((void *)f_zlacpy_f, enzyme_runtime_activity, enzyme_const,
                      uplo, enzyme_const, m, enzyme_const, n, enzyme_dup, A,
                      rt_A ? dA : A, enzyme_const, lda, enzyme_dup, B,
                      rt_B ? dB : B, enzyme_const, ldb);
  }
  for (int i = 0; i < 36; i++) {
    if (rt_A) {
      APPROX_EQ(dA[i].re, dA_exp[i].re, 1e-12);
      APPROX_EQ(dA[i].im, dA_exp[i].im, 1e-12);
    }
    if (rt_B) {
      APPROX_EQ(dB[i].re, dB_exp[i].re, 1e-12);
      APPROX_EQ(dB[i].im, dB_exp[i].im, 1e-12);
    }
  }
}

static void test_single_prec(void) {
  c32 x[4] = {{1, 2}, {3, 4}, {5, 6}, {7, 8}};
  c32 dx[4] = {{0.1f, -0.1f}, {0.2f, -0.2f}, {0.3f, -0.3f}, {0.4f, -0.4f}};
  c32 y[4] = {{0, 0}, {0, 0}, {0, 0}, {0, 0}};
  c32 dy[4] = {{1.5f, 0.5f}, {-2.0f, 1.0f}, {0.25f, -0.75f}, {3.0f, -1.5f}};
  __enzyme_autodiff((void *)f_ccopy_c, enzyme_const, 4, enzyme_dup, x, dx,
                    enzyme_const, 1, enzyme_dup, y, dy, enzyme_const, -1);
  APPROX_EQ(dx[0].re, 3.1f, 1e-5);
  APPROX_EQ(dx[0].im, -1.6f, 1e-5);
  APPROX_EQ(dx[3].re, 1.9f, 1e-5);
  APPROX_EQ(dx[3].im, 0.1f, 1e-5);
  for (int i = 0; i < 4; i++) {
    APPROX_EQ(dy[i].re, 0.0f, 1e-6);
    APPROX_EQ(dy[i].im, 0.0f, 1e-6);
  }

  c32 A[4] = {{1, 1}, {2, 2}, {3, 3}, {4, 4}};
  c32 dA[4] = {{0, 0}, {0, 0}, {0, 0}, {0, 0}};
  c32 B[4] = {{0, 0}, {0, 0}, {0, 0}, {0, 0}};
  c32 dB[4] = {{1, -1}, {2, -2}, {3, -3}, {4, -4}};
  __enzyme_autodiff((void *)f_clacpy_c, enzyme_const, 101, enzyme_const, 121,
                    enzyme_const, 2, enzyme_const, 2, enzyme_dup, A, dA,
                    enzyme_const, 2, enzyme_dup, B, dB, enzyme_const, 2);
  // RowMajor upper 2x2: (0,0)=idx0, (0,1)=idx1, (1,1)=idx3 copied; (1,0)=idx2 untouched
  APPROX_EQ(dA[0].re, 1.0f, 1e-5);
  APPROX_EQ(dA[1].re, 2.0f, 1e-5);
  APPROX_EQ(dA[2].re, 0.0f, 1e-5);
  APPROX_EQ(dA[3].re, 4.0f, 1e-5);
  APPROX_EQ(dB[0].re, 0.0f, 1e-5);
  APPROX_EQ(dB[1].re, 0.0f, 1e-5);
  APPROX_EQ(dB[2].re, 3.0f, 1e-5);
  APPROX_EQ(dB[3].re, 0.0f, 1e-5);
}

int main(void) {
  int incs[4] = {1, 2, -1, -2};
  for (int use_cblas = 0; use_cblas < 2; use_cblas++) {
    for (int ix = 0; ix < 4; ix++) {
      for (int iy = 0; iy < 4; iy++) {
        for (int mask = 0; mask < 4; mask++) {
          test_zcopy(use_cblas, incs[ix], incs[iy], mask & 1, (mask >> 1) & 1);
        }
      }
    }
  }
  int uplos_f[3] = {'U', 'L', 'G'};
  int uplos_c[3] = {121, 122, 0};
  int dims[3][2] = {{3, 3}, {2, 4}, {4, 2}};
  for (int d = 0; d < 3; d++) {
    for (int u = 0; u < 3; u++) {
      for (int mask = 0; mask < 4; mask++) {
        test_zlacpy(0, 102, uplos_f[u], dims[d][0], dims[d][1], mask & 1,
                    (mask >> 1) & 1);
        test_zlacpy(1, 101, uplos_c[u], dims[d][0], dims[d][1], mask & 1,
                    (mask >> 1) & 1);
        test_zlacpy(1, 102, uplos_c[u], dims[d][0], dims[d][1], mask & 1,
                    (mask >> 1) & 1);
      }
    }
  }
  test_single_prec();
  return 0;
}
