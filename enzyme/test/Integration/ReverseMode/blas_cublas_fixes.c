// RUN: if [ %llvmver -ge 12 ]; then %clang -O0 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O1 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O3 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme -mllvm -enzyme-inline=1 | %lli - ; fi

// Numeric and memory-safety integration test for cuBLAS derivative fixes:
// 1. Combined-mode loop caching of device allocations (distinct pointers,
//    exact gradient, each allocation freed once).
// 2. Hoisted cuBLAS v2 scalar-result alloca (no stack overflow across many
//    loop iterations).
// 3. Real cuBLAS spmv reverse-mode diagonal fixup via cublasDger_v2.

#include <stdio.h>
#include "../test_utils.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

extern void __enzyme_autodiff(void *, ...);

static int g_allocs = 0;
static int g_frees = 0;
static int g_track = 0;
static void *g_live[16];
static int g_live_n = 0;

__attribute__((noinline)) int cudaMalloc(void **p, size_t bytes) {
  *p = malloc(bytes ? bytes : 1);
  g_allocs++;
  if (g_track && g_live_n < 16)
    g_live[g_live_n++] = *p;
  return 0;
}

__attribute__((noinline)) int cudaFree(void *p) {
  g_frees++;
  if (g_track) {
    int found = 0;
    for (int i = 0; i < g_live_n; i++) {
      if (g_live[i] == p) {
        g_live[i] = NULL;
        found = 1;
        break;
      }
    }
    if (!found) {
      fprintf(stderr, "double or unknown cudaFree(%p)\n", p);
      abort();
    }
  }
  free(p);
  return 0;
}

__attribute__((noinline)) int cublasDcopy_v2(void *h, int n, const double *x,
                                             int incx, double *y, int incy) {
  (void)h;
  for (int i = 0; i < n; i++)
    y[i * incy] = x[i * incx];
  return 0;
}

__attribute__((noinline)) int cublasDscal_v2(void *h, int n,
                                             const double *alpha, double *x,
                                             int incx) {
  (void)h;
  double a = *alpha;
  for (int i = 0; i < n; i++)
    x[i * incx] *= a;
  return 0;
}

__attribute__((noinline)) int cublasDdot_v2(void *h, int n, const double *x,
                                            int incx, const double *y, int incy,
                                            double *res) {
  (void)h;
  double s = 0.0;
  for (int i = 0; i < n; i++)
    s += x[i * incx] * y[i * incy];
  *res = s;
  return 0;
}

__attribute__((noinline)) int cublasDger_v2(void *h, int m, int n,
                                            const double *alpha,
                                            const double *x, int incx,
                                            const double *y, int incy,
                                            double *A, int lda) {
  (void)h;
  double a = *alpha;
  for (int j = 0; j < n; j++)
    for (int i = 0; i < m; i++)
      A[i + j * lda] += a * x[i * incx] * y[j * incy];
  return 0;
}

static int packed_idx(int uplo, int n, int r, int c) {
  // CUBLAS_FILL_MODE_LOWER = 0, CUBLAS_FILL_MODE_UPPER = 1
  if (uplo == 0) {
    if (r < c) {
      int t = r;
      r = c;
      c = t;
    }
    return c * n - (c * (c - 1)) / 2 + (r - c);
  }
  if (r > c) {
    int t = r;
    r = c;
    c = t;
  }
  return (c * (c + 1)) / 2 + r;
}

__attribute__((noinline)) int cublasDspmv_v2(void *h, int uplo, int n,
                                             const double *alpha,
                                             const double *ap, const double *x,
                                             int incx, const double *beta,
                                             double *y, int incy) {
  (void)h;
  double a = *alpha, b = *beta;
  for (int i = 0; i < n; i++) {
    double s = 0.0;
    for (int j = 0; j < n; j++)
      s += ap[packed_idx(uplo, n, i, j)] * x[j * incx];
    y[i * incy] = a * s + b * y[i * incy];
  }
  return 0;
}

__attribute__((noinline)) int cublasDspr2_v2(void *h, int uplo, int n,
                                             const double *alpha,
                                             const double *x, int incx,
                                             const double *y, int incy,
                                             double *ap) {
  (void)h;
  double a = *alpha;
  for (int j = 0; j < n; j++) {
    int i0 = (uplo == 0) ? j : 0;
    int i1 = (uplo == 0) ? n : j + 1;
    for (int i = i0; i < i1; i++) {
      int k = packed_idx(uplo, n, i, j);
      ap[k] += a * (x[i * incx] * y[j * incy] + y[i * incy] * x[j * incx]);
    }
  }
  return 0;
}

__attribute__((noinline)) static void f_scal_loop(void *h, int n, double *al,
                                                  double *x, int iters) {
  for (int i = 0; i < iters; i++)
    cublasDscal_v2(h, n, al, x, 1);
}

__attribute__((noinline)) static void f_spmv(void *h, int uplo, int n,
                                             double *al, double *ap, double *x,
                                             double *be, double *y) {
  cublasDspmv_v2(h, uplo, n, al, ap, x, 1, be, y, 1);
}

int main(void) {
  // 1. Combined-mode loop with device caches (both constant and runtime iters).
  for (int tc = 0; tc < 2; tc++) {
    int iters = (tc == 0) ? 3 : 4;
    double x[3] = {1.0, 2.0, 3.0};
    double dx[3] = {1.0, 1.0, 1.0};
    double al = 2.0, dal = 0.0;
    g_allocs = g_frees = g_live_n = 0;
    g_track = 1;
    __enzyme_autodiff((void *)f_scal_loop, enzyme_const, (void *)0,
                      enzyme_const, 3, enzyme_dup, &al, &dal, enzyme_dup, x, dx,
                      enzyme_const, iters);
    g_track = 0;
    double expect_dal = iters * pow(al, iters - 1) * (1.0 + 2.0 + 3.0);
    APPROX_EQ(dal, expect_dal, 1e-10);
    APPROX_EQ(dx[0], pow(al, iters), 1e-10);
    if (g_allocs != iters || g_frees != iters) {
      fprintf(stderr, "alloc/free mismatch: %d vs %d (expected %d)\n", g_allocs,
              g_frees, iters);
      abort();
    }
  }

  // 2. Real cuBLAS spmv active ap (both lower and upper packed storage).
  for (int uplo = 0; uplo < 2; uplo++) {
    const int n = 3, np = 6;
    double ap[6] = {2.0, 0.5, -1.0, 3.0, 0.25, 4.0};
    double dap[6] = {0.1, -0.2, 0.3, -0.4, 0.5, -0.6};
    double dap0[6];
    memcpy(dap0, dap, sizeof dap);
    double x[3] = {1.5, -2.0, 0.5};
    double y[3] = {0.7, -0.3, 1.1};
    double dy[3] = {2.0, -1.0, 3.0};
    double dy0[3];
    memcpy(dy0, dy, sizeof dy);
    double al = 1.5, be = 0.5;
    __enzyme_autodiff((void *)f_spmv, enzyme_const, (void *)0, enzyme_const,
                      uplo, enzyme_const, n, enzyme_const, &al, enzyme_dup, ap,
                      dap, enzyme_const, x, enzyme_const, &be, enzyme_dup, y,
                      dy);
    for (int i = 0; i < n; i++)
      APPROX_EQ(dy[i], be * dy0[i], 1e-10);
    for (int j = 0; j < n; j++) {
      int i0 = (uplo == 0) ? j : 0;
      int i1 = (uplo == 0) ? n : j + 1;
      for (int i = i0; i < i1; i++) {
        int k = packed_idx(uplo, n, i, j);
        double contrib = (i == j) ? al * x[i] * dy0[i]
                                  : al * (x[i] * dy0[j] + x[j] * dy0[i]);
        APPROX_EQ(dap[k], dap0[k] + contrib, 1e-10);
      }
    }
  }
  return 0;
}
