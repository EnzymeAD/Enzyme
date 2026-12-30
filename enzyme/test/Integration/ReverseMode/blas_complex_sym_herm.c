// clang-format off
// RUN: if [ %llvmver -ge 12 ]; then %clang -O0 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O1 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O3 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme -mllvm -enzyme-inline=1 | %lli - ; fi
// clang-format on

// Exhaustive forward- and reverse-mode tests for complex symmetric and
// Hermitian BLAS rules across Fortran, CBLAS ColMajor, and CBLAS RowMajor:
// symv, spmv, hemv, hpmv, her, her2, symm, hemm, syrk, syr2k, herk, her2k.
// Verifies forward mode against central finite differences, reverse mode
// against forward mode via the exact real inner-product adjoint identity,
// NaN poisoning outside referenced triangles, and Hermitian diagonal
// imaginary-part semantics (input Im ignored, output Im zeroed, pre-existing
// input-shadow Im preserved).

#include "../blas_complex_inline.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

extern void __enzyme_autodiff(void *, ...);
extern void __enzyme_fwddiff(void *, ...);
extern int enzyme_const;
extern int enzyme_dup;
extern int enzyme_out;

#define z_add c64_add
#define z_mul c64_mul
#define z_conj c64_conj
#define c_add c32_add
#define c_mul c32_mul
#define c_conj c32_conj
#define vec_idx blas_at

static inline int is_l_ch(char c) { return c == 'L' || c == 'l'; }
static inline int is_n_ch(char c) { return c == 'N' || c == 'n'; }
static inline int to_cblas_uplo(char c) { return is_l_ch(c) ? 122 : 121; }
static inline int to_cblas_side(char c) { return is_l_ch(c) ? 141 : 142; }
static inline int to_cblas_trans(char c) {
  if (is_n_ch(c))
    return 111;
  return (c == 'C' || c == 'c') ? 113 : 112;
}
static inline char from_uplo(int u) { return u == 122 ? 'L' : 'U'; }
static inline char from_side(int s) { return s == 141 ? 'L' : 'R'; }
static inline char from_trans(int t) {
  return t == 111 ? 'N' : (t == 113 ? 'C' : 'T');
}

static inline c64 mat_get_z(int layout, const c64 *A, int lda, int i, int j) {
  return layout == 101 ? A[i * lda + j] : A[i + j * lda];
}
static inline void mat_set_z(int layout, c64 *A, int lda, int i, int j, c64 v) {
  if (layout == 101)
    A[i * lda + j] = v;
  else
    A[i + j * lda] = v;
}
static inline c32 mat_get_c(int layout, const c32 *A, int lda, int i, int j) {
  return layout == 101 ? A[i * lda + j] : A[i + j * lda];
}
static inline void mat_set_c(int layout, c32 *A, int lda, int i, int j, c32 v) {
  if (layout == 101)
    A[i * lda + j] = v;
  else
    A[i + j * lda] = v;
}
static inline double mat_get_d(int layout, const double *A, int lda, int i,
                               int j) {
  return layout == 101 ? A[i * lda + j] : A[i + j * lda];
}
static inline void mat_set_d(int layout, double *A, int lda, int i, int j,
                             double v) {
  if (layout == 101)
    A[i * lda + j] = v;
  else
    A[i + j * lda] = v;
}

static inline int packed_idx(int layout, int lo, int n, int i, int j) {
  if (layout == 102) {
    if (lo) {
      if (i < j) {
        int t = i;
        i = j;
        j = t;
      }
      return j * n - (j * (j - 1)) / 2 + (i - j);
    } else {
      if (i > j) {
        int t = i;
        i = j;
        j = t;
      }
      return (j * (j + 1)) / 2 + i;
    }
  } else {
    // RowMajor: upper packed == ColMajor lower with (i,j) swapped.
    if (lo) {
      if (i < j) {
        int t = i;
        i = j;
        j = t;
      }
      return (i * (i + 1)) / 2 + j;
    } else {
      if (i > j) {
        int t = i;
        i = j;
        j = t;
      }
      return i * n - (i * (i - 1)) / 2 + (j - i);
    }
  }
}

static inline c64 sym_get_z(int layout, int lo, int herm, const c64 *A, int lda,
                            int i, int j) {
  if (i == j) {
    c64 v = mat_get_z(layout, A, lda, i, i);
    return herm ? (c64){v.re, 0.0} : v;
  }
  int in_tri = lo ? (i > j) : (i < j);
  if (in_tri)
    return mat_get_z(layout, A, lda, i, j);
  c64 v = mat_get_z(layout, A, lda, j, i);
  return herm ? z_conj(v) : v;
}

static inline c32 sym_get_c(int layout, int lo, int herm, const c32 *A, int lda,
                            int i, int j) {
  if (i == j) {
    c32 v = mat_get_c(layout, A, lda, i, i);
    return herm ? (c32){v.re, 0.0f} : v;
  }
  int in_tri = lo ? (i > j) : (i < j);
  if (in_tri)
    return mat_get_c(layout, A, lda, i, j);
  c32 v = mat_get_c(layout, A, lda, j, i);
  return herm ? c_conj(v) : v;
}

// Reference Level-2/3 BLAS implementations (Level-1 in header).

static void ref_symv_hemv_z(int layout, int uplo, int herm, int n, c64 a,
                            const c64 *A, int lda, const c64 *x, int incx,
                            c64 b, c64 *y, int incy) {
  int lo = (uplo == 122);
  for (int i = 0; i < n; ++i) {
    c64 s = {0.0, 0.0};
    for (int j = 0; j < n; ++j)
      s = z_add(s, z_mul(sym_get_z(layout, lo, herm, A, lda, i, j),
                         x[vec_idx(j, n, incx)]));
    int ky = vec_idx(i, n, incy);
    c64 y0 = (b.re == 0.0 && b.im == 0.0) ? (c64){0.0, 0.0} : z_mul(b, y[ky]);
    y[ky] = z_add(z_mul(a, s), y0);
  }
}
static void ref_symv_hemv_c(int layout, int uplo, int herm, int n, c32 a,
                            const c32 *A, int lda, const c32 *x, int incx,
                            c32 b, c32 *y, int incy) {
  int lo = (uplo == 122);
  for (int i = 0; i < n; ++i) {
    c32 s = {0.0f, 0.0f};
    for (int j = 0; j < n; ++j)
      s = c_add(s, c_mul(sym_get_c(layout, lo, herm, A, lda, i, j),
                         x[vec_idx(j, n, incx)]));
    int ky = vec_idx(i, n, incy);
    c32 y0 =
        (b.re == 0.0f && b.im == 0.0f) ? (c32){0.0f, 0.0f} : c_mul(b, y[ky]);
    y[ky] = c_add(c_mul(a, s), y0);
  }
}

__attribute__((noinline)) void cblas_zsymv(int layout, int uplo, int n,
                                           const void *al, const void *A,
                                           int lda, const void *x, int incx,
                                           const void *be, void *y, int incy) {
  ref_symv_hemv_z(layout, uplo, 0, n, *(const c64 *)al, (const c64 *)A, lda,
                  (const c64 *)x, incx, *(const c64 *)be, (c64 *)y, incy);
}
__attribute__((noinline)) void zsymv_(const char *uplo, const int *n,
                                      const void *al, const void *A,
                                      const int *lda, const void *x,
                                      const int *incx, const void *be, void *y,
                                      const int *incy, long l1) {
  (void)l1;
  cblas_zsymv(102, to_cblas_uplo(*uplo), *n, al, A, *lda, x, *incx, be, y,
              *incy);
}
__attribute__((noinline)) void cblas_csymv(int layout, int uplo, int n,
                                           const void *al, const void *A,
                                           int lda, const void *x, int incx,
                                           const void *be, void *y, int incy) {
  ref_symv_hemv_c(layout, uplo, 0, n, *(const c32 *)al, (const c32 *)A, lda,
                  (const c32 *)x, incx, *(const c32 *)be, (c32 *)y, incy);
}
__attribute__((noinline)) void cblas_zhemv(int layout, int uplo, int n,
                                           const void *al, const void *A,
                                           int lda, const void *x, int incx,
                                           const void *be, void *y, int incy) {
  ref_symv_hemv_z(layout, uplo, 1, n, *(const c64 *)al, (const c64 *)A, lda,
                  (const c64 *)x, incx, *(const c64 *)be, (c64 *)y, incy);
}
__attribute__((noinline)) void zhemv_(const char *uplo, const int *n,
                                      const void *al, const void *A,
                                      const int *lda, const void *x,
                                      const int *incx, const void *be, void *y,
                                      const int *incy, long l1) {
  (void)l1;
  cblas_zhemv(102, to_cblas_uplo(*uplo), *n, al, A, *lda, x, *incx, be, y,
              *incy);
}
__attribute__((noinline)) void cblas_chemv(int layout, int uplo, int n,
                                           const void *al, const void *A,
                                           int lda, const void *x, int incx,
                                           const void *be, void *y, int incy) {
  ref_symv_hemv_c(layout, uplo, 1, n, *(const c32 *)al, (const c32 *)A, lda,
                  (const c32 *)x, incx, *(const c32 *)be, (c32 *)y, incy);
}

static void ref_spmv_hpmv_z(int layout, int uplo, int herm, int n, c64 a,
                            const c64 *ap, const c64 *x, int incx, c64 b,
                            c64 *y, int incy) {
  int lo = (uplo == 122);
  for (int i = 0; i < n; ++i) {
    c64 s = {0.0, 0.0};
    for (int j = 0; j < n; ++j) {
      c64 v = ap[packed_idx(layout, lo, n, i, j)];
      if (i == j && herm)
        v.im = 0.0;
      else if (herm && (lo ? (i < j) : (i > j)))
        v = z_conj(v);
      s = z_add(s, z_mul(v, x[vec_idx(j, n, incx)]));
    }
    int ky = vec_idx(i, n, incy);
    c64 y0 = (b.re == 0.0 && b.im == 0.0) ? (c64){0.0, 0.0} : z_mul(b, y[ky]);
    y[ky] = z_add(z_mul(a, s), y0);
  }
}
__attribute__((noinline)) void cblas_zspmv(int layout, int uplo, int n,
                                           const void *al, const void *ap,
                                           const void *x, int incx,
                                           const void *be, void *y, int incy) {
  ref_spmv_hpmv_z(layout, uplo, 0, n, *(const c64 *)al, (const c64 *)ap,
                  (const c64 *)x, incx, *(const c64 *)be, (c64 *)y, incy);
}
__attribute__((noinline)) void zspmv_(const char *uplo, const int *n,
                                      const void *al, const void *ap,
                                      const void *x, const int *incx,
                                      const void *be, void *y, const int *incy,
                                      long l1) {
  (void)l1;
  cblas_zspmv(102, to_cblas_uplo(*uplo), *n, al, ap, x, *incx, be, y, *incy);
}
__attribute__((noinline)) void cblas_zhpmv(int layout, int uplo, int n,
                                           const void *al, const void *ap,
                                           const void *x, int incx,
                                           const void *be, void *y, int incy) {
  ref_spmv_hpmv_z(layout, uplo, 1, n, *(const c64 *)al, (const c64 *)ap,
                  (const c64 *)x, incx, *(const c64 *)be, (c64 *)y, incy);
}
__attribute__((noinline)) void zhpmv_(const char *uplo, const int *n,
                                      const void *al, const void *ap,
                                      const void *x, const int *incx,
                                      const void *be, void *y, const int *incy,
                                      long l1) {
  (void)l1;
  cblas_zhpmv(102, to_cblas_uplo(*uplo), *n, al, ap, x, *incx, be, y, *incy);
}

__attribute__((noinline)) void cblas_zhpr2(int layout, int uplo, int n,
                                           const void *al, const void *x,
                                           int incx, const void *y, int incy,
                                           void *ap) {
  int lo = (uplo == 122);
  c64 a = *(const c64 *)al;
  const c64 *xv = (const c64 *)x;
  const c64 *yv = (const c64 *)y;
  c64 *apv = (c64 *)ap;
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j)
      if (lo ? (i >= j) : (i <= j)) {
        int idx = packed_idx(layout, lo, n, i, j);
        c64 xi = xv[vec_idx(i, n, incx)], xj = xv[vec_idx(j, n, incx)];
        c64 yi = yv[vec_idx(i, n, incy)], yj = yv[vec_idx(j, n, incy)];
        c64 t = z_add(z_mul(a, z_mul(xi, z_conj(yj))),
                      z_mul(z_conj(a), z_mul(yi, z_conj(xj))));
        if (i == j)
          apv[idx] = (c64){apv[idx].re + t.re, 0.0};
        else
          apv[idx] = z_add(apv[idx], t);
      }
}
__attribute__((noinline)) void zhpr2_(const char *uplo, const int *n,
                                      const void *al, const void *x,
                                      const int *incx, const void *y,
                                      const int *incy, void *ap, long l1) {
  (void)l1;
  cblas_zhpr2(102, to_cblas_uplo(*uplo), *n, al, x, *incx, y, *incy, ap);
}

__attribute__((noinline)) void cblas_zher(int layout, int uplo, int n,
                                          double alpha, const void *x, int incx,
                                          void *A, int lda) {
  int lo = (uplo == 122);
  const c64 *xv = (const c64 *)x;
  c64 *Av = (c64 *)A;
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j)
      if (lo ? (i >= j) : (i <= j)) {
        c64 xi = xv[vec_idx(i, n, incx)], xj = xv[vec_idx(j, n, incx)];
        c64 p = z_mul(xi, z_conj(xj));
        c64 cur = mat_get_z(layout, Av, lda, i, j);
        if (i == j)
          mat_set_z(layout, Av, lda, i, j, (c64){cur.re + alpha * p.re, 0.0});
        else
          mat_set_z(layout, Av, lda, i, j,
                    (c64){cur.re + alpha * p.re, cur.im + alpha * p.im});
      }
}
__attribute__((noinline)) void zher_(const char *uplo, const int *n,
                                     const double *alpha, const void *x,
                                     const int *incx, void *A, const int *lda,
                                     long l1) {
  (void)l1;
  cblas_zher(102, to_cblas_uplo(*uplo), *n, *alpha, x, *incx, A, *lda);
}
__attribute__((noinline)) void cblas_zher2(int layout, int uplo, int n,
                                           const void *al, const void *x,
                                           int incx, const void *y, int incy,
                                           void *A, int lda) {
  int lo = (uplo == 122);
  c64 a = *(const c64 *)al;
  const c64 *xv = (const c64 *)x;
  const c64 *yv = (const c64 *)y;
  c64 *Av = (c64 *)A;
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j)
      if (lo ? (i >= j) : (i <= j)) {
        c64 xi = xv[vec_idx(i, n, incx)], xj = xv[vec_idx(j, n, incx)];
        c64 yi = yv[vec_idx(i, n, incy)], yj = yv[vec_idx(j, n, incy)];
        c64 t = z_add(z_mul(a, z_mul(xi, z_conj(yj))),
                      z_mul(z_conj(a), z_mul(yi, z_conj(xj))));
        c64 cur = mat_get_z(layout, Av, lda, i, j);
        if (i == j)
          mat_set_z(layout, Av, lda, i, j, (c64){cur.re + t.re, 0.0});
        else
          mat_set_z(layout, Av, lda, i, j, z_add(cur, t));
      }
}
__attribute__((noinline)) void zher2_(const char *uplo, const int *n,
                                      const void *al, const void *x,
                                      const int *incx, const void *y,
                                      const int *incy, void *A, const int *lda,
                                      long l1) {
  (void)l1;
  cblas_zher2(102, to_cblas_uplo(*uplo), *n, al, x, *incx, y, *incy, A, *lda);
}
__attribute__((noinline)) void cblas_cher2(int layout, int uplo, int n,
                                           const void *al, const void *x,
                                           int incx, const void *y, int incy,
                                           void *A, int lda) {
  int lo = (uplo == 122);
  c32 a = *(const c32 *)al;
  const c32 *xv = (const c32 *)x;
  const c32 *yv = (const c32 *)y;
  c32 *Av = (c32 *)A;
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j)
      if (lo ? (i >= j) : (i <= j)) {
        c32 xi = xv[vec_idx(i, n, incx)], xj = xv[vec_idx(j, n, incx)];
        c32 yi = yv[vec_idx(i, n, incy)], yj = yv[vec_idx(j, n, incy)];
        c32 t = c_add(c_mul(a, c_mul(xi, c_conj(yj))),
                      c_mul(c_conj(a), c_mul(yi, c_conj(xj))));
        c32 cur = mat_get_c(layout, Av, lda, i, j);
        if (i == j)
          mat_set_c(layout, Av, lda, i, j, (c32){cur.re + t.re, 0.0f});
        else
          mat_set_c(layout, Av, lda, i, j, c_add(cur, t));
      }
}

static void ref_symm_hemm_z(int layout, int side, int uplo, int herm, int m,
                            int n, c64 a, const c64 *A, int lda, const c64 *B,
                            int ldb, c64 b, c64 *C, int ldc) {
  int left = (side == 141), lo = (uplo == 122);
  for (int i = 0; i < m; ++i)
    for (int j = 0; j < n; ++j) {
      c64 s = {0.0, 0.0};
      if (left) {
        for (int p = 0; p < m; ++p)
          s = z_add(s, z_mul(sym_get_z(layout, lo, herm, A, lda, i, p),
                             mat_get_z(layout, B, ldb, p, j)));
      } else {
        for (int p = 0; p < n; ++p)
          s = z_add(s, z_mul(mat_get_z(layout, B, ldb, i, p),
                             sym_get_z(layout, lo, herm, A, lda, p, j)));
      }
      c64 c0 = (b.re == 0.0 && b.im == 0.0)
                   ? (c64){0.0, 0.0}
                   : z_mul(b, mat_get_z(layout, C, ldc, i, j));
      mat_set_z(layout, C, ldc, i, j, z_add(z_mul(a, s), c0));
    }
}
static void ref_symm_hemm_c(int layout, int side, int uplo, int herm, int m,
                            int n, c32 a, const c32 *A, int lda, const c32 *B,
                            int ldb, c32 b, c32 *C, int ldc) {
  int left = (side == 141), lo = (uplo == 122);
  for (int i = 0; i < m; ++i)
    for (int j = 0; j < n; ++j) {
      c32 s = {0.0f, 0.0f};
      if (left) {
        for (int p = 0; p < m; ++p)
          s = c_add(s, c_mul(sym_get_c(layout, lo, herm, A, lda, i, p),
                             mat_get_c(layout, B, ldb, p, j)));
      } else {
        for (int p = 0; p < n; ++p)
          s = c_add(s, c_mul(mat_get_c(layout, B, ldb, i, p),
                             sym_get_c(layout, lo, herm, A, lda, p, j)));
      }
      c32 c0 = (b.re == 0.0f && b.im == 0.0f)
                   ? (c32){0.0f, 0.0f}
                   : c_mul(b, mat_get_c(layout, C, ldc, i, j));
      mat_set_c(layout, C, ldc, i, j, c_add(c_mul(a, s), c0));
    }
}
__attribute__((noinline)) void cblas_zsymm(int layout, int side, int uplo,
                                           int m, int n, const void *al,
                                           const void *A, int lda,
                                           const void *B, int ldb,
                                           const void *be, void *C, int ldc) {
  ref_symm_hemm_z(layout, side, uplo, 0, m, n, *(const c64 *)al, (const c64 *)A,
                  lda, (const c64 *)B, ldb, *(const c64 *)be, (c64 *)C, ldc);
}
__attribute__((noinline)) void zsymm_(const char *side, const char *uplo,
                                      const int *m, const int *n,
                                      const void *al, const void *A,
                                      const int *lda, const void *B,
                                      const int *ldb, const void *be, void *C,
                                      const int *ldc, long l1, long l2) {
  (void)l1;
  (void)l2;
  cblas_zsymm(102, to_cblas_side(*side), to_cblas_uplo(*uplo), *m, *n, al, A,
              *lda, B, *ldb, be, C, *ldc);
}
__attribute__((noinline)) void cblas_csymm(int layout, int side, int uplo,
                                           int m, int n, const void *al,
                                           const void *A, int lda,
                                           const void *B, int ldb,
                                           const void *be, void *C, int ldc) {
  ref_symm_hemm_c(layout, side, uplo, 0, m, n, *(const c32 *)al, (const c32 *)A,
                  lda, (const c32 *)B, ldb, *(const c32 *)be, (c32 *)C, ldc);
}
__attribute__((noinline)) void cblas_zhemm(int layout, int side, int uplo,
                                           int m, int n, const void *al,
                                           const void *A, int lda,
                                           const void *B, int ldb,
                                           const void *be, void *C, int ldc) {
  ref_symm_hemm_z(layout, side, uplo, 1, m, n, *(const c64 *)al, (const c64 *)A,
                  lda, (const c64 *)B, ldb, *(const c64 *)be, (c64 *)C, ldc);
}
__attribute__((noinline)) void zhemm_(const char *side, const char *uplo,
                                      const int *m, const int *n,
                                      const void *al, const void *A,
                                      const int *lda, const void *B,
                                      const int *ldb, const void *be, void *C,
                                      const int *ldc, long l1, long l2) {
  (void)l1;
  (void)l2;
  cblas_zhemm(102, to_cblas_side(*side), to_cblas_uplo(*uplo), *m, *n, al, A,
              *lda, B, *ldb, be, C, *ldc);
}
__attribute__((noinline)) void cblas_chemm(int layout, int side, int uplo,
                                           int m, int n, const void *al,
                                           const void *A, int lda,
                                           const void *B, int ldb,
                                           const void *be, void *C, int ldc) {
  ref_symm_hemm_c(layout, side, uplo, 1, m, n, *(const c32 *)al, (const c32 *)A,
                  lda, (const c32 *)B, ldb, *(const c32 *)be, (c32 *)C, ldc);
}
__attribute__((noinline)) void cblas_dsymm(int layout, int side, int uplo,
                                           int m, int n, double a,
                                           const double *A, int lda,
                                           const double *B, int ldb, double b,
                                           double *C, int ldc) {
  int left = (side == 141), lo = (uplo == 122);
  for (int i = 0; i < m; ++i)
    for (int j = 0; j < n; ++j) {
      double s = 0.0;
      if (left) {
        for (int p = 0; p < m; ++p) {
          double aip = (lo ? (i >= p) : (i <= p))
                           ? mat_get_d(layout, A, lda, i, p)
                           : mat_get_d(layout, A, lda, p, i);
          s += aip * mat_get_d(layout, B, ldb, p, j);
        }
      } else {
        for (int p = 0; p < n; ++p) {
          double apj = (lo ? (p >= j) : (p <= j))
                           ? mat_get_d(layout, A, lda, p, j)
                           : mat_get_d(layout, A, lda, j, p);
          s += mat_get_d(layout, B, ldb, i, p) * apj;
        }
      }
      double c0 = (b == 0.0) ? 0.0 : b * mat_get_d(layout, C, ldc, i, j);
      mat_set_d(layout, C, ldc, i, j, a * s + c0);
    }
}

__attribute__((noinline)) void cblas_dsyrk(int layout, int uplo, int trans,
                                           int n, int k, double a,
                                           const double *A, int lda, double b,
                                           double *C, int ldc) {
  int lo = (uplo == 122), norm = (trans == 111);
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j)
      if (lo ? (i >= j) : (i <= j)) {
        double s = 0.0;
        for (int p = 0; p < k; ++p) {
          double ai = norm ? mat_get_d(layout, A, lda, i, p)
                           : mat_get_d(layout, A, lda, p, i);
          double aj = norm ? mat_get_d(layout, A, lda, j, p)
                           : mat_get_d(layout, A, lda, p, j);
          s += ai * aj;
        }
        double c0 = (b == 0.0) ? 0.0 : b * mat_get_d(layout, C, ldc, i, j);
        mat_set_d(layout, C, ldc, i, j, a * s + c0);
      }
}
__attribute__((noinline)) void cblas_dsyr2k(int layout, int uplo, int trans,
                                            int n, int k, double a,
                                            const double *A, int lda,
                                            const double *B, int ldb, double b,
                                            double *C, int ldc) {
  int lo = (uplo == 122), norm = (trans == 111);
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j)
      if (lo ? (i >= j) : (i <= j)) {
        double s = 0.0;
        for (int p = 0; p < k; ++p) {
          double ai = norm ? mat_get_d(layout, A, lda, i, p)
                           : mat_get_d(layout, A, lda, p, i);
          double aj = norm ? mat_get_d(layout, A, lda, j, p)
                           : mat_get_d(layout, A, lda, p, j);
          double bi = norm ? mat_get_d(layout, B, ldb, i, p)
                           : mat_get_d(layout, B, ldb, p, i);
          double bj = norm ? mat_get_d(layout, B, ldb, j, p)
                           : mat_get_d(layout, B, ldb, p, j);
          s += ai * bj + bi * aj;
        }
        double c0 = (b == 0.0) ? 0.0 : b * mat_get_d(layout, C, ldc, i, j);
        mat_set_d(layout, C, ldc, i, j, a * s + c0);
      }
}

__attribute__((noinline)) void cblas_zsyrk(int layout, int uplo, int trans,
                                           int n, int k, const void *al,
                                           const void *A, int lda,
                                           const void *be, void *C, int ldc) {
  int lo = (uplo == 122), norm = (trans == 111);
  c64 a = *(const c64 *)al, b = *(const c64 *)be;
  const c64 *Av = (const c64 *)A;
  c64 *Cv = (c64 *)C;
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j)
      if (lo ? (i >= j) : (i <= j)) {
        c64 s = {0.0, 0.0};
        for (int p = 0; p < k; ++p) {
          c64 ai = norm ? mat_get_z(layout, Av, lda, i, p)
                        : mat_get_z(layout, Av, lda, p, i);
          c64 aj = norm ? mat_get_z(layout, Av, lda, j, p)
                        : mat_get_z(layout, Av, lda, p, j);
          s = z_add(s, z_mul(ai, aj));
        }
        c64 c0 = (b.re == 0.0 && b.im == 0.0)
                     ? (c64){0.0, 0.0}
                     : z_mul(b, mat_get_z(layout, Cv, ldc, i, j));
        mat_set_z(layout, Cv, ldc, i, j, z_add(z_mul(a, s), c0));
      }
}
__attribute__((noinline)) void zsyrk_(const char *uplo, const char *trans,
                                      const int *n, const int *k,
                                      const void *al, const void *A,
                                      const int *lda, const void *be, void *C,
                                      const int *ldc, long l1, long l2) {
  (void)l1;
  (void)l2;
  cblas_zsyrk(102, to_cblas_uplo(*uplo), to_cblas_trans(*trans), *n, *k, al, A,
              *lda, be, C, *ldc);
}
__attribute__((noinline)) void cblas_csyrk(int layout, int uplo, int trans,
                                           int n, int k, const void *al,
                                           const void *A, int lda,
                                           const void *be, void *C, int ldc) {
  int lo = (uplo == 122), norm = (trans == 111);
  c32 a = *(const c32 *)al, b = *(const c32 *)be;
  const c32 *Av = (const c32 *)A;
  c32 *Cv = (c32 *)C;
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j)
      if (lo ? (i >= j) : (i <= j)) {
        c32 s = {0.0f, 0.0f};
        for (int p = 0; p < k; ++p) {
          c32 ai = norm ? mat_get_c(layout, Av, lda, i, p)
                        : mat_get_c(layout, Av, lda, p, i);
          c32 aj = norm ? mat_get_c(layout, Av, lda, j, p)
                        : mat_get_c(layout, Av, lda, p, j);
          s = c_add(s, c_mul(ai, aj));
        }
        c32 c0 = (b.re == 0.0f && b.im == 0.0f)
                     ? (c32){0.0f, 0.0f}
                     : c_mul(b, mat_get_c(layout, Cv, ldc, i, j));
        mat_set_c(layout, Cv, ldc, i, j, c_add(c_mul(a, s), c0));
      }
}
__attribute__((noinline)) void cblas_zsyr2k(int layout, int uplo, int trans,
                                            int n, int k, const void *al,
                                            const void *A, int lda,
                                            const void *B, int ldb,
                                            const void *be, void *C, int ldc) {
  int lo = (uplo == 122), norm = (trans == 111);
  c64 a = *(const c64 *)al, b = *(const c64 *)be;
  const c64 *Av = (const c64 *)A, *Bv = (const c64 *)B;
  c64 *Cv = (c64 *)C;
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j)
      if (lo ? (i >= j) : (i <= j)) {
        c64 s = {0.0, 0.0};
        for (int p = 0; p < k; ++p) {
          c64 ai = norm ? mat_get_z(layout, Av, lda, i, p)
                        : mat_get_z(layout, Av, lda, p, i);
          c64 aj = norm ? mat_get_z(layout, Av, lda, j, p)
                        : mat_get_z(layout, Av, lda, p, j);
          c64 bi = norm ? mat_get_z(layout, Bv, ldb, i, p)
                        : mat_get_z(layout, Bv, ldb, p, i);
          c64 bj = norm ? mat_get_z(layout, Bv, ldb, j, p)
                        : mat_get_z(layout, Bv, ldb, p, j);
          s = z_add(s, z_add(z_mul(ai, bj), z_mul(bi, aj)));
        }
        c64 c0 = (b.re == 0.0 && b.im == 0.0)
                     ? (c64){0.0, 0.0}
                     : z_mul(b, mat_get_z(layout, Cv, ldc, i, j));
        mat_set_z(layout, Cv, ldc, i, j, z_add(z_mul(a, s), c0));
      }
}
__attribute__((noinline)) void zsyr2k_(const char *uplo, const char *trans,
                                       const int *n, const int *k,
                                       const void *al, const void *A,
                                       const int *lda, const void *B,
                                       const int *ldb, const void *be, void *C,
                                       const int *ldc, long l1, long l2) {
  (void)l1;
  (void)l2;
  cblas_zsyr2k(102, to_cblas_uplo(*uplo), to_cblas_trans(*trans), *n, *k, al, A,
               *lda, B, *ldb, be, C, *ldc);
}
__attribute__((noinline)) void cblas_csyr2k(int layout, int uplo, int trans,
                                            int n, int k, const void *al,
                                            const void *A, int lda,
                                            const void *B, int ldb,
                                            const void *be, void *C, int ldc) {
  int lo = (uplo == 122), norm = (trans == 111);
  c32 a = *(const c32 *)al, b = *(const c32 *)be;
  const c32 *Av = (const c32 *)A, *Bv = (const c32 *)B;
  c32 *Cv = (c32 *)C;
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j)
      if (lo ? (i >= j) : (i <= j)) {
        c32 s = {0.0f, 0.0f};
        for (int p = 0; p < k; ++p) {
          c32 ai = norm ? mat_get_c(layout, Av, lda, i, p)
                        : mat_get_c(layout, Av, lda, p, i);
          c32 aj = norm ? mat_get_c(layout, Av, lda, j, p)
                        : mat_get_c(layout, Av, lda, p, j);
          c32 bi = norm ? mat_get_c(layout, Bv, ldb, i, p)
                        : mat_get_c(layout, Bv, ldb, p, i);
          c32 bj = norm ? mat_get_c(layout, Bv, ldb, j, p)
                        : mat_get_c(layout, Bv, ldb, p, j);
          s = c_add(s, c_add(c_mul(ai, bj), c_mul(bi, aj)));
        }
        c32 c0 = (b.re == 0.0f && b.im == 0.0f)
                     ? (c32){0.0f, 0.0f}
                     : c_mul(b, mat_get_c(layout, Cv, ldc, i, j));
        mat_set_c(layout, Cv, ldc, i, j, c_add(c_mul(a, s), c0));
      }
}

__attribute__((noinline)) void cblas_zherk(int layout, int uplo, int trans,
                                           int n, int k, double alpha,
                                           const void *A, int lda, double beta,
                                           void *C, int ldc) {
  int lo = (uplo == 122), norm = (trans == 111);
  const c64 *Av = (const c64 *)A;
  c64 *Cv = (c64 *)C;
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j)
      if (lo ? (i >= j) : (i <= j)) {
        c64 s = {0.0, 0.0};
        for (int p = 0; p < k; ++p) {
          c64 t1 = norm ? mat_get_z(layout, Av, lda, i, p)
                        : z_conj(mat_get_z(layout, Av, lda, p, i));
          c64 t2 = norm ? z_conj(mat_get_z(layout, Av, lda, j, p))
                        : mat_get_z(layout, Av, lda, p, j);
          s = z_add(s, z_mul(t1, t2));
        }
        c64 cur = mat_get_z(layout, Cv, ldc, i, j);
        if (i == j) {
          double c0 = (beta == 0.0) ? 0.0 : beta * cur.re;
          mat_set_z(layout, Cv, ldc, i, j, (c64){alpha * s.re + c0, 0.0});
        } else {
          c64 c0 = (beta == 0.0) ? (c64){0.0, 0.0}
                                 : (c64){beta * cur.re, beta * cur.im};
          mat_set_z(layout, Cv, ldc, i, j,
                    (c64){alpha * s.re + c0.re, alpha * s.im + c0.im});
        }
      }
}
__attribute__((noinline)) void
zherk_(const char *uplo, const char *trans, const int *n, const int *k,
       const double *alpha, const void *A, const int *lda, const double *beta,
       void *C, const int *ldc, long l1, long l2) {
  (void)l1;
  (void)l2;
  cblas_zherk(102, to_cblas_uplo(*uplo), to_cblas_trans(*trans), *n, *k, *alpha,
              A, *lda, *beta, C, *ldc);
}
__attribute__((noinline)) void cblas_cherk(int layout, int uplo, int trans,
                                           int n, int k, float alpha,
                                           const void *A, int lda, float beta,
                                           void *C, int ldc) {
  int lo = (uplo == 122), norm = (trans == 111);
  const c32 *Av = (const c32 *)A;
  c32 *Cv = (c32 *)C;
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j)
      if (lo ? (i >= j) : (i <= j)) {
        c32 s = {0.0f, 0.0f};
        for (int p = 0; p < k; ++p) {
          c32 t1 = norm ? mat_get_c(layout, Av, lda, i, p)
                        : c_conj(mat_get_c(layout, Av, lda, p, i));
          c32 t2 = norm ? c_conj(mat_get_c(layout, Av, lda, j, p))
                        : mat_get_c(layout, Av, lda, p, j);
          s = c_add(s, c_mul(t1, t2));
        }
        c32 cur = mat_get_c(layout, Cv, ldc, i, j);
        if (i == j) {
          float c0 = (beta == 0.0f) ? 0.0f : beta * cur.re;
          mat_set_c(layout, Cv, ldc, i, j, (c32){alpha * s.re + c0, 0.0f});
        } else {
          c32 c0 = (beta == 0.0f) ? (c32){0.0f, 0.0f}
                                  : (c32){beta * cur.re, beta * cur.im};
          mat_set_c(layout, Cv, ldc, i, j,
                    (c32){alpha * s.re + c0.re, alpha * s.im + c0.im});
        }
      }
}
__attribute__((noinline)) void cblas_zher2k(int layout, int uplo, int trans,
                                            int n, int k, const void *al,
                                            const void *A, int lda,
                                            const void *B, int ldb, double beta,
                                            void *C, int ldc) {
  int lo = (uplo == 122), norm = (trans == 111);
  c64 a = *(const c64 *)al;
  const c64 *Av = (const c64 *)A, *Bv = (const c64 *)B;
  c64 *Cv = (c64 *)C;
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j)
      if (lo ? (i >= j) : (i <= j)) {
        c64 s1 = {0.0, 0.0}, s2 = {0.0, 0.0};
        for (int p = 0; p < k; ++p) {
          c64 ai = norm ? mat_get_z(layout, Av, lda, i, p)
                        : z_conj(mat_get_z(layout, Av, lda, p, i));
          c64 bj = norm ? z_conj(mat_get_z(layout, Bv, ldb, j, p))
                        : mat_get_z(layout, Bv, ldb, p, j);
          c64 bi = norm ? mat_get_z(layout, Bv, ldb, i, p)
                        : z_conj(mat_get_z(layout, Bv, ldb, p, i));
          c64 aj = norm ? z_conj(mat_get_z(layout, Av, lda, j, p))
                        : mat_get_z(layout, Av, lda, p, j);
          s1 = z_add(s1, z_mul(ai, bj));
          s2 = z_add(s2, z_mul(bi, aj));
        }
        c64 t = z_add(z_mul(a, s1), z_mul(z_conj(a), s2));
        c64 cur = mat_get_z(layout, Cv, ldc, i, j);
        if (i == j) {
          double c0 = (beta == 0.0) ? 0.0 : beta * cur.re;
          mat_set_z(layout, Cv, ldc, i, j, (c64){t.re + c0, 0.0});
        } else {
          c64 c0 = (beta == 0.0) ? (c64){0.0, 0.0}
                                 : (c64){beta * cur.re, beta * cur.im};
          mat_set_z(layout, Cv, ldc, i, j, z_add(t, c0));
        }
      }
}
__attribute__((noinline)) void
zher2k_(const char *uplo, const char *trans, const int *n, const int *k,
        const void *al, const void *A, const int *lda, const void *B,
        const int *ldb, const double *beta, void *C, const int *ldc, long l1,
        long l2) {
  (void)l1;
  (void)l2;
  cblas_zher2k(102, to_cblas_uplo(*uplo), to_cblas_trans(*trans), *n, *k, al, A,
               *lda, B, *ldb, *beta, C, *ldc);
}
__attribute__((noinline)) void cblas_cher2k(int layout, int uplo, int trans,
                                            int n, int k, const void *al,
                                            const void *A, int lda,
                                            const void *B, int ldb, float beta,
                                            void *C, int ldc) {
  int lo = (uplo == 122), norm = (trans == 111);
  c32 a = *(const c32 *)al;
  const c32 *Av = (const c32 *)A, *Bv = (const c32 *)B;
  c32 *Cv = (c32 *)C;
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j)
      if (lo ? (i >= j) : (i <= j)) {
        c32 s1 = {0.0f, 0.0f}, s2 = {0.0f, 0.0f};
        for (int p = 0; p < k; ++p) {
          c32 ai = norm ? mat_get_c(layout, Av, lda, i, p)
                        : c_conj(mat_get_c(layout, Av, lda, p, i));
          c32 bj = norm ? c_conj(mat_get_c(layout, Bv, ldb, j, p))
                        : mat_get_c(layout, Bv, ldb, p, j);
          c32 bi = norm ? mat_get_c(layout, Bv, ldb, i, p)
                        : c_conj(mat_get_c(layout, Bv, ldb, p, i));
          c32 aj = norm ? c_conj(mat_get_c(layout, Av, lda, j, p))
                        : mat_get_c(layout, Av, lda, p, j);
          s1 = c_add(s1, c_mul(ai, bj));
          s2 = c_add(s2, c_mul(bi, aj));
        }
        c32 t = c_add(c_mul(a, s1), c_mul(c_conj(a), s2));
        c32 cur = mat_get_c(layout, Cv, ldc, i, j);
        if (i == j) {
          float c0 = (beta == 0.0f) ? 0.0f : beta * cur.re;
          mat_set_c(layout, Cv, ldc, i, j, (c32){t.re + c0, 0.0f});
        } else {
          c32 c0 = (beta == 0.0f) ? (c32){0.0f, 0.0f}
                                  : (c32){beta * cur.re, beta * cur.im};
          mat_set_c(layout, Cv, ldc, i, j, c_add(t, c0));
        }
      }
}

// Differentiated wrappers.
static void f_zsymv_f(int uplo, int n, const c64 *al, const c64 *A, int lda,
                      const c64 *x, int incx, const c64 *be, c64 *y, int incy) {
  char ul = (char)uplo;
  zsymv_(&ul, &n, al, A, &lda, x, &incx, be, y, &incy, 1);
}
static void f_zsymv_c(int layout, int uplo, int n, const c64 *al, const c64 *A,
                      int lda, const c64 *x, int incx, const c64 *be, c64 *y,
                      int incy) {
  cblas_zsymv(layout, uplo, n, al, A, lda, x, incx, be, y, incy);
}
static void f_zhemv_f(int uplo, int n, const c64 *al, const c64 *A, int lda,
                      const c64 *x, int incx, const c64 *be, c64 *y, int incy) {
  char ul = (char)uplo;
  zhemv_(&ul, &n, al, A, &lda, x, &incx, be, y, &incy, 1);
}
static void f_zhemv_c(int layout, int uplo, int n, const c64 *al, const c64 *A,
                      int lda, const c64 *x, int incx, const c64 *be, c64 *y,
                      int incy) {
  cblas_zhemv(layout, uplo, n, al, A, lda, x, incx, be, y, incy);
}
static void f_chemv_c(int layout, int uplo, int n, const c32 *al, const c32 *A,
                      int lda, const c32 *x, int incx, const c32 *be, c32 *y,
                      int incy) {
  cblas_chemv(layout, uplo, n, al, A, lda, x, incx, be, y, incy);
}

static void f_zspmv_f(int uplo, int n, const c64 *al, const c64 *ap,
                      const c64 *x, int incx, const c64 *be, c64 *y, int incy) {
  char ul = (char)uplo;
  zspmv_(&ul, &n, al, ap, x, &incx, be, y, &incy, 1);
}
static void f_zspmv_c(int layout, int uplo, int n, const c64 *al, const c64 *ap,
                      const c64 *x, int incx, const c64 *be, c64 *y, int incy) {
  cblas_zspmv(layout, uplo, n, al, ap, x, incx, be, y, incy);
}
static void f_zhpmv_f(int uplo, int n, const c64 *al, const c64 *ap,
                      const c64 *x, int incx, const c64 *be, c64 *y, int incy) {
  char ul = (char)uplo;
  zhpmv_(&ul, &n, al, ap, x, &incx, be, y, &incy, 1);
}
static void f_zhpmv_c(int layout, int uplo, int n, const c64 *al, const c64 *ap,
                      const c64 *x, int incx, const c64 *be, c64 *y, int incy) {
  cblas_zhpmv(layout, uplo, n, al, ap, x, incx, be, y, incy);
}

static void f_zher_f(int uplo, int n, const double *al, const c64 *x, int incx,
                     c64 *A, int lda) {
  char ul = (char)uplo;
  zher_(&ul, &n, al, x, &incx, A, &lda, 1);
}
static void f_zher_c(int layout, int uplo, int n, const double *al,
                     const c64 *x, int incx, c64 *A, int lda) {
  cblas_zher(layout, uplo, n, *al, x, incx, A, lda);
}
static void f_zher2_f(int uplo, int n, const c64 *al, const c64 *x, int incx,
                      const c64 *y, int incy, c64 *A, int lda) {
  char ul = (char)uplo;
  zher2_(&ul, &n, al, x, &incx, y, &incy, A, &lda, 1);
}
static void f_zher2_c(int layout, int uplo, int n, const c64 *al, const c64 *x,
                      int incx, const c64 *y, int incy, c64 *A, int lda) {
  cblas_zher2(layout, uplo, n, al, x, incx, y, incy, A, lda);
}

static void f_zsymm_f(int side, int uplo, int m, int n, const c64 *al,
                      const c64 *A, int lda, const c64 *B, int ldb,
                      const c64 *be, c64 *C, int ldc) {
  char sd = (char)side, ul = (char)uplo;
  zsymm_(&sd, &ul, &m, &n, al, A, &lda, B, &ldb, be, C, &ldc, 1, 1);
}
static void f_zsymm_c(int layout, int side, int uplo, int m, int n,
                      const c64 *al, const c64 *A, int lda, const c64 *B,
                      int ldb, const c64 *be, c64 *C, int ldc) {
  cblas_zsymm(layout, side, uplo, m, n, al, A, lda, B, ldb, be, C, ldc);
}
static void f_zhemm_f(int side, int uplo, int m, int n, const c64 *al,
                      const c64 *A, int lda, const c64 *B, int ldb,
                      const c64 *be, c64 *C, int ldc) {
  char sd = (char)side, ul = (char)uplo;
  zhemm_(&sd, &ul, &m, &n, al, A, &lda, B, &ldb, be, C, &ldc, 1, 1);
}
static void f_zhemm_c(int layout, int side, int uplo, int m, int n,
                      const c64 *al, const c64 *A, int lda, const c64 *B,
                      int ldb, const c64 *be, c64 *C, int ldc) {
  cblas_zhemm(layout, side, uplo, m, n, al, A, lda, B, ldb, be, C, ldc);
}
static void f_chemm_c(int layout, int side, int uplo, int m, int n,
                      const c32 *al, const c32 *A, int lda, const c32 *B,
                      int ldb, const c32 *be, c32 *C, int ldc) {
  cblas_chemm(layout, side, uplo, m, n, al, A, lda, B, ldb, be, C, ldc);
}

static void f_zsyrk_f(int uplo, int tr, int n, int k, const c64 *al,
                      const c64 *A, int lda, const c64 *be, c64 *C, int ldc) {
  char ul = (char)uplo, ctr = (char)tr;
  zsyrk_(&ul, &ctr, &n, &k, al, A, &lda, be, C, &ldc, 1, 1);
}
static void f_zsyrk_c(int layout, int uplo, int tr, int n, int k, const c64 *al,
                      const c64 *A, int lda, const c64 *be, c64 *C, int ldc) {
  cblas_zsyrk(layout, uplo, tr, n, k, al, A, lda, be, C, ldc);
}
static void f_zsyr2k_f(int uplo, int tr, int n, int k, const c64 *al,
                       const c64 *A, int lda, const c64 *B, int ldb,
                       const c64 *be, c64 *C, int ldc) {
  char ul = (char)uplo, ctr = (char)tr;
  zsyr2k_(&ul, &ctr, &n, &k, al, A, &lda, B, &ldb, be, C, &ldc, 1, 1);
}
static void f_zsyr2k_c(int layout, int uplo, int tr, int n, int k,
                       const c64 *al, const c64 *A, int lda, const c64 *B,
                       int ldb, const c64 *be, c64 *C, int ldc) {
  cblas_zsyr2k(layout, uplo, tr, n, k, al, A, lda, B, ldb, be, C, ldc);
}
static void f_dsyr2k_c(int layout, int uplo, int tr, int n, int k,
                       const double *al, const double *A, int lda,
                       const double *B, int ldb, const double *be, double *C,
                       int ldc) {
  cblas_dsyr2k(layout, uplo, tr, n, k, *al, A, lda, B, ldb, *be, C, ldc);
}

static void f_zherk_f(int uplo, int tr, int n, int k, const double *al,
                      const c64 *A, int lda, const double *be, c64 *C,
                      int ldc) {
  char ul = (char)uplo, ctr = (char)tr;
  zherk_(&ul, &ctr, &n, &k, al, A, &lda, be, C, &ldc, 1, 1);
}
static void f_zherk_c(int layout, int uplo, int tr, int n, int k,
                      const double *al, const c64 *A, int lda, const double *be,
                      c64 *C, int ldc) {
  cblas_zherk(layout, uplo, tr, n, k, *al, A, lda, *be, C, ldc);
}
static void f_cherk_c(int layout, int uplo, int tr, int n, int k,
                      const float *al, const c32 *A, int lda, const float *be,
                      c32 *C, int ldc) {
  cblas_cherk(layout, uplo, tr, n, k, *al, A, lda, *be, C, ldc);
}
static void f_zher2k_f(int uplo, int tr, int n, int k, const c64 *al,
                       const c64 *A, int lda, const c64 *B, int ldb,
                       const double *be, c64 *C, int ldc) {
  char ul = (char)uplo, ctr = (char)tr;
  zher2k_(&ul, &ctr, &n, &k, al, A, &lda, B, &ldb, be, C, &ldc, 1, 1);
}
static void f_zher2k_c(int layout, int uplo, int tr, int n, int k,
                       const c64 *al, const c64 *A, int lda, const c64 *B,
                       int ldb, const double *be, c64 *C, int ldc) {
  cblas_zher2k(layout, uplo, tr, n, k, al, A, lda, B, ldb, *be, C, ldc);
}

static void fill_z(c64 *v, int n, int seed) {
  for (int i = 0; i < n; ++i) {
    v[i].re = 0.27 * ((i * 7 + seed * 3) % 9 - 4) + 0.13;
    v[i].im = -0.21 * ((i * 5 + seed * 11) % 7 - 3) + 0.17;
  }
}
static void fill_c(c32 *v, int n, int seed) {
  for (int i = 0; i < n; ++i) {
    v[i].re = 0.27f * ((i * 7 + seed * 3) % 9 - 4) + 0.13f;
    v[i].im = -0.21f * ((i * 5 + seed * 11) % 7 - 3) + 0.17f;
  }
}
static void fill_d(double *v, int n, int seed) {
  for (int i = 0; i < n; ++i)
    v[i] = 0.27 * ((i * 7 + seed * 3) % 9 - 4) + 0.13;
}

static void poison_tri_z(int layout, int lo, c64 *A, int lda, int n) {
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j)
      if (lo ? (i < j) : (i > j))
        mat_set_z(layout, A, lda, i, j, (c64){NAN, NAN});
}

static void test_symv_hemv_z(int is_herm, int is_fortran, int layout, int uplo,
                             int incx, int incy, c64 alpha, c64 beta) {
  const int n = 4, lda = n + 2;
  const int lo = (uplo == 122);
  char ul = from_uplo(uplo);
  int ax = incx < 0 ? -incx : incx, ay = incy < 0 ? -incy : incy;
  c64 A[64], dA[64], dA0[64], tA[64];
  c64 x[32], dx[32], dx0[32], tx[32];
  c64 y0[32], y[32], y_fwd[32], dy[32], dy_seed[32], ty[32], ty_out[32];
  fill_z(A, lda * n, 1 + uplo);
  poison_tri_z(layout, lo, A, lda, n);
  // Deliberately give diagonal nonzero imaginary part even for Hermitian!
  for (int i = 0; i < n; ++i) {
    c64 v = mat_get_z(layout, A, lda, i, i);
    mat_set_z(layout, A, lda, i, i, (c64){v.re, 5.25 + i});
  }
  fill_z(dA, lda * n, 4);
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j) {
      if (lo ? (i < j) : (i > j))
        mat_set_z(layout, dA, lda, i, j, (c64){23.5, -11.25});
      else if (i == j && is_herm)
        mat_set_z(layout, dA, lda, i, i, (c64){0.3 + i, -7.75 - i});
    }
  memcpy(dA0, dA, sizeof(dA));
  fill_z(tA, lda * n, 7);
  fill_z(x, n * ax, 2);
  fill_z(dx, n * ax, 5);
  memcpy(dx0, dx, sizeof(dx));
  fill_z(tx, n * ax, 8);
  fill_z(y0, n * ay, 3);
  fill_z(dy_seed, n * ay, 6);
  fill_z(ty, n * ay, 9);
  memcpy(y, y0, sizeof(y));
  memcpy(y_fwd, y0, sizeof(y));
  memcpy(dy, dy_seed, sizeof(dy));
  memcpy(ty_out, ty, sizeof(ty));
  c64 dalpha = {0.1, -0.2}, dalpha0 = dalpha, talpha = {0.35, -0.45};
  c64 dbeta = {-0.15, 0.25}, dbeta0 = dbeta, tbeta = {-0.25, 0.55};

  if (is_fortran) {
    if (is_herm) {
      __enzyme_autodiff((void *)f_zhemv_f, enzyme_const, (int)ul, enzyme_const,
                        n, enzyme_dup, &alpha, &dalpha, enzyme_dup, A, dA,
                        enzyme_const, lda, enzyme_dup, x, dx, enzyme_const,
                        incx, enzyme_dup, &beta, &dbeta, enzyme_dup, y, dy,
                        enzyme_const, incy);
      __enzyme_fwddiff((void *)f_zhemv_f, enzyme_const, (int)ul, enzyme_const,
                       n, enzyme_dup, &alpha, &talpha, enzyme_dup, A, tA,
                       enzyme_const, lda, enzyme_dup, x, tx, enzyme_const, incx,
                       enzyme_dup, &beta, &tbeta, enzyme_dup, y_fwd, ty_out,
                       enzyme_const, incy);
    } else {
      __enzyme_autodiff((void *)f_zsymv_f, enzyme_const, (int)ul, enzyme_const,
                        n, enzyme_dup, &alpha, &dalpha, enzyme_dup, A, dA,
                        enzyme_const, lda, enzyme_dup, x, dx, enzyme_const,
                        incx, enzyme_dup, &beta, &dbeta, enzyme_dup, y, dy,
                        enzyme_const, incy);
      __enzyme_fwddiff((void *)f_zsymv_f, enzyme_const, (int)ul, enzyme_const,
                       n, enzyme_dup, &alpha, &talpha, enzyme_dup, A, tA,
                       enzyme_const, lda, enzyme_dup, x, tx, enzyme_const, incx,
                       enzyme_dup, &beta, &tbeta, enzyme_dup, y_fwd, ty_out,
                       enzyme_const, incy);
    }
  } else {
    if (is_herm) {
      __enzyme_autodiff((void *)f_zhemv_c, enzyme_const, layout, enzyme_const,
                        uplo, enzyme_const, n, enzyme_dup, &alpha, &dalpha,
                        enzyme_dup, A, dA, enzyme_const, lda, enzyme_dup, x, dx,
                        enzyme_const, incx, enzyme_dup, &beta, &dbeta,
                        enzyme_dup, y, dy, enzyme_const, incy);
      __enzyme_fwddiff((void *)f_zhemv_c, enzyme_const, layout, enzyme_const,
                       uplo, enzyme_const, n, enzyme_dup, &alpha, &talpha,
                       enzyme_dup, A, tA, enzyme_const, lda, enzyme_dup, x, tx,
                       enzyme_const, incx, enzyme_dup, &beta, &tbeta,
                       enzyme_dup, y_fwd, ty_out, enzyme_const, incy);
    } else {
      __enzyme_autodiff((void *)f_zsymv_c, enzyme_const, layout, enzyme_const,
                        uplo, enzyme_const, n, enzyme_dup, &alpha, &dalpha,
                        enzyme_dup, A, dA, enzyme_const, lda, enzyme_dup, x, dx,
                        enzyme_const, incx, enzyme_dup, &beta, &dbeta,
                        enzyme_dup, y, dy, enzyme_const, incy);
      __enzyme_fwddiff((void *)f_zsymv_c, enzyme_const, layout, enzyme_const,
                       uplo, enzyme_const, n, enzyme_dup, &alpha, &talpha,
                       enzyme_dup, A, tA, enzyme_const, lda, enzyme_dup, x, tx,
                       enzyme_const, incx, enzyme_dup, &beta, &tbeta,
                       enzyme_dup, y_fwd, ty_out, enzyme_const, incy);
    }
  }

  // Forward vs FD.
  double eps = 1e-6;
  c64 Ap[64], Am[64], xp[32], xm[32], yp[32], ym[32];
  memcpy(Ap, A, sizeof(A));
  memcpy(Am, A, sizeof(A));
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j)
      if (lo ? (i >= j) : (i <= j)) {
        c64 a = mat_get_z(layout, A, lda, i, j);
        c64 t = mat_get_z(layout, tA, lda, i, j);
        mat_set_z(layout, Ap, lda, i, j,
                  (c64){a.re + eps * t.re, a.im + eps * t.im});
        mat_set_z(layout, Am, lda, i, j,
                  (c64){a.re - eps * t.re, a.im - eps * t.im});
      }
  for (int i = 0; i < n * ax; ++i) {
    xp[i] = (c64){x[i].re + eps * tx[i].re, x[i].im + eps * tx[i].im};
    xm[i] = (c64){x[i].re - eps * tx[i].re, x[i].im - eps * tx[i].im};
  }
  for (int i = 0; i < n * ay; ++i) {
    yp[i] = (c64){y0[i].re + eps * ty[i].re, y0[i].im + eps * ty[i].im};
    ym[i] = (c64){y0[i].re - eps * ty[i].re, y0[i].im - eps * ty[i].im};
  }
  c64 alp = {alpha.re + eps * talpha.re, alpha.im + eps * talpha.im};
  c64 alm = {alpha.re - eps * talpha.re, alpha.im - eps * talpha.im};
  c64 bep = {beta.re + eps * tbeta.re, beta.im + eps * tbeta.im};
  c64 bem = {beta.re - eps * tbeta.re, beta.im - eps * tbeta.im};
  ref_symv_hemv_z(layout, uplo, is_herm, n, alp, Ap, lda, xp, incx, bep, yp,
                  incy);
  ref_symv_hemv_z(layout, uplo, is_herm, n, alm, Am, lda, xm, incx, bem, ym,
                  incy);
  for (int i = 0; i < n; ++i) {
    int k = vec_idx(i, n, incy);
    APPROX_EQ(ty_out[k].re, (yp[k].re - ym[k].re) / (2 * eps), 1e-6);
    APPROX_EQ(ty_out[k].im, (yp[k].im - ym[k].im) / (2 * eps), 1e-6);
  }

  // Adjoint identity & Hermitian diagonal Im preservation.
  double lhs = 0.0, rhs = 0.0;
  for (int i = 0; i < n; ++i) {
    int ky = vec_idx(i, n, incy);
    int kx = vec_idx(i, n, incx);
    lhs += dy_seed[ky].re * ty_out[ky].re + dy_seed[ky].im * ty_out[ky].im;
    rhs += dy[ky].re * ty[ky].re + dy[ky].im * ty[ky].im;
    rhs += (dx[kx].re - dx0[kx].re) * tx[kx].re +
           (dx[kx].im - dx0[kx].im) * tx[kx].im;
  }
  rhs += (dalpha.re - dalpha0.re) * talpha.re +
         (dalpha.im - dalpha0.im) * talpha.im;
  rhs += (dbeta.re - dbeta0.re) * tbeta.re + (dbeta.im - dbeta0.im) * tbeta.im;
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j) {
      c64 da = mat_get_z(layout, dA, lda, i, j);
      c64 da0 = mat_get_z(layout, dA0, lda, i, j);
      if (lo ? (i < j) : (i > j)) {
        APPROX_EQ(da.re, da0.re, 1e-12);
        APPROX_EQ(da.im, da0.im, 1e-12);
      } else {
        if (i == j && is_herm)
          APPROX_EQ(da.im, da0.im, 1e-12);
        c64 ta = mat_get_z(layout, tA, lda, i, j);
        rhs += (da.re - da0.re) * ta.re + (da.im - da0.im) * ta.im;
      }
    }
  APPROX_EQ(lhs, rhs, 1e-8);
}

static void test_spmv_hpmv_z(int is_herm, int is_fortran, int layout, int uplo,
                             int incx, int incy) {
  const int n = 4, sz = (n * (n + 1)) / 2;
  const int lo = (uplo == 122);
  char ul = from_uplo(uplo);
  int ax = incx < 0 ? -incx : incx, ay = incy < 0 ? -incy : incy;
  c64 ap[16], dap[16], dap0[16], tap[16];
  c64 x[32], dx[32], dx0[32], tx[32];
  c64 y0[32], y[32], y_fwd[32], dy[32], dy_seed[32], ty[32], ty_out[32];
  fill_z(ap, sz, 2 + uplo);
  fill_z(dap, sz, 5);
  for (int i = 0; i < n; ++i) {
    int k = packed_idx(layout, lo, n, i, i);
    ap[k].im = 4.5 + i;
    if (is_herm)
      dap[k].im = -9.25 - i;
  }
  memcpy(dap0, dap, sizeof(dap));
  fill_z(tap, sz, 8);
  fill_z(x, n * ax, 3);
  fill_z(dx, n * ax, 6);
  memcpy(dx0, dx, sizeof(dx));
  fill_z(tx, n * ax, 9);
  fill_z(y0, n * ay, 4);
  fill_z(dy_seed, n * ay, 7);
  fill_z(ty, n * ay, 10);
  memcpy(y, y0, sizeof(y));
  memcpy(y_fwd, y0, sizeof(y));
  memcpy(dy, dy_seed, sizeof(dy));
  memcpy(ty_out, ty, sizeof(ty));
  c64 alpha = {1.2, -0.7}, dalpha = {0, 0}, talpha = {0.3, -0.2};
  c64 beta = {-0.4, 0.8}, dbeta = {0, 0}, tbeta = {-0.1, 0.4};

  if (is_fortran) {
    if (is_herm) {
      __enzyme_autodiff((void *)f_zhpmv_f, enzyme_const, (int)ul, enzyme_const,
                        n, enzyme_dup, &alpha, &dalpha, enzyme_dup, ap, dap,
                        enzyme_dup, x, dx, enzyme_const, incx, enzyme_dup,
                        &beta, &dbeta, enzyme_dup, y, dy, enzyme_const, incy);
      __enzyme_fwddiff((void *)f_zhpmv_f, enzyme_const, (int)ul, enzyme_const,
                       n, enzyme_dup, &alpha, &talpha, enzyme_dup, ap, tap,
                       enzyme_dup, x, tx, enzyme_const, incx, enzyme_dup, &beta,
                       &tbeta, enzyme_dup, y_fwd, ty_out, enzyme_const, incy);
    } else {
      __enzyme_autodiff((void *)f_zspmv_f, enzyme_const, (int)ul, enzyme_const,
                        n, enzyme_dup, &alpha, &dalpha, enzyme_dup, ap, dap,
                        enzyme_dup, x, dx, enzyme_const, incx, enzyme_dup,
                        &beta, &dbeta, enzyme_dup, y, dy, enzyme_const, incy);
      __enzyme_fwddiff((void *)f_zspmv_f, enzyme_const, (int)ul, enzyme_const,
                       n, enzyme_dup, &alpha, &talpha, enzyme_dup, ap, tap,
                       enzyme_dup, x, tx, enzyme_const, incx, enzyme_dup, &beta,
                       &tbeta, enzyme_dup, y_fwd, ty_out, enzyme_const, incy);
    }
  } else {
    if (is_herm) {
      __enzyme_autodiff((void *)f_zhpmv_c, enzyme_const, layout, enzyme_const,
                        uplo, enzyme_const, n, enzyme_dup, &alpha, &dalpha,
                        enzyme_dup, ap, dap, enzyme_dup, x, dx, enzyme_const,
                        incx, enzyme_dup, &beta, &dbeta, enzyme_dup, y, dy,
                        enzyme_const, incy);
      __enzyme_fwddiff((void *)f_zhpmv_c, enzyme_const, layout, enzyme_const,
                       uplo, enzyme_const, n, enzyme_dup, &alpha, &talpha,
                       enzyme_dup, ap, tap, enzyme_dup, x, tx, enzyme_const,
                       incx, enzyme_dup, &beta, &tbeta, enzyme_dup, y_fwd,
                       ty_out, enzyme_const, incy);
    } else {
      __enzyme_autodiff((void *)f_zspmv_c, enzyme_const, layout, enzyme_const,
                        uplo, enzyme_const, n, enzyme_dup, &alpha, &dalpha,
                        enzyme_dup, ap, dap, enzyme_dup, x, dx, enzyme_const,
                        incx, enzyme_dup, &beta, &dbeta, enzyme_dup, y, dy,
                        enzyme_const, incy);
      __enzyme_fwddiff((void *)f_zspmv_c, enzyme_const, layout, enzyme_const,
                       uplo, enzyme_const, n, enzyme_dup, &alpha, &talpha,
                       enzyme_dup, ap, tap, enzyme_dup, x, tx, enzyme_const,
                       incx, enzyme_dup, &beta, &tbeta, enzyme_dup, y_fwd,
                       ty_out, enzyme_const, incy);
    }
  }

  double lhs = 0.0, rhs = 0.0;
  for (int i = 0; i < n; ++i) {
    int ky = vec_idx(i, n, incy);
    int kx = vec_idx(i, n, incx);
    lhs += dy_seed[ky].re * ty_out[ky].re + dy_seed[ky].im * ty_out[ky].im;
    rhs += dy[ky].re * ty[ky].re + dy[ky].im * ty[ky].im;
    rhs += (dx[kx].re - dx0[kx].re) * tx[kx].re +
           (dx[kx].im - dx0[kx].im) * tx[kx].im;
    if (is_herm) {
      int dk = packed_idx(layout, lo, n, i, i);
      APPROX_EQ(dap[dk].im, dap0[dk].im, 1e-12);
    }
  }
  rhs += dalpha.re * talpha.re + dalpha.im * talpha.im;
  rhs += dbeta.re * tbeta.re + dbeta.im * tbeta.im;
  for (int k = 0; k < sz; ++k)
    rhs += (dap[k].re - dap0[k].re) * tap[k].re +
           (dap[k].im - dap0[k].im) * tap[k].im;
  APPROX_EQ(lhs, rhs, 1e-8);
}

static void test_her_her2_z(int is_her2, int is_fortran, int layout, int uplo,
                            int incx, int incy) {
  const int n = 4, lda = n + 2;
  const int lo = (uplo == 122);
  char ul = from_uplo(uplo);
  int ax = incx < 0 ? -incx : incx, ay = incy < 0 ? -incy : incy;
  c64 A0[64], A[64], A_fwd[64], dA[64], dA_seed[64], tA[64], tA_out[64];
  c64 x[32], dx[32], dx0[32], tx[32], y[32], dy[32], dy0[32], ty[32];
  fill_z(A0, lda * n, 2 + uplo);
  poison_tri_z(layout, lo, A0, lda, n);
  fill_z(dA_seed, lda * n, 5);
  fill_z(tA, lda * n, 8);
  for (int i = 0; i < n; ++i) {
    // Nonzero Im on input A, input tangent tA, and incoming adjoint dA_seed!
    c64 a = mat_get_z(layout, A0, lda, i, i);
    mat_set_z(layout, A0, lda, i, i, (c64){a.re, 3.5 + i});
    c64 ds = mat_get_z(layout, dA_seed, lda, i, i);
    mat_set_z(layout, dA_seed, lda, i, i, (c64){ds.re, -6.25 - i});
    c64 ta = mat_get_z(layout, tA, lda, i, i);
    mat_set_z(layout, tA, lda, i, i, (c64){ta.re, 4.75 + i});
  }
  memcpy(A, A0, sizeof(A));
  memcpy(A_fwd, A0, sizeof(A));
  memcpy(dA, dA_seed, sizeof(dA));
  memcpy(tA_out, tA, sizeof(tA));
  fill_z(x, n * ax, 3);
  fill_z(dx, n * ax, 6);
  memcpy(dx0, dx, sizeof(dx));
  fill_z(tx, n * ax, 9);
  fill_z(y, n * ay, 4);
  fill_z(dy, n * ay, 7);
  memcpy(dy0, dy, sizeof(dy));
  fill_z(ty, n * ay, 10);

  double ral = 1.35, dral = 0.0, tral = -0.45;
  c64 zal = {1.15, -0.65}, dzal = {0.0, 0.0}, tzal = {-0.35, 0.55};

  if (is_fortran) {
    if (is_her2) {
      __enzyme_autodiff((void *)f_zher2_f, enzyme_const, (int)ul, enzyme_const,
                        n, enzyme_dup, &zal, &dzal, enzyme_dup, x, dx,
                        enzyme_const, incx, enzyme_dup, y, dy, enzyme_const,
                        incy, enzyme_dup, A, dA, enzyme_const, lda);
      __enzyme_fwddiff((void *)f_zher2_f, enzyme_const, (int)ul, enzyme_const,
                       n, enzyme_dup, &zal, &tzal, enzyme_dup, x, tx,
                       enzyme_const, incx, enzyme_dup, y, ty, enzyme_const,
                       incy, enzyme_dup, A_fwd, tA_out, enzyme_const, lda);
    } else {
      __enzyme_autodiff((void *)f_zher_f, enzyme_const, (int)ul, enzyme_const,
                        n, enzyme_dup, &ral, &dral, enzyme_dup, x, dx,
                        enzyme_const, incx, enzyme_dup, A, dA, enzyme_const,
                        lda);
      __enzyme_fwddiff((void *)f_zher_f, enzyme_const, (int)ul, enzyme_const, n,
                       enzyme_dup, &ral, &tral, enzyme_dup, x, tx, enzyme_const,
                       incx, enzyme_dup, A_fwd, tA_out, enzyme_const, lda);
    }
  } else {
    if (is_her2) {
      __enzyme_autodiff((void *)f_zher2_c, enzyme_const, layout, enzyme_const,
                        uplo, enzyme_const, n, enzyme_dup, &zal, &dzal,
                        enzyme_dup, x, dx, enzyme_const, incx, enzyme_dup, y,
                        dy, enzyme_const, incy, enzyme_dup, A, dA, enzyme_const,
                        lda);
      __enzyme_fwddiff((void *)f_zher2_c, enzyme_const, layout, enzyme_const,
                       uplo, enzyme_const, n, enzyme_dup, &zal, &tzal,
                       enzyme_dup, x, tx, enzyme_const, incx, enzyme_dup, y, ty,
                       enzyme_const, incy, enzyme_dup, A_fwd, tA_out,
                       enzyme_const, lda);
    } else {
      __enzyme_autodiff((void *)f_zher_c, enzyme_const, layout, enzyme_const,
                        uplo, enzyme_const, n, enzyme_dup, &ral, &dral,
                        enzyme_dup, x, dx, enzyme_const, incx, enzyme_dup, A,
                        dA, enzyme_const, lda);
      __enzyme_fwddiff((void *)f_zher_c, enzyme_const, layout, enzyme_const,
                       uplo, enzyme_const, n, enzyme_dup, &ral, &tral,
                       enzyme_dup, x, tx, enzyme_const, incx, enzyme_dup, A_fwd,
                       tA_out, enzyme_const, lda);
    }
  }

  // Forward vs FD + verify Im(tA_out[i,i]) == 0 and Im(dA[i,i]) == 0.
  double eps = 1e-6;
  c64 Ap[64], Am[64], xp[32], xm[32], yp[32], ym[32];
  memcpy(Ap, A0, sizeof(A0));
  memcpy(Am, A0, sizeof(A0));
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j)
      if (lo ? (i >= j) : (i <= j)) {
        c64 a = mat_get_z(layout, A0, lda, i, j);
        c64 t = mat_get_z(layout, tA, lda, i, j);
        mat_set_z(layout, Ap, lda, i, j,
                  (c64){a.re + eps * t.re, a.im + eps * t.im});
        mat_set_z(layout, Am, lda, i, j,
                  (c64){a.re - eps * t.re, a.im - eps * t.im});
      }
  for (int i = 0; i < n * ax; ++i) {
    xp[i] = (c64){x[i].re + eps * tx[i].re, x[i].im + eps * tx[i].im};
    xm[i] = (c64){x[i].re - eps * tx[i].re, x[i].im - eps * tx[i].im};
  }
  for (int i = 0; i < n * ay; ++i) {
    yp[i] = (c64){y[i].re + eps * ty[i].re, y[i].im + eps * ty[i].im};
    ym[i] = (c64){y[i].re - eps * ty[i].re, y[i].im - eps * ty[i].im};
  }
  if (is_her2) {
    c64 zp = {zal.re + eps * tzal.re, zal.im + eps * tzal.im};
    c64 zm = {zal.re - eps * tzal.re, zal.im - eps * tzal.im};
    cblas_zher2(layout, uplo, n, &zp, xp, incx, yp, incy, Ap, lda);
    cblas_zher2(layout, uplo, n, &zm, xm, incx, ym, incy, Am, lda);
  } else {
    cblas_zher(layout, uplo, n, ral + eps * tral, xp, incx, Ap, lda);
    cblas_zher(layout, uplo, n, ral - eps * tral, xm, incx, Am, lda);
  }
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j)
      if (lo ? (i >= j) : (i <= j)) {
        c64 got = mat_get_z(layout, tA_out, lda, i, j);
        c64 p = mat_get_z(layout, Ap, lda, i, j);
        c64 q = mat_get_z(layout, Am, lda, i, j);
        APPROX_EQ(got.re, (p.re - q.re) / (2 * eps), 1e-6);
        APPROX_EQ(got.im, (p.im - q.im) / (2 * eps), 1e-6);
        if (i == j) {
          APPROX_EQ(got.im, 0.0, 1e-12);
          APPROX_EQ(mat_get_z(layout, dA, lda, i, i).im, 0.0, 1e-12);
        }
      }

  double lhs = 0.0, rhs = 0.0;
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j)
      if (lo ? (i >= j) : (i <= j)) {
        c64 ds = mat_get_z(layout, dA_seed, lda, i, j);
        c64 tout = mat_get_z(layout, tA_out, lda, i, j);
        c64 da = mat_get_z(layout, dA, lda, i, j);
        c64 ta = mat_get_z(layout, tA, lda, i, j);
        lhs += ds.re * tout.re + ds.im * tout.im;
        rhs += da.re * ta.re + da.im * ta.im;
      }
  for (int i = 0; i < n; ++i) {
    int kx = vec_idx(i, n, incx);
    rhs += (dx[kx].re - dx0[kx].re) * tx[kx].re +
           (dx[kx].im - dx0[kx].im) * tx[kx].im;
    if (is_her2) {
      int ky = vec_idx(i, n, incy);
      rhs += (dy[ky].re - dy0[ky].re) * ty[ky].re +
             (dy[ky].im - dy0[ky].im) * ty[ky].im;
    }
  }
  if (is_her2)
    rhs += dzal.re * tzal.re + dzal.im * tzal.im;
  else
    rhs += dral * tral;
  APPROX_EQ(lhs, rhs, 1e-8);
}

static void test_symm_hemm_z(int is_herm, int is_fortran, int layout, int side,
                             int uplo, int m, int n, c64 alpha, c64 beta) {
  const int k = (side == 141) ? m : n;
  const int lo = (uplo == 122);
  const int lda = k + 2, ldb = (layout == 101 ? n : m) + 2;
  const int ldc = ldb;
  char sd = from_side(side), ul = from_uplo(uplo);
  c64 A[64], dA[64], dA0[64], tA[64];
  c64 B[64], dB[64], dB0[64], tB[64];
  c64 C0[64], C[64], C_fwd[64], dC[64], dC_seed[64], tC[64], tC_out[64];
  fill_z(A, lda * k, 1 + side + uplo);
  poison_tri_z(layout, lo, A, lda, k);
  for (int i = 0; i < k; ++i) {
    c64 a = mat_get_z(layout, A, lda, i, i);
    mat_set_z(layout, A, lda, i, i, (c64){a.re, 6.25 + i});
  }
  fill_z(dA, lda * k, 4);
  for (int i = 0; i < k; ++i)
    for (int j = 0; j < k; ++j) {
      if (lo ? (i < j) : (i > j))
        mat_set_z(layout, dA, lda, i, j, (c64){-15.5, 9.75});
      else if (i == j && is_herm)
        mat_set_z(layout, dA, lda, i, i, (c64){0.5 + i, -8.5 - i});
    }
  memcpy(dA0, dA, sizeof(dA));
  fill_z(tA, lda * k, 7);
  fill_z(B, ldb * (layout == 101 ? m : n), 2);
  fill_z(dB, ldb * (layout == 101 ? m : n), 5);
  memcpy(dB0, dB, sizeof(dB));
  fill_z(tB, ldb * (layout == 101 ? m : n), 8);
  fill_z(C0, ldc * (layout == 101 ? m : n), 3);
  fill_z(dC_seed, ldc * (layout == 101 ? m : n), 6);
  fill_z(tC, ldc * (layout == 101 ? m : n), 9);
  memcpy(C, C0, sizeof(C));
  memcpy(C_fwd, C0, sizeof(C));
  memcpy(dC, dC_seed, sizeof(dC));
  memcpy(tC_out, tC, sizeof(tC));
  c64 dalpha = {0, 0}, talpha = {0.25, -0.35};
  c64 dbeta = {0, 0}, tbeta = {-0.2, 0.45};

  if (is_fortran) {
    if (is_herm) {
      __enzyme_autodiff((void *)f_zhemm_f, enzyme_const, (int)sd, enzyme_const,
                        (int)ul, enzyme_const, m, enzyme_const, n, enzyme_dup,
                        &alpha, &dalpha, enzyme_dup, A, dA, enzyme_const, lda,
                        enzyme_dup, B, dB, enzyme_const, ldb, enzyme_dup, &beta,
                        &dbeta, enzyme_dup, C, dC, enzyme_const, ldc);
      __enzyme_fwddiff((void *)f_zhemm_f, enzyme_const, (int)sd, enzyme_const,
                       (int)ul, enzyme_const, m, enzyme_const, n, enzyme_dup,
                       &alpha, &talpha, enzyme_dup, A, tA, enzyme_const, lda,
                       enzyme_dup, B, tB, enzyme_const, ldb, enzyme_dup, &beta,
                       &tbeta, enzyme_dup, C_fwd, tC_out, enzyme_const, ldc);
    } else {
      __enzyme_autodiff((void *)f_zsymm_f, enzyme_const, (int)sd, enzyme_const,
                        (int)ul, enzyme_const, m, enzyme_const, n, enzyme_dup,
                        &alpha, &dalpha, enzyme_dup, A, dA, enzyme_const, lda,
                        enzyme_dup, B, dB, enzyme_const, ldb, enzyme_dup, &beta,
                        &dbeta, enzyme_dup, C, dC, enzyme_const, ldc);
      __enzyme_fwddiff((void *)f_zsymm_f, enzyme_const, (int)sd, enzyme_const,
                       (int)ul, enzyme_const, m, enzyme_const, n, enzyme_dup,
                       &alpha, &talpha, enzyme_dup, A, tA, enzyme_const, lda,
                       enzyme_dup, B, tB, enzyme_const, ldb, enzyme_dup, &beta,
                       &tbeta, enzyme_dup, C_fwd, tC_out, enzyme_const, ldc);
    }
  } else {
    if (is_herm) {
      __enzyme_autodiff((void *)f_zhemm_c, enzyme_const, layout, enzyme_const,
                        side, enzyme_const, uplo, enzyme_const, m, enzyme_const,
                        n, enzyme_dup, &alpha, &dalpha, enzyme_dup, A, dA,
                        enzyme_const, lda, enzyme_dup, B, dB, enzyme_const, ldb,
                        enzyme_dup, &beta, &dbeta, enzyme_dup, C, dC,
                        enzyme_const, ldc);
      __enzyme_fwddiff((void *)f_zhemm_c, enzyme_const, layout, enzyme_const,
                       side, enzyme_const, uplo, enzyme_const, m, enzyme_const,
                       n, enzyme_dup, &alpha, &talpha, enzyme_dup, A, tA,
                       enzyme_const, lda, enzyme_dup, B, tB, enzyme_const, ldb,
                       enzyme_dup, &beta, &tbeta, enzyme_dup, C_fwd, tC_out,
                       enzyme_const, ldc);
    } else {
      __enzyme_autodiff((void *)f_zsymm_c, enzyme_const, layout, enzyme_const,
                        side, enzyme_const, uplo, enzyme_const, m, enzyme_const,
                        n, enzyme_dup, &alpha, &dalpha, enzyme_dup, A, dA,
                        enzyme_const, lda, enzyme_dup, B, dB, enzyme_const, ldb,
                        enzyme_dup, &beta, &dbeta, enzyme_dup, C, dC,
                        enzyme_const, ldc);
      __enzyme_fwddiff((void *)f_zsymm_c, enzyme_const, layout, enzyme_const,
                       side, enzyme_const, uplo, enzyme_const, m, enzyme_const,
                       n, enzyme_dup, &alpha, &talpha, enzyme_dup, A, tA,
                       enzyme_const, lda, enzyme_dup, B, tB, enzyme_const, ldb,
                       enzyme_dup, &beta, &tbeta, enzyme_dup, C_fwd, tC_out,
                       enzyme_const, ldc);
    }
  }

  double lhs = 0.0, rhs = 0.0;
  for (int i = 0; i < m; ++i)
    for (int j = 0; j < n; ++j) {
      c64 s = mat_get_z(layout, dC_seed, ldc, i, j);
      c64 tout = mat_get_z(layout, tC_out, ldc, i, j);
      c64 dc = mat_get_z(layout, dC, ldc, i, j);
      c64 tc = mat_get_z(layout, tC, ldc, i, j);
      c64 db = mat_get_z(layout, dB, ldb, i, j);
      c64 db0 = mat_get_z(layout, dB0, ldb, i, j);
      c64 tb = mat_get_z(layout, tB, ldb, i, j);
      lhs += s.re * tout.re + s.im * tout.im;
      rhs += dc.re * tc.re + dc.im * tc.im;
      rhs += (db.re - db0.re) * tb.re + (db.im - db0.im) * tb.im;
    }
  rhs += dalpha.re * talpha.re + dalpha.im * talpha.im;
  rhs += dbeta.re * tbeta.re + dbeta.im * tbeta.im;
  for (int i = 0; i < k; ++i)
    for (int j = 0; j < k; ++j) {
      c64 da = mat_get_z(layout, dA, lda, i, j);
      c64 da0 = mat_get_z(layout, dA0, lda, i, j);
      if (lo ? (i < j) : (i > j)) {
        APPROX_EQ(da.re, da0.re, 1e-12);
        APPROX_EQ(da.im, da0.im, 1e-12);
      } else {
        if (i == j && is_herm)
          APPROX_EQ(da.im, da0.im, 1e-12);
        c64 ta = mat_get_z(layout, tA, lda, i, j);
        rhs += (da.re - da0.re) * ta.re + (da.im - da0.im) * ta.im;
      }
    }
  APPROX_EQ(lhs, rhs, 1e-8);
}

static void test_syrk_syr2k_z(int is_r2k, int is_fortran, int layout, int uplo,
                              int trans, c64 alpha, c64 beta) {
  const int n = 4, k = 3, lo = (uplo == 122), norm = (trans == 111);
  const int mA = norm ? n : k, nA = norm ? k : n;
  const int lda = (layout == 101 ? nA : mA) + 2, ldb = lda, ldc = n + 2;
  char ul = from_uplo(uplo), tr = from_trans(trans);
  c64 A[64], dA[64], dA0[64], tA[64];
  c64 B[64], dB[64], dB0[64], tB[64];
  c64 C0[64], C[64], C_fwd[64], dC[64], dC_seed[64], tC[64], tC_out[64];
  fill_z(A, lda * (layout == 101 ? mA : nA), 1 + trans);
  fill_z(dA, lda * (layout == 101 ? mA : nA), 4);
  memcpy(dA0, dA, sizeof(dA));
  fill_z(tA, lda * (layout == 101 ? mA : nA), 7);
  fill_z(B, ldb * (layout == 101 ? mA : nA), 2 + uplo);
  fill_z(dB, ldb * (layout == 101 ? mA : nA), 5);
  memcpy(dB0, dB, sizeof(dB));
  fill_z(tB, ldb * (layout == 101 ? mA : nA), 8);
  fill_z(C0, ldc * n, 3);
  poison_tri_z(layout, lo, C0, ldc, n);
  fill_z(dC_seed, ldc * n, 6);
  fill_z(tC, ldc * n, 9);
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j)
      if (lo ? (i < j) : (i > j))
        mat_set_z(layout, dC_seed, ldc, i, j, (c64){17.25, -13.5});
  memcpy(C, C0, sizeof(C));
  memcpy(C_fwd, C0, sizeof(C));
  memcpy(dC, dC_seed, sizeof(dC));
  memcpy(tC_out, tC, sizeof(tC));
  c64 dalpha = {0, 0}, talpha = {0.3, -0.4};
  c64 dbeta = {0, 0}, tbeta = {-0.25, 0.35};

  if (is_fortran) {
    if (is_r2k) {
      __enzyme_autodiff((void *)f_zsyr2k_f, enzyme_const, (int)ul, enzyme_const,
                        (int)tr, enzyme_const, n, enzyme_const, k, enzyme_dup,
                        &alpha, &dalpha, enzyme_dup, A, dA, enzyme_const, lda,
                        enzyme_dup, B, dB, enzyme_const, ldb, enzyme_dup, &beta,
                        &dbeta, enzyme_dup, C, dC, enzyme_const, ldc);
      __enzyme_fwddiff((void *)f_zsyr2k_f, enzyme_const, (int)ul, enzyme_const,
                       (int)tr, enzyme_const, n, enzyme_const, k, enzyme_dup,
                       &alpha, &talpha, enzyme_dup, A, tA, enzyme_const, lda,
                       enzyme_dup, B, tB, enzyme_const, ldb, enzyme_dup, &beta,
                       &tbeta, enzyme_dup, C_fwd, tC_out, enzyme_const, ldc);
    } else {
      __enzyme_autodiff((void *)f_zsyrk_f, enzyme_const, (int)ul, enzyme_const,
                        (int)tr, enzyme_const, n, enzyme_const, k, enzyme_dup,
                        &alpha, &dalpha, enzyme_dup, A, dA, enzyme_const, lda,
                        enzyme_dup, &beta, &dbeta, enzyme_dup, C, dC,
                        enzyme_const, ldc);
      __enzyme_fwddiff((void *)f_zsyrk_f, enzyme_const, (int)ul, enzyme_const,
                       (int)tr, enzyme_const, n, enzyme_const, k, enzyme_dup,
                       &alpha, &talpha, enzyme_dup, A, tA, enzyme_const, lda,
                       enzyme_dup, &beta, &tbeta, enzyme_dup, C_fwd, tC_out,
                       enzyme_const, ldc);
    }
  } else {
    if (is_r2k) {
      __enzyme_autodiff((void *)f_zsyr2k_c, enzyme_const, layout, enzyme_const,
                        uplo, enzyme_const, trans, enzyme_const, n,
                        enzyme_const, k, enzyme_dup, &alpha, &dalpha,
                        enzyme_dup, A, dA, enzyme_const, lda, enzyme_dup, B, dB,
                        enzyme_const, ldb, enzyme_dup, &beta, &dbeta,
                        enzyme_dup, C, dC, enzyme_const, ldc);
      __enzyme_fwddiff((void *)f_zsyr2k_c, enzyme_const, layout, enzyme_const,
                       uplo, enzyme_const, trans, enzyme_const, n, enzyme_const,
                       k, enzyme_dup, &alpha, &talpha, enzyme_dup, A, tA,
                       enzyme_const, lda, enzyme_dup, B, tB, enzyme_const, ldb,
                       enzyme_dup, &beta, &tbeta, enzyme_dup, C_fwd, tC_out,
                       enzyme_const, ldc);
    } else {
      __enzyme_autodiff((void *)f_zsyrk_c, enzyme_const, layout, enzyme_const,
                        uplo, enzyme_const, trans, enzyme_const, n,
                        enzyme_const, k, enzyme_dup, &alpha, &dalpha,
                        enzyme_dup, A, dA, enzyme_const, lda, enzyme_dup, &beta,
                        &dbeta, enzyme_dup, C, dC, enzyme_const, ldc);
      __enzyme_fwddiff((void *)f_zsyrk_c, enzyme_const, layout, enzyme_const,
                       uplo, enzyme_const, trans, enzyme_const, n, enzyme_const,
                       k, enzyme_dup, &alpha, &talpha, enzyme_dup, A, tA,
                       enzyme_const, lda, enzyme_dup, &beta, &tbeta, enzyme_dup,
                       C_fwd, tC_out, enzyme_const, ldc);
    }
  }

  double lhs = 0.0, rhs = 0.0;
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j) {
      c64 s = mat_get_z(layout, dC_seed, ldc, i, j);
      c64 dc = mat_get_z(layout, dC, ldc, i, j);
      if (lo ? (i < j) : (i > j)) {
        APPROX_EQ(dc.re, s.re, 1e-12);
        APPROX_EQ(dc.im, s.im, 1e-12);
      } else {
        c64 tout = mat_get_z(layout, tC_out, ldc, i, j);
        c64 tc = mat_get_z(layout, tC, ldc, i, j);
        lhs += s.re * tout.re + s.im * tout.im;
        rhs += dc.re * tc.re + dc.im * tc.im;
      }
    }
  for (int i = 0; i < mA; ++i)
    for (int j = 0; j < nA; ++j) {
      c64 da = mat_get_z(layout, dA, lda, i, j);
      c64 da0 = mat_get_z(layout, dA0, lda, i, j);
      c64 ta = mat_get_z(layout, tA, lda, i, j);
      rhs += (da.re - da0.re) * ta.re + (da.im - da0.im) * ta.im;
      if (is_r2k) {
        c64 db = mat_get_z(layout, dB, ldb, i, j);
        c64 db0 = mat_get_z(layout, dB0, ldb, i, j);
        c64 tb = mat_get_z(layout, tB, ldb, i, j);
        rhs += (db.re - db0.re) * tb.re + (db.im - db0.im) * tb.im;
      }
    }
  rhs += dalpha.re * talpha.re + dalpha.im * talpha.im;
  rhs += dbeta.re * tbeta.re + dbeta.im * tbeta.im;
  APPROX_EQ(lhs, rhs, 1e-8);
}

static void test_herk_her2k_z(int is_r2k, int is_fortran, int layout, int uplo,
                              int trans, double ralpha, c64 zalpha,
                              double beta) {
  const int n = 4, k = 3, lo = (uplo == 122), norm = (trans == 111);
  const int mA = norm ? n : k, nA = norm ? k : n;
  const int lda = (layout == 101 ? nA : mA) + 2, ldb = lda, ldc = n + 2;
  char ul = from_uplo(uplo), tr = from_trans(trans);
  c64 A[64], dA[64], dA0[64], tA[64];
  c64 B[64], dB[64], dB0[64], tB[64];
  c64 C0[64], C[64], C_fwd[64], dC[64], dC_seed[64], tC[64], tC_out[64];
  fill_z(A, lda * (layout == 101 ? mA : nA), 1 + trans);
  fill_z(dA, lda * (layout == 101 ? mA : nA), 4);
  memcpy(dA0, dA, sizeof(dA));
  fill_z(tA, lda * (layout == 101 ? mA : nA), 7);
  fill_z(B, ldb * (layout == 101 ? mA : nA), 2 + uplo);
  fill_z(dB, ldb * (layout == 101 ? mA : nA), 5);
  memcpy(dB0, dB, sizeof(dB));
  fill_z(tB, ldb * (layout == 101 ? mA : nA), 8);
  fill_z(C0, ldc * n, 3);
  poison_tri_z(layout, lo, C0, ldc, n);
  fill_z(dC_seed, ldc * n, 6);
  fill_z(tC, ldc * n, 9);
  for (int i = 0; i < n; ++i) {
    // Nonzero Im on diagonal of C0, dC_seed, and tC!
    c64 c0 = mat_get_z(layout, C0, ldc, i, i);
    mat_set_z(layout, C0, ldc, i, i, (c64){c0.re, 5.5 + i});
    c64 ds = mat_get_z(layout, dC_seed, ldc, i, i);
    mat_set_z(layout, dC_seed, ldc, i, i, (c64){ds.re, -7.25 - i});
    c64 tc = mat_get_z(layout, tC, ldc, i, i);
    mat_set_z(layout, tC, ldc, i, i, (c64){tc.re, 4.125 + i});
    for (int j = 0; j < n; ++j)
      if (lo ? (i < j) : (i > j))
        mat_set_z(layout, dC_seed, ldc, i, j, (c64){19.5, -14.25});
  }
  memcpy(C, C0, sizeof(C));
  memcpy(C_fwd, C0, sizeof(C));
  memcpy(dC, dC_seed, sizeof(dC));
  memcpy(tC_out, tC, sizeof(tC));
  double dral = 0.0, tral = -0.35;
  c64 dzal = {0.0, 0.0}, tzal = {0.3, -0.4};
  double dbeta = 0.0, tbeta = -0.25;

  if (is_fortran) {
    if (is_r2k) {
      __enzyme_autodiff((void *)f_zher2k_f, enzyme_const, (int)ul, enzyme_const,
                        (int)tr, enzyme_const, n, enzyme_const, k, enzyme_dup,
                        &zalpha, &dzal, enzyme_dup, A, dA, enzyme_const, lda,
                        enzyme_dup, B, dB, enzyme_const, ldb, enzyme_dup, &beta,
                        &dbeta, enzyme_dup, C, dC, enzyme_const, ldc);
      __enzyme_fwddiff((void *)f_zher2k_f, enzyme_const, (int)ul, enzyme_const,
                       (int)tr, enzyme_const, n, enzyme_const, k, enzyme_dup,
                       &zalpha, &tzal, enzyme_dup, A, tA, enzyme_const, lda,
                       enzyme_dup, B, tB, enzyme_const, ldb, enzyme_dup, &beta,
                       &tbeta, enzyme_dup, C_fwd, tC_out, enzyme_const, ldc);
    } else {
      __enzyme_autodiff((void *)f_zherk_f, enzyme_const, (int)ul, enzyme_const,
                        (int)tr, enzyme_const, n, enzyme_const, k, enzyme_dup,
                        &ralpha, &dral, enzyme_dup, A, dA, enzyme_const, lda,
                        enzyme_dup, &beta, &dbeta, enzyme_dup, C, dC,
                        enzyme_const, ldc);
      __enzyme_fwddiff((void *)f_zherk_f, enzyme_const, (int)ul, enzyme_const,
                       (int)tr, enzyme_const, n, enzyme_const, k, enzyme_dup,
                       &ralpha, &tral, enzyme_dup, A, tA, enzyme_const, lda,
                       enzyme_dup, &beta, &tbeta, enzyme_dup, C_fwd, tC_out,
                       enzyme_const, ldc);
    }
  } else {
    if (is_r2k) {
      __enzyme_autodiff((void *)f_zher2k_c, enzyme_const, layout, enzyme_const,
                        uplo, enzyme_const, trans, enzyme_const, n,
                        enzyme_const, k, enzyme_dup, &zalpha, &dzal, enzyme_dup,
                        A, dA, enzyme_const, lda, enzyme_dup, B, dB,
                        enzyme_const, ldb, enzyme_dup, &beta, &dbeta,
                        enzyme_dup, C, dC, enzyme_const, ldc);
      __enzyme_fwddiff((void *)f_zher2k_c, enzyme_const, layout, enzyme_const,
                       uplo, enzyme_const, trans, enzyme_const, n, enzyme_const,
                       k, enzyme_dup, &zalpha, &tzal, enzyme_dup, A, tA,
                       enzyme_const, lda, enzyme_dup, B, tB, enzyme_const, ldb,
                       enzyme_dup, &beta, &tbeta, enzyme_dup, C_fwd, tC_out,
                       enzyme_const, ldc);
    } else {
      __enzyme_autodiff((void *)f_zherk_c, enzyme_const, layout, enzyme_const,
                        uplo, enzyme_const, trans, enzyme_const, n,
                        enzyme_const, k, enzyme_dup, &ralpha, &dral, enzyme_dup,
                        A, dA, enzyme_const, lda, enzyme_dup, &beta, &dbeta,
                        enzyme_dup, C, dC, enzyme_const, ldc);
      __enzyme_fwddiff((void *)f_zherk_c, enzyme_const, layout, enzyme_const,
                       uplo, enzyme_const, trans, enzyme_const, n, enzyme_const,
                       k, enzyme_dup, &ralpha, &tral, enzyme_dup, A, tA,
                       enzyme_const, lda, enzyme_dup, &beta, &tbeta, enzyme_dup,
                       C_fwd, tC_out, enzyme_const, ldc);
    }
  }

  // Forward vs FD + verify Im(tC_out[i,i]) == 0 and Im(dC[i,i]) == 0.
  double eps = 1e-6;
  c64 Ap[64], Am[64], Bp[64], Bm[64], Cp[64], Cm[64];
  memcpy(Ap, A, sizeof(A));
  memcpy(Am, A, sizeof(A));
  memcpy(Bp, B, sizeof(B));
  memcpy(Bm, B, sizeof(B));
  memcpy(Cp, C0, sizeof(C0));
  memcpy(Cm, C0, sizeof(C0));
  for (int i = 0; i < mA; ++i)
    for (int j = 0; j < nA; ++j) {
      c64 a = mat_get_z(layout, A, lda, i, j);
      c64 ta = mat_get_z(layout, tA, lda, i, j);
      mat_set_z(layout, Ap, lda, i, j,
                (c64){a.re + eps * ta.re, a.im + eps * ta.im});
      mat_set_z(layout, Am, lda, i, j,
                (c64){a.re - eps * ta.re, a.im - eps * ta.im});
      if (is_r2k) {
        c64 b = mat_get_z(layout, B, ldb, i, j);
        c64 tb = mat_get_z(layout, tB, ldb, i, j);
        mat_set_z(layout, Bp, ldb, i, j,
                  (c64){b.re + eps * tb.re, b.im + eps * tb.im});
        mat_set_z(layout, Bm, ldb, i, j,
                  (c64){b.re - eps * tb.re, b.im - eps * tb.im});
      }
    }
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j)
      if (lo ? (i >= j) : (i <= j)) {
        c64 c = mat_get_z(layout, C0, ldc, i, j);
        c64 tc = mat_get_z(layout, tC, ldc, i, j);
        mat_set_z(layout, Cp, ldc, i, j,
                  (c64){c.re + eps * tc.re, c.im + eps * tc.im});
        mat_set_z(layout, Cm, ldc, i, j,
                  (c64){c.re - eps * tc.re, c.im - eps * tc.im});
      }
  if (is_r2k) {
    c64 zp = {zalpha.re + eps * tzal.re, zalpha.im + eps * tzal.im};
    c64 zm = {zalpha.re - eps * tzal.re, zalpha.im - eps * tzal.im};
    cblas_zher2k(layout, uplo, trans, n, k, &zp, Ap, lda, Bp, ldb,
                 beta + eps * tbeta, Cp, ldc);
    cblas_zher2k(layout, uplo, trans, n, k, &zm, Am, lda, Bm, ldb,
                 beta - eps * tbeta, Cm, ldc);
  } else {
    cblas_zherk(layout, uplo, trans, n, k, ralpha + eps * tral, Ap, lda,
                beta + eps * tbeta, Cp, ldc);
    cblas_zherk(layout, uplo, trans, n, k, ralpha - eps * tral, Am, lda,
                beta - eps * tbeta, Cm, ldc);
  }

  double lhs = 0.0, rhs = 0.0;
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j) {
      c64 s = mat_get_z(layout, dC_seed, ldc, i, j);
      c64 dc = mat_get_z(layout, dC, ldc, i, j);
      if (lo ? (i < j) : (i > j)) {
        APPROX_EQ(dc.re, s.re, 1e-12);
        APPROX_EQ(dc.im, s.im, 1e-12);
      } else {
        c64 tout = mat_get_z(layout, tC_out, ldc, i, j);
        c64 p = mat_get_z(layout, Cp, ldc, i, j);
        c64 q = mat_get_z(layout, Cm, ldc, i, j);
        APPROX_EQ(tout.re, (p.re - q.re) / (2 * eps), 1e-6);
        APPROX_EQ(tout.im, (p.im - q.im) / (2 * eps), 1e-6);
        if (i == j) {
          APPROX_EQ(tout.im, 0.0, 1e-12);
          APPROX_EQ(dc.im, 0.0, 1e-12);
        }
        c64 tc = mat_get_z(layout, tC, ldc, i, j);
        lhs += s.re * tout.re + s.im * tout.im;
        rhs += dc.re * tc.re + dc.im * tc.im;
      }
    }
  for (int i = 0; i < mA; ++i)
    for (int j = 0; j < nA; ++j) {
      c64 da = mat_get_z(layout, dA, lda, i, j);
      c64 da0 = mat_get_z(layout, dA0, lda, i, j);
      c64 ta = mat_get_z(layout, tA, lda, i, j);
      rhs += (da.re - da0.re) * ta.re + (da.im - da0.im) * ta.im;
      if (is_r2k) {
        c64 db = mat_get_z(layout, dB, ldb, i, j);
        c64 db0 = mat_get_z(layout, dB0, ldb, i, j);
        c64 tb = mat_get_z(layout, tB, ldb, i, j);
        rhs += (db.re - db0.re) * tb.re + (db.im - db0.im) * tb.im;
      }
    }
  if (is_r2k)
    rhs += dzal.re * tzal.re + dzal.im * tzal.im;
  else
    rhs += dral * tral;
  rhs += dbeta * tbeta;
  APPROX_EQ(lhs, rhs, 1e-8);
}

static void test_dsyr2k_real(int layout, int uplo, int trans) {
  const int n = 4, k = 3, lo = (uplo == 122), norm = (trans == 111);
  const int mA = norm ? n : k, nA = norm ? k : n;
  const int lda = (layout == 101 ? nA : mA) + 1, ldb = lda, ldc = n + 1;
  double A[32], dA[32], dA0[32], tA[32], B[32], dB[32], dB0[32], tB[32];
  double C0[32], C[32], C_fwd[32], dC[32], dC_seed[32], tC[32], tC_out[32];
  fill_d(A, lda * (layout == 101 ? mA : nA), 1);
  fill_d(dA, lda * (layout == 101 ? mA : nA), 4);
  memcpy(dA0, dA, sizeof(dA));
  fill_d(tA, lda * (layout == 101 ? mA : nA), 7);
  fill_d(B, ldb * (layout == 101 ? mA : nA), 2);
  fill_d(dB, ldb * (layout == 101 ? mA : nA), 5);
  memcpy(dB0, dB, sizeof(dB));
  fill_d(tB, ldb * (layout == 101 ? mA : nA), 8);
  fill_d(C0, ldc * n, 3);
  fill_d(dC_seed, ldc * n, 6);
  fill_d(tC, ldc * n, 9);
  memcpy(C, C0, sizeof(C));
  memcpy(C_fwd, C0, sizeof(C));
  memcpy(dC, dC_seed, sizeof(dC));
  memcpy(tC_out, tC, sizeof(tC));
  double alpha = 1.25, dalpha = 0.0, talpha = -0.35;
  double beta = 0.6, dbeta = 0.0, tbeta = 0.45;
  __enzyme_autodiff((void *)f_dsyr2k_c, enzyme_const, layout, enzyme_const,
                    uplo, enzyme_const, trans, enzyme_const, n, enzyme_const, k,
                    enzyme_dup, &alpha, &dalpha, enzyme_dup, A, dA,
                    enzyme_const, lda, enzyme_dup, B, dB, enzyme_const, ldb,
                    enzyme_dup, &beta, &dbeta, enzyme_dup, C, dC, enzyme_const,
                    ldc);
  __enzyme_fwddiff((void *)f_dsyr2k_c, enzyme_const, layout, enzyme_const, uplo,
                   enzyme_const, trans, enzyme_const, n, enzyme_const, k,
                   enzyme_dup, &alpha, &talpha, enzyme_dup, A, tA, enzyme_const,
                   lda, enzyme_dup, B, tB, enzyme_const, ldb, enzyme_dup, &beta,
                   &tbeta, enzyme_dup, C_fwd, tC_out, enzyme_const, ldc);
  double lhs = 0.0, rhs = dalpha * talpha + dbeta * tbeta;
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j)
      if (lo ? (i >= j) : (i <= j)) {
        lhs += mat_get_d(layout, dC_seed, ldc, i, j) *
               mat_get_d(layout, tC_out, ldc, i, j);
        rhs +=
            mat_get_d(layout, dC, ldc, i, j) * mat_get_d(layout, tC, ldc, i, j);
      }
  for (int i = 0; i < mA; ++i)
    for (int j = 0; j < nA; ++j) {
      rhs += (mat_get_d(layout, dA, lda, i, j) -
              mat_get_d(layout, dA0, lda, i, j)) *
             mat_get_d(layout, tA, lda, i, j);
      rhs += (mat_get_d(layout, dB, ldb, i, j) -
              mat_get_d(layout, dB0, ldb, i, j)) *
             mat_get_d(layout, tB, ldb, i, j);
    }
  APPROX_EQ(lhs, rhs, 1e-8);
}

static void test_complex_float_smoke(void) {
  const int n = 3, k = 2, m = 3;
  const int lda = 4, ldb = 4, ldc = 4;
  c32 A[16], dA[16], tA[16], B[16], dB[16], tB[16], C0[16], C[16], Cf[16],
      dC[16], dCs[16], tC[16], tCo[16];
  c32 x[8], dx[8], tx[8], y0[8], y[8], yf[8], dy[8], dys[8], ty[8], tyo[8];
  fill_c(A, 16, 1);
  fill_c(tA, 16, 2);
  fill_c(B, 16, 3);
  fill_c(tB, 16, 4);
  fill_c(C0, 16, 5);
  fill_c(dCs, 16, 6);
  fill_c(tC, 16, 7);
  fill_c(x, 8, 2);
  fill_c(tx, 8, 3);
  fill_c(y0, 8, 4);
  fill_c(dys, 8, 5);
  fill_c(ty, 8, 6);
  c32 al = {1.1f, -0.5f}, dal = {0, 0}, tal = {0.2f, -0.3f};
  c32 be = {0.4f, 0.7f}, dbe = {0, 0}, tbe = {-0.1f, 0.2f};

  // chemv (RowMajor, L)
  memset(dA, 0, sizeof(dA));
  memset(dx, 0, sizeof(dx));
  memcpy(y, y0, sizeof(y));
  memcpy(yf, y0, sizeof(y));
  memcpy(dy, dys, sizeof(dy));
  memcpy(tyo, ty, sizeof(ty));
  __enzyme_autodiff((void *)f_chemv_c, enzyme_const, 101, enzyme_const, 122,
                    enzyme_const, n, enzyme_dup, &al, &dal, enzyme_dup, A, dA,
                    enzyme_const, lda, enzyme_dup, x, dx, enzyme_const, 1,
                    enzyme_dup, &be, &dbe, enzyme_dup, y, dy, enzyme_const, 1);
  __enzyme_fwddiff((void *)f_chemv_c, enzyme_const, 101, enzyme_const, 122,
                   enzyme_const, n, enzyme_dup, &al, &tal, enzyme_dup, A, tA,
                   enzyme_const, lda, enzyme_dup, x, tx, enzyme_const, 1,
                   enzyme_dup, &be, &tbe, enzyme_dup, yf, tyo, enzyme_const, 1);
  double lhs = 0.0, rhs = (double)dal.re * tal.re + (double)dal.im * tal.im +
                          (double)dbe.re * tbe.re + (double)dbe.im * tbe.im;
  for (int i = 0; i < n; ++i) {
    lhs += (double)dys[i].re * tyo[i].re + (double)dys[i].im * tyo[i].im;
    rhs += (double)dy[i].re * ty[i].re + (double)dy[i].im * ty[i].im +
           (double)dx[i].re * tx[i].re + (double)dx[i].im * tx[i].im;
    for (int j = 0; j <= i; ++j) {
      c32 da = mat_get_c(101, dA, lda, i, j);
      c32 ta = mat_get_c(101, tA, lda, i, j);
      rhs += (double)da.re * ta.re + (double)da.im * ta.im;
    }
  }
  APPROX_EQ(lhs, rhs, 1e-4);

  // chemm (ColMajor, R, U)
  memset(dA, 0, sizeof(dA));
  memset(dB, 0, sizeof(dB));
  dal = (c32){0, 0};
  dbe = (c32){0, 0};
  memcpy(C, C0, sizeof(C));
  memcpy(Cf, C0, sizeof(C));
  memcpy(dC, dCs, sizeof(dC));
  memcpy(tCo, tC, sizeof(tC));
  __enzyme_autodiff((void *)f_chemm_c, enzyme_const, 102, enzyme_const, 142,
                    enzyme_const, 121, enzyme_const, m, enzyme_const, n,
                    enzyme_dup, &al, &dal, enzyme_dup, A, dA, enzyme_const, lda,
                    enzyme_dup, B, dB, enzyme_const, ldb, enzyme_dup, &be, &dbe,
                    enzyme_dup, C, dC, enzyme_const, ldc);
  __enzyme_fwddiff((void *)f_chemm_c, enzyme_const, 102, enzyme_const, 142,
                   enzyme_const, 121, enzyme_const, m, enzyme_const, n,
                   enzyme_dup, &al, &tal, enzyme_dup, A, tA, enzyme_const, lda,
                   enzyme_dup, B, tB, enzyme_const, ldb, enzyme_dup, &be, &tbe,
                   enzyme_dup, Cf, tCo, enzyme_const, ldc);
  lhs = 0.0;
  rhs = (double)dal.re * tal.re + (double)dal.im * tal.im +
        (double)dbe.re * tbe.re + (double)dbe.im * tbe.im;
  for (int i = 0; i < m; ++i)
    for (int j = 0; j < n; ++j) {
      c32 s = mat_get_c(102, dCs, ldc, i, j);
      c32 to = mat_get_c(102, tCo, ldc, i, j);
      c32 dc = mat_get_c(102, dC, ldc, i, j);
      c32 tc = mat_get_c(102, tC, ldc, i, j);
      c32 db = mat_get_c(102, dB, ldb, i, j);
      c32 tb = mat_get_c(102, tB, ldb, i, j);
      lhs += (double)s.re * to.re + (double)s.im * to.im;
      rhs += (double)dc.re * tc.re + (double)dc.im * tc.im +
             (double)db.re * tb.re + (double)db.im * tb.im;
    }
  for (int i = 0; i < n; ++i)
    for (int j = i; j < n; ++j) {
      c32 da = mat_get_c(102, dA, lda, i, j);
      c32 ta = mat_get_c(102, tA, lda, i, j);
      rhs += (double)da.re * ta.re + (double)da.im * ta.im;
    }
  APPROX_EQ(lhs, rhs, 1e-4);

  // cherk (RowMajor, L, C)
  float ral = 1.2f, dral = 0.0f, tral = -0.3f;
  float rbe = 0.7f, drbe = 0.0f, trbe = 0.25f;
  memset(dA, 0, sizeof(dA));
  memcpy(C, C0, sizeof(C));
  memcpy(Cf, C0, sizeof(C));
  memcpy(dC, dCs, sizeof(dC));
  memcpy(tCo, tC, sizeof(tC));
  __enzyme_autodiff((void *)f_cherk_c, enzyme_const, 101, enzyme_const, 122,
                    enzyme_const, 113, enzyme_const, n, enzyme_const, k,
                    enzyme_dup, &ral, &dral, enzyme_dup, A, dA, enzyme_const,
                    lda, enzyme_dup, &rbe, &drbe, enzyme_dup, C, dC,
                    enzyme_const, ldc);
  __enzyme_fwddiff((void *)f_cherk_c, enzyme_const, 101, enzyme_const, 122,
                   enzyme_const, 113, enzyme_const, n, enzyme_const, k,
                   enzyme_dup, &ral, &tral, enzyme_dup, A, tA, enzyme_const,
                   lda, enzyme_dup, &rbe, &trbe, enzyme_dup, Cf, tCo,
                   enzyme_const, ldc);
  lhs = 0.0;
  rhs = (double)dral * tral + (double)drbe * trbe;
  for (int i = 0; i < n; ++i)
    for (int j = 0; j <= i; ++j) {
      c32 s = mat_get_c(101, dCs, ldc, i, j);
      c32 to = mat_get_c(101, tCo, ldc, i, j);
      c32 dc = mat_get_c(101, dC, ldc, i, j);
      c32 tc = mat_get_c(101, tC, ldc, i, j);
      lhs += (double)s.re * to.re + (double)s.im * to.im;
      rhs += (double)dc.re * tc.re + (double)dc.im * tc.im;
    }
  for (int i = 0; i < k; ++i)
    for (int j = 0; j < n; ++j) {
      c32 da = mat_get_c(101, dA, lda, i, j);
      c32 ta = mat_get_c(101, tA, lda, i, j);
      rhs += (double)da.re * ta.re + (double)da.im * ta.im;
    }
  APPROX_EQ(lhs, rhs, 1e-4);
}

int main(void) {
  const int layouts[2] = {102, 101};
  const int uplos[2] = {121, 122};
  const int sides[2] = {141, 142};
  const int sym_trans[2] = {111, 112};
  const int herm_trans[2] = {111, 113};
  c64 al = {1.3, -0.7}, be = {-0.5, 0.8}, z0 = {0.0, 0.0};

  // symv & hemv: Fortran + CBLAS ColMajor/RowMajor + negative strides + zero
  // beta
  for (int h = 0; h < 2; ++h)
    for (int u = 0; u < 2; ++u) {
      test_symv_hemv_z(h, 1, 102, uplos[u], 1, 1, al, be);
      test_symv_hemv_z(h, 1, 102, uplos[u], -2, 1, al, z0);
      for (int l = 0; l < 2; ++l) {
        test_symv_hemv_z(h, 0, layouts[l], uplos[u], 1, 1, al, be);
        test_symv_hemv_z(h, 0, layouts[l], uplos[u], 2, -2, al, be);
      }
    }

  // spmv & hpmv: Fortran + CBLAS ColMajor/RowMajor + negative strides
  for (int h = 0; h < 2; ++h)
    for (int u = 0; u < 2; ++u) {
      test_spmv_hpmv_z(h, 1, 102, uplos[u], 1, -2);
      for (int l = 0; l < 2; ++l)
        test_spmv_hpmv_z(h, 0, layouts[l], uplos[u], -1, 2);
    }

  // her & her2: Fortran + CBLAS ColMajor/RowMajor + negative strides
  for (int r2 = 0; r2 < 2; ++r2)
    for (int u = 0; u < 2; ++u) {
      test_her_her2_z(r2, 1, 102, uplos[u], 1, -2);
      for (int l = 0; l < 2; ++l)
        test_her_her2_z(r2, 0, layouts[l], uplos[u], -2, 1);
    }

  // symm & hemm: Fortran + CBLAS ColMajor/RowMajor + L/R + rectangular + beta=0
  for (int h = 0; h < 2; ++h)
    for (int s = 0; s < 2; ++s)
      for (int u = 0; u < 2; ++u) {
        test_symm_hemm_z(h, 1, 102, sides[s], uplos[u], 3, 4, al, be);
        test_symm_hemm_z(h, 1, 102, sides[s], uplos[u], 4, 3, al, z0);
        for (int l = 0; l < 2; ++l) {
          test_symm_hemm_z(h, 0, layouts[l], sides[s], uplos[u], 3, 4, al, be);
          test_symm_hemm_z(h, 0, layouts[l], sides[s], uplos[u], 4, 3, al, be);
        }
      }

  // syrk & syr2k: Fortran + CBLAS ColMajor/RowMajor + N/T + beta=0 + real
  // dsyr2k
  for (int r2 = 0; r2 < 2; ++r2)
    for (int u = 0; u < 2; ++u)
      for (int t = 0; t < 2; ++t) {
        test_syrk_syr2k_z(r2, 1, 102, uplos[u], sym_trans[t], al, be);
        test_syrk_syr2k_z(r2, 1, 102, uplos[u], sym_trans[t], al, z0);
        for (int l = 0; l < 2; ++l)
          test_syrk_syr2k_z(r2, 0, layouts[l], uplos[u], sym_trans[t], al, be);
      }
  for (int l = 0; l < 2; ++l)
    for (int u = 0; u < 2; ++u)
      for (int t = 0; t < 2; ++t)
        test_dsyr2k_real(layouts[l], uplos[u], sym_trans[t]);

  // herk & her2k: Fortran + CBLAS ColMajor/RowMajor + N/C + beta=0
  for (int r2 = 0; r2 < 2; ++r2)
    for (int u = 0; u < 2; ++u)
      for (int t = 0; t < 2; ++t) {
        test_herk_her2k_z(r2, 1, 102, uplos[u], herm_trans[t], 1.35, al, 0.7);
        test_herk_her2k_z(r2, 1, 102, uplos[u], herm_trans[t], 1.35, al, 0.0);
        for (int l = 0; l < 2; ++l)
          test_herk_her2k_z(r2, 0, layouts[l], uplos[u], herm_trans[t], 1.35,
                            al, 0.7);
      }

  // Complex float (c) smoke across Level-2/3 Hermitian
  test_complex_float_smoke();

  return 0;
}
