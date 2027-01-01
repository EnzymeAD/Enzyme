// clang-format off
// RUN: if [ %llvmver -ge 12 ]; then %clang -O0 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O1 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O3 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme -mllvm -enzyme-inline=1 | %lli - ; fi
// clang-format on

// End-to-end verification of complex triangular BLAS/LAPACK derivatives:
// trmv, trsv, trmm, trsm, trtrs across {L, R} x {U, L} x {N, T, C} x {N, U},
// Fortran + CBLAS ColMajor/RowMajor, c + z precisions, single- & multi-RHS,
// negative strides, alpha == 0 / 1, A-inactive, NaN-poisoned unreferenced
// triangles & unit diagonals, and large n > 128 blocked recursive TriRankK.

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "../blas_complex_inline.h"

extern void __enzyme_autodiff(void *, ...);
extern void __enzyme_fwddiff(void *, ...);

#define z_add c64_add
#define z_sub c64_sub
#define z_mul c64_mul
#define z_div c64_div
#define z_conj c64_conj
#define c_add c32_add
#define c_sub c32_sub
#define c_mul c32_mul
#define c_div c32_div
#define c_conj c32_conj
#define vec_idx blas_at

static int is_n_ch(char c) { return c == 'N' || c == 'n'; }
static int is_t_ch(char c) { return c == 'T' || c == 't'; }
static int is_l_ch(char c) { return c == 'L' || c == 'l'; }
static int is_u_ch(char c) { return c == 'U' || c == 'u'; }

static char to_trans_ch(int t) {
  return t == 111 ? 'N' : (t == 112 ? 'T' : 'C');
}
static char to_uplo_ch(int u) { return u == 121 ? 'U' : 'L'; }
static char to_diag_ch(int d) { return d == 132 ? 'U' : 'N'; }
static char to_side_ch(int s) { return s == 141 ? 'L' : 'R'; }
static int to_cblas_trans(char c) {
  return is_n_ch(c) ? 111 : (is_t_ch(c) ? 112 : 113);
}
static int to_cblas_uplo(char c) { return is_u_ch(c) ? 121 : 122; }
static int to_cblas_diag(char c) { return is_u_ch(c) ? 132 : 131; }
static int to_cblas_side(char c) { return is_l_ch(c) ? 141 : 142; }

static inline c64 mat_get_z(int layout, const c64 *A, int ld, int i, int j) {
  return layout == 101 ? A[i * ld + j] : A[i + j * ld];
}
static inline void mat_set_z(int layout, c64 *A, int ld, int i, int j, c64 v) {
  if (layout == 101)
    A[i * ld + j] = v;
  else
    A[i + j * ld] = v;
}
static inline c32 mat_get_c(int layout, const c32 *A, int ld, int i, int j) {
  return layout == 101 ? A[i * ld + j] : A[i + j * ld];
}
static inline void mat_set_c(int layout, c32 *A, int ld, int i, int j, c32 v) {
  if (layout == 101)
    A[i * ld + j] = v;
  else
    A[i + j * ld] = v;
}

static inline c64 tri_entry_z(int layout, char uplo, char trans, char diag,
                              const c64 *A, int lda, int i, int j) {
  int r = is_n_ch(trans) ? i : j;
  int c = is_n_ch(trans) ? j : i;
  int lo = is_l_ch(uplo);
  if (lo ? (r < c) : (r > c))
    return (c64){0.0, 0.0};
  if (r == c && is_u_ch(diag))
    return (c64){1.0, 0.0};
  c64 v = mat_get_z(layout, A, lda, r, c);
  return (!is_n_ch(trans) && !is_t_ch(trans)) ? z_conj(v) : v;
}

static inline c32 tri_entry_c(int layout, char uplo, char trans, char diag,
                              const c32 *A, int lda, int i, int j) {
  int r = is_n_ch(trans) ? i : j;
  int c = is_n_ch(trans) ? j : i;
  int lo = is_l_ch(uplo);
  if (lo ? (r < c) : (r > c))
    return (c32){0.0f, 0.0f};
  if (r == c && is_u_ch(diag))
    return (c32){1.0f, 0.0f};
  c32 v = mat_get_c(layout, A, lda, r, c);
  return (!is_n_ch(trans) && !is_t_ch(trans)) ? c_conj(v) : v;
}

// Reference Level-2/3 complex BLAS & LAPACK shims (Level-1 in header).

__attribute__((noinline)) void cblas_zgemm(int layout, int transa, int transb,
                                           int m, int n, int k,
                                           const void *alpha, const void *A,
                                           int lda, const void *B, int ldb,
                                           const void *beta, void *C, int ldc) {
  char ta = to_trans_ch(transa), tb = to_trans_ch(transb);
  c64 a = *(const c64 *)alpha, b = *(const c64 *)beta;
  const c64 *Av = (const c64 *)A, *Bv = (const c64 *)B;
  c64 *Cv = (c64 *)C;
  for (int i = 0; i < m; ++i)
    for (int j = 0; j < n; ++j) {
      c64 sum = {0.0, 0.0};
      for (int p = 0; p < k; ++p) {
        c64 av = is_n_ch(ta) ? mat_get_z(layout, Av, lda, i, p)
                             : mat_get_z(layout, Av, lda, p, i);
        if (!is_n_ch(ta) && !is_t_ch(ta))
          av = z_conj(av);
        c64 bv = is_n_ch(tb) ? mat_get_z(layout, Bv, ldb, p, j)
                             : mat_get_z(layout, Bv, ldb, j, p);
        if (!is_n_ch(tb) && !is_t_ch(tb))
          bv = z_conj(bv);
        sum = z_add(sum, z_mul(av, bv));
      }
      c64 cij = (b.re == 0.0 && b.im == 0.0)
                    ? (c64){0.0, 0.0}
                    : z_mul(b, mat_get_z(layout, Cv, ldc, i, j));
      mat_set_z(layout, Cv, ldc, i, j, z_add(z_mul(a, sum), cij));
    }
}
__attribute__((noinline)) void zgemm_(const char *ta, const char *tb,
                                      const int *m, const int *n, const int *k,
                                      const void *alpha, const void *A,
                                      const int *lda, const void *B,
                                      const int *ldb, const void *beta, void *C,
                                      const int *ldc, long l1, long l2) {
  (void)l1;
  (void)l2;
  cblas_zgemm(102, to_cblas_trans(*ta), to_cblas_trans(*tb), *m, *n, *k, alpha,
              A, *lda, B, *ldb, beta, C, *ldc);
}

__attribute__((noinline)) void cblas_cgemm(int layout, int transa, int transb,
                                           int m, int n, int k,
                                           const void *alpha, const void *A,
                                           int lda, const void *B, int ldb,
                                           const void *beta, void *C, int ldc) {
  char ta = to_trans_ch(transa), tb = to_trans_ch(transb);
  c32 a = *(const c32 *)alpha, b = *(const c32 *)beta;
  const c32 *Av = (const c32 *)A, *Bv = (const c32 *)B;
  c32 *Cv = (c32 *)C;
  for (int i = 0; i < m; ++i)
    for (int j = 0; j < n; ++j) {
      c32 sum = {0.0f, 0.0f};
      for (int p = 0; p < k; ++p) {
        c32 av = is_n_ch(ta) ? mat_get_c(layout, Av, lda, i, p)
                             : mat_get_c(layout, Av, lda, p, i);
        if (!is_n_ch(ta) && !is_t_ch(ta))
          av = c_conj(av);
        c32 bv = is_n_ch(tb) ? mat_get_c(layout, Bv, ldb, p, j)
                             : mat_get_c(layout, Bv, ldb, j, p);
        if (!is_n_ch(tb) && !is_t_ch(tb))
          bv = c_conj(bv);
        sum = c_add(sum, c_mul(av, bv));
      }
      c32 cij = (b.re == 0.0f && b.im == 0.0f)
                    ? (c32){0.0f, 0.0f}
                    : c_mul(b, mat_get_c(layout, Cv, ldc, i, j));
      mat_set_c(layout, Cv, ldc, i, j, c_add(c_mul(a, sum), cij));
    }
}
__attribute__((noinline)) void cgemm_(const char *ta, const char *tb,
                                      const int *m, const int *n, const int *k,
                                      const void *alpha, const void *A,
                                      const int *lda, const void *B,
                                      const int *ldb, const void *beta, void *C,
                                      const int *ldc, long l1, long l2) {
  (void)l1;
  (void)l2;
  cblas_cgemm(102, to_cblas_trans(*ta), to_cblas_trans(*tb), *m, *n, *k, alpha,
              A, *lda, B, *ldb, beta, C, *ldc);
}

__attribute__((noinline)) void cblas_ztrmv(int layout, int uplo, int trans,
                                           int diag, int n, const void *A,
                                           int lda, void *x, int incx) {
  char ul = to_uplo_ch(uplo), tr = to_trans_ch(trans), dg = to_diag_ch(diag);
  const c64 *Av = (const c64 *)A;
  c64 *xv = (c64 *)x;
  c64 *out = (c64 *)malloc((size_t)(n > 0 ? n : 1) * sizeof(c64));
  for (int i = 0; i < n; ++i) {
    c64 s = {0.0, 0.0};
    for (int j = 0; j < n; ++j)
      s = z_add(s, z_mul(tri_entry_z(layout, ul, tr, dg, Av, lda, i, j),
                         xv[vec_idx(j, n, incx)]));
    out[i] = s;
  }
  for (int i = 0; i < n; ++i)
    xv[vec_idx(i, n, incx)] = out[i];
  free(out);
}
__attribute__((noinline)) void ztrmv_(const char *uplo, const char *trans,
                                      const char *diag, const int *n,
                                      const void *A, const int *lda, void *x,
                                      const int *incx, long l1, long l2,
                                      long l3) {
  (void)l1;
  (void)l2;
  (void)l3;
  cblas_ztrmv(102, to_cblas_uplo(*uplo), to_cblas_trans(*trans),
              to_cblas_diag(*diag), *n, A, *lda, x, *incx);
}
__attribute__((noinline)) void cblas_ctrmv(int layout, int uplo, int trans,
                                           int diag, int n, const void *A,
                                           int lda, void *x, int incx) {
  char ul = to_uplo_ch(uplo), tr = to_trans_ch(trans), dg = to_diag_ch(diag);
  const c32 *Av = (const c32 *)A;
  c32 *xv = (c32 *)x;
  c32 *out = (c32 *)malloc((size_t)(n > 0 ? n : 1) * sizeof(c32));
  for (int i = 0; i < n; ++i) {
    c32 s = {0.0f, 0.0f};
    for (int j = 0; j < n; ++j)
      s = c_add(s, c_mul(tri_entry_c(layout, ul, tr, dg, Av, lda, i, j),
                         xv[vec_idx(j, n, incx)]));
    out[i] = s;
  }
  for (int i = 0; i < n; ++i)
    xv[vec_idx(i, n, incx)] = out[i];
  free(out);
}

__attribute__((noinline)) void cblas_ztrsv(int layout, int uplo, int trans,
                                           int diag, int n, const void *A,
                                           int lda, void *x, int incx) {
  char ul = to_uplo_ch(uplo), tr = to_trans_ch(trans), dg = to_diag_ch(diag);
  const c64 *Av = (const c64 *)A;
  c64 *xv = (c64 *)x;
  int op_lower = (is_l_ch(ul) == is_n_ch(tr));
  if (op_lower) {
    for (int i = 0; i < n; ++i) {
      c64 s = xv[vec_idx(i, n, incx)];
      for (int j = 0; j < i; ++j)
        s = z_sub(s, z_mul(tri_entry_z(layout, ul, tr, dg, Av, lda, i, j),
                           xv[vec_idx(j, n, incx)]));
      if (!is_u_ch(dg))
        s = z_div(s, tri_entry_z(layout, ul, tr, dg, Av, lda, i, i));
      xv[vec_idx(i, n, incx)] = s;
    }
  } else {
    for (int i = n - 1; i >= 0; --i) {
      c64 s = xv[vec_idx(i, n, incx)];
      for (int j = i + 1; j < n; ++j)
        s = z_sub(s, z_mul(tri_entry_z(layout, ul, tr, dg, Av, lda, i, j),
                           xv[vec_idx(j, n, incx)]));
      if (!is_u_ch(dg))
        s = z_div(s, tri_entry_z(layout, ul, tr, dg, Av, lda, i, i));
      xv[vec_idx(i, n, incx)] = s;
    }
  }
}
__attribute__((noinline)) void ztrsv_(const char *uplo, const char *trans,
                                      const char *diag, const int *n,
                                      const void *A, const int *lda, void *x,
                                      const int *incx, long l1, long l2,
                                      long l3) {
  (void)l1;
  (void)l2;
  (void)l3;
  cblas_ztrsv(102, to_cblas_uplo(*uplo), to_cblas_trans(*trans),
              to_cblas_diag(*diag), *n, A, *lda, x, *incx);
}
__attribute__((noinline)) void cblas_ctrsv(int layout, int uplo, int trans,
                                           int diag, int n, const void *A,
                                           int lda, void *x, int incx) {
  char ul = to_uplo_ch(uplo), tr = to_trans_ch(trans), dg = to_diag_ch(diag);
  const c32 *Av = (const c32 *)A;
  c32 *xv = (c32 *)x;
  int op_lower = (is_l_ch(ul) == is_n_ch(tr));
  if (op_lower) {
    for (int i = 0; i < n; ++i) {
      c32 s = xv[vec_idx(i, n, incx)];
      for (int j = 0; j < i; ++j)
        s = c_sub(s, c_mul(tri_entry_c(layout, ul, tr, dg, Av, lda, i, j),
                           xv[vec_idx(j, n, incx)]));
      if (!is_u_ch(dg))
        s = c_div(s, tri_entry_c(layout, ul, tr, dg, Av, lda, i, i));
      xv[vec_idx(i, n, incx)] = s;
    }
  } else {
    for (int i = n - 1; i >= 0; --i) {
      c32 s = xv[vec_idx(i, n, incx)];
      for (int j = i + 1; j < n; ++j)
        s = c_sub(s, c_mul(tri_entry_c(layout, ul, tr, dg, Av, lda, i, j),
                           xv[vec_idx(j, n, incx)]));
      if (!is_u_ch(dg))
        s = c_div(s, tri_entry_c(layout, ul, tr, dg, Av, lda, i, i));
      xv[vec_idx(i, n, incx)] = s;
    }
  }
}
__attribute__((noinline)) void ctrsv_(const char *uplo, const char *trans,
                                      const char *diag, const int *n,
                                      const void *A, const int *lda, void *x,
                                      const int *incx, long l1, long l2,
                                      long l3) {
  (void)l1;
  (void)l2;
  (void)l3;
  cblas_ctrsv(102, to_cblas_uplo(*uplo), to_cblas_trans(*trans),
              to_cblas_diag(*diag), *n, A, *lda, x, *incx);
}

__attribute__((noinline)) void cblas_ztrmm(int layout, int side, int uplo,
                                           int transa, int diag, int m, int n,
                                           const void *alpha, const void *A,
                                           int lda, void *B, int ldb) {
  char sd = to_side_ch(side), ul = to_uplo_ch(uplo), tr = to_trans_ch(transa),
       dg = to_diag_ch(diag);
  c64 a = *(const c64 *)alpha;
  const c64 *Av = (const c64 *)A;
  c64 *Bv = (c64 *)B;
  if (a.re == 0.0 && a.im == 0.0) {
    for (int i = 0; i < m; ++i)
      for (int j = 0; j < n; ++j)
        mat_set_z(layout, Bv, ldb, i, j, (c64){0.0, 0.0});
    return;
  }
  c64 *out = (c64 *)malloc((size_t)(m * n > 0 ? m * n : 1) * sizeof(c64));
  if (is_l_ch(sd)) {
    for (int i = 0; i < m; ++i)
      for (int j = 0; j < n; ++j) {
        c64 s = {0.0, 0.0};
        for (int p = 0; p < m; ++p)
          s = z_add(s, z_mul(tri_entry_z(layout, ul, tr, dg, Av, lda, i, p),
                             mat_get_z(layout, Bv, ldb, p, j)));
        out[i * n + j] = z_mul(a, s);
      }
  } else {
    for (int i = 0; i < m; ++i)
      for (int j = 0; j < n; ++j) {
        c64 s = {0.0, 0.0};
        for (int p = 0; p < n; ++p)
          s = z_add(s, z_mul(mat_get_z(layout, Bv, ldb, i, p),
                             tri_entry_z(layout, ul, tr, dg, Av, lda, p, j)));
        out[i * n + j] = z_mul(a, s);
      }
  }
  for (int i = 0; i < m; ++i)
    for (int j = 0; j < n; ++j)
      mat_set_z(layout, Bv, ldb, i, j, out[i * n + j]);
  free(out);
}
__attribute__((noinline)) void ztrmm_(const char *side, const char *uplo,
                                      const char *transa, const char *diag,
                                      const int *m, const int *n,
                                      const void *alpha, const void *A,
                                      const int *lda, void *B, const int *ldb,
                                      long l1, long l2, long l3, long l4) {
  (void)l1;
  (void)l2;
  (void)l3;
  (void)l4;
  cblas_ztrmm(102, to_cblas_side(*side), to_cblas_uplo(*uplo),
              to_cblas_trans(*transa), to_cblas_diag(*diag), *m, *n, alpha, A,
              *lda, B, *ldb);
}
__attribute__((noinline)) void cblas_ctrmm(int layout, int side, int uplo,
                                           int transa, int diag, int m, int n,
                                           const void *alpha, const void *A,
                                           int lda, void *B, int ldb) {
  char sd = to_side_ch(side), ul = to_uplo_ch(uplo), tr = to_trans_ch(transa),
       dg = to_diag_ch(diag);
  c32 a = *(const c32 *)alpha;
  const c32 *Av = (const c32 *)A;
  c32 *Bv = (c32 *)B;
  if (a.re == 0.0f && a.im == 0.0f) {
    for (int i = 0; i < m; ++i)
      for (int j = 0; j < n; ++j)
        mat_set_c(layout, Bv, ldb, i, j, (c32){0.0f, 0.0f});
    return;
  }
  c32 *out = (c32 *)malloc((size_t)(m * n > 0 ? m * n : 1) * sizeof(c32));
  if (is_l_ch(sd)) {
    for (int i = 0; i < m; ++i)
      for (int j = 0; j < n; ++j) {
        c32 s = {0.0f, 0.0f};
        for (int p = 0; p < m; ++p)
          s = c_add(s, c_mul(tri_entry_c(layout, ul, tr, dg, Av, lda, i, p),
                             mat_get_c(layout, Bv, ldb, p, j)));
        out[i * n + j] = c_mul(a, s);
      }
  } else {
    for (int i = 0; i < m; ++i)
      for (int j = 0; j < n; ++j) {
        c32 s = {0.0f, 0.0f};
        for (int p = 0; p < n; ++p)
          s = c_add(s, c_mul(mat_get_c(layout, Bv, ldb, i, p),
                             tri_entry_c(layout, ul, tr, dg, Av, lda, p, j)));
        out[i * n + j] = c_mul(a, s);
      }
  }
  for (int i = 0; i < m; ++i)
    for (int j = 0; j < n; ++j)
      mat_set_c(layout, Bv, ldb, i, j, out[i * n + j]);
  free(out);
}

__attribute__((noinline)) void cblas_ztrsm(int layout, int side, int uplo,
                                           int transa, int diag, int m, int n,
                                           const void *alpha, const void *A,
                                           int lda, void *B, int ldb) {
  char sd = to_side_ch(side), ul = to_uplo_ch(uplo), tr = to_trans_ch(transa),
       dg = to_diag_ch(diag);
  c64 a = *(const c64 *)alpha;
  const c64 *Av = (const c64 *)A;
  c64 *Bv = (c64 *)B;
  if (a.re == 0.0 && a.im == 0.0) {
    for (int i = 0; i < m; ++i)
      for (int j = 0; j < n; ++j)
        mat_set_z(layout, Bv, ldb, i, j, (c64){0.0, 0.0});
    return;
  }
  int op_lower = (is_l_ch(ul) == is_n_ch(tr));
  if (is_l_ch(sd)) {
    for (int j = 0; j < n; ++j) {
      if (op_lower) {
        for (int i = 0; i < m; ++i) {
          c64 s = z_mul(a, mat_get_z(layout, Bv, ldb, i, j));
          for (int p = 0; p < i; ++p)
            s = z_sub(s, z_mul(tri_entry_z(layout, ul, tr, dg, Av, lda, i, p),
                               mat_get_z(layout, Bv, ldb, p, j)));
          if (!is_u_ch(dg))
            s = z_div(s, tri_entry_z(layout, ul, tr, dg, Av, lda, i, i));
          mat_set_z(layout, Bv, ldb, i, j, s);
        }
      } else {
        for (int i = m - 1; i >= 0; --i) {
          c64 s = z_mul(a, mat_get_z(layout, Bv, ldb, i, j));
          for (int p = i + 1; p < m; ++p)
            s = z_sub(s, z_mul(tri_entry_z(layout, ul, tr, dg, Av, lda, i, p),
                               mat_get_z(layout, Bv, ldb, p, j)));
          if (!is_u_ch(dg))
            s = z_div(s, tri_entry_z(layout, ul, tr, dg, Av, lda, i, i));
          mat_set_z(layout, Bv, ldb, i, j, s);
        }
      }
    }
  } else {
    for (int i = 0; i < m; ++i) {
      if (op_lower) {
        for (int j = n - 1; j >= 0; --j) {
          c64 s = z_mul(a, mat_get_z(layout, Bv, ldb, i, j));
          for (int p = j + 1; p < n; ++p)
            s = z_sub(s, z_mul(mat_get_z(layout, Bv, ldb, i, p),
                               tri_entry_z(layout, ul, tr, dg, Av, lda, p, j)));
          if (!is_u_ch(dg))
            s = z_div(s, tri_entry_z(layout, ul, tr, dg, Av, lda, j, j));
          mat_set_z(layout, Bv, ldb, i, j, s);
        }
      } else {
        for (int j = 0; j < n; ++j) {
          c64 s = z_mul(a, mat_get_z(layout, Bv, ldb, i, j));
          for (int p = 0; p < j; ++p)
            s = z_sub(s, z_mul(mat_get_z(layout, Bv, ldb, i, p),
                               tri_entry_z(layout, ul, tr, dg, Av, lda, p, j)));
          if (!is_u_ch(dg))
            s = z_div(s, tri_entry_z(layout, ul, tr, dg, Av, lda, j, j));
          mat_set_z(layout, Bv, ldb, i, j, s);
        }
      }
    }
  }
}
__attribute__((noinline)) void ztrsm_(const char *side, const char *uplo,
                                      const char *transa, const char *diag,
                                      const int *m, const int *n,
                                      const void *alpha, const void *A,
                                      const int *lda, void *B, const int *ldb,
                                      long l1, long l2, long l3, long l4) {
  (void)l1;
  (void)l2;
  (void)l3;
  (void)l4;
  cblas_ztrsm(102, to_cblas_side(*side), to_cblas_uplo(*uplo),
              to_cblas_trans(*transa), to_cblas_diag(*diag), *m, *n, alpha, A,
              *lda, B, *ldb);
}
__attribute__((noinline)) void cblas_ctrsm(int layout, int side, int uplo,
                                           int transa, int diag, int m, int n,
                                           const void *alpha, const void *A,
                                           int lda, void *B, int ldb) {
  char sd = to_side_ch(side), ul = to_uplo_ch(uplo), tr = to_trans_ch(transa),
       dg = to_diag_ch(diag);
  c32 a = *(const c32 *)alpha;
  const c32 *Av = (const c32 *)A;
  c32 *Bv = (c32 *)B;
  if (a.re == 0.0f && a.im == 0.0f) {
    for (int i = 0; i < m; ++i)
      for (int j = 0; j < n; ++j)
        mat_set_c(layout, Bv, ldb, i, j, (c32){0.0f, 0.0f});
    return;
  }
  int op_lower = (is_l_ch(ul) == is_n_ch(tr));
  if (is_l_ch(sd)) {
    for (int j = 0; j < n; ++j) {
      if (op_lower) {
        for (int i = 0; i < m; ++i) {
          c32 s = c_mul(a, mat_get_c(layout, Bv, ldb, i, j));
          for (int p = 0; p < i; ++p)
            s = c_sub(s, c_mul(tri_entry_c(layout, ul, tr, dg, Av, lda, i, p),
                               mat_get_c(layout, Bv, ldb, p, j)));
          if (!is_u_ch(dg))
            s = c_div(s, tri_entry_c(layout, ul, tr, dg, Av, lda, i, i));
          mat_set_c(layout, Bv, ldb, i, j, s);
        }
      } else {
        for (int i = m - 1; i >= 0; --i) {
          c32 s = c_mul(a, mat_get_c(layout, Bv, ldb, i, j));
          for (int p = i + 1; p < m; ++p)
            s = c_sub(s, c_mul(tri_entry_c(layout, ul, tr, dg, Av, lda, i, p),
                               mat_get_c(layout, Bv, ldb, p, j)));
          if (!is_u_ch(dg))
            s = c_div(s, tri_entry_c(layout, ul, tr, dg, Av, lda, i, i));
          mat_set_c(layout, Bv, ldb, i, j, s);
        }
      }
    }
  } else {
    for (int i = 0; i < m; ++i) {
      if (op_lower) {
        for (int j = n - 1; j >= 0; --j) {
          c32 s = c_mul(a, mat_get_c(layout, Bv, ldb, i, j));
          for (int p = j + 1; p < n; ++p)
            s = c_sub(s, c_mul(mat_get_c(layout, Bv, ldb, i, p),
                               tri_entry_c(layout, ul, tr, dg, Av, lda, p, j)));
          if (!is_u_ch(dg))
            s = c_div(s, tri_entry_c(layout, ul, tr, dg, Av, lda, j, j));
          mat_set_c(layout, Bv, ldb, i, j, s);
        }
      } else {
        for (int j = 0; j < n; ++j) {
          c32 s = c_mul(a, mat_get_c(layout, Bv, ldb, i, j));
          for (int p = 0; p < j; ++p)
            s = c_sub(s, c_mul(mat_get_c(layout, Bv, ldb, i, p),
                               tri_entry_c(layout, ul, tr, dg, Av, lda, p, j)));
          if (!is_u_ch(dg))
            s = c_div(s, tri_entry_c(layout, ul, tr, dg, Av, lda, j, j));
          mat_set_c(layout, Bv, ldb, i, j, s);
        }
      }
    }
  }
}
__attribute__((noinline)) void ctrmv_(const char *uplo, const char *trans,
                                      const char *diag, const int *n,
                                      const void *A, const int *lda, void *x,
                                      const int *incx, long l1, long l2,
                                      long l3) {
  (void)l1;
  (void)l2;
  (void)l3;
  cblas_ctrmv(102, to_cblas_uplo(*uplo), to_cblas_trans(*trans),
              to_cblas_diag(*diag), *n, A, *lda, x, *incx);
}
__attribute__((noinline)) void ctrmm_(const char *side, const char *uplo,
                                      const char *transa, const char *diag,
                                      const int *m, const int *n,
                                      const void *alpha, const void *A,
                                      const int *lda, void *B, const int *ldb,
                                      long l1, long l2, long l3, long l4) {
  (void)l1;
  (void)l2;
  (void)l3;
  (void)l4;
  cblas_ctrmm(102, to_cblas_side(*side), to_cblas_uplo(*uplo),
              to_cblas_trans(*transa), to_cblas_diag(*diag), *m, *n, alpha, A,
              *lda, B, *ldb);
}
__attribute__((noinline)) void ctrsm_(const char *side, const char *uplo,
                                      const char *transa, const char *diag,
                                      const int *m, const int *n,
                                      const void *alpha, const void *A,
                                      const int *lda, void *B, const int *ldb,
                                      long l1, long l2, long l3, long l4) {
  (void)l1;
  (void)l2;
  (void)l3;
  (void)l4;
  cblas_ctrsm(102, to_cblas_side(*side), to_cblas_uplo(*uplo),
              to_cblas_trans(*transa), to_cblas_diag(*diag), *m, *n, alpha, A,
              *lda, B, *ldb);
}

__attribute__((noinline)) void ztrtrs_(const char *uplo, const char *trans,
                                       const char *diag, const int *n,
                                       const int *nrhs, const void *A,
                                       const int *lda, void *B, const int *ldb,
                                       int *info, long l1, long l2, long l3) {
  (void)l1;
  (void)l2;
  (void)l3;
  *info = 0;
  c64 one = {1.0, 0.0};
  cblas_ztrsm(102, 141, to_cblas_uplo(*uplo), to_cblas_trans(*trans),
              to_cblas_diag(*diag), *n, *nrhs, &one, A, *lda, B, *ldb);
}
__attribute__((noinline)) void ctrtrs_(const char *uplo, const char *trans,
                                       const char *diag, const int *n,
                                       const int *nrhs, const void *A,
                                       const int *lda, void *B, const int *ldb,
                                       int *info, long l1, long l2, long l3) {
  (void)l1;
  (void)l2;
  (void)l3;
  *info = 0;
  c32 one = {1.0f, 0.0f};
  cblas_ctrsm(102, 141, to_cblas_uplo(*uplo), to_cblas_trans(*trans),
              to_cblas_diag(*diag), *n, *nrhs, &one, A, *lda, B, *ldb);
}

// Differentiated wrappers.
static void f_ztrmv_f(int uplo, int tr, int diag, int n, const c64 *A, int lda,
                      c64 *x, int incx) {
  char ul = (char)uplo, ctr = (char)tr, dg = (char)diag;
  ztrmv_(&ul, &ctr, &dg, &n, A, &lda, x, &incx, 1, 1, 1);
}
static void f_ztrmv_c(int layout, int uplo, int tr, int diag, int n,
                      const c64 *A, int lda, c64 *x, int incx) {
  cblas_ztrmv(layout, uplo, tr, diag, n, A, lda, x, incx);
}
static void f_ctrmv_c(int layout, int uplo, int tr, int diag, int n,
                      const c32 *A, int lda, c32 *x, int incx) {
  cblas_ctrmv(layout, uplo, tr, diag, n, A, lda, x, incx);
}

static void f_ztrsv_f(int uplo, int tr, int diag, int n, const c64 *A, int lda,
                      c64 *x, int incx) {
  char ul = (char)uplo, ctr = (char)tr, dg = (char)diag;
  ztrsv_(&ul, &ctr, &dg, &n, A, &lda, x, &incx, 1, 1, 1);
}
static void f_ztrsv_c(int layout, int uplo, int tr, int diag, int n,
                      const c64 *A, int lda, c64 *x, int incx) {
  cblas_ztrsv(layout, uplo, tr, diag, n, A, lda, x, incx);
}
static void f_ctrsv_c(int layout, int uplo, int tr, int diag, int n,
                      const c32 *A, int lda, c32 *x, int incx) {
  cblas_ctrsv(layout, uplo, tr, diag, n, A, lda, x, incx);
}

static void f_ztrmm_f(int side, int uplo, int tr, int diag, int m, int n,
                      const c64 *alpha, const c64 *A, int lda, c64 *B,
                      int ldb) {
  char sd = (char)side, ul = (char)uplo, ctr = (char)tr, dg = (char)diag;
  ztrmm_(&sd, &ul, &ctr, &dg, &m, &n, alpha, A, &lda, B, &ldb, 1, 1, 1, 1);
}
static void f_ztrmm_c(int layout, int side, int uplo, int tr, int diag, int m,
                      int n, const c64 *alpha, const c64 *A, int lda, c64 *B,
                      int ldb) {
  cblas_ztrmm(layout, side, uplo, tr, diag, m, n, alpha, A, lda, B, ldb);
}
static void f_ctrmm_c(int layout, int side, int uplo, int tr, int diag, int m,
                      int n, const c32 *alpha, const c32 *A, int lda, c32 *B,
                      int ldb) {
  cblas_ctrmm(layout, side, uplo, tr, diag, m, n, alpha, A, lda, B, ldb);
}

static void f_ztrsm_f(int side, int uplo, int tr, int diag, int m, int n,
                      const c64 *alpha, const c64 *A, int lda, c64 *B,
                      int ldb) {
  char sd = (char)side, ul = (char)uplo, ctr = (char)tr, dg = (char)diag;
  ztrsm_(&sd, &ul, &ctr, &dg, &m, &n, alpha, A, &lda, B, &ldb, 1, 1, 1, 1);
}
static void f_ztrsm_ow_f(int side, int uplo, int tr, int diag, int m, int n,
                         const c64 *alpha, c64 *A, int lda, c64 *B, int ldb) {
  char sd = (char)side, ul = (char)uplo, ctr = (char)tr, dg = (char)diag;
  ztrsm_(&sd, &ul, &ctr, &dg, &m, &n, alpha, A, &lda, B, &ldb, 1, 1, 1, 1);
  A[0] = (c64){-99.0, 77.0};
  B[0] = (c64){-88.0, 66.0};
}
static void f_ztrsm_c(int layout, int side, int uplo, int tr, int diag, int m,
                      int n, const c64 *alpha, const c64 *A, int lda, c64 *B,
                      int ldb) {
  cblas_ztrsm(layout, side, uplo, tr, diag, m, n, alpha, A, lda, B, ldb);
}
static void f_ctrsm_c(int layout, int side, int uplo, int tr, int diag, int m,
                      int n, const c32 *alpha, const c32 *A, int lda, c32 *B,
                      int ldb) {
  cblas_ctrsm(layout, side, uplo, tr, diag, m, n, alpha, A, lda, B, ldb);
}

static void f_ztrtrs(int uplo, int tr, int diag, int n, int nrhs, const c64 *A,
                     int lda, c64 *B, int ldb, int *info) {
  char ul = (char)uplo, ctr = (char)tr, dg = (char)diag;
  ztrtrs_(&ul, &ctr, &dg, &n, &nrhs, A, &lda, B, &ldb, info, 1, 1, 1);
}
static void f_ctrtrs(int uplo, int tr, int diag, int n, int nrhs, const c32 *A,
                     int lda, c32 *B, int ldb, int *info) {
  char ul = (char)uplo, ctr = (char)tr, dg = (char)diag;
  ctrtrs_(&ul, &ctr, &dg, &n, &nrhs, A, &lda, B, &ldb, info, 1, 1, 1);
}

// Deterministic well-conditioned triangular matrix fillers with NaN poisoning
// outside the referenced triangle (and on the diagonal when unit).
static void fill_vec_z(c64 *v, int n, int seed) {
  for (int i = 0; i < n; ++i) {
    v[i].re = 0.23 * ((i * 7 + seed * 3) % 9 - 4) + 0.17;
    v[i].im = -0.19 * ((i * 5 + seed * 11) % 7 - 3) + 0.11;
  }
}
static void fill_vec_c(c32 *v, int n, int seed) {
  for (int i = 0; i < n; ++i) {
    v[i].re = 0.23f * ((i * 7 + seed * 3) % 9 - 4) + 0.17f;
    v[i].im = -0.19f * ((i * 5 + seed * 11) % 7 - 3) + 0.11f;
  }
}

static void fill_tri_z(int layout, char uplo, char diag, c64 *A, int lda, int n,
                       int seed, int poison_unref, int diag_dom) {
  int lo = is_l_ch(uplo);
  int unit = is_u_ch(diag);
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j) {
      int in_tri = lo ? (i >= j) : (i <= j);
      if (unit && i == j)
        in_tri = 0;
      if (!in_tri) {
        c64 val = poison_unref ? (c64){NAN, NAN} : (c64){0.0, 0.0};
        mat_set_z(layout, A, lda, i, j, val);
      } else {
        double re = 0.15 * (((i * 11 + j * 7 + seed) % 9) - 4) + 0.07;
        double im = -0.13 * (((i * 5 + j * 13 + seed) % 7) - 3) + 0.09;
        if (i == j && diag_dom) {
          re += 2.5;
          im += 0.4;
        }
        mat_set_z(layout, A, lda, i, j, (c64){re, im});
      }
    }
}

static void fill_tri_c(int layout, char uplo, char diag, c32 *A, int lda, int n,
                       int seed, int poison_unref, int diag_dom) {
  int lo = is_l_ch(uplo);
  int unit = is_u_ch(diag);
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j) {
      int in_tri = lo ? (i >= j) : (i <= j);
      if (unit && i == j)
        in_tri = 0;
      if (!in_tri) {
        c32 val = poison_unref ? (c32){NAN, NAN} : (c32){0.0f, 0.0f};
        mat_set_c(layout, A, lda, i, j, val);
      } else {
        float re = 0.15f * (((i * 11 + j * 7 + seed) % 9) - 4) + 0.07f;
        float im = -0.13f * (((i * 5 + j * 13 + seed) % 7) - 3) + 0.09f;
        if (i == j && diag_dom) {
          re += 2.5f;
          im += 0.4f;
        }
        mat_set_c(layout, A, lda, i, j, (c32){re, im});
      }
    }
}

static void test_trmv_trsv_z(int is_solve, int is_fortran, int layout, int uplo,
                             int trans, int diag, int incx) {
  const int n = 4, lda = n + 2;
  const int a_sz = lda * n;
  const int abs_inc = incx < 0 ? -incx : incx;
  const int x_sz = n * abs_inc + 2;
  char ul = to_uplo_ch(uplo), tr = to_trans_ch(trans), dg = to_diag_ch(diag);

  c64 A[64], dA[64], dA0[64], tA[64];
  c64 x0[64], x[64], x_fwd[64], dx[64], dx_seed[64], tx[64], tx_out[64];
  memset(A, 0, sizeof(A));
  memset(dA, 0, sizeof(dA));
  memset(tA, 0, sizeof(tA));
  fill_tri_z(layout, ul, dg, A, lda, n, 3 + trans, /*poison=*/1, is_solve);
  fill_tri_z(layout, ul, dg, dA, lda, n, 7 + uplo, /*poison=*/0, 0);
  fill_tri_z(layout, ul, dg, tA, lda, n, 11 + diag, /*poison=*/0, 0);
  // Put sentinel values in unreferenced triangle/unit diag of dA to verify they
  // are never modified.
  int lo = is_l_ch(ul), unit = is_u_ch(dg);
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j)
      if ((lo ? (i < j) : (i > j)) || (unit && i == j))
        mat_set_z(layout, dA, lda, i, j, (c64){42.5, -17.25});
  memcpy(dA0, dA, sizeof(dA));

  fill_vec_z(x0, x_sz, 5);
  fill_vec_z(dx_seed, x_sz, 9);
  fill_vec_z(tx, x_sz, 13);
  memcpy(x, x0, sizeof(x));
  memcpy(x_fwd, x0, sizeof(x));
  memcpy(dx, dx_seed, sizeof(dx));
  memcpy(tx_out, tx, sizeof(tx_out));

  if (is_fortran) {
    if (is_solve) {
      __enzyme_autodiff((void *)f_ztrsv_f, enzyme_const, (int)ul, enzyme_const,
                        (int)tr, enzyme_const, (int)dg, enzyme_const, n,
                        enzyme_dup, A, dA, enzyme_const, lda, enzyme_dup, x, dx,
                        enzyme_const, incx);
      __enzyme_fwddiff((void *)f_ztrsv_f, enzyme_const, (int)ul, enzyme_const,
                       (int)tr, enzyme_const, (int)dg, enzyme_const, n,
                       enzyme_dup, A, tA, enzyme_const, lda, enzyme_dup, x_fwd,
                       tx_out, enzyme_const, incx);
    } else {
      __enzyme_autodiff((void *)f_ztrmv_f, enzyme_const, (int)ul, enzyme_const,
                        (int)tr, enzyme_const, (int)dg, enzyme_const, n,
                        enzyme_dup, A, dA, enzyme_const, lda, enzyme_dup, x, dx,
                        enzyme_const, incx);
      __enzyme_fwddiff((void *)f_ztrmv_f, enzyme_const, (int)ul, enzyme_const,
                       (int)tr, enzyme_const, (int)dg, enzyme_const, n,
                       enzyme_dup, A, tA, enzyme_const, lda, enzyme_dup, x_fwd,
                       tx_out, enzyme_const, incx);
    }
  } else {
    if (is_solve) {
      __enzyme_autodiff((void *)f_ztrsv_c, enzyme_const, layout, enzyme_const,
                        uplo, enzyme_const, trans, enzyme_const, diag,
                        enzyme_const, n, enzyme_dup, A, dA, enzyme_const, lda,
                        enzyme_dup, x, dx, enzyme_const, incx);
      __enzyme_fwddiff((void *)f_ztrsv_c, enzyme_const, layout, enzyme_const,
                       uplo, enzyme_const, trans, enzyme_const, diag,
                       enzyme_const, n, enzyme_dup, A, tA, enzyme_const, lda,
                       enzyme_dup, x_fwd, tx_out, enzyme_const, incx);
    } else {
      __enzyme_autodiff((void *)f_ztrmv_c, enzyme_const, layout, enzyme_const,
                        uplo, enzyme_const, trans, enzyme_const, diag,
                        enzyme_const, n, enzyme_dup, A, dA, enzyme_const, lda,
                        enzyme_dup, x, dx, enzyme_const, incx);
      __enzyme_fwddiff((void *)f_ztrmv_c, enzyme_const, layout, enzyme_const,
                       uplo, enzyme_const, trans, enzyme_const, diag,
                       enzyme_const, n, enzyme_dup, A, tA, enzyme_const, lda,
                       enzyme_dup, x_fwd, tx_out, enzyme_const, incx);
    }
  }

  // Forward mode vs finite difference.
  double eps = 1e-6;
  c64 Ap[64], Am[64], xp[64], xm[64];
  memcpy(Ap, A, sizeof(A));
  memcpy(Am, A, sizeof(A));
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j) {
      int in_tri = (lo ? (i >= j) : (i <= j)) && !(unit && i == j);
      if (in_tri) {
        c64 a = mat_get_z(layout, A, lda, i, j);
        c64 t = mat_get_z(layout, tA, lda, i, j);
        mat_set_z(layout, Ap, lda, i, j,
                  (c64){a.re + eps * t.re, a.im + eps * t.im});
        mat_set_z(layout, Am, lda, i, j,
                  (c64){a.re - eps * t.re, a.im - eps * t.im});
      }
    }
  for (int i = 0; i < x_sz; ++i) {
    xp[i] = (c64){x0[i].re + eps * tx[i].re, x0[i].im + eps * tx[i].im};
    xm[i] = (c64){x0[i].re - eps * tx[i].re, x0[i].im - eps * tx[i].im};
  }
  if (is_solve) {
    cblas_ztrsv(layout, uplo, trans, diag, n, Ap, lda, xp, incx);
    cblas_ztrsv(layout, uplo, trans, diag, n, Am, lda, xm, incx);
  } else {
    cblas_ztrmv(layout, uplo, trans, diag, n, Ap, lda, xp, incx);
    cblas_ztrmv(layout, uplo, trans, diag, n, Am, lda, xm, incx);
  }
  for (int i = 0; i < n; ++i) {
    int k = vec_idx(i, n, incx);
    APPROX_EQ(tx_out[k].re, (xp[k].re - xm[k].re) / (2 * eps), 1e-6);
    APPROX_EQ(tx_out[k].im, (xp[k].im - xm[k].im) / (2 * eps), 1e-6);
  }

  // Adjoint identity: <dx_seed, tx_out> == <dA - dA0, tA> + <dx, tx>
  double lhs = 0.0, rhs = 0.0;
  for (int i = 0; i < n; ++i) {
    int k = vec_idx(i, n, incx);
    lhs += dx_seed[k].re * tx_out[k].re + dx_seed[k].im * tx_out[k].im;
    rhs += dx[k].re * tx[k].re + dx[k].im * tx[k].im;
  }
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j) {
      int in_tri = (lo ? (i >= j) : (i <= j)) && !(unit && i == j);
      c64 da = mat_get_z(layout, dA, lda, i, j);
      c64 da0 = mat_get_z(layout, dA0, lda, i, j);
      if (!in_tri) {
        APPROX_EQ(da.re, da0.re, 1e-12);
        APPROX_EQ(da.im, da0.im, 1e-12);
      } else {
        c64 ta = mat_get_z(layout, tA, lda, i, j);
        rhs += (da.re - da0.re) * ta.re + (da.im - da0.im) * ta.im;
      }
    }
  (void)a_sz;
  APPROX_EQ(lhs, rhs, 1e-8);
}

static void test_trmv_trsv_c(int is_solve, int layout, int uplo, int trans,
                             int diag) {
  const int n = 4, lda = n + 1;
  char ul = to_uplo_ch(uplo), dg = to_diag_ch(diag);
  int lo = is_l_ch(ul), unit = is_u_ch(dg);

  c32 A[32], dA[32], tA[32], x0[8], x[8], x_fwd[8], dx[8], dx_seed[8], tx[8],
      tx_out[8];
  memset(A, 0, sizeof(A));
  memset(dA, 0, sizeof(dA));
  memset(tA, 0, sizeof(tA));
  fill_tri_c(layout, ul, dg, A, lda, n, 4 + trans, 1, is_solve);
  fill_tri_c(layout, ul, dg, tA, lda, n, 9 + uplo, 0, 0);
  fill_vec_c(x0, n, 2);
  fill_vec_c(dx_seed, n, 6);
  fill_vec_c(tx, n, 10);
  memcpy(x, x0, sizeof(x));
  memcpy(x_fwd, x0, sizeof(x));
  memcpy(dx, dx_seed, sizeof(dx));
  memcpy(tx_out, tx, sizeof(tx_out));

  if (is_solve) {
    __enzyme_autodiff((void *)f_ctrsv_c, enzyme_const, layout, enzyme_const,
                      uplo, enzyme_const, trans, enzyme_const, diag,
                      enzyme_const, n, enzyme_dup, A, dA, enzyme_const, lda,
                      enzyme_dup, x, dx, enzyme_const, 1);
    __enzyme_fwddiff((void *)f_ctrsv_c, enzyme_const, layout, enzyme_const,
                     uplo, enzyme_const, trans, enzyme_const, diag,
                     enzyme_const, n, enzyme_dup, A, tA, enzyme_const, lda,
                     enzyme_dup, x_fwd, tx_out, enzyme_const, 1);
  } else {
    __enzyme_autodiff((void *)f_ctrmv_c, enzyme_const, layout, enzyme_const,
                      uplo, enzyme_const, trans, enzyme_const, diag,
                      enzyme_const, n, enzyme_dup, A, dA, enzyme_const, lda,
                      enzyme_dup, x, dx, enzyme_const, 1);
    __enzyme_fwddiff((void *)f_ctrmv_c, enzyme_const, layout, enzyme_const,
                     uplo, enzyme_const, trans, enzyme_const, diag,
                     enzyme_const, n, enzyme_dup, A, tA, enzyme_const, lda,
                     enzyme_dup, x_fwd, tx_out, enzyme_const, 1);
  }

  double lhs = 0.0, rhs = 0.0;
  for (int i = 0; i < n; ++i) {
    lhs += (double)dx_seed[i].re * tx_out[i].re +
           (double)dx_seed[i].im * tx_out[i].im;
    rhs += (double)dx[i].re * tx[i].re + (double)dx[i].im * tx[i].im;
  }
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j)
      if ((lo ? (i >= j) : (i <= j)) && !(unit && i == j)) {
        c32 da = mat_get_c(layout, dA, lda, i, j);
        c32 ta = mat_get_c(layout, tA, lda, i, j);
        rhs += (double)da.re * ta.re + (double)da.im * ta.im;
      }
  APPROX_EQ(lhs, rhs, 1e-4);
}

static void test_trmm_trsm_z(int is_solve, int is_fortran, int layout, int side,
                             int uplo, int trans, int diag, int m, int n,
                             c64 alpha, int a_active) {
  const int k = (side == 141) ? m : n;
  const int lda = k + 2;
  const int ldb = (layout == 101 ? n : m) + 2;
  const int a_sz = lda * k;
  const int b_sz = ldb * (layout == 101 ? m : n);
  char sd = to_side_ch(side), ul = to_uplo_ch(uplo), tr = to_trans_ch(trans),
       dg = to_diag_ch(diag);
  int lo = is_l_ch(ul), unit = is_u_ch(dg);

  c64 *A = (c64 *)calloc((size_t)a_sz, sizeof(c64));
  c64 *dA = (c64 *)calloc((size_t)a_sz, sizeof(c64));
  c64 *dA0 = (c64 *)calloc((size_t)a_sz, sizeof(c64));
  c64 *tA = (c64 *)calloc((size_t)a_sz, sizeof(c64));
  c64 *B0 = (c64 *)calloc((size_t)b_sz, sizeof(c64));
  c64 *B = (c64 *)calloc((size_t)b_sz, sizeof(c64));
  c64 *B_fwd = (c64 *)calloc((size_t)b_sz, sizeof(c64));
  c64 *dB = (c64 *)calloc((size_t)b_sz, sizeof(c64));
  c64 *dB_seed = (c64 *)calloc((size_t)b_sz, sizeof(c64));
  c64 *tB = (c64 *)calloc((size_t)b_sz, sizeof(c64));
  c64 *tB_out = (c64 *)calloc((size_t)b_sz, sizeof(c64));

  fill_tri_z(layout, ul, dg, A, lda, k, 2 + trans + side, /*poison=*/1,
             is_solve);
  if (a_active) {
    fill_tri_z(layout, ul, dg, dA, lda, k, 5 + uplo, 0, 0);
    fill_tri_z(layout, ul, dg, tA, lda, k, 8 + diag, 0, 0);
    for (int i = 0; i < k; ++i)
      for (int j = 0; j < k; ++j)
        if ((lo ? (i < j) : (i > j)) || (unit && i == j))
          mat_set_z(layout, dA, lda, i, j, (c64){19.25, -31.5});
  }
  memcpy(dA0, dA, (size_t)a_sz * sizeof(c64));

  fill_vec_z(B0, b_sz, 3);
  fill_vec_z(dB_seed, b_sz, 6);
  fill_vec_z(tB, b_sz, 9);
  memcpy(B, B0, (size_t)b_sz * sizeof(c64));
  memcpy(B_fwd, B0, (size_t)b_sz * sizeof(c64));
  memcpy(dB, dB_seed, (size_t)b_sz * sizeof(c64));
  memcpy(tB_out, tB, (size_t)b_sz * sizeof(c64));
  c64 talpha = {0.0, 0.0};

  if (is_fortran) {
    if (is_solve) {
      if (a_active) {
        __enzyme_autodiff(
            (void *)f_ztrsm_f, enzyme_const, (int)sd, enzyme_const, (int)ul,
            enzyme_const, (int)tr, enzyme_const, (int)dg, enzyme_const, m,
            enzyme_const, n, enzyme_const, &alpha, enzyme_dup, A, dA,
            enzyme_const, lda, enzyme_dup, B, dB, enzyme_const, ldb);
        __enzyme_fwddiff((void *)f_ztrsm_f, enzyme_const, (int)sd, enzyme_const,
                         (int)ul, enzyme_const, (int)tr, enzyme_const, (int)dg,
                         enzyme_const, m, enzyme_const, n, enzyme_dup, &alpha,
                         &talpha, enzyme_dup, A, tA, enzyme_const, lda,
                         enzyme_dup, B_fwd, tB_out, enzyme_const, ldb);
      } else {
        __enzyme_autodiff(
            (void *)f_ztrsm_f, enzyme_const, (int)sd, enzyme_const, (int)ul,
            enzyme_const, (int)tr, enzyme_const, (int)dg, enzyme_const, m,
            enzyme_const, n, enzyme_const, &alpha, enzyme_const, A,
            enzyme_const, lda, enzyme_dup, B, dB, enzyme_const, ldb);
        __enzyme_fwddiff((void *)f_ztrsm_f, enzyme_const, (int)sd, enzyme_const,
                         (int)ul, enzyme_const, (int)tr, enzyme_const, (int)dg,
                         enzyme_const, m, enzyme_const, n, enzyme_const, &alpha,
                         enzyme_const, A, enzyme_const, lda, enzyme_dup, B_fwd,
                         tB_out, enzyme_const, ldb);
      }
    } else {
      if (a_active) {
        __enzyme_autodiff(
            (void *)f_ztrmm_f, enzyme_const, (int)sd, enzyme_const, (int)ul,
            enzyme_const, (int)tr, enzyme_const, (int)dg, enzyme_const, m,
            enzyme_const, n, enzyme_const, &alpha, enzyme_dup, A, dA,
            enzyme_const, lda, enzyme_dup, B, dB, enzyme_const, ldb);
        __enzyme_fwddiff((void *)f_ztrmm_f, enzyme_const, (int)sd, enzyme_const,
                         (int)ul, enzyme_const, (int)tr, enzyme_const, (int)dg,
                         enzyme_const, m, enzyme_const, n, enzyme_dup, &alpha,
                         &talpha, enzyme_dup, A, tA, enzyme_const, lda,
                         enzyme_dup, B_fwd, tB_out, enzyme_const, ldb);
      } else {
        __enzyme_autodiff(
            (void *)f_ztrmm_f, enzyme_const, (int)sd, enzyme_const, (int)ul,
            enzyme_const, (int)tr, enzyme_const, (int)dg, enzyme_const, m,
            enzyme_const, n, enzyme_const, &alpha, enzyme_const, A,
            enzyme_const, lda, enzyme_dup, B, dB, enzyme_const, ldb);
        __enzyme_fwddiff((void *)f_ztrmm_f, enzyme_const, (int)sd, enzyme_const,
                         (int)ul, enzyme_const, (int)tr, enzyme_const, (int)dg,
                         enzyme_const, m, enzyme_const, n, enzyme_const, &alpha,
                         enzyme_const, A, enzyme_const, lda, enzyme_dup, B_fwd,
                         tB_out, enzyme_const, ldb);
      }
    }
  } else {
    if (is_solve) {
      if (a_active) {
        __enzyme_autodiff((void *)f_ztrsm_c, enzyme_const, layout, enzyme_const,
                          side, enzyme_const, uplo, enzyme_const, trans,
                          enzyme_const, diag, enzyme_const, m, enzyme_const, n,
                          enzyme_const, &alpha, enzyme_dup, A, dA, enzyme_const,
                          lda, enzyme_dup, B, dB, enzyme_const, ldb);
        __enzyme_fwddiff((void *)f_ztrsm_c, enzyme_const, layout, enzyme_const,
                         side, enzyme_const, uplo, enzyme_const, trans,
                         enzyme_const, diag, enzyme_const, m, enzyme_const, n,
                         enzyme_dup, &alpha, &talpha, enzyme_dup, A, tA,
                         enzyme_const, lda, enzyme_dup, B_fwd, tB_out,
                         enzyme_const, ldb);
      } else {
        __enzyme_autodiff((void *)f_ztrsm_c, enzyme_const, layout, enzyme_const,
                          side, enzyme_const, uplo, enzyme_const, trans,
                          enzyme_const, diag, enzyme_const, m, enzyme_const, n,
                          enzyme_const, &alpha, enzyme_const, A, enzyme_const,
                          lda, enzyme_dup, B, dB, enzyme_const, ldb);
        __enzyme_fwddiff((void *)f_ztrsm_c, enzyme_const, layout, enzyme_const,
                         side, enzyme_const, uplo, enzyme_const, trans,
                         enzyme_const, diag, enzyme_const, m, enzyme_const, n,
                         enzyme_const, &alpha, enzyme_const, A, enzyme_const,
                         lda, enzyme_dup, B_fwd, tB_out, enzyme_const, ldb);
      }
    } else {
      if (a_active) {
        __enzyme_autodiff((void *)f_ztrmm_c, enzyme_const, layout, enzyme_const,
                          side, enzyme_const, uplo, enzyme_const, trans,
                          enzyme_const, diag, enzyme_const, m, enzyme_const, n,
                          enzyme_const, &alpha, enzyme_dup, A, dA, enzyme_const,
                          lda, enzyme_dup, B, dB, enzyme_const, ldb);
        __enzyme_fwddiff((void *)f_ztrmm_c, enzyme_const, layout, enzyme_const,
                         side, enzyme_const, uplo, enzyme_const, trans,
                         enzyme_const, diag, enzyme_const, m, enzyme_const, n,
                         enzyme_dup, &alpha, &talpha, enzyme_dup, A, tA,
                         enzyme_const, lda, enzyme_dup, B_fwd, tB_out,
                         enzyme_const, ldb);
      } else {
        __enzyme_autodiff((void *)f_ztrmm_c, enzyme_const, layout, enzyme_const,
                          side, enzyme_const, uplo, enzyme_const, trans,
                          enzyme_const, diag, enzyme_const, m, enzyme_const, n,
                          enzyme_const, &alpha, enzyme_const, A, enzyme_const,
                          lda, enzyme_dup, B, dB, enzyme_const, ldb);
        __enzyme_fwddiff((void *)f_ztrmm_c, enzyme_const, layout, enzyme_const,
                         side, enzyme_const, uplo, enzyme_const, trans,
                         enzyme_const, diag, enzyme_const, m, enzyme_const, n,
                         enzyme_const, &alpha, enzyme_const, A, enzyme_const,
                         lda, enzyme_dup, B_fwd, tB_out, enzyme_const, ldb);
      }
    }
  }

  // Forward vs FD for small matrices.
  if (m <= 6 && n <= 6) {
    double eps = 1e-6;
    c64 *Ap = (c64 *)malloc((size_t)a_sz * sizeof(c64));
    c64 *Am = (c64 *)malloc((size_t)a_sz * sizeof(c64));
    c64 *Bp = (c64 *)malloc((size_t)b_sz * sizeof(c64));
    c64 *Bm = (c64 *)malloc((size_t)b_sz * sizeof(c64));
    memcpy(Ap, A, (size_t)a_sz * sizeof(c64));
    memcpy(Am, A, (size_t)a_sz * sizeof(c64));
    if (a_active) {
      for (int i = 0; i < k; ++i)
        for (int j = 0; j < k; ++j)
          if ((lo ? (i >= j) : (i <= j)) && !(unit && i == j)) {
            c64 a = mat_get_z(layout, A, lda, i, j);
            c64 t = mat_get_z(layout, tA, lda, i, j);
            mat_set_z(layout, Ap, lda, i, j,
                      (c64){a.re + eps * t.re, a.im + eps * t.im});
            mat_set_z(layout, Am, lda, i, j,
                      (c64){a.re - eps * t.re, a.im - eps * t.im});
          }
    }
    for (int i = 0; i < b_sz; ++i) {
      Bp[i] = (c64){B0[i].re + eps * tB[i].re, B0[i].im + eps * tB[i].im};
      Bm[i] = (c64){B0[i].re - eps * tB[i].re, B0[i].im - eps * tB[i].im};
    }
    if (is_solve) {
      cblas_ztrsm(layout, side, uplo, trans, diag, m, n, &alpha, Ap, lda, Bp,
                  ldb);
      cblas_ztrsm(layout, side, uplo, trans, diag, m, n, &alpha, Am, lda, Bm,
                  ldb);
    } else {
      cblas_ztrmm(layout, side, uplo, trans, diag, m, n, &alpha, Ap, lda, Bp,
                  ldb);
      cblas_ztrmm(layout, side, uplo, trans, diag, m, n, &alpha, Am, lda, Bm,
                  ldb);
    }
    for (int i = 0; i < m; ++i)
      for (int j = 0; j < n; ++j) {
        c64 p = mat_get_z(layout, Bp, ldb, i, j);
        c64 q = mat_get_z(layout, Bm, ldb, i, j);
        c64 got = mat_get_z(layout, tB_out, ldb, i, j);
        APPROX_EQ(got.re, (p.re - q.re) / (2 * eps), 1e-6);
        APPROX_EQ(got.im, (p.im - q.im) / (2 * eps), 1e-6);
      }
    free(Ap);
    free(Am);
    free(Bp);
    free(Bm);
  }

  // Adjoint identity: <dB_seed, tB_out> == <dA - dA0, tA> + <dB, tB>
  double lhs = 0.0, rhs = 0.0;
  for (int i = 0; i < m; ++i)
    for (int j = 0; j < n; ++j) {
      c64 s = mat_get_z(layout, dB_seed, ldb, i, j);
      c64 tout = mat_get_z(layout, tB_out, ldb, i, j);
      c64 db = mat_get_z(layout, dB, ldb, i, j);
      c64 tb = mat_get_z(layout, tB, ldb, i, j);
      lhs += s.re * tout.re + s.im * tout.im;
      rhs += db.re * tb.re + db.im * tb.im;
    }
  if (a_active) {
    for (int i = 0; i < k; ++i)
      for (int j = 0; j < k; ++j) {
        int in_tri = (lo ? (i >= j) : (i <= j)) && !(unit && i == j);
        c64 da = mat_get_z(layout, dA, lda, i, j);
        c64 da0 = mat_get_z(layout, dA0, lda, i, j);
        if (!in_tri) {
          APPROX_EQ(da.re, da0.re, 1e-12);
          APPROX_EQ(da.im, da0.im, 1e-12);
        } else {
          c64 ta = mat_get_z(layout, tA, lda, i, j);
          rhs += (da.re - da0.re) * ta.re + (da.im - da0.im) * ta.im;
        }
      }
  }
  double tol = (m > 16 || n > 16) ? 1e-5 : 1e-8;
  APPROX_EQ(lhs, rhs, tol);

  free(A);
  free(dA);
  free(dA0);
  free(tA);
  free(B0);
  free(B);
  free(B_fwd);
  free(dB);
  free(dB_seed);
  free(tB);
  free(tB_out);
}

static void test_trmm_trsm_c(int is_solve, int layout, int side, int uplo,
                             int trans, int diag) {
  const int m = 3, n = 4;
  const int k = (side == 141) ? m : n;
  const int lda = k + 1, ldb = (layout == 101 ? n : m) + 1;
  const int a_sz = lda * k, b_sz = ldb * (layout == 101 ? m : n);
  char ul = to_uplo_ch(uplo), dg = to_diag_ch(diag);
  int lo = is_l_ch(ul), unit = is_u_ch(dg);

  c32 A[32], dA[32], tA[32], B0[32], B[32], B_fwd[32], dB[32], dB_seed[32],
      tB[32], tB_out[32];
  memset(A, 0, sizeof(A));
  memset(dA, 0, sizeof(dA));
  memset(tA, 0, sizeof(tA));
  fill_tri_c(layout, ul, dg, A, lda, k, 3 + trans, 1, is_solve);
  fill_tri_c(layout, ul, dg, tA, lda, k, 7 + side, 0, 0);
  fill_vec_c(B0, b_sz, 2);
  fill_vec_c(dB_seed, b_sz, 5);
  fill_vec_c(tB, b_sz, 8);
  memcpy(B, B0, sizeof(B));
  memcpy(B_fwd, B0, sizeof(B));
  memcpy(dB, dB_seed, sizeof(dB));
  memcpy(tB_out, tB, sizeof(tB_out));
  c32 alpha = {1.2f, -0.7f}, talpha = {0.0f, 0.0f};
  (void)a_sz;

  if (is_solve) {
    __enzyme_autodiff((void *)f_ctrsm_c, enzyme_const, layout, enzyme_const,
                      side, enzyme_const, uplo, enzyme_const, trans,
                      enzyme_const, diag, enzyme_const, m, enzyme_const, n,
                      enzyme_const, &alpha, enzyme_dup, A, dA, enzyme_const,
                      lda, enzyme_dup, B, dB, enzyme_const, ldb);
    __enzyme_fwddiff((void *)f_ctrsm_c, enzyme_const, layout, enzyme_const,
                     side, enzyme_const, uplo, enzyme_const, trans,
                     enzyme_const, diag, enzyme_const, m, enzyme_const, n,
                     enzyme_dup, &alpha, &talpha, enzyme_dup, A, tA,
                     enzyme_const, lda, enzyme_dup, B_fwd, tB_out, enzyme_const,
                     ldb);
  } else {
    __enzyme_autodiff((void *)f_ctrmm_c, enzyme_const, layout, enzyme_const,
                      side, enzyme_const, uplo, enzyme_const, trans,
                      enzyme_const, diag, enzyme_const, m, enzyme_const, n,
                      enzyme_const, &alpha, enzyme_dup, A, dA, enzyme_const,
                      lda, enzyme_dup, B, dB, enzyme_const, ldb);
    __enzyme_fwddiff((void *)f_ctrmm_c, enzyme_const, layout, enzyme_const,
                     side, enzyme_const, uplo, enzyme_const, trans,
                     enzyme_const, diag, enzyme_const, m, enzyme_const, n,
                     enzyme_dup, &alpha, &talpha, enzyme_dup, A, tA,
                     enzyme_const, lda, enzyme_dup, B_fwd, tB_out, enzyme_const,
                     ldb);
  }

  double lhs = 0.0, rhs = 0.0;
  for (int i = 0; i < m; ++i)
    for (int j = 0; j < n; ++j) {
      c32 s = mat_get_c(layout, dB_seed, ldb, i, j);
      c32 tout = mat_get_c(layout, tB_out, ldb, i, j);
      c32 db = mat_get_c(layout, dB, ldb, i, j);
      c32 tb = mat_get_c(layout, tB, ldb, i, j);
      lhs += (double)s.re * tout.re + (double)s.im * tout.im;
      rhs += (double)db.re * tb.re + (double)db.im * tb.im;
    }
  for (int i = 0; i < k; ++i)
    for (int j = 0; j < k; ++j)
      if ((lo ? (i >= j) : (i <= j)) && !(unit && i == j)) {
        c32 da = mat_get_c(layout, dA, lda, i, j);
        c32 ta = mat_get_c(layout, tA, lda, i, j);
        rhs += (double)da.re * ta.re + (double)da.im * ta.im;
      }
  APPROX_EQ(lhs, rhs, 1e-4);
}

static void test_trtrs_z(int uplo, int trans, int diag, int nrhs) {
  const int n = 4, lda = n + 2, ldb = n + 1;
  char ul = to_uplo_ch(uplo), tr = to_trans_ch(trans), dg = to_diag_ch(diag);
  int lo = is_l_ch(ul), unit = is_u_ch(dg);

  c64 A[64], dA[64], dA0[64], tA[64];
  c64 B0[64], B[64], B_fwd[64], dB[64], dB_seed[64], tB[64], tB_out[64];
  memset(A, 0, sizeof(A));
  memset(dA, 0, sizeof(dA));
  memset(tA, 0, sizeof(tA));
  fill_tri_z(102, ul, dg, A, lda, n, 4 + trans, 1, 1);
  fill_tri_z(102, ul, dg, dA, lda, n, 7 + uplo, 0, 0);
  fill_tri_z(102, ul, dg, tA, lda, n, 11 + diag, 0, 0);
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j)
      if ((lo ? (i < j) : (i > j)) || (unit && i == j))
        mat_set_z(102, dA, lda, i, j, (c64){-13.5, 29.0});
  memcpy(dA0, dA, sizeof(dA));

  int b_sz = ldb * nrhs;
  fill_vec_z(B0, b_sz, 3);
  fill_vec_z(dB_seed, b_sz, 8);
  fill_vec_z(tB, b_sz, 12);
  memcpy(B, B0, sizeof(B));
  memcpy(B_fwd, B0, sizeof(B));
  memcpy(dB, dB_seed, sizeof(dB));
  memcpy(tB_out, tB, sizeof(tB_out));
  int info1 = 0, info2 = 0;

  __enzyme_autodiff((void *)f_ztrtrs, enzyme_const, (int)ul, enzyme_const,
                    (int)tr, enzyme_const, (int)dg, enzyme_const, n,
                    enzyme_const, nrhs, enzyme_dup, A, dA, enzyme_const, lda,
                    enzyme_dup, B, dB, enzyme_const, ldb, enzyme_const, &info1);
  __enzyme_fwddiff((void *)f_ztrtrs, enzyme_const, (int)ul, enzyme_const,
                   (int)tr, enzyme_const, (int)dg, enzyme_const, n,
                   enzyme_const, nrhs, enzyme_dup, A, tA, enzyme_const, lda,
                   enzyme_dup, B_fwd, tB_out, enzyme_const, ldb, enzyme_const,
                   &info2);

  double lhs = 0.0, rhs = 0.0;
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < nrhs; ++j) {
      c64 s = mat_get_z(102, dB_seed, ldb, i, j);
      c64 tout = mat_get_z(102, tB_out, ldb, i, j);
      c64 db = mat_get_z(102, dB, ldb, i, j);
      c64 tb = mat_get_z(102, tB, ldb, i, j);
      lhs += s.re * tout.re + s.im * tout.im;
      rhs += db.re * tb.re + db.im * tb.im;
    }
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j) {
      int in_tri = (lo ? (i >= j) : (i <= j)) && !(unit && i == j);
      c64 da = mat_get_z(102, dA, lda, i, j);
      c64 da0 = mat_get_z(102, dA0, lda, i, j);
      if (!in_tri) {
        APPROX_EQ(da.re, da0.re, 1e-12);
        APPROX_EQ(da.im, da0.im, 1e-12);
      } else {
        c64 ta = mat_get_z(102, tA, lda, i, j);
        rhs += (da.re - da0.re) * ta.re + (da.im - da0.im) * ta.im;
      }
    }
  APPROX_EQ(lhs, rhs, 1e-8);
}

static void test_trtrs_c(int uplo, int trans, int diag) {
  const int n = 4, nrhs = 3, lda = n + 1, ldb = n + 1;
  char ul = to_uplo_ch(uplo), tr = to_trans_ch(trans), dg = to_diag_ch(diag);
  int lo = is_l_ch(ul), unit = is_u_ch(dg);

  c32 A[32], dA[32], tA[32], B0[32], B[32], B_fwd[32], dB[32], dB_seed[32],
      tB[32], tB_out[32];
  memset(A, 0, sizeof(A));
  memset(dA, 0, sizeof(dA));
  memset(tA, 0, sizeof(tA));
  fill_tri_c(102, ul, dg, A, lda, n, 2 + trans, 1, 1);
  fill_tri_c(102, ul, dg, tA, lda, n, 6 + uplo, 0, 0);
  fill_vec_c(B0, ldb * nrhs, 4);
  fill_vec_c(dB_seed, ldb * nrhs, 7);
  fill_vec_c(tB, ldb * nrhs, 10);
  memcpy(B, B0, sizeof(B));
  memcpy(B_fwd, B0, sizeof(B));
  memcpy(dB, dB_seed, sizeof(dB));
  memcpy(tB_out, tB, sizeof(tB_out));
  int info1 = 0, info2 = 0;

  __enzyme_autodiff((void *)f_ctrtrs, enzyme_const, (int)ul, enzyme_const,
                    (int)tr, enzyme_const, (int)dg, enzyme_const, n,
                    enzyme_const, nrhs, enzyme_dup, A, dA, enzyme_const, lda,
                    enzyme_dup, B, dB, enzyme_const, ldb, enzyme_const, &info1);
  __enzyme_fwddiff((void *)f_ctrtrs, enzyme_const, (int)ul, enzyme_const,
                   (int)tr, enzyme_const, (int)dg, enzyme_const, n,
                   enzyme_const, nrhs, enzyme_dup, A, tA, enzyme_const, lda,
                   enzyme_dup, B_fwd, tB_out, enzyme_const, ldb, enzyme_const,
                   &info2);

  double lhs = 0.0, rhs = 0.0;
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < nrhs; ++j) {
      c32 s = mat_get_c(102, dB_seed, ldb, i, j);
      c32 tout = mat_get_c(102, tB_out, ldb, i, j);
      c32 db = mat_get_c(102, dB, ldb, i, j);
      c32 tb = mat_get_c(102, tB, ldb, i, j);
      lhs += (double)s.re * tout.re + (double)s.im * tout.im;
      rhs += (double)db.re * tb.re + (double)db.im * tb.im;
    }
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j)
      if ((lo ? (i >= j) : (i <= j)) && !(unit && i == j)) {
        c32 da = mat_get_c(102, dA, lda, i, j);
        c32 ta = mat_get_c(102, tA, lda, i, j);
        rhs += (double)da.re * ta.re + (double)da.im * ta.im;
      }
  APPROX_EQ(lhs, rhs, 1e-4);
}

// Reverse mode of ztrmm with respect to alpha: dalpha += <op(A) B, dB>, with
// the inner product conjugating its first argument. A is inactive, so the
// rule for alpha is the only one that needs the B the call was given.
static void test_trmm_alpha_z(int is_fortran, int layout, int side, int uplo,
                              int trans, int diag, int m, int n, c64 alpha) {
  const int k = (side == 141) ? m : n;
  const int lda = k + 2;
  const int ldb = (layout == 101 ? n : m) + 2;
  const int a_sz = lda * k;
  const int b_sz = ldb * (layout == 101 ? m : n);
  char sd = to_side_ch(side), ul = to_uplo_ch(uplo), tr = to_trans_ch(trans),
       dg = to_diag_ch(diag);

  c64 *A = (c64 *)calloc((size_t)a_sz, sizeof(c64));
  c64 *B0 = (c64 *)calloc((size_t)b_sz, sizeof(c64));
  c64 *B = (c64 *)calloc((size_t)b_sz, sizeof(c64));
  c64 *dB = (c64 *)calloc((size_t)b_sz, sizeof(c64));
  c64 *dB_seed = (c64 *)calloc((size_t)b_sz, sizeof(c64));
  c64 *AB = (c64 *)calloc((size_t)b_sz, sizeof(c64));

  fill_tri_z(layout, ul, dg, A, lda, k, 2 + trans + side, /*poison=*/1, 0);
  fill_vec_z(B0, b_sz, 3);
  fill_vec_z(dB_seed, b_sz, 6);
  memcpy(B, B0, (size_t)b_sz * sizeof(c64));
  memcpy(dB, dB_seed, (size_t)b_sz * sizeof(c64));
  memcpy(AB, B0, (size_t)b_sz * sizeof(c64));
  const c64 dalpha0 = {0.25, -0.5};
  c64 dalpha = dalpha0;

  if (is_fortran)
    __enzyme_autodiff((void *)f_ztrmm_f, enzyme_const, (int)sd, enzyme_const,
                      (int)ul, enzyme_const, (int)tr, enzyme_const, (int)dg,
                      enzyme_const, m, enzyme_const, n, enzyme_dup, &alpha,
                      &dalpha, enzyme_const, A, enzyme_const, lda, enzyme_dup,
                      B, dB, enzyme_const, ldb);
  else
    __enzyme_autodiff((void *)f_ztrmm_c, enzyme_const, layout, enzyme_const,
                      side, enzyme_const, uplo, enzyme_const, trans,
                      enzyme_const, diag, enzyme_const, m, enzyme_const, n,
                      enzyme_dup, &alpha, &dalpha, enzyme_const, A,
                      enzyme_const, lda, enzyme_dup, B, dB, enzyme_const, ldb);

  c64 one = {1.0, 0.0};
  cblas_ztrmm(layout, side, uplo, trans, diag, m, n, &one, A, lda, AB, ldb);
  c64 want = dalpha0;
  for (int i = 0; i < m; ++i)
    for (int j = 0; j < n; ++j)
      want = z_add(want, z_mul(z_conj(mat_get_z(layout, AB, ldb, i, j)),
                               mat_get_z(layout, dB_seed, ldb, i, j)));
  APPROX_EQ(dalpha.re, want.re, 1e-9);
  APPROX_EQ(dalpha.im, want.im, 1e-9);

  free(A);
  free(B0);
  free(B);
  free(dB);
  free(dB_seed);
  free(AB);
}

static void test_trsm_alpha_z(int is_fortran, int layout, int side, int uplo,
                              int trans, int diag, int m, int n, c64 alpha,
                              int a_active, int overwrite) {
  const int k = (side == 141) ? m : n;
  const int lda = k + 2;
  const int ldb = (layout == 101 ? n : m) + 2;
  const int a_sz = lda * k;
  const int b_sz = ldb * (layout == 101 ? m : n);
  char sd = to_side_ch(side), ul = to_uplo_ch(uplo), tr = to_trans_ch(trans),
       dg = to_diag_ch(diag);
  int lo = is_l_ch(ul), unit = is_u_ch(dg);

  c64 *A0 = (c64 *)calloc((size_t)a_sz, sizeof(c64));
  c64 *A = (c64 *)calloc((size_t)a_sz, sizeof(c64));
  c64 *A_fwd = (c64 *)calloc((size_t)a_sz, sizeof(c64));
  c64 *dA = (c64 *)calloc((size_t)a_sz, sizeof(c64));
  c64 *dA0 = (c64 *)calloc((size_t)a_sz, sizeof(c64));
  c64 *tA = (c64 *)calloc((size_t)a_sz, sizeof(c64));
  c64 *tA_out = (c64 *)calloc((size_t)a_sz, sizeof(c64));
  c64 *B0 = (c64 *)calloc((size_t)b_sz, sizeof(c64));
  c64 *B = (c64 *)calloc((size_t)b_sz, sizeof(c64));
  c64 *B_fwd = (c64 *)calloc((size_t)b_sz, sizeof(c64));
  c64 *dB = (c64 *)calloc((size_t)b_sz, sizeof(c64));
  c64 *dB_seed = (c64 *)calloc((size_t)b_sz, sizeof(c64));
  c64 *tB = (c64 *)calloc((size_t)b_sz, sizeof(c64));
  c64 *tB_out = (c64 *)calloc((size_t)b_sz, sizeof(c64));

  fill_tri_z(layout, ul, dg, A0, lda, k, 2 + trans + side, /*poison=*/1,
             /*diag_dom=*/1);
  if (a_active) {
    fill_tri_z(layout, ul, dg, dA, lda, k, 5 + uplo, 0, 0);
    fill_tri_z(layout, ul, dg, tA, lda, k, 8 + diag, 0, 0);
    for (int i = 0; i < k; ++i)
      for (int j = 0; j < k; ++j)
        if ((lo ? (i < j) : (i > j)) || (unit && i == j))
          mat_set_z(layout, dA, lda, i, j, (c64){19.25, -31.5});
  }
  memcpy(A, A0, (size_t)a_sz * sizeof(c64));
  memcpy(A_fwd, A0, (size_t)a_sz * sizeof(c64));
  memcpy(dA0, dA, (size_t)a_sz * sizeof(c64));
  memcpy(tA_out, tA, (size_t)a_sz * sizeof(c64));

  fill_vec_z(B0, b_sz, 3);
  fill_vec_z(dB_seed, b_sz, 6);
  fill_vec_z(tB, b_sz, 9);
  memcpy(B, B0, (size_t)b_sz * sizeof(c64));
  memcpy(B_fwd, B0, (size_t)b_sz * sizeof(c64));
  memcpy(dB, dB_seed, (size_t)b_sz * sizeof(c64));
  memcpy(tB_out, tB, (size_t)b_sz * sizeof(c64));

  c64 dalpha0 = {0.35, -0.45};
  c64 dalpha = dalpha0;
  c64 talpha = {-0.75, 0.85};

  if (overwrite) {
    __enzyme_autodiff((void *)f_ztrsm_ow_f, enzyme_const, (int)sd, enzyme_const,
                      (int)ul, enzyme_const, (int)tr, enzyme_const, (int)dg,
                      enzyme_const, m, enzyme_const, n, enzyme_dup, &alpha,
                      &dalpha, enzyme_dup, A, dA, enzyme_const, lda, enzyme_dup,
                      B, dB, enzyme_const, ldb);
    __enzyme_fwddiff((void *)f_ztrsm_ow_f, enzyme_const, (int)sd, enzyme_const,
                     (int)ul, enzyme_const, (int)tr, enzyme_const, (int)dg,
                     enzyme_const, m, enzyme_const, n, enzyme_dup, &alpha,
                     &talpha, enzyme_dup, A_fwd, tA_out, enzyme_const, lda,
                     enzyme_dup, B_fwd, tB_out, enzyme_const, ldb);
  } else if (is_fortran) {
    if (a_active) {
      __enzyme_autodiff((void *)f_ztrsm_f, enzyme_const, (int)sd, enzyme_const,
                        (int)ul, enzyme_const, (int)tr, enzyme_const, (int)dg,
                        enzyme_const, m, enzyme_const, n, enzyme_dup, &alpha,
                        &dalpha, enzyme_dup, A, dA, enzyme_const, lda,
                        enzyme_dup, B, dB, enzyme_const, ldb);
      __enzyme_fwddiff((void *)f_ztrsm_f, enzyme_const, (int)sd, enzyme_const,
                       (int)ul, enzyme_const, (int)tr, enzyme_const, (int)dg,
                       enzyme_const, m, enzyme_const, n, enzyme_dup, &alpha,
                       &talpha, enzyme_dup, A_fwd, tA_out, enzyme_const, lda,
                       enzyme_dup, B_fwd, tB_out, enzyme_const, ldb);
    } else {
      __enzyme_autodiff((void *)f_ztrsm_f, enzyme_const, (int)sd, enzyme_const,
                        (int)ul, enzyme_const, (int)tr, enzyme_const, (int)dg,
                        enzyme_const, m, enzyme_const, n, enzyme_dup, &alpha,
                        &dalpha, enzyme_const, A, enzyme_const, lda, enzyme_dup,
                        B, dB, enzyme_const, ldb);
      __enzyme_fwddiff((void *)f_ztrsm_f, enzyme_const, (int)sd, enzyme_const,
                       (int)ul, enzyme_const, (int)tr, enzyme_const, (int)dg,
                       enzyme_const, m, enzyme_const, n, enzyme_dup, &alpha,
                       &talpha, enzyme_const, A_fwd, enzyme_const, lda,
                       enzyme_dup, B_fwd, tB_out, enzyme_const, ldb);
    }
  } else {
    if (a_active) {
      __enzyme_autodiff((void *)f_ztrsm_c, enzyme_const, layout, enzyme_const,
                        side, enzyme_const, uplo, enzyme_const, trans,
                        enzyme_const, diag, enzyme_const, m, enzyme_const, n,
                        enzyme_dup, &alpha, &dalpha, enzyme_dup, A, dA,
                        enzyme_const, lda, enzyme_dup, B, dB, enzyme_const,
                        ldb);
      __enzyme_fwddiff((void *)f_ztrsm_c, enzyme_const, layout, enzyme_const,
                       side, enzyme_const, uplo, enzyme_const, trans,
                       enzyme_const, diag, enzyme_const, m, enzyme_const, n,
                       enzyme_dup, &alpha, &talpha, enzyme_dup, A_fwd, tA_out,
                       enzyme_const, lda, enzyme_dup, B_fwd, tB_out,
                       enzyme_const, ldb);
    } else {
      __enzyme_autodiff((void *)f_ztrsm_c, enzyme_const, layout, enzyme_const,
                        side, enzyme_const, uplo, enzyme_const, trans,
                        enzyme_const, diag, enzyme_const, m, enzyme_const, n,
                        enzyme_dup, &alpha, &dalpha, enzyme_const, A,
                        enzyme_const, lda, enzyme_dup, B, dB, enzyme_const,
                        ldb);
      __enzyme_fwddiff((void *)f_ztrsm_c, enzyme_const, layout, enzyme_const,
                       side, enzyme_const, uplo, enzyme_const, trans,
                       enzyme_const, diag, enzyme_const, m, enzyme_const, n,
                       enzyme_dup, &alpha, &talpha, enzyme_const, A_fwd,
                       enzyme_const, lda, enzyme_dup, B_fwd, tB_out,
                       enzyme_const, ldb);
    }
  }

  // Adjoint identity:
  //   <dB_seed, tB_out> == <dalpha - dalpha0, talpha> + <dA - dA0, tA> + <dB, tB>
  // (when overwrite=1, A[0] and B[0] are overwritten with constants, so tA_out[0]
  //  and tB_out[0] are 0 and dA0[0] is zeroed by reverse of the store).
  double lhs = 0.0, rhs = 0.0;
  rhs += (dalpha.re - dalpha0.re) * talpha.re +
         (dalpha.im - dalpha0.im) * talpha.im;
  for (int i = 0; i < m; ++i)
    for (int j = 0; j < n; ++j) {
      c64 s = mat_get_z(layout, dB_seed, ldb, i, j);
      c64 tout = mat_get_z(layout, tB_out, ldb, i, j);
      c64 db = mat_get_z(layout, dB, ldb, i, j);
      c64 tb = mat_get_z(layout, tB, ldb, i, j);
      lhs += s.re * tout.re + s.im * tout.im;
      rhs += db.re * tb.re + db.im * tb.im;
    }
  if (a_active) {
    for (int i = 0; i < k; ++i)
      for (int j = 0; j < k; ++j) {
        int in_tri = (lo ? (i >= j) : (i <= j)) && !(unit && i == j);
        c64 da = mat_get_z(layout, dA, lda, i, j);
        c64 da0 = mat_get_z(layout, dA0, lda, i, j);
        if (overwrite && i == 0 && j == 0)
          da0 = (c64){0.0, 0.0};
        if (!in_tri) {
          APPROX_EQ(da.re, da0.re, 1e-12);
          APPROX_EQ(da.im, da0.im, 1e-12);
        } else {
          c64 ta = mat_get_z(layout, tA, lda, i, j);
          rhs += (da.re - da0.re) * ta.re + (da.im - da0.im) * ta.im;
        }
      }
  }
  APPROX_EQ(lhs, rhs, 1e-8);

  free(A0);
  free(A);
  free(A_fwd);
  free(dA);
  free(dA0);
  free(tA);
  free(tA_out);
  free(B0);
  free(B);
  free(B_fwd);
  free(dB);
  free(dB_seed);
  free(tB);
  free(tB_out);
}

static void test_trsm_alpha_c(int layout, int side, int uplo, int trans,
                              int diag) {
  const int m = 3, n = 4;
  const int k = (side == 141) ? m : n;
  const int lda = k + 1, ldb = (layout == 101 ? n : m) + 1;
  const int b_sz = ldb * (layout == 101 ? m : n);
  char ul = to_uplo_ch(uplo), dg = to_diag_ch(diag);
  int lo = is_l_ch(ul), unit = is_u_ch(dg);

  c32 A[32], dA[32], tA[32], B0[32], B[32], B_fwd[32], dB[32], dB_seed[32],
      tB[32], tB_out[32];
  memset(A, 0, sizeof(A));
  memset(dA, 0, sizeof(dA));
  memset(tA, 0, sizeof(tA));
  fill_tri_c(layout, ul, dg, A, lda, k, 3 + trans, 1, 1);
  fill_tri_c(layout, ul, dg, tA, lda, k, 7 + side, 0, 0);
  fill_vec_c(B0, b_sz, 2);
  fill_vec_c(dB_seed, b_sz, 5);
  fill_vec_c(tB, b_sz, 8);
  memcpy(B, B0, sizeof(B));
  memcpy(B_fwd, B0, sizeof(B));
  memcpy(dB, dB_seed, sizeof(dB));
  memcpy(tB_out, tB, sizeof(tB_out));
  c32 alpha = {1.2f, -0.7f}, dalpha = {0.0f, 0.0f}, talpha = {-0.6f, 0.9f};

  __enzyme_autodiff((void *)f_ctrsm_c, enzyme_const, layout, enzyme_const, side,
                    enzyme_const, uplo, enzyme_const, trans, enzyme_const, diag,
                    enzyme_const, m, enzyme_const, n, enzyme_dup, &alpha,
                    &dalpha, enzyme_dup, A, dA, enzyme_const, lda, enzyme_dup,
                    B, dB, enzyme_const, ldb);
  __enzyme_fwddiff((void *)f_ctrsm_c, enzyme_const, layout, enzyme_const, side,
                   enzyme_const, uplo, enzyme_const, trans, enzyme_const, diag,
                   enzyme_const, m, enzyme_const, n, enzyme_dup, &alpha,
                   &talpha, enzyme_dup, A, tA, enzyme_const, lda, enzyme_dup,
                   B_fwd, tB_out, enzyme_const, ldb);

  double lhs = 0.0, rhs = (double)dalpha.re * talpha.re +
                          (double)dalpha.im * talpha.im;
  for (int i = 0; i < m; ++i)
    for (int j = 0; j < n; ++j) {
      c32 s = mat_get_c(layout, dB_seed, ldb, i, j);
      c32 tout = mat_get_c(layout, tB_out, ldb, i, j);
      c32 db = mat_get_c(layout, dB, ldb, i, j);
      c32 tb = mat_get_c(layout, tB, ldb, i, j);
      lhs += (double)s.re * tout.re + (double)s.im * tout.im;
      rhs += (double)db.re * tb.re + (double)db.im * tb.im;
    }
  for (int i = 0; i < k; ++i)
    for (int j = 0; j < k; ++j)
      if ((lo ? (i >= j) : (i <= j)) && !(unit && i == j)) {
        c32 da = mat_get_c(layout, dA, lda, i, j);
        c32 ta = mat_get_c(layout, tA, lda, i, j);
        rhs += (double)da.re * ta.re + (double)da.im * ta.im;
      }
  APPROX_EQ(lhs, rhs, 1e-4);
}

int main() {
  const int sides[2] = {141, 142};      // L, R
  const int uplos[2] = {121, 122};      // U, L
  const int trans[3] = {111, 112, 113}; // N, T, C
  const int diags[2] = {131, 132};      // N, U
  const int layouts[2] = {102, 101};    // ColMajor, RowMajor
  c64 alpha = {1.3, -0.6};
  c64 alpha_one = {1.0, 0.0};
  c64 alpha_zero = {0.0, 0.0};

  // 1. ztrmv + ztrsv: all {U, L} x {N, T, C} x {N, U} x
  // Fortran/ColMajor/RowMajor
  //    plus negative stride and single-precision c.
  for (int is_solve = 0; is_solve < 2; ++is_solve) {
    for (int u = 0; u < 2; ++u)
      for (int t = 0; t < 3; ++t)
        for (int d = 0; d < 2; ++d) {
          test_trmv_trsv_z(is_solve, 1, 102, uplos[u], trans[t], diags[d], 1);
          test_trmv_trsv_z(is_solve, 0, 102, uplos[u], trans[t], diags[d], -2);
          test_trmv_trsv_z(is_solve, 0, 101, uplos[u], trans[t], diags[d], 2);
        }
    test_trmv_trsv_c(is_solve, 102, 121, 112, 131);
    test_trmv_trsv_c(is_solve, 101, 122, 113, 132);
  }

  // 2. ztrmm + ztrsm: all {L, R} x {U, L} x {N, T, C} x {N, U} across Fortran,
  //    CBLAS ColMajor/RowMajor, p == 1 fast path & p == 3 blocked path.
  for (int is_solve = 0; is_solve < 2; ++is_solve) {
    for (int s = 0; s < 2; ++s)
      for (int u = 0; u < 2; ++u)
        for (int t = 0; t < 3; ++t)
          for (int d = 0; d < 2; ++d) {
            int m1 = (sides[s] == 141) ? 4 : 1;
            int n1 = (sides[s] == 141) ? 1 : 4;
            // p == 1 path (both ColMajor & RowMajor)
            test_trmm_trsm_z(is_solve, 0, 102, sides[s], uplos[u], trans[t],
                             diags[d], m1, n1, alpha, 1);
            test_trmm_trsm_z(is_solve, 0, 101, sides[s], uplos[u], trans[t],
                             diags[d], m1, n1, alpha, 1);
            // p == 3 path (Fortran + RowMajor)
            test_trmm_trsm_z(is_solve, 1, 102, sides[s], uplos[u], trans[t],
                             diags[d], 3, 4, alpha, 1);
            test_trmm_trsm_z(is_solve, 0, 101, sides[s], uplos[u], trans[t],
                             diags[d], 3, 4, alpha, 1);
          }
    // Special cases: alpha == 0, alpha == 1, A-inactive (standalone B rule), c
    for (int l = 0; l < 2; ++l) {
      test_trmm_trsm_z(is_solve, 0, layouts[l], 141, 122, 112, 131, 3, 4,
                       alpha_zero, 1);
      test_trmm_trsm_z(is_solve, 0, layouts[l], 142, 121, 113, 132, 3, 4,
                       alpha_one, 1);
      for (int t = 0; t < 3; ++t) {
        test_trmm_trsm_z(is_solve, 0, layouts[l], 141, 122, trans[t], 131, 3, 4,
                         alpha, /*a_active=*/0);
        test_trmm_trsm_z(is_solve, 0, layouts[l], 142, 121, trans[t], 132, 3, 4,
                         alpha, /*a_active=*/0);
      }
      test_trmm_trsm_c(is_solve, layouts[l], 141, 122, 112, 131);
      test_trmm_trsm_c(is_solve, layouts[l], 142, 121, 113, 132);
    }
  }

  // 2b. ztrmm with an active alpha, including alpha == 0.
  for (int s = 0; s < 2; ++s)
    for (int u = 0; u < 2; ++u)
      for (int t = 0; t < 3; ++t)
        for (int d = 0; d < 2; ++d) {
          test_trmm_alpha_z(1, 102, sides[s], uplos[u], trans[t], diags[d], 3,
                            4, alpha);
          test_trmm_alpha_z(0, 101, sides[s], uplos[u], trans[t], diags[d], 3,
                            4, alpha);
          test_trmm_alpha_z(0, 102, sides[s], uplos[u], trans[t], diags[d], 4,
                            3, alpha_zero);
        }

  // 3. ztrtrs + ctrtrs: all {U, L} x {N, T, C} x {N, U} x {nrhs=1, nrhs=3}.
  for (int u = 0; u < 2; ++u)
    for (int t = 0; t < 3; ++t)
      for (int d = 0; d < 2; ++d) {
        test_trtrs_z(uplos[u], trans[t], diags[d], 1);
        test_trtrs_z(uplos[u], trans[t], diags[d], 3);
      }
  test_trtrs_c(121, 112, 131);
  test_trtrs_c(122, 113, 132);

  // 4. Large n = 132 > kTriRankKNB (128) recursive divide-and-conquer path.
  test_trmm_trsm_z(/*is_solve=*/0, 0, 102, 141, 122, 112, 131, 132, 3, alpha,
                   1);
  test_trmm_trsm_z(/*is_solve=*/1, 0, 101, 142, 121, 112, 132, 3, 132, alpha,
                   1);

  // 5. Reverse-mode trsm with active alpha: all {L, R} x {U, L} x {N, T, C} x
  //    {N, U} across Fortran, CBLAS ColMajor/RowMajor, alpha == 0, A-inactive,
  //    dual pre+post caching (overwrite=1), and single-precision ctrsm.
  for (int s = 0; s < 2; ++s)
    for (int u = 0; u < 2; ++u)
      for (int t = 0; t < 3; ++t)
        for (int d = 0; d < 2; ++d) {
          test_trsm_alpha_z(1, 102, sides[s], uplos[u], trans[t], diags[d], 3,
                            4, alpha, 1, 0);
          test_trsm_alpha_z(0, 101, sides[s], uplos[u], trans[t], diags[d], 3,
                            4, alpha, 1, 0);
        }
  for (int l = 0; l < 2; ++l) {
    test_trsm_alpha_z(0, layouts[l], 141, 122, 112, 131, 3, 4, alpha_zero, 1,
                      0);
    test_trsm_alpha_z(0, layouts[l], 142, 121, 113, 132, 3, 4, alpha_zero, 0,
                      0);
    test_trsm_alpha_z(0, layouts[l], 141, 121, 113, 131, 3, 4, alpha, 0, 0);
    test_trsm_alpha_c(layouts[l], 141, 122, 112, 131);
    test_trsm_alpha_c(layouts[l], 142, 121, 113, 132);
  }
  test_trsm_alpha_z(1, 102, 141, 122, 113, 131, 3, 4, alpha, 1, 1);
  test_trsm_alpha_z(1, 102, 142, 121, 112, 131, 3, 4, alpha, 1, 1);

  return 0;
}
