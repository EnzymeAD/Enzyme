// clang-format off
// RUN: if [ %llvmver -ge 12 ]; then %clang -O0 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O1 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O3 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme -mllvm -enzyme-inline=1 | %lli - ; fi
// clang-format on

// gemm, symm and syrk overwrite C if beta is zero, and lacpy overwrites B, so
// the adjoint of the overwritten matrix has to become exactly zero, whatever
// it held. Scaling it by zero instead would keep a NaN or an Inf.

#define ENZ_HEADERS 1
#include "../test_utils.h"
#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern int enzyme_dup, enzyme_const;
void __enzyme_autodiff(void *, ...);

static inline int is_eq(char c, char u) {
  return c == u || c == (char)(u + 32);
}

// The primal results are not checked, so these only have to exist.
__attribute__((noinline)) void
dgemm_(const char *ta, const char *tb, const int *m, const int *n, const int *k,
       const double *al, const double *A, const int *lda, const double *B,
       const int *ldb, const double *be, double *C, const int *ldc, size_t l1,
       size_t l2) {
  (void)ta, (void)tb, (void)k, (void)al, (void)A, (void)lda, (void)B;
  (void)ldb, (void)l1, (void)l2;
  for (int j = 0; j < *n; j++)
    for (int i = 0; i < *m; i++)
      C[i + j * *ldc] = *be == 0.0 ? 1.0 : *be * C[i + j * *ldc] + 1.0;
}
__attribute__((noinline)) void
dsymm_(const char *side, const char *uplo, const int *m, const int *n,
       const double *al, const double *A, const int *lda, const double *B,
       const int *ldb, const double *be, double *C, const int *ldc, size_t l1,
       size_t l2) {
  (void)side, (void)uplo, (void)al, (void)A, (void)lda, (void)B, (void)ldb;
  (void)l1, (void)l2;
  for (int j = 0; j < *n; j++)
    for (int i = 0; i < *m; i++)
      C[i + j * *ldc] = *be == 0.0 ? 1.0 : *be * C[i + j * *ldc] + 1.0;
}
__attribute__((noinline)) void
dsyrk_(const char *uplo, const char *tr, const int *n, const int *k,
       const double *al, const double *A, const int *lda, const double *be,
       double *C, const int *ldc, size_t l1, size_t l2) {
  (void)tr, (void)k, (void)al, (void)A, (void)lda, (void)l1, (void)l2;
  int lo = is_eq(*uplo, 'L');
  for (int j = 0; j < *n; j++)
    for (int i = lo ? j : 0; i < (lo ? *n : j + 1); i++)
      C[i + j * *ldc] = *be == 0.0 ? 1.0 : *be * C[i + j * *ldc] + 1.0;
}
__attribute__((noinline)) void dlacpy_(const char *uplo, const int *m,
                                       const int *n, const double *A,
                                       const int *lda, double *B,
                                       const int *ldb, size_t l1) {
  (void)l1;
  int up = is_eq(*uplo, 'U'), lo = is_eq(*uplo, 'L');
  for (int j = 0; j < *n; j++)
    for (int i = 0; i < *m; i++)
      if ((!up && !lo) || (up && i <= j) || (lo && i >= j))
        B[i + j * *ldb] = A[i + j * *lda];
}
__attribute__((noinline)) void
cblas_dlacpy(int layout, char uplo, int m, int n, const double *A, int lda,
             double *B, int ldb) {
  if (layout != 101 && layout != 102)
    abort();
  int row_major = layout == 101;
  int up = is_eq(uplo, 'U'), lo = is_eq(uplo, 'L');
  for (int j = 0; j < n; j++)
    for (int i = 0; i < m; i++)
      if ((!up && !lo) || (up && i <= j) || (lo && i >= j)) {
        int ia = row_major ? i * lda + j : i + j * lda;
        int ib = row_major ? i * ldb + j : i + j * ldb;
        B[ib] = A[ia];
      }
}
__attribute__((noinline)) void dscal_(const int *n, const double *a, double *x,
                                      const int *ix) {
  for (int i = 0; i < *n; i++)
    x[i * *ix] *= *a;
}

static void w_dgemm(int m, int n, int k, double *al, double *A, double *B,
                    double *be, double *C, int ld) {
  char N = 'N';
  dgemm_(&N, &N, &m, &n, &k, al, A, &ld, B, &ld, be, C, &ld, 1, 1);
}
static void w_dsymm(int m, int n, double *al, double *A, double *B, double *be,
                    double *C, int ld) {
  char L = 'L', U = 'U';
  dsymm_(&L, &U, &m, &n, al, A, &ld, B, &ld, be, C, &ld, 1, 1);
}
static void w_dsyrk(int uplo, int n, int k, double *al, double *A, double *be,
                    double *C, int ld) {
  char u = (char)uplo, N = 'N';
  dsyrk_(&u, &N, &n, &k, al, A, &ld, be, C, &ld, 1, 1);
}
static void w_dlacpy(int uplo, int m, int n, double *A, double *B, int ld) {
  char u = (char)uplo;
  dlacpy_(&u, &m, &n, A, &ld, B, &ld, 1);
}
static void w_cblas_dlacpy(int layout, int uplo, int m, int n, double *A,
                           double *B, int ld) {
  cblas_dlacpy(layout, (char)uplo, m, n, A, ld, B, ld);
}

enum { LD = 7, MAXN = 6, LEN = LD * MAXN };

// Whether entry (i, j) of an m x n matrix belongs to the part selected by
// uplo: 'U', 'L', or anything else for all of it.
static int in_part(char uplo, int m, int n, int i, int j) {
  if (i >= m || j >= n)
    return 0;
  if (uplo == 'U')
    return i <= j;
  if (uplo == 'L')
    return i >= j;
  return 1;
}

// The adjoint starts out as NaN and Inf in the selected part and as a marker
// everywhere else, which must not be touched.
static void fill_adjoint(double *dC, char uplo, int m, int n) {
  for (int j = 0; j < MAXN; j++)
    for (int i = 0; i < LD; i++)
      dC[i + j * LD] = in_part(uplo, m, n, i, j)
                           ? ((i + j) % 2 ? NAN : INFINITY)
                           : 100.0 + i + j * LD;
}
static void check_adjoint(const char *tag, const double *dC, char uplo, int m,
                          int n, double scale, double seed) {
  for (int j = 0; j < MAXN; j++)
    for (int i = 0; i < LD; i++) {
      int in = in_part(uplo, m, n, i, j);
      double want = in ? scale * seed : 100.0 + i + j * LD;
      double got = dC[i + j * LD];
      if (!(got == want)) {
        fprintf(stderr, "FAIL %s uplo=%c m=%d n=%d (%d,%d): got %g want %g\n",
                tag, uplo, m, n, i, j, got, want);
        abort();
      }
    }
}

int main(void) {
  double A[LEN], B[LEN], C[LEN], dC[LEN];
  for (int i = 0; i < LEN; i++) {
    A[i] = 0.5 + 0.01 * i;
    B[i] = 1.5 - 0.02 * i;
  }
  double al = 0.7;
  const int m = 4, n = 5, k = 3;

  // beta == 0: the adjoint of C is cleared, even if it is not finite.
  {
    double be = 0.0;
    memset(C, 0, sizeof(C));
    fill_adjoint(dC, 'A', m, n);
    __enzyme_autodiff((void *)w_dgemm, enzyme_const, m, enzyme_const, n,
                      enzyme_const, k, enzyme_const, &al, enzyme_const, A,
                      enzyme_const, B, enzyme_const, &be, enzyme_dup, C, dC,
                      enzyme_const, (int)LD);
    check_adjoint("dgemm beta=0", dC, 'A', m, n, 0.0, 0.0);

    memset(C, 0, sizeof(C));
    fill_adjoint(dC, 'A', m, n);
    __enzyme_autodiff((void *)w_dsymm, enzyme_const, m, enzyme_const, n,
                      enzyme_const, &al, enzyme_const, A, enzyme_const, B,
                      enzyme_const, &be, enzyme_dup, C, dC, enzyme_const,
                      (int)LD);
    check_adjoint("dsymm beta=0", dC, 'A', m, n, 0.0, 0.0);

    const char uplos[] = {'U', 'L'};
    for (int ui = 0; ui < 2; ui++) {
      memset(C, 0, sizeof(C));
      fill_adjoint(dC, uplos[ui], n, n);
      __enzyme_autodiff((void *)w_dsyrk, enzyme_const, (int)uplos[ui],
                        enzyme_const, n, enzyme_const, k, enzyme_const, &al,
                        enzyme_const, A, enzyme_const, &be, enzyme_dup, C, dC,
                        enzyme_const, (int)LD);
      check_adjoint("dsyrk beta=0", dC, uplos[ui], n, n, 0.0, 0.0);
    }
  }

  // Any other beta scales the adjoint of C, and a beta of one keeps it.
  const double betas[] = {2.5, 1.0};
  for (int bi = 0; bi < 2; bi++) {
    double be = betas[bi];
    const double seed = 3.0;
    memset(C, 0, sizeof(C));
    for (int i = 0; i < LEN; i++)
      dC[i] = in_part('A', m, n, i % LD, i / LD) ? seed : 100.0 + i;
    __enzyme_autodiff((void *)w_dgemm, enzyme_const, m, enzyme_const, n,
                      enzyme_const, k, enzyme_const, &al, enzyme_const, A,
                      enzyme_const, B, enzyme_const, &be, enzyme_dup, C, dC,
                      enzyme_const, (int)LD);
    check_adjoint("dgemm", dC, 'A', m, n, be, seed);

    memset(C, 0, sizeof(C));
    for (int i = 0; i < LEN; i++)
      dC[i] = in_part('A', m, n, i % LD, i / LD) ? seed : 100.0 + i;
    __enzyme_autodiff((void *)w_dsymm, enzyme_const, m, enzyme_const, n,
                      enzyme_const, &al, enzyme_const, A, enzyme_const, B,
                      enzyme_const, &be, enzyme_dup, C, dC, enzyme_const,
                      (int)LD);
    check_adjoint("dsymm", dC, 'A', m, n, be, seed);

    const char uplos[] = {'U', 'L'};
    for (int ui = 0; ui < 2; ui++) {
      memset(C, 0, sizeof(C));
      for (int i = 0; i < LEN; i++)
        dC[i] = in_part(uplos[ui], n, n, i % LD, i / LD) ? seed : 100.0 + i;
      __enzyme_autodiff((void *)w_dsyrk, enzyme_const, (int)uplos[ui],
                        enzyme_const, n, enzyme_const, k, enzyme_const, &al,
                        enzyme_const, A, enzyme_const, &be, enzyme_dup, C, dC,
                        enzyme_const, (int)LD);
      check_adjoint("dsyrk", dC, uplos[ui], n, n, be, seed);
    }
  }

  // lacpy overwrites the selected part of B: upper, lower, or all of it for
  // any other uplo. The matrix need not be square.
  {
    const char uplos[] = {'U', 'L', 'A', '\0'};
    const int dims[][2] = {{4, 5}, {5, 3}, {4, 4}};
    for (int ui = 0; ui < 4; ui++)
      for (int di = 0; di < 3; di++) {
        int lm = dims[di][0], ln = dims[di][1];
        memset(C, 0, sizeof(C));
        fill_adjoint(dC, uplos[ui], lm, ln);
        __enzyme_autodiff((void *)w_dlacpy, enzyme_const, (int)uplos[ui],
                          enzyme_const, lm, enzyme_const, ln, enzyme_const, A,
                          enzyme_dup, C, dC, enzyme_const, (int)LD);
        check_adjoint("dlacpy", dC, uplos[ui], lm, ln, 0.0, 0.0);
      }

    // CBLAS row-major and column-major, padded and contiguous, including i8
    // 'y' (121) and 'z' (122) which must select the full matrix rather than
    // being mistaken for CBLAS_UPLO enum values.
    const char cblas_uplos[] = {'U', 'L', 'A', '\0', 'y', 'z'};
    const int layouts[] = {101, 102};
    for (int li = 0; li < 2; li++)
      for (int ui = 0; ui < 6; ui++)
        for (int di = 0; di < 3; di++)
          for (int contig = 0; contig < 2; contig++) {
            int lay = layouts[li];
            int row_major = lay == 101;
            char u = cblas_uplos[ui];
            char part = is_eq(u, 'U') ? 'U' : is_eq(u, 'L') ? 'L' : 'A';
            int lm = dims[di][0], ln = dims[di][1];
            int inner = row_major ? ln : lm;
            int outer = row_major ? lm : ln;
            int ld = contig ? inner : LD;
            memset(C, 0, sizeof(C));
            for (int idx = 0; idx < LEN; idx++) {
              int o = idx / ld, in_idx = idx % ld;
              int i = row_major ? o : in_idx;
              int j = row_major ? in_idx : o;
              int in = o < outer && in_idx < inner && in_part(part, lm, ln, i, j);
              dC[idx] = in ? ((i + j) % 2 ? NAN : INFINITY) : 100.0 + idx;
            }
            __enzyme_autodiff((void *)w_cblas_dlacpy, enzyme_const, lay,
                              enzyme_const, (int)u, enzyme_const, lm,
                              enzyme_const, ln, enzyme_const, A, enzyme_dup, C,
                              dC, enzyme_const, ld);
            for (int idx = 0; idx < LEN; idx++) {
              int o = idx / ld, in_idx = idx % ld;
              int i = row_major ? o : in_idx;
              int j = row_major ? in_idx : o;
              int in = o < outer && in_idx < inner && in_part(part, lm, ln, i, j);
              double want = in ? 0.0 : 100.0 + idx;
              if (!(dC[idx] == want)) {
                fprintf(stderr,
                        "FAIL cblas_dlacpy lay=%d uplo=%d contig=%d m=%d n=%d "
                        "idx=%d: got %g want %g\n",
                        lay, (int)u, contig, lm, ln, idx, dC[idx], want);
                abort();
              }
            }
          }
  }
  return 0;
}
