// clang-format off
// RUN: if [ %llvmver -ge 12 ]; then %clang -O0 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O1 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O3 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme -mllvm -enzyme-inline=1 | %lli - ; fi
// clang-format on

// Verifies cuBLAS C API (cublas*) and Fortran API (cublas_*) helpers for
// syrk, lacpy, and gemm: geam clears beta == 0 / overwritten shadows without
// reading NaNs or touching entries outside the selected triangle.

#define ENZ_HEADERS 1
#include "../test_utils.h"
#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern int enzyme_dup, enzyme_const;
void __enzyme_fwddiff(void *, ...);
void __enzyme_autodiff(void *, ...);

static int geam_calls = 0;

__attribute__((noinline)) int
cublasDgeam(void *handle, int ta, int tb, int m, int n, const double *alpha,
            const double *A, int lda, const double *beta, const double *B,
            int ldb, double *C, int ldc) {
  (void)handle;
  if (ta != 0 || tb != 0)
    abort();
  geam_calls++;
  double al = *alpha, be = *beta;
  for (int j = 0; j < n; j++)
    for (int i = 0; i < m; i++) {
      // By cuBLAS spec, a matrix whose scalar is zero is not referenced.
      double aTerm = al == 0.0 ? 0.0 : al * A[i + j * lda];
      double bTerm = be == 0.0 ? 0.0 : be * B[i + j * ldb];
      C[i + j * ldc] = aTerm + bTerm;
    }
  return 0;
}

__attribute__((noinline)) void
cublas_dgeam(void *handle, const char *ta, const char *tb, const int *m,
             const int *n, const double *alpha, const double *A, const int *lda,
             const double *beta, const double *B, const int *ldb, double *C,
             const int *ldc, int l1, int l2) {
  (void)l1;
  (void)l2;
  if ((*ta != 'N' && *ta != 'n') || (*tb != 'N' && *tb != 'n'))
    abort();
  cublasDgeam(handle, 0, 0, *m, *n, alpha, A, *lda, beta, B, *ldb, C, *ldc);
}

__attribute__((noinline)) int
cublasDsyrk_v2(void *handle, int uplo, int trans, int n, int k,
               const double *alpha, const double *A, int lda,
               const double *beta, double *C, int ldc) {
  (void)handle;
  (void)trans;
  (void)k;
  (void)alpha;
  (void)A;
  (void)lda;
  int lo = uplo == 0;
  for (int j = 0; j < n; j++)
    for (int i = lo ? j : 0; i < (lo ? n : j + 1); i++)
      C[i + j * ldc] = *beta == 0.0 ? 1.0 : *beta * C[i + j * ldc] + 1.0;
  return 0;
}

__attribute__((noinline)) int
cublasDlacpy(void *handle, int uplo, int m, int n, const double *A, int lda,
             double *B, int ldb) {
  (void)handle;
  int lo = uplo == 0, up = uplo == 1;
  for (int j = 0; j < n; j++)
    for (int i = 0; i < m; i++)
      if ((!lo && !up) || (lo && i >= j) || (up && i <= j))
        B[i + j * ldb] = A[i + j * lda];
  return 0;
}

__attribute__((noinline)) void
cublas_dgemm(void *handle, const char *ta, const char *tb, const int *m,
             const int *n, const int *k, const double *al, const double *A,
             const int *lda, const double *B, const int *ldb, const double *be,
             double *C, const int *ldc, int l1, int l2) {
  (void)handle;
  (void)ta;
  (void)tb;
  (void)k;
  (void)al;
  (void)A;
  (void)lda;
  (void)B;
  (void)ldb;
  (void)l1;
  (void)l2;
  for (int j = 0; j < *n; j++)
    for (int i = 0; i < *m; i++)
      C[i + j * *ldc] = *be == 0.0 ? 1.0 : *be * C[i + j * *ldc] + 1.0;
}

static void w_syrk(void *h, int uplo, int n, int k, double *al, double *A,
                   double *be, double *C, int ld) {
  cublasDsyrk_v2(h, uplo, 0, n, k, al, A, ld, be, C, ld);
}

static void w_lacpy(void *h, int uplo, int m, int n, double *A, double *B,
                    int ld) {
  cublasDlacpy(h, uplo, m, n, A, ld, B, ld);
}

static void w_cublas_f_gemm(void *h, int m, int n, int k, double *al, double *A,
                            double *B, double *be, double *C, int ld) {
  char N = 'N';
  cublas_dgemm(h, &N, &N, &m, &n, &k, al, A, &ld, B, &ld, be, C, &ld, 1, 1);
}

enum { LD = 7, MAXN = 6, LEN = LD * MAXN };

static int in_part(int uplo, int m, int n, int i, int j) {
  if (i >= m || j >= n)
    return 0;
  if (uplo == 0)
    return i >= j;
  if (uplo == 1)
    return i <= j;
  return 1;
}

int main(void) {
  void *handle = (void *)0x1234;
  double A[LEN], B[LEN], C[LEN], dC[LEN];
  for (int i = 0; i < LEN; i++) {
    A[i] = 0.5 + 0.01 * i;
    B[i] = 1.5 - 0.02 * i;
  }
  double al = 0.7;

  // 1. cublasDsyrk_v2 forward & reverse with beta == 0 and NaN/Inf in dC.
  for (int uplo = 0; uplo < 2; uplo++) {
    int n = 4, k = 3;
    double be = 0.0, dbe = 1.5;
    for (int i = 0; i < LEN; i++) {
      C[i] = 2.0 + 0.1 * i;
      dC[i] = in_part(uplo, n, n, i % LD, i / LD) ? (i % 2 ? NAN : INFINITY)
                                                  : 100.0 + i;
    }
    geam_calls = 0;
    __enzyme_fwddiff((void *)w_syrk, enzyme_const, handle, enzyme_const, uplo,
                     enzyme_const, n, enzyme_const, k, enzyme_const, &al,
                     enzyme_const, A, enzyme_dup, &be, &dbe, enzyme_dup, C, dC,
                     enzyme_const, (int)LD);
    if (geam_calls != n)
      abort();
    for (int i = 0; i < LEN; i++) {
      int in = in_part(uplo, n, n, i % LD, i / LD);
      double want = in ? dbe * (2.0 + 0.1 * i) : 100.0 + i;
      if (!(fabs(dC[i] - want) < 1e-12)) {
        fprintf(stderr, "FAIL fwd syrk beta=0 uplo=%d idx=%d got %g want %g\n",
                uplo, i, dC[i], want);
        abort();
      }
    }

    // Reverse mode with beta == 0 and NaN/Inf in dC.
    for (int i = 0; i < LEN; i++) {
      C[i] = 2.0 + 0.1 * i;
      dC[i] = in_part(uplo, n, n, i % LD, i / LD) ? (i % 2 ? NAN : INFINITY)
                                                  : 100.0 + i;
    }
    geam_calls = 0;
    __enzyme_autodiff((void *)w_syrk, enzyme_const, handle, enzyme_const, uplo,
                      enzyme_const, n, enzyme_const, k, enzyme_const, &al,
                      enzyme_const, A, enzyme_const, &be, enzyme_dup, C, dC,
                      enzyme_const, (int)LD);
    if (geam_calls != n)
      abort();
    for (int i = 0; i < LEN; i++) {
      int in = in_part(uplo, n, n, i % LD, i / LD);
      double want = in ? 0.0 : 100.0 + i;
      if (!(dC[i] == want)) {
        fprintf(stderr, "FAIL rev syrk beta=0 uplo=%d idx=%d got %g want %g\n",
                uplo, i, dC[i], want);
        abort();
      }
    }

    // Forward mode with beta != 0, dbeta != 0 (fused geam).
    be = 2.5;
    dbe = -0.5;
    for (int i = 0; i < LEN; i++) {
      C[i] = 2.0 + 0.1 * i;
      dC[i] = in_part(uplo, n, n, i % LD, i / LD) ? 3.0 + 0.2 * i : 100.0 + i;
    }
    geam_calls = 0;
    __enzyme_fwddiff((void *)w_syrk, enzyme_const, handle, enzyme_const, uplo,
                     enzyme_const, n, enzyme_const, k, enzyme_const, &al,
                     enzyme_const, A, enzyme_dup, &be, &dbe, enzyme_dup, C, dC,
                     enzyme_const, (int)LD);
    if (geam_calls != n)
      abort();
    for (int i = 0; i < LEN; i++) {
      int in = in_part(uplo, n, n, i % LD, i / LD);
      double want =
          in ? be * (3.0 + 0.2 * i) + dbe * (2.0 + 0.1 * i) : 100.0 + i;
      if (!(fabs(dC[i] - want) < 1e-12)) {
        fprintf(stderr, "FAIL fwd syrk gen uplo=%d idx=%d got %g want %g\n",
                uplo, i, dC[i], want);
        abort();
      }
    }
  }

  // 2. cublasDlacpy forward & reverse for LOWER (0), UPPER (1), FULL (2).
  const int dims[][2] = {{4, 5}, {5, 3}, {4, 4}};
  for (int uplo = 0; uplo < 3; uplo++)
    for (int di = 0; di < 3; di++) {
      int m = dims[di][0], n = dims[di][1];
      for (int rev = 0; rev < 2; rev++) {
        memset(C, 0, sizeof(C));
        for (int i = 0; i < LEN; i++)
          dC[i] = in_part(uplo, m, n, i % LD, i / LD)
                      ? (i % 2 ? NAN : INFINITY)
                      : 100.0 + i;
        geam_calls = 0;
        if (rev)
          __enzyme_autodiff((void *)w_lacpy, enzyme_const, handle, enzyme_const,
                            uplo, enzyme_const, m, enzyme_const, n,
                            enzyme_const, A, enzyme_dup, C, dC, enzyme_const,
                            (int)LD);
        else
          __enzyme_fwddiff((void *)w_lacpy, enzyme_const, handle, enzyme_const,
                           uplo, enzyme_const, m, enzyme_const, n, enzyme_const,
                           A, enzyme_dup, C, dC, enzyme_const, (int)LD);
        int expect_calls = uplo == 2 ? 1 : (uplo == 0 ? (m < n ? m : n) : n);
        if (geam_calls != expect_calls) {
          fprintf(stderr, "FAIL lacpy geam_calls=%d want %d (uplo=%d %dx%d)\n",
                  geam_calls, expect_calls, uplo, m, n);
          abort();
        }
        for (int i = 0; i < LEN; i++) {
          int in = in_part(uplo, m, n, i % LD, i / LD);
          double want = in ? 0.0 : 100.0 + i;
          if (!(dC[i] == want)) {
            fprintf(stderr, "FAIL lacpy rev=%d uplo=%d %dx%d idx=%d got %g\n",
                    rev, uplo, m, n, i, dC[i]);
            abort();
          }
        }
      }
    }

  // 3. Fortran cublas_dgemm forward & reverse with beta == 0 (uses cublas_dgeam,
  // never host memset).
  {
    int m = 4, n = 5, k = 3;
    double be = 0.0;
    for (int rev = 0; rev < 2; rev++) {
      memset(C, 0, sizeof(C));
      for (int i = 0; i < LEN; i++)
        dC[i] = in_part(2, m, n, i % LD, i / LD) ? (i % 2 ? NAN : INFINITY)
                                                 : 100.0 + i;
      geam_calls = 0;
      if (rev)
        __enzyme_autodiff((void *)w_cublas_f_gemm, enzyme_const, handle,
                          enzyme_const, m, enzyme_const, n, enzyme_const, k,
                          enzyme_const, &al, enzyme_const, A, enzyme_const, B,
                          enzyme_const, &be, enzyme_dup, C, dC, enzyme_const,
                          (int)LD);
      else
        __enzyme_fwddiff((void *)w_cublas_f_gemm, enzyme_const, handle,
                         enzyme_const, m, enzyme_const, n, enzyme_const, k,
                         enzyme_const, &al, enzyme_const, A, enzyme_const, B,
                         enzyme_const, &be, enzyme_dup, C, dC, enzyme_const,
                         (int)LD);
      if (geam_calls != 1) {
        fprintf(stderr, "FAIL cublas_dgemm rev=%d geam_calls=%d\n", rev,
                geam_calls);
        abort();
      }
      for (int i = 0; i < LEN; i++) {
        int in = in_part(2, m, n, i % LD, i / LD);
        double want = in ? 0.0 : 100.0 + i;
        if (!(dC[i] == want)) {
          fprintf(stderr, "FAIL cublas_dgemm rev=%d idx=%d got %g\n", rev, i,
                  dC[i]);
          abort();
        }
      }
    }
  }
  return 0;
}
