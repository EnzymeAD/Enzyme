// RUN: if [ %llvmver -ge 12 ]; then %clang -O1 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O3 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme -mllvm -enzyme-inline=1 | %lli - ; fi

#define ENZ_HEADERS 1
#include "../test_utils.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

extern int enzyme_dup, enzyme_const;
extern void *__enzyme_augmentfwd(void *, ...);
extern void __enzyme_fwdsplit(void *, ...);
extern void __enzyme_fwddiff(void *, ...);

static int is_lower(char c) { return c == 'L' || c == 'l'; }
static int is_left(char c) { return c == 'L' || c == 'l'; }
static int is_nt(char c) { return c == 'N' || c == 'n'; }
static int is_unit(char c) { return c == 'U' || c == 'u'; }

static void ref_trmm(int left, int lo, int tr, int unit, int m, int n,
                     double alpha, const double *A, int lda, double *B,
                     int ldb) {
  int k = left ? m : n;
  double *out = (double *)calloc((size_t)m * (size_t)n, sizeof(double));
  for (int i = 0; i < m; i++) {
    for (int j = 0; j < n; j++) {
      double s = 0.0;
      for (int p = 0; p < k; p++) {
        int r = left ? i : p;
        int c = left ? p : j;
        int ar = tr ? c : r;
        int ac = tr ? r : c;
        double a = 0.0;
        if (ar == ac)
          a = unit ? 1.0 : A[ar + ac * lda];
        else if (lo ? (ar > ac) : (ar < ac))
          a = A[ar + ac * lda];
        double b = left ? B[p + j * ldb] : B[i + p * ldb];
        s += a * b;
      }
      out[i + j * m] = alpha * s;
    }
  }
  for (int j = 0; j < n; j++)
    for (int i = 0; i < m; i++)
      B[i + j * ldb] = out[i + j * m];
  free(out);
}

static void ref_trsm(int left, int lo, int tr, int unit, int m, int n,
                     double alpha, const double *A, int lda, double *B,
                     int ldb) {
  int k = left ? m : n;
  int eff_lo = tr ? !lo : lo;
  for (int j = 0; j < n; j++)
    for (int i = 0; i < m; i++)
      B[i + j * ldb] *= alpha;
  if (left) {
    for (int j = 0; j < n; j++) {
      for (int step = 0; step < k; step++) {
        int i = eff_lo ? step : (k - 1 - step);
        double s = B[i + j * ldb];
        for (int p = 0; p < step; p++) {
          int q = eff_lo ? p : (k - 1 - p);
          double a = tr ? A[q + i * lda] : A[i + q * lda];
          s -= a * B[q + j * ldb];
        }
        if (!unit)
          s /= A[i + i * lda];
        B[i + j * ldb] = s;
      }
    }
  } else {
    for (int i = 0; i < m; i++) {
      for (int step = 0; step < k; step++) {
        int j = eff_lo ? (k - 1 - step) : step;
        double s = B[i + j * ldb];
        for (int p = 0; p < step; p++) {
          int q = eff_lo ? (k - 1 - p) : p;
          double a = tr ? A[j + q * lda] : A[q + j * lda];
          s -= B[i + q * ldb] * a;
        }
        if (!unit)
          s /= A[j + j * lda];
        B[i + j * ldb] = s;
      }
    }
  }
}

__attribute__((noinline)) void
dtrmm_(const char *s, const char *u, const char *t, const char *d, const int *m,
       const int *n, const double *a, const double *A, const int *lda,
       double *B, const int *ldb, int l1, int l2, int l3, int l4) {
  (void)l1;
  (void)l2;
  (void)l3;
  (void)l4;
  ref_trmm(is_left(*s), is_lower(*u), !is_nt(*t), is_unit(*d), *m, *n, *a, A,
           *lda, B, *ldb);
}

__attribute__((noinline)) void
dtrsm_(const char *s, const char *u, const char *t, const char *d, const int *m,
       const int *n, const double *a, const double *A, const int *lda,
       double *B, const int *ldb, int l1, int l2, int l3, int l4) {
  (void)l1;
  (void)l2;
  (void)l3;
  (void)l4;
  ref_trsm(is_left(*s), is_lower(*u), !is_nt(*t), is_unit(*d), *m, *n, *a, A,
           *lda, B, *ldb);
}

__attribute__((noinline)) void daxpy_(const int *n, const double *a,
                                      const double *x, const int *ix, double *y,
                                      const int *iy) {
  for (int i = 0; i < *n; i++)
    y[i * (*iy)] += (*a) * x[i * (*ix)];
}

__attribute__((noinline)) void dcopy_(const int *n, const double *x,
                                      const int *ix, double *y,
                                      const int *iy) {
  for (int i = 0; i < *n; i++)
    y[i * (*iy)] = x[i * (*ix)];
}

__attribute__((noinline)) void dscal_(const int *n, const double *a, double *x,
                                      const int *ix) {
  for (int i = 0; i < *n; i++)
    x[i * (*ix)] *= (*a);
}

enum { M = 3, N = 2, LDA = 4, LDB = 5 };

__attribute__((noinline)) static void f_trsm(double *A, double *B) {
  int m = M, n = N, lda = LDA, ldb = LDB;
  double alpha = 1.25;
  dtrsm_("L", "U", "N", "N", &m, &n, &alpha, A, &lda, B, &ldb, 1, 1, 1, 1);
}

__attribute__((noinline)) static void f_trmm(double *A, double *B) {
  int m = M, n = N, lda = LDA, ldb = LDB;
  double alpha = 1.25;
  dtrmm_("L", "U", "N", "N", &m, &n, &alpha, A, &lda, B, &ldb, 1, 1, 1, 1);
}

static void init(double *A, double *dA, double *B, double *dB) {
  for (int j = 0; j < M; j++)
    for (int i = 0; i < LDA; i++) {
      A[i + j * LDA] = 1.0 + 0.1 * (i + j * M) + (i == j ? 3.0 : 0.0);
      dA[i + j * LDA] = 0.3 + 0.01 * (i + j * M);
    }
  for (int j = 0; j < N; j++)
    for (int i = 0; i < LDB; i++) {
      B[i + j * LDB] = 2.0 - 0.1 * (i + j * M);
      dB[i + j * LDB] = 0.5 + 0.1 * (i + j * M);
    }
}

int main(void) {
  double A[LDA * M], dA[LDA * M], B[LDB * N], dB[LDB * N];
  double B2[LDB * N], dB2[LDB * N];

  // trsm: AfterPrimal must not read freed cache, and must use cached ld for B.
  init(A, dA, B, dB);
  __enzyme_fwddiff((void *)f_trsm, enzyme_dup, A, dA, enzyme_dup, B, dB);
  init(A, dA, B2, dB2);
  void *tape = __enzyme_augmentfwd((void *)f_trsm, enzyme_dup, A, dA,
                                   enzyme_dup, B2, dB2);
  // Clobber B2 after augmentfwd to prove fwdsplit reads the cached copy.
  memset(B2, 0, sizeof(B2));
  __enzyme_fwdsplit((void *)f_trsm, enzyme_dup, A, dA, enzyme_dup, B2, dB2,
                    tape);
  for (int j = 0; j < N; j++)
    for (int i = 0; i < M; i++)
      APPROX_EQ(dB2[i + j * LDB], dB[i + j * LDB], 1e-10);

  // trmm with ldb > m: tangent rule must pass cached leading dimension m.
  init(A, dA, B, dB);
  __enzyme_fwddiff((void *)f_trmm, enzyme_dup, A, dA, enzyme_dup, B, dB);
  init(A, dA, B2, dB2);
  tape = __enzyme_augmentfwd((void *)f_trmm, enzyme_dup, A, dA, enzyme_dup, B2,
                             dB2);
  memset(B2, 0, sizeof(B2));
  __enzyme_fwdsplit((void *)f_trmm, enzyme_dup, A, dA, enzyme_dup, B2, dB2,
                    tape);
  for (int j = 0; j < N; j++)
    for (int i = 0; i < M; i++)
      APPROX_EQ(dB2[i + j * LDB], dB[i + j * LDB], 1e-10);

  return 0;
}
