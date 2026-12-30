// RUN: if [ %llvmver -ge 12 ]; then %clang -O0 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi

#define ENZ_HEADERS 1
#include "../test_utils.h"
#include <math.h>

extern int enzyme_width;
extern void __enzyme_fwddiff(void *, ...);

typedef struct {
  double r, i;
} zc;

static inline int midx(int cm, int r, int c, int ld) {
  return cm ? (r + c * ld) : (r * ld + c);
}

// Interchanges row k of the n columns of A with row ipiv[k], for k from k1 to
// k2, as LAPACK does. es is the number of doubles per element.
static void ref_laswp(int cm, int es, int n, double *A, int lda, int k1, int k2,
                      const int *ipiv, int incx) {
  if (incx == 0)
    return;
  int ix = incx > 0 ? k1 : k1 + (k1 - k2) * incx;
  for (int t = 0; t <= k2 - k1; t++) {
    int i = incx > 0 ? k1 + t : k2 - t;
    int ip = ipiv[ix - 1];
    for (int j = 0; j < n; j++)
      for (int e = 0; e < es; e++) {
        double tmp = A[es * midx(cm, i - 1, j, lda) + e];
        A[es * midx(cm, i - 1, j, lda) + e] =
            A[es * midx(cm, ip - 1, j, lda) + e];
        A[es * midx(cm, ip - 1, j, lda) + e] = tmp;
      }
    ix += incx;
  }
}

__attribute__((noinline)) void dlaswp_(const int *n, double *A, const int *lda,
                                       const int *k1, const int *k2,
                                       const int *ipiv, const int *incx) {
  ref_laswp(1, 1, *n, A, *lda, *k1, *k2, ipiv, *incx);
}
__attribute__((noinline)) void zlaswp_(const int *n, zc *A, const int *lda,
                                       const int *k1, const int *k2,
                                       const int *ipiv, const int *incx) {
  ref_laswp(1, 2, *n, (double *)A, *lda, *k1, *k2, ipiv, *incx);
}
__attribute__((noinline)) void cblas_dlaswp(int lay, int n, double *A, int lda,
                                            int k1, int k2, const int *ipiv,
                                            int incx) {
  ref_laswp(lay == 102, 1, n, A, lda, k1, k2, ipiv, incx);
}

static void w_dlaswp(int n, double *A, int lda, int k1, int k2, const int *ipiv,
                     int incx) {
  dlaswp_(&n, A, &lda, &k1, &k2, ipiv, &incx);
}
static void w_zlaswp(int n, zc *A, int lda, int k1, int k2, const int *ipiv,
                     int incx) {
  zlaswp_(&n, A, &lda, &k1, &k2, ipiv, &incx);
}
static void w_cblas(int lay, int n, double *A, int lda, int k1, int k2,
                    const int *ipiv, int incx) {
  cblas_dlaswp(lay, n, A, lda, k1, k2, ipiv, incx);
}

enum { M = 5, N = 3, LDA = 7, SZ = 2 * LDA * LDA, NP = 16 };

// The row that row k (from k1 to k2) is interchanged with is stored where
// laswp reads it.
static void set_pivots(int *ipiv, int k1, int k2, int incx) {
  int s = incx < 0 ? -incx : incx;
  for (int i = 0; i < NP; i++)
    ipiv[i] = -1000;
  for (int k = k1; k <= k2; k++)
    ipiv[k1 + (k - k1) * s - 1] = 1 + (3 * k + 1) % M;
}

int main(void) {
  const int incs[5] = {1, -1, 2, -2, 0}, k1s[2] = {1, 2}, k2s[2] = {4, 1};
  // mode 0: Fortran, 1: CBLAS column major, 2: CBLAS row major, 3: complex
  for (int mode = 0; mode < 4; mode++)
    for (int ii = 0; ii < 5; ii++)
      for (int ik1 = 0; ik1 < 2; ik1++)
        for (int ik2 = 0; ik2 < 2; ik2++) {
          int cm = (mode != 2), es = (mode == 3) ? 2 : 1;
          int incx = incs[ii], k1 = k1s[ik1], k2 = k2s[ik2];
          int ipiv[NP];
          double A[SZ], dA[SZ], dA2[SZ], A0[SZ], dA0[SZ], dA20[SZ];
          set_pivots(ipiv, k1, k2, incx);
          for (int i = 0; i < SZ; i++) {
            A0[i] = 0.3 * i - 1.7;
            dA0[i] = 1.1 - 0.07 * i * i;
            dA20[i] = 0.5 * i + 0.2;
          }
          memcpy(A, A0, sizeof(A));
          memcpy(dA, dA0, sizeof(dA));
          memcpy(dA2, dA20, sizeof(dA2));
          if (mode == 0)
            __enzyme_fwddiff((void *)w_dlaswp, enzyme_width, 2, enzyme_const, N,
                             enzyme_dup, A, dA, dA2, enzyme_const, LDA,
                             enzyme_const, k1, enzyme_const, k2, enzyme_const,
                             ipiv, enzyme_const, incx);
          else if (mode == 3)
            __enzyme_fwddiff((void *)w_zlaswp, enzyme_const, N, enzyme_dup, A,
                             dA, enzyme_const, LDA, enzyme_const, k1,
                             enzyme_const, k2, enzyme_const, ipiv, enzyme_const,
                             incx);
          else
            __enzyme_fwddiff((void *)w_cblas, enzyme_const, cm ? 102 : 101,
                             enzyme_const, N, enzyme_dup, A, dA, enzyme_const,
                             LDA, enzyme_const, k1, enzyme_const, k2,
                             enzyme_const, ipiv, enzyme_const, incx);
          ref_laswp(cm, es, N, A0, LDA, k1, k2, ipiv, incx);
          ref_laswp(cm, es, N, dA0, LDA, k1, k2, ipiv, incx);
          if (mode == 0)
            ref_laswp(cm, es, N, dA20, LDA, k1, k2, ipiv, incx);
          for (int i = 0; i < SZ; i++) {
            APPROX_EQ(A[i], A0[i], 0.0);
            APPROX_EQ(dA[i], dA0[i], 0.0);
            APPROX_EQ(dA2[i], dA20[i], 0.0);
          }
        }

  printf("ALL PASSED\n");
  return 0;
}
