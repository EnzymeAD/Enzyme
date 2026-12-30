// Unoptimized reference implementations of the BLAS and LAPACK routines that
// the LU routines getrf, getrs and gesv and their derivatives call, for tests.
//
// Including this file defines them for the scalar type LU_T, which is real
// unless LU_COMPLEX is defined, with the routine prefix LU_P (e.g. d or z):
// the Fortran interface (dgemm_, ...) with 32-bit integers and, if LU_CBLAS
// is defined, the same routines taking a CBLAS layout and enums (cblas_dgemm,
// ...). It can be included once per scalar type.

#ifndef ENZYME_TEST_BLAS_LU_REF_H
#define ENZYME_TEST_BLAS_LU_REF_H

#include <assert.h>
#include <complex.h>
#include <math.h>
#include <stdlib.h>

#define LU_CAT2(a, b) a##b
#define LU_CAT(a, b) LU_CAT2(a, b)

// Index of the element (r, c) of a matrix with leading dimension ld, which is
// stored by columns if cm.
static inline int lu_idx(int cm, int r, int c, int ld) {
  return cm ? (r + c * ld) : (r * ld + c);
}
// 0 for 'N', 1 for 'T' and 2 for 'C'.
static inline int lu_trans(char t) {
  return (t == 'N' || t == 'n') ? 0 : ((t == 'T' || t == 't') ? 1 : 2);
}
static inline int lu_is(char c, char upper) {
  return c == upper || c == upper + ('a' - 'A');
}

#endif // ENZYME_TEST_BLAS_LU_REF_H

// lu_<prefix><name>, the reference implementation of a routine, and
// <prefix><name>_, its Fortran interface.
#define LU_R(name) LU_CAT(lu_, LU_CAT(LU_P, name))
#define LU_F(name) LU_CAT(LU_P, LU_CAT(name, _))
#define LU_C(name) LU_CAT(cblas_, LU_CAT(LU_P, name))
#ifdef LU_COMPLEX
#define LU_CONJ(x) conj(x)
#define LU_ABS(x) (fabs(creal(x)) + fabs(cimag(x)))
#else
#define LU_CONJ(x) (x)
#define LU_ABS(x) fabs(x)
#endif

// Element (i, j) of op(A), for the trans of lu_trans.
static LU_T LU_R(op)(int cm, int trans, const LU_T *A, int lda, int i, int j) {
  LU_T v = trans ? A[lu_idx(cm, j, i, lda)] : A[lu_idx(cm, i, j, lda)];
  return trans == 2 ? LU_CONJ(v) : v;
}
// Element (i, j) of op(T), where T is the lower or the upper triangle of A,
// with ones on its diagonal if unit.
static LU_T LU_R(tri)(int cm, int lower, int trans, int unit, const LU_T *A,
                      int lda, int i, int j) {
  int r = trans ? j : i, c = trans ? i : j;
  if (r == c && unit)
    return 1;
  if (lower ? (r < c) : (r > c))
    return 0;
  return LU_R(op)(cm, trans, A, lda, i, j);
}

// y = alpha op(A) x + beta y
static void LU_R(gemv)(int cm, int trans, int m, int n, LU_T alpha,
                       const LU_T *A, int lda, const LU_T *x, int incx,
                       LU_T beta, LU_T *y, int incy) {
  int rows = trans ? n : m, cols = trans ? m : n;
  for (int i = 0; i < rows; i++) {
    LU_T s = 0;
    for (int j = 0; j < cols; j++)
      s += LU_R(op)(cm, trans, A, lda, i, j) * x[j * incx];
    LU_T *yi = &y[i * incy];
    *yi = alpha * s + (beta == 0 ? 0 : beta * *yi);
  }
}

#ifndef LU_COMPLEX
// A += alpha x y^T
static void LU_R(ger)(int cm, int m, int n, LU_T alpha, const LU_T *x, int incx,
                      const LU_T *y, int incy, LU_T *A, int lda) {
  for (int j = 0; j < n; j++)
    for (int i = 0; i < m; i++)
      A[lu_idx(cm, i, j, lda)] += alpha * x[i * incx] * y[j * incy];
}
#endif

// C = alpha op(A) op(B) + beta C
static void LU_R(gemm)(int cm, int ta, int tb, int m, int n, int k, LU_T alpha,
                       const LU_T *A, int lda, const LU_T *B, int ldb,
                       LU_T beta, LU_T *C, int ldc) {
  for (int j = 0; j < n; j++)
    for (int i = 0; i < m; i++) {
      LU_T s = 0;
      for (int p = 0; p < k; p++)
        s += LU_R(op)(cm, ta, A, lda, i, p) * LU_R(op)(cm, tb, B, ldb, p, j);
      LU_T *c = &C[lu_idx(cm, i, j, ldc)];
      *c = alpha * s + (beta == 0 ? 0 : beta * *c);
    }
}

// B = alpha op(T) B, or alpha B op(T) unless left
static void LU_R(trmm)(int cm, int left, int lower, int trans, int unit, int m,
                       int n, LU_T alpha, const LU_T *A, int lda, LU_T *B,
                       int ldb) {
  LU_T *X = (LU_T *)malloc(sizeof(LU_T) * (m * n + 1));
  for (int j = 0; j < n; j++)
    for (int i = 0; i < m; i++)
      X[i + j * m] = B[lu_idx(cm, i, j, ldb)];
  for (int j = 0; j < n; j++)
    for (int i = 0; i < m; i++) {
      LU_T s = 0;
      if (left)
        for (int p = 0; p < m; p++)
          s += LU_R(tri)(cm, lower, trans, unit, A, lda, i, p) * X[p + j * m];
      else
        for (int p = 0; p < n; p++)
          s += X[i + p * m] * LU_R(tri)(cm, lower, trans, unit, A, lda, p, j);
      B[lu_idx(cm, i, j, ldb)] = alpha * s;
    }
  free(X);
}

// B = alpha op(T)^-1 B, or alpha B op(T)^-1 unless left
static void LU_R(trsm)(int cm, int left, int lower, int trans, int unit, int m,
                       int n, LU_T alpha, const LU_T *A, int lda, LU_T *B,
                       int ldb) {
  // Whether op(T) is lower triangular.
  int oplo = lower != (trans != 0);
  for (int j0 = 0; j0 < n; j0++)
    for (int i0 = 0; i0 < m; i0++) {
      // The entries that an entry depends on are solved for before it.
      int i = (left && !oplo) ? m - 1 - i0 : i0;
      int j = (!left && oplo) ? n - 1 - j0 : j0;
      LU_T s = alpha * B[lu_idx(cm, i, j, ldb)];
      if (left)
        for (int p = oplo ? 0 : i + 1; p < (oplo ? i : m); p++)
          s -= LU_R(tri)(cm, lower, trans, unit, A, lda, i, p) *
               B[lu_idx(cm, p, j, ldb)];
      else
        for (int p = oplo ? j + 1 : 0; p < (oplo ? n : j); p++)
          s -= B[lu_idx(cm, i, p, ldb)] *
               LU_R(tri)(cm, lower, trans, unit, A, lda, p, j);
      int d = left ? i : j;
      B[lu_idx(cm, i, j, ldb)] =
          s / LU_R(tri)(cm, lower, trans, unit, A, lda, d, d);
    }
}

// Interchanges row k of the n columns of A with row ipiv[k], for k from k1 to
// k2, and in the opposite order if incx is negative.
static void LU_R(laswp)(int cm, int n, LU_T *A, int lda, int k1, int k2,
                        const int *ipiv, int incx) {
  if (incx == 0)
    return;
  int ix = incx > 0 ? k1 : k1 + (k1 - k2) * incx;
  for (int t = 0; t <= k2 - k1; t++) {
    int i = incx > 0 ? k1 + t : k2 - t;
    int ip = ipiv[ix - 1];
    for (int j = 0; j < n; j++) {
      LU_T tmp = A[lu_idx(cm, i - 1, j, lda)];
      A[lu_idx(cm, i - 1, j, lda)] = A[lu_idx(cm, ip - 1, j, lda)];
      A[lu_idx(cm, ip - 1, j, lda)] = tmp;
    }
    ix += incx;
  }
}

// LU factorization with partial pivoting of the m x n matrix A.
static void LU_R(getrf)(int cm, int m, int n, LU_T *A, int lda, int *ipiv,
                        int *info) {
  *info = 0;
  for (int j = 0; j < (m < n ? m : n); j++) {
    int p = j;
    for (int i = j + 1; i < m; i++)
      if (LU_ABS(A[lu_idx(cm, i, j, lda)]) > LU_ABS(A[lu_idx(cm, p, j, lda)]))
        p = i;
    ipiv[j] = p + 1;
    LU_R(laswp)(cm, n, A, lda, j + 1, j + 1, ipiv, 1);
    LU_T piv = A[lu_idx(cm, j, j, lda)];
    if (piv == 0) {
      if (*info == 0)
        *info = j + 1;
      continue;
    }
    for (int i = j + 1; i < m; i++) {
      LU_T l = A[lu_idx(cm, i, j, lda)] / piv;
      A[lu_idx(cm, i, j, lda)] = l;
      for (int c = j + 1; c < n; c++)
        A[lu_idx(cm, i, c, lda)] -= l * A[lu_idx(cm, j, c, lda)];
    }
  }
}

// Solves op(A) X = B given the LU factorization of A.
static void LU_R(getrs)(int cm, int trans, int n, int nrhs, const LU_T *A,
                        int lda, const int *ipiv, LU_T *B, int ldb, int *info) {
  *info = 0;
  if (trans == 0) {
    LU_R(laswp)(cm, nrhs, B, ldb, 1, n, ipiv, 1);
    LU_R(trsm)(cm, 1, 1, 0, 1, n, nrhs, 1, A, lda, B, ldb);
    LU_R(trsm)(cm, 1, 0, 0, 0, n, nrhs, 1, A, lda, B, ldb);
  } else {
    LU_R(trsm)(cm, 1, 0, trans, 0, n, nrhs, 1, A, lda, B, ldb);
    LU_R(trsm)(cm, 1, 1, trans, 1, n, nrhs, 1, A, lda, B, ldb);
    LU_R(laswp)(cm, nrhs, B, ldb, 1, n, ipiv, -1);
  }
}

// Factors A as P A = L U and, if info == 0, solves A X = B.
static void LU_R(gesv)(int cm, int n, int nrhs, LU_T *A, int lda, int *ipiv,
                       LU_T *B, int ldb, int *info) {
  LU_R(getrf)(cm, n, n, A, lda, ipiv, info);
  if (*info == 0)
    LU_R(getrs)(cm, 0, n, nrhs, A, lda, ipiv, B, ldb, info);
}

__attribute__((noinline)) void LU_F(gemv)(const char *trans, const int *m,
                                          const int *n, const LU_T *alpha,
                                          const LU_T *A, const int *lda,
                                          const LU_T *x, const int *incx,
                                          const LU_T *beta, LU_T *y,
                                          const int *incy) {
  LU_R(gemv)(1, lu_trans(*trans), *m, *n, *alpha, A, *lda, x, *incx, *beta, y,
             *incy);
}
#ifndef LU_COMPLEX
__attribute__((noinline)) void LU_F(ger)(const int *m, const int *n,
                                         const LU_T *alpha, const LU_T *x,
                                         const int *incx, const LU_T *y,
                                         const int *incy, LU_T *A,
                                         const int *lda) {
  LU_R(ger)(1, *m, *n, *alpha, x, *incx, y, *incy, A, *lda);
}
#endif
__attribute__((noinline)) void LU_F(gemm)(const char *ta, const char *tb,
                                          const int *m, const int *n,
                                          const int *k, const LU_T *alpha,
                                          const LU_T *A, const int *lda,
                                          const LU_T *B, const int *ldb,
                                          const LU_T *beta, LU_T *C,
                                          const int *ldc) {
  LU_R(gemm)(1, lu_trans(*ta), lu_trans(*tb), *m, *n, *k, *alpha, A, *lda, B,
             *ldb, *beta, C, *ldc);
}
__attribute__((noinline)) void LU_F(trmm)(const char *side, const char *uplo,
                                          const char *trans, const char *diag,
                                          const int *m, const int *n,
                                          const LU_T *alpha, const LU_T *A,
                                          const int *lda, LU_T *B,
                                          const int *ldb) {
  LU_R(trmm)(1, lu_is(*side, 'L'), lu_is(*uplo, 'L'), lu_trans(*trans),
             lu_is(*diag, 'U'), *m, *n, *alpha, A, *lda, B, *ldb);
}
__attribute__((noinline)) void LU_F(trsm)(const char *side, const char *uplo,
                                          const char *trans, const char *diag,
                                          const int *m, const int *n,
                                          const LU_T *alpha, const LU_T *A,
                                          const int *lda, LU_T *B,
                                          const int *ldb) {
  LU_R(trsm)(1, lu_is(*side, 'L'), lu_is(*uplo, 'L'), lu_trans(*trans),
             lu_is(*diag, 'U'), *m, *n, *alpha, A, *lda, B, *ldb);
}
// The vector routines are only called with unit increments.
__attribute__((noinline)) void LU_F(trmv)(const char *uplo, const char *trans,
                                          const char *diag, const int *n,
                                          const LU_T *A, const int *lda,
                                          LU_T *x, const int *incx) {
  assert(*incx == 1);
  LU_R(trmm)(1, 1, lu_is(*uplo, 'L'), lu_trans(*trans), lu_is(*diag, 'U'), *n,
             1, 1, A, *lda, x, *n > 1 ? *n : 1);
}
__attribute__((noinline)) void LU_F(trsv)(const char *uplo, const char *trans,
                                          const char *diag, const int *n,
                                          const LU_T *A, const int *lda,
                                          LU_T *x, const int *incx) {
  assert(*incx == 1);
  LU_R(trsm)(1, 1, lu_is(*uplo, 'L'), lu_trans(*trans), lu_is(*diag, 'U'), *n,
             1, 1, A, *lda, x, *n > 1 ? *n : 1);
}
__attribute__((noinline)) void LU_F(copy)(const int *n, const LU_T *x,
                                          const int *incx, LU_T *y,
                                          const int *incy) {
  assert(*incx == 1 && *incy == 1);
  for (int i = 0; i < *n; i++)
    y[i] = x[i];
}
__attribute__((noinline)) void LU_F(axpy)(const int *n, const LU_T *alpha,
                                          const LU_T *x, const int *incx,
                                          LU_T *y, const int *incy) {
  assert(*incx == 1 && *incy == 1);
  for (int i = 0; i < *n; i++)
    y[i] += *alpha * x[i];
}
__attribute__((noinline)) void LU_F(scal)(const int *n, const LU_T *alpha,
                                          LU_T *x, const int *incx) {
  assert(*incx == 1);
  for (int i = 0; i < *n; i++)
    x[i] *= *alpha;
}
__attribute__((noinline)) void LU_F(laswp)(const int *n, LU_T *A,
                                           const int *lda, const int *k1,
                                           const int *k2, const int *ipiv,
                                           const int *incx) {
  LU_R(laswp)(1, *n, A, *lda, *k1, *k2, ipiv, *incx);
}
__attribute__((noinline)) void LU_F(getrf)(const int *m, const int *n, LU_T *A,
                                           const int *lda, int *ipiv,
                                           int *info) {
  LU_R(getrf)(1, *m, *n, A, *lda, ipiv, info);
}
__attribute__((noinline)) void LU_F(getrs)(const char *trans, const int *n,
                                           const int *nrhs, const LU_T *A,
                                           const int *lda, const int *ipiv,
                                           LU_T *B, const int *ldb, int *info) {
  LU_R(getrs)(1, lu_trans(*trans), *n, *nrhs, A, *lda, ipiv, B, *ldb, info);
}
__attribute__((noinline)) void LU_F(gesv)(const int *n, const int *nrhs,
                                          LU_T *A, const int *lda, int *ipiv,
                                          LU_T *B, const int *ldb, int *info) {
  LU_R(gesv)(1, *n, *nrhs, A, *lda, ipiv, B, *ldb, info);
}

#ifdef LU_CBLAS
__attribute__((noinline)) void LU_C(gemv)(int lay, int trans, int m, int n,
                                          LU_T alpha, const LU_T *A, int lda,
                                          const LU_T *x, int incx, LU_T beta,
                                          LU_T *y, int incy) {
  LU_R(gemv)(lay == 102, trans - 111, m, n, alpha, A, lda, x, incx, beta, y,
             incy);
}
#ifndef LU_COMPLEX
__attribute__((noinline)) void LU_C(ger)(int lay, int m, int n, LU_T alpha,
                                         const LU_T *x, int incx, const LU_T *y,
                                         int incy, LU_T *A, int lda) {
  LU_R(ger)(lay == 102, m, n, alpha, x, incx, y, incy, A, lda);
}
#endif
__attribute__((noinline)) void LU_C(gemm)(int lay, int ta, int tb, int m, int n,
                                          int k, LU_T alpha, const LU_T *A,
                                          int lda, const LU_T *B, int ldb,
                                          LU_T beta, LU_T *C, int ldc) {
  LU_R(gemm)(lay == 102, ta - 111, tb - 111, m, n, k, alpha, A, lda, B, ldb,
             beta, C, ldc);
}
__attribute__((noinline)) void LU_C(trmm)(int lay, int side, int uplo,
                                          int trans, int diag, int m, int n,
                                          LU_T alpha, const LU_T *A, int lda,
                                          LU_T *B, int ldb) {
  LU_R(trmm)(lay == 102, side == 141, uplo == 122, trans - 111, diag == 132, m,
             n, alpha, A, lda, B, ldb);
}
__attribute__((noinline)) void LU_C(trsm)(int lay, int side, int uplo,
                                          int trans, int diag, int m, int n,
                                          LU_T alpha, const LU_T *A, int lda,
                                          LU_T *B, int ldb) {
  LU_R(trsm)(lay == 102, side == 141, uplo == 122, trans - 111, diag == 132, m,
             n, alpha, A, lda, B, ldb);
}
__attribute__((noinline)) void LU_C(laswp)(int lay, int n, LU_T *A, int lda,
                                           int k1, int k2, const int *ipiv,
                                           int incx) {
  LU_R(laswp)(lay == 102, n, A, lda, k1, k2, ipiv, incx);
}
__attribute__((noinline)) void LU_C(getrf)(int lay, int m, int n, LU_T *A,
                                           int lda, int *ipiv, int *info) {
  LU_R(getrf)(lay == 102, m, n, A, lda, ipiv, info);
}
__attribute__((noinline)) void LU_C(getrs)(int lay, int trans, int n, int nrhs,
                                           const LU_T *A, int lda,
                                           const int *ipiv, LU_T *B, int ldb,
                                           int *info) {
  LU_R(getrs)(lay == 102, trans - 111, n, nrhs, A, lda, ipiv, B, ldb, info);
}
__attribute__((noinline)) void LU_C(gesv)(int lay, int n, int nrhs, LU_T *A,
                                          int lda, int *ipiv, LU_T *B, int ldb,
                                          int *info) {
  LU_R(gesv)(lay == 102, n, nrhs, A, lda, ipiv, B, ldb, info);
}
#endif

#undef LU_R
#undef LU_F
#undef LU_C
#undef LU_CONJ
#undef LU_ABS
