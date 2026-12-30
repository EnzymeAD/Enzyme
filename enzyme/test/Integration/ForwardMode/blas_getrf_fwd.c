// RUN: if [ %llvmver -ge 12 ]; then %clang -O0 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi

#define ENZ_HEADERS 1
#include "../test_utils.h"

#define LU_CBLAS
#define LU_T double
#define LU_P d
#include "../blas_lu_ref.h"
#undef LU_CBLAS
#undef LU_T
#undef LU_P
#define LU_COMPLEX
#define LU_T double _Complex
#define LU_P z
#include "../blas_lu_ref.h"

extern void __enzyme_fwddiff(void *, ...);

// LU factorization in place, P A = L U.
static void factor_d(int m, int n, double *A, int lda, int *ipiv, int *info) {
  dgetrf_(&m, &n, A, &lda, ipiv, info);
}
static void factor_z(int m, int n, double _Complex *A, int lda, int *ipiv,
                     int *info) {
  zgetrf_(&m, &n, A, &lda, ipiv, info);
}
static void factor_cblas(int layout, int m, int n, double *A, int lda,
                         int *ipiv, int *info) {
  cblas_dgetrf(layout, m, n, A, lda, ipiv, info);
}

enum { MAXDIM = 150, LD = MAXDIM + 2, SZ = 2 * LD * LD };

// The factorization that is not differentiated. Matrices are arrays of
// doubles, of which a complex element takes two.
static int ref_factor(int mode, int m, int n, double *A, int ld, int *ipiv) {
  int info;
  if (mode == 3)
    lu_zgetrf(1, m, n, (double _Complex *)A, ld, ipiv, &info);
  else
    lu_dgetrf(mode != 2, m, n, A, ld, ipiv, &info);
  return info;
}

static double rnd(unsigned *seed) {
  *seed = *seed * 1103515245u + 12345u;
  return (double)((*seed >> 8) & 0xffff) / 32768.0 - 1.0;
}

static double M[SZ], A[SZ], dA[SZ], Ap[SZ], Am[SZ], A0[SZ];

// The tangents of the factors are compared with central differences.
// mode 0: Fortran, 1: CBLAS column major, 2: CBLAS row major, 3: complex
// The leading dimension of the matrix is the smallest one if tight. If
// singular, the last row of the matrix is half its first one, which makes the
// last pivot zero.
static void check(int mode, int m, int n, int tight, int singular) {
  const double h = 2e-7;
  unsigned seed = 41 + 7 * m + n + mode;
  int cm = mode != 2, es = mode == 3 ? 2 : 1, k = m < n ? m : n;
  int minld = (cm ? m : n) > 1 ? (cm ? m : n) : 1, ld = tight ? minld : LD;
  int ipiv[MAXDIM], ipiv0[MAXDIM], ipivp[MAXDIM], ipivm[MAXDIM];
  for (int i = 0; i < SZ; i++) {
    A[i] = 0.5 * rnd(&seed);
    dA[i] = rnd(&seed);
  }
  // A large entry per column, off the diagonal, makes the matrix well
  // conditioned and its rows be interchanged.
  for (int j = 0; j < k; j++)
    A[es * lu_idx(cm, (j + 2) % m, j, ld)] += 3.0;
  if (singular)
    for (int j = 0; j < n; j++)
      for (int e = 0; e < es; e++)
        A[es * lu_idx(cm, m - 1, j, ld) + e] =
            0.5 * A[es * lu_idx(cm, 0, j, ld) + e];
  for (int i = 0; i < SZ; i++) {
    M[i] = A0[i] = A[i];
    Ap[i] = A[i] + h * dA[i];
    Am[i] = A[i] - h * dA[i];
  }
  TEST_EQ(ref_factor(mode, m, n, A0, ld, ipiv0), singular ? k : 0);
  TEST_EQ(ref_factor(mode, m, n, Ap, ld, ipivp), 0);
  TEST_EQ(ref_factor(mode, m, n, Am, ld, ipivm), 0);

  int info = -1;
  if (mode == 0)
    __enzyme_fwddiff((void *)factor_d, enzyme_const, m, enzyme_const, n,
                     enzyme_dup, A, dA, enzyme_const, ld, enzyme_const, ipiv,
                     enzyme_const, &info);
  else if (mode == 3)
    __enzyme_fwddiff((void *)factor_z, enzyme_const, m, enzyme_const, n,
                     enzyme_dup, A, dA, enzyme_const, ld, enzyme_const, ipiv,
                     enzyme_const, &info);
  else
    __enzyme_fwddiff((void *)factor_cblas, enzyme_const, cm ? 102 : 101,
                     enzyme_const, m, enzyme_const, n, enzyme_dup, A, dA,
                     enzyme_const, ld, enzyme_const, ipiv, enzyme_const, &info);

  TEST_EQ(info, singular ? k : 0);
  for (int j = 0; j < k; j++) {
    TEST_EQ(ipiv[j], ipiv0[j]);
    TEST_EQ(ipivp[j], ipiv0[j]);
    TEST_EQ(ipivm[j], ipiv0[j]);
  }
  for (int i = 0; i < SZ; i++) {
    double fd = (Ap[i] - Am[i]) / (2 * h);
    TEST_EQ(isfinite(A[i]), 1);
    TEST_EQ(isfinite(dA[i]), 1);
    APPROX_EQ(A[i], A0[i], 1e-12 * (1.0 + __builtin_fabs(A0[i])));
    APPROX_EQ(dA[i], fd, 1e-6 * (1.0 + __builtin_fabs(fd)));
  }

  // The tangent of the factors of a matrix whose tangent is zero is zero,
  // even if the matrix is singular.
  if (mode != 0)
    return;
  for (int i = 0; i < SZ; i++) {
    A[i] = M[i];
    dA[i] = 0.0;
  }
  __enzyme_fwddiff((void *)factor_d, enzyme_const, m, enzyme_const, n,
                   enzyme_dup, A, dA, enzyme_const, ld, enzyme_const, ipiv,
                   enzyme_const, &info);
  for (int i = 0; i < SZ; i++) {
    TEST_EQ(isfinite(A[i]), 1);
    APPROX_EQ(A[i], A0[i], 1e-12);
    TEST_EQ(dA[i] == 0.0, 1);
  }
}

// Scaling a complex matrix and its tangent by a power of two leaves L and dL
// unchanged and scales U and dU by the same factor, even when |pivot|^2
// overflows or underflows double.
static void check_complex_scale(void) {
  enum { N = 4, L = 6, ZSZ = 2 * L * L };
  unsigned seed = 97;
  double baseA[ZSZ], baseDA[ZSZ], A1[ZSZ], dA1[ZSZ], As[ZSZ], dAs[ZSZ];
  int ipiv1[N], ipivs[N], info = -1;
  for (int i = 0; i < ZSZ; i++) {
    baseA[i] = 0.5 * rnd(&seed);
    baseDA[i] = rnd(&seed);
  }
  for (int j = 0; j < N; j++)
    baseA[2 * lu_idx(1, (j + 2) % N, j, L)] += 3.0;
  memcpy(A1, baseA, sizeof(A1));
  memcpy(dA1, baseDA, sizeof(dA1));
  __enzyme_fwddiff((void *)factor_z, enzyme_const, N, enzyme_const, N,
                   enzyme_dup, A1, dA1, enzyme_const, L, enzyme_const, ipiv1,
                   enzyme_const, &info);
  TEST_EQ(info, 0);

  const double scales[2] = {ldexp(1.0, 600), ldexp(1.0, -600)};
  for (int si = 0; si < 2; si++) {
    double sc = scales[si];
    for (int i = 0; i < ZSZ; i++) {
      As[i] = baseA[i] * sc;
      dAs[i] = baseDA[i] * sc;
    }
    __enzyme_fwddiff((void *)factor_z, enzyme_const, N, enzyme_const, N,
                     enzyme_dup, As, dAs, enzyme_const, L, enzyme_const, ipivs,
                     enzyme_const, &info);
    TEST_EQ(info, 0);
    for (int j = 0; j < N; j++) {
      TEST_EQ(ipivs[j], ipiv1[j]);
      for (int i = 0; i < N; i++) {
        double f = i > j ? 1.0 : sc;
        for (int e = 0; e < 2; e++) {
          int idx = 2 * lu_idx(1, i, j, L) + e;
          TEST_EQ(isfinite(dAs[idx]), 1);
          APPROX_EQ(dAs[idx] / f, dA1[idx], 1e-12);
        }
      }
    }
  }
}

int main(void) {
  // Empty, square, tall and wide matrices. The derivative is computed 64
  // columns at a time: the larger ones take a block of 64 columns, or two,
  // and then none or one of 1, 6 or 12.
  const int dims[][2] = {{0, 3},     {3, 0},     {1, 1},    {2, 2},    {5, 5},
                         {7, 4},     {4, 7},     {33, 33},  {64, 64},  {65, 65},
                         {128, 128}, {129, 129}, {100, 70}, {70, 100}, {150, 140}};
  const int ndims = sizeof(dims) / sizeof(dims[0]);
  for (int mode = 0; mode < 4; mode++)
    for (int tight = 0; tight < 2; tight++)
      for (int d = 0; d < ndims; d++)
        check(mode, dims[d][0], dims[d][1], tight, /*singular=*/0);

  // The derivative is finite if the last pivot is zero, which it only is for
  // a matrix with no more rows than columns.
  for (int mode = 0; mode < 4; mode++)
    for (int d = 0; d < ndims; d++)
      if (1 < dims[d][0] && dims[d][0] <= dims[d][1])
        check(mode, dims[d][0], dims[d][1], /*tight=*/d % 2, /*singular=*/1);

  check_complex_scale();

  printf("ALL PASSED\n");
  return 0;
}
