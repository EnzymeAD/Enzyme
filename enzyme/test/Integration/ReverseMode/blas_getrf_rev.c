// RUN: if [ %llvmver -ge 12 ]; then %clang -O0 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi

#define ENZ_HEADERS 1
#include "../test_utils.h"

#define LU_CBLAS
#define LU_T double
#define LU_P d
#include "../blas_lu_ref.h"

extern void __enzyme_autodiff(void *, ...);

enum { MAXDIM = 150, LD = MAXDIM + 2, SZ = LD * LD };

// LU factorization in place, P A = L U.
static void factor(int *m, int *n, double *A, int *lda, int *ipiv, int *info) {
  dgetrf_(m, n, A, lda, ipiv, info);
}
static void factor_cblas(int layout, int m, int n, double *A, int lda,
                         int *ipiv, int *info) {
  cblas_dgetrf(layout, m, n, A, lda, ipiv, info);
}
// The factors are copied to F, and then overwritten along with all the other
// arguments, so that the reverse pass has to use copies of them.
static void copy_and_clobber(int *m, int *n, double *A, int *lda, int *ipiv,
                             double *F) {
  for (int i = 0; i < SZ; i++) {
    F[i] = A[i];
    A[i] = 1.0;
  }
  for (int i = 0; i < MAXDIM; i++)
    ipiv[i] = 1;
  *m = *n = *lda = 1;
}
static void factor_overwrite(int *m, int *n, double *A, int *lda, int *ipiv,
                             int *info, double *F) {
  factor(m, n, A, lda, ipiv, info);
  copy_and_clobber(m, n, A, lda, ipiv, F);
}
// The same with the factorization in a function of its own, so that the copies
// are passed from the forward pass of that function to its reverse pass.
__attribute__((noinline)) static void factor_inner(int *m, int *n, double *A,
                                                   int *lda, int *ipiv,
                                                   int *info) {
  factor(m, n, A, lda, ipiv, info);
}
static void factor_split(int *m, int *n, double *A, int *lda, int *ipiv,
                         int *info, double *F) {
  factor_inner(m, n, A, lda, ipiv, info);
  copy_and_clobber(m, n, A, lda, ipiv, F);
}
// The same through the CBLAS interface, which takes the scalars by value.
static void factor_cblas_overwrite(int layout, int m, int n, double *A, int lda,
                                   int *ipiv, int *info, double *F) {
  cblas_dgetrf(layout, m, n, A, lda, ipiv, info);
  copy_and_clobber(&m, &n, A, &lda, ipiv, F);
}

static double rnd(unsigned *seed) {
  *seed = *seed * 1103515245u + 12345u;
  return (double)((*seed >> 8) & 0xffff) / 32768.0 - 1.0;
}

static double A[SZ], A0[SZ], dA[SZ], F[SZ], dF[SZ], w[SZ], V[SZ], At[SZ];

// The weighted sum, with weights w, of the entries of the factors of the
// matrix A0 + t V, stored by columns if cm.
static double objective(int cm, int m, int n, int ld, double t) {
  int ipiv[MAXDIM], info;
  double res = 0.0;
  for (int i = 0; i < SZ; i++)
    At[i] = A0[i] + t * V[i];
  lu_dgetrf(cm, m, n, At, ld, ipiv, &info);
  for (int i = 0; i < SZ; i++)
    res += w[i] * At[i];
  return res;
}

// The adjoint of the matrix, for the adjoint w of its factors, is compared
// with central differences of the objective along random directions and, for
// small matrices, along the entries.
// mode 0: Fortran, 1: CBLAS column major, 2: CBLAS row major,
// 3: Fortran with overwritten arguments,
// 4: Fortran with arguments overwritten by the caller,
// 5: CBLAS column major with overwritten arguments
// The leading dimension of the matrix is the smallest one if tight. If
// singular, the last row of the matrix is half its first one, which makes the
// last pivot zero.
static void check(int mode, int m, int n, int tight, int singular) {
  const double h = 2e-7;
  unsigned seed = 53 + 11 * m + n + mode;
  int cm = mode != 2, k = m < n ? m : n, ipiv[MAXDIM];
  int minld = (cm ? m : n) > 1 ? (cm ? m : n) : 1, ld = tight ? minld : LD;
  int overwritten = mode >= 3;
  for (int i = 0; i < SZ; i++) {
    A0[i] = 0.5 * rnd(&seed);
    w[i] = rnd(&seed);
    F[i] = 0.0;
  }
  // A large entry per column, off the diagonal, makes the matrix well
  // conditioned and its rows be interchanged.
  for (int j = 0; j < k; j++)
    A0[lu_idx(cm, (j + 2) % m, j, ld)] += 3.0;
  if (singular)
    for (int j = 0; j < n; j++)
      A0[lu_idx(cm, m - 1, j, ld)] = 0.5 * A0[lu_idx(cm, 0, j, ld)];
  // The adjoint of the factors is that of the matrix they overwrite, or that
  // of their copy F.
  for (int i = 0; i < SZ; i++) {
    A[i] = A0[i];
    dA[i] = overwritten ? 0.0 : w[i];
    dF[i] = w[i];
  }

  int mm = m, nn = n, lda = ld, info = -1;
  if (mode == 0)
    __enzyme_autodiff((void *)factor, enzyme_const, &mm, enzyme_const, &nn,
                      enzyme_dup, A, dA, enzyme_const, &lda, enzyme_const, ipiv,
                      enzyme_const, &info);
  else if (mode == 3)
    __enzyme_autodiff((void *)factor_overwrite, enzyme_const, &mm,
                      enzyme_const, &nn, enzyme_dup, A, dA, enzyme_const, &lda,
                      enzyme_const, ipiv, enzyme_const, &info, enzyme_dup, F,
                      dF);
  else if (mode == 4)
    __enzyme_autodiff((void *)factor_split, enzyme_const, &mm, enzyme_const,
                      &nn, enzyme_dup, A, dA, enzyme_const, &lda, enzyme_const,
                      ipiv, enzyme_const, &info, enzyme_dup, F, dF);
  else if (mode == 5)
    __enzyme_autodiff((void *)factor_cblas_overwrite, enzyme_const, 102,
                      enzyme_const, m, enzyme_const, n, enzyme_dup, A, dA,
                      enzyme_const, ld, enzyme_const, ipiv, enzyme_const, &info,
                      enzyme_dup, F, dF);
  else
    __enzyme_autodiff((void *)factor_cblas, enzyme_const, cm ? 102 : 101,
                      enzyme_const, m, enzyme_const, n, enzyme_dup, A, dA,
                      enzyme_const, ld, enzyme_const, ipiv, enzyme_const,
                      &info);
  TEST_EQ(info, singular ? k : 0);

  // Every entry of a small matrix is perturbed, as are those next to it.
  int entries = (m <= 7 && n <= 7) ? (m + 1) * (n + 1) : 0;
  for (int dir = -3; dir < entries; dir++) {
    int entry = dir < 0 ? -1 : lu_idx(cm, dir / (n + 1), dir % (n + 1), ld);
    double expected = 0.0;
    for (int i = 0; i < SZ; i++) {
      V[i] = dir < 0 ? rnd(&seed) : (i == entry ? 1.0 : 0.0);
      expected += dA[i] * V[i];
    }
    double fd =
        (objective(cm, m, n, ld, h) - objective(cm, m, n, ld, -h)) / (2 * h);
    TEST_EQ(isfinite(expected), 1);
    APPROX_EQ(expected / (1.0 + __builtin_fabs(fd)),
              fd / (1.0 + __builtin_fabs(fd)), 1e-6);
  }

  // The adjoint of a matrix whose factors have a zero adjoint is zero, even
  // if the matrix is singular or the padding beyond it holds NaN.
  if (mode != 0)
    return;
  for (int i = 0; i < SZ; i++) {
    A[i] = A0[i];
    dA[i] = NAN;
  }
  for (int j = 0; j < n; j++)
    for (int i = 0; i < m; i++)
      dA[lu_idx(1, i, j, ld)] = 0.0;
  __enzyme_autodiff((void *)factor, enzyme_const, &mm, enzyme_const, &nn,
                    enzyme_dup, A, dA, enzyme_const, &lda, enzyme_const, ipiv,
                    enzyme_const, &info);
  for (int j = 0; j < n; j++)
    for (int i = 0; i < m; i++)
      TEST_EQ(dA[lu_idx(1, i, j, ld)] == 0.0, 1);
}

int main(void) {
  // Empty, square, tall and wide matrices. The derivative is computed 64
  // columns at a time: the larger ones take a block of 64 columns, or two,
  // and then none or one of 1, 6 or 12.
  const int dims[][2] = {{0, 3},     {3, 0},     {1, 1},    {2, 2},    {5, 5},
                         {7, 4},     {4, 7},     {33, 33},  {64, 64},  {65, 65},
                         {128, 128}, {129, 129}, {100, 70}, {70, 100}, {150, 140}};
  const int ndims = sizeof(dims) / sizeof(dims[0]);
  for (int mode = 0; mode < 6; mode++)
    for (int tight = 0; tight < 2; tight++)
      for (int d = 0; d < ndims; d++)
        check(mode, dims[d][0], dims[d][1], tight, /*singular=*/0);

  // The derivative is finite if the last pivot is zero, which it only is for
  // a matrix with no more rows than columns.
  for (int mode = 0; mode < 6; mode++)
    for (int d = 0; d < ndims; d++)
      if (1 < dims[d][0] && dims[d][0] <= dims[d][1])
        check(mode, dims[d][0], dims[d][1], /*tight=*/d % 2, /*singular=*/1);

  printf("ALL PASSED\n");
  return 0;
}
