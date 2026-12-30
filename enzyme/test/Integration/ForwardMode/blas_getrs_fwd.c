// RUN: if [ %llvmver -ge 12 ]; then %clang -O0 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi

#define ENZ_HEADERS 1
#include "../test_utils.h"

#define LU_T double
#define LU_P d
#include "../blas_lu_ref.h"
#undef LU_T
#undef LU_P
#define LU_COMPLEX
#define LU_T double _Complex
#define LU_P z
#include "../blas_lu_ref.h"

extern void __enzyme_fwddiff(void *, ...);

// Solve op(A) X = B in place, given the LU factorization of A.
static void solve_d(char *trans, int n, int nrhs, double *F, int lda, int *ipiv,
                    double *B, int ldb) {
  int info = -1;
  dgetrs_(trans, &n, &nrhs, F, &lda, ipiv, B, &ldb, &info);
  TEST_EQ(info, 0);
}
static void solve_z(char *trans, int n, int nrhs, double _Complex *F, int lda,
                    int *ipiv, double _Complex *B, int ldb) {
  int info = -1;
  zgetrs_(trans, &n, &nrhs, F, &lda, ipiv, B, &ldb, &info);
  TEST_EQ(info, 0);
}

enum { N = 4, LD = 6, SZ = 2 * LD * LD };

// The solve that is not differentiated. Matrices are arrays of doubles, of
// which a complex element takes two.
static void ref_solve(int cplx, char trans, int nrhs, double *F, int *ipiv,
                      double *B) {
  int info;
  if (cplx)
    lu_zgetrs(1, lu_trans(trans), N, nrhs, (double _Complex *)F, LD, ipiv,
              (double _Complex *)B, LD, &info);
  else
    lu_dgetrs(1, lu_trans(trans), N, nrhs, F, LD, ipiv, B, LD, &info);
}

static double rnd(unsigned *seed) {
  *seed = *seed * 1103515245u + 12345u;
  return (double)((*seed >> 8) & 0xffff) / 32768.0 - 1.0;
}

// The tangent of the solution is compared with central differences, with
// respect to the factors unless they are constant, and to the right-hand side.
static void check(int cplx, char trans, int nrhs, int constF) {
  const double h = 1e-6;
  unsigned seed = 17 + 3 * nrhs + trans + cplx;
  int es = cplx ? 2 : 1, ipiv[N], info;
  double F[SZ], dF[SZ], B[SZ], dB[SZ], X[SZ], Fp[SZ], Fm[SZ], Bp[SZ], Bm[SZ];
  double A[SZ], R[SZ];
  for (int i = 0; i < SZ; i++) {
    F[i] = 0.5 * rnd(&seed);
    dF[i] = constF ? 0.0 : rnd(&seed);
    B[i] = rnd(&seed);
    dB[i] = rnd(&seed);
  }
  // A large entry per column, off the diagonal, makes the matrix well
  // conditioned and its rows be interchanged.
  for (int j = 0; j < N; j++)
    F[es * lu_idx(1, (j + 2) % N, j, LD)] += 3.0;
  memcpy(A, F, sizeof(A));
  if (cplx)
    lu_zgetrf(1, N, N, (double _Complex *)F, LD, ipiv, &info);
  else
    lu_dgetrf(1, N, N, F, LD, ipiv, &info);
  TEST_EQ(info, 0);
  for (int i = 0; i < SZ; i++) {
    X[i] = R[i] = B[i];
    Fp[i] = F[i] + h * dF[i];
    Fm[i] = F[i] - h * dF[i];
    Bp[i] = B[i] + h * dB[i];
    Bm[i] = B[i] - h * dB[i];
  }
  ref_solve(cplx, trans, nrhs, F, ipiv, X);
  ref_solve(cplx, trans, nrhs, Fp, ipiv, Bp);
  ref_solve(cplx, trans, nrhs, Fm, ipiv, Bm);

  if (cplx)
    __enzyme_fwddiff((void *)solve_z, enzyme_const, &trans, enzyme_const, N,
                     enzyme_const, nrhs, enzyme_dup, F, dF, enzyme_const, LD,
                     enzyme_const, ipiv, enzyme_dup, B, dB, enzyme_const, LD);
  else if (constF)
    __enzyme_fwddiff((void *)solve_d, enzyme_const, &trans, enzyme_const, N,
                     enzyme_const, nrhs, enzyme_const, F, enzyme_const, LD,
                     enzyme_const, ipiv, enzyme_dup, B, dB, enzyme_const, LD);
  else
    __enzyme_fwddiff((void *)solve_d, enzyme_const, &trans, enzyme_const, N,
                     enzyme_const, nrhs, enzyme_dup, F, dF, enzyme_const, LD,
                     enzyme_const, ipiv, enzyme_dup, B, dB, enzyme_const, LD);

  for (int i = 0; i < es * LD * LD; i++) {
    APPROX_EQ(B[i], X[i], 1e-12);
    APPROX_EQ(dB[i], (Bp[i] - Bm[i]) / (2 * h), 1e-7);
  }

  // The solution X also satisfies op(A) X = B for the matrix A that was
  // factored, which does not depend on the reference solve.
  if (cplx)
    lu_zgemm(1, lu_trans(trans), 0, N, nrhs, N, -1.0, (double _Complex *)A, LD,
             (double _Complex *)B, LD, 1.0, (double _Complex *)R, LD);
  else
    lu_dgemm(1, lu_trans(trans), 0, N, nrhs, N, -1.0, A, LD, B, LD, 1.0, R, LD);
  for (int j = 0; j < nrhs; j++)
    for (int i = 0; i < es * N; i++)
      APPROX_EQ(R[es * j * LD + i], 0.0, 1e-12);
}

int main(void) {
  const char trans[3] = {'N', 'T', 'C'};
  // One right-hand side is solved for with trsv, and several with trsm.
  for (int t = 0; t < 3; t++)
    for (int nrhs = 1; nrhs <= 3; nrhs += 2) {
      check(0, trans[t], nrhs, 0);
      check(0, trans[t], nrhs, 1);
      check(1, trans[t], nrhs, 0);
    }

  printf("ALL PASSED\n");
  return 0;
}
