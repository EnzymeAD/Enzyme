// RUN: if [ %llvmver -ge 12 ]; then %clang -O0 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi

#define ENZ_HEADERS 1
#include "../test_utils.h"

#define LU_T double
#define LU_P d
#include "../blas_lu_ref.h"

extern void __enzyme_autodiff(void *, ...);

enum { N = 4, LD = 6, SZ = LD * LD };

// Solve op(A) X = B in place, given the LU factorization of A.
static void solve(char *trans, int *n, int *nrhs, double *F, int *lda,
                  int *ipiv, double *B, int *ldb) {
  int info = -1;
  dgetrs_(trans, n, nrhs, F, lda, ipiv, B, ldb, &info);
  TEST_EQ(info, 0);
}
// The same with all the arguments but the solution overwritten afterwards, so
// that the reverse pass has to use copies of them.
static void clobber(char *trans, int *n, int *nrhs, double *F, int *lda,
                    int *ipiv, int *ldb) {
  for (int i = 0; i < SZ; i++)
    F[i] = 1.0;
  for (int i = 0; i < N; i++)
    ipiv[i] = 1;
  *trans = 'X';
  *n = *nrhs = *lda = *ldb = 1;
}
static void solve_overwrite(char *trans, int *n, int *nrhs, double *F, int *lda,
                            int *ipiv, double *B, int *ldb) {
  solve(trans, n, nrhs, F, lda, ipiv, B, ldb);
  clobber(trans, n, nrhs, F, lda, ipiv, ldb);
}
// The same with the solve in a function of its own, so that the copies are
// passed from the forward pass of that function to its reverse pass.
__attribute__((noinline)) static void solve_inner(char *trans, int *n,
                                                  int *nrhs, double *F,
                                                  int *lda, int *ipiv,
                                                  double *B, int *ldb) {
  solve(trans, n, nrhs, F, lda, ipiv, B, ldb);
}
static void solve_split(char *trans, int *n, int *nrhs, double *F, int *lda,
                        int *ipiv, double *B, int *ldb) {
  solve_inner(trans, n, nrhs, F, lda, ipiv, B, ldb);
  clobber(trans, n, nrhs, F, lda, ipiv, ldb);
}
// Returns the weighted sum, with weights w, of the entries of the solution,
// which is overwritten afterwards like the other arguments, as by a caller
// that reuses its right-hand side.
static double solve_reuse(char *trans, int *n, int *nrhs, double *F, int *lda,
                          int *ipiv, double *B, int *ldb, const double *w) {
  double res = 0.0;
  solve(trans, n, nrhs, F, lda, ipiv, B, ldb);
  for (int i = 0; i < SZ; i++) {
    res += w[i] * B[i];
    B[i] = 1.0;
  }
  clobber(trans, n, nrhs, F, lda, ipiv, ldb);
  return res;
}

static double rnd(unsigned *seed) {
  *seed = *seed * 1103515245u + 12345u;
  return (double)((*seed >> 8) & 0xffff) / 32768.0 - 1.0;
}

// The weighted sum, with weights w, of the entries of the solution.
static double objective(char trans, int nrhs, const double *F, int *ipiv,
                        const double *B, const double *w) {
  double Fc[SZ], X[SZ], res = 0.0;
  int info;
  memcpy(Fc, F, sizeof(Fc));
  memcpy(X, B, sizeof(X));
  lu_dgetrs(1, lu_trans(trans), N, nrhs, Fc, LD, ipiv, X, LD, &info);
  for (int i = 0; i < SZ; i++)
    res += w[i] * X[i];
  return res;
}

// The adjoints of the factors and of the right-hand side, for the adjoint w of
// the solution, are compared with central differences of the objective.
// mode 0: plain, 1: overwritten arguments, 2: arguments overwritten by the
// caller of the function with the solve, 3: overwritten arguments and solution
static void check(int mode, char trans, int nrhs) {
  const double h = 1e-6;
  unsigned seed = 29 + 5 * nrhs + trans + mode;
  int ipiv[N], ipiv0[N], info;
  double F[SZ], F0[SZ], dF[SZ], dF0[SZ], B[SZ], B0[SZ], dB[SZ], w[SZ];
  for (int i = 0; i < SZ; i++) {
    F[i] = 0.5 * rnd(&seed);
    dF0[i] = rnd(&seed);
    B0[i] = rnd(&seed);
    w[i] = rnd(&seed);
  }
  // A large entry per column, off the diagonal, makes the matrix well
  // conditioned and its rows be interchanged.
  for (int j = 0; j < N; j++)
    F[lu_idx(1, (j + 2) % N, j, LD)] += 3.0;
  lu_dgetrf(1, N, N, F, LD, ipiv, &info);
  TEST_EQ(info, 0);
  memcpy(F0, F, sizeof(F));
  memcpy(ipiv0, ipiv, sizeof(ipiv));
  memcpy(dF, dF0, sizeof(dF));
  memcpy(B, B0, sizeof(B));
  // The adjoint of the solution is w, which the sum that is differentiated
  // adds to a shadow of zeros if the solution is overwritten.
  for (int i = 0; i < SZ; i++)
    dB[i] = mode == 3 ? 0.0 : w[i];

  char tr = trans;
  int n = N, nr = nrhs, lda = LD, ldb = LD;
  if (mode == 0)
    __enzyme_autodiff((void *)solve, enzyme_const, &tr, enzyme_const, &n,
                      enzyme_const, &nr, enzyme_dup, F, dF, enzyme_const, &lda,
                      enzyme_const, ipiv, enzyme_dup, B, dB, enzyme_const,
                      &ldb);
  else if (mode == 1)
    __enzyme_autodiff((void *)solve_overwrite, enzyme_const, &tr, enzyme_const,
                      &n, enzyme_const, &nr, enzyme_dup, F, dF, enzyme_const,
                      &lda, enzyme_const, ipiv, enzyme_dup, B, dB,
                      enzyme_const, &ldb);
  else if (mode == 2)
    __enzyme_autodiff((void *)solve_split, enzyme_const, &tr, enzyme_const, &n,
                      enzyme_const, &nr, enzyme_dup, F, dF, enzyme_const, &lda,
                      enzyme_const, ipiv, enzyme_dup, B, dB, enzyme_const,
                      &ldb);
  else
    __enzyme_autodiff((void *)solve_reuse, enzyme_const, &tr, enzyme_const, &n,
                      enzyme_const, &nr, enzyme_dup, F, dF, enzyme_const, &lda,
                      enzyme_const, ipiv, enzyme_dup, B, dB, enzyme_const, &ldb,
                      enzyme_const, w);

  // The adjoint of the factors is added to their shadow, which the overwrite
  // of the factors zeroes beforehand.
  for (int i = 0; i < SZ; i++) {
    double Fp[SZ], Fm[SZ], Bp[SZ], Bm[SZ];
    memcpy(Fp, F0, sizeof(Fp));
    memcpy(Fm, F0, sizeof(Fm));
    memcpy(Bp, B0, sizeof(Bp));
    memcpy(Bm, B0, sizeof(Bm));
    Fp[i] += h;
    Fm[i] -= h;
    Bp[i] += h;
    Bm[i] -= h;
    double gF = (objective(trans, nrhs, Fp, ipiv0, B0, w) -
                 objective(trans, nrhs, Fm, ipiv0, B0, w)) /
                (2 * h);
    double gB = (objective(trans, nrhs, F0, ipiv0, Bp, w) -
                 objective(trans, nrhs, F0, ipiv0, Bm, w)) /
                (2 * h);
    APPROX_EQ(dF[i], (mode == 0 ? dF0[i] : 0.0) + gF, 1e-7);
    APPROX_EQ(dB[i], gB, 1e-7);
  }
}

int main(void) {
  const char trans[2] = {'N', 'T'};
  // One right-hand side is solved for with trsv, and several with trsm.
  for (int mode = 0; mode < 4; mode++)
    for (int t = 0; t < 2; t++)
      for (int nrhs = 1; nrhs <= 3; nrhs += 2)
        check(mode, trans[t], nrhs);

  printf("ALL PASSED\n");
  return 0;
}
