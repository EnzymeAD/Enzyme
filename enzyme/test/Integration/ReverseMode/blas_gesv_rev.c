// RUN: if [ %llvmver -ge 12 ]; then %clang -O0 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi

#define ENZ_HEADERS 1
#include "../test_utils.h"

#define LU_CBLAS
#define LU_T double
#define LU_P d
#include "../blas_lu_ref.h"

extern int enzyme_runtime_activity;
extern void __enzyme_autodiff(void *, ...);

enum { MAXDIM = 100, LDA = MAXDIM + 2, LDB = MAXDIM + 3, SZ = LDB * LDB };

static void solve(int *n, int *nrhs, double *A, int *lda, int *ipiv, double *B,
                  int *ldb, int *info) {
  dgesv_(n, nrhs, A, lda, ipiv, B, ldb, info);
}
static void solve_cblas(int layout, int n, int nrhs, double *A, int lda,
                        int *ipiv, double *B, int ldb, int *info) {
  cblas_dgesv(layout, n, nrhs, A, lda, ipiv, B, ldb, info);
}
static void copy_and_clobber(int *n, int *nrhs, double *A, int *lda, int *ipiv,
                             double *B, int *ldb, double *F, double *X) {
  for (int i = 0; i < SZ; i++) {
    F[i] = A[i];
    X[i] = B[i];
    A[i] = 1.0;
    B[i] = 1.0;
  }
  for (int i = 0; i < MAXDIM; i++)
    ipiv[i] = 1;
  *n = *nrhs = *lda = *ldb = 1;
}
static void solve_overwrite(int *n, int *nrhs, double *A, int *lda, int *ipiv,
                            double *B, int *ldb, int *info, double *F,
                            double *X) {
  solve(n, nrhs, A, lda, ipiv, B, ldb, info);
  copy_and_clobber(n, nrhs, A, lda, ipiv, B, ldb, F, X);
}
__attribute__((noinline)) static void solve_inner(int *n, int *nrhs, double *A,
                                                  int *lda, int *ipiv,
                                                  double *B, int *ldb,
                                                  int *info) {
  solve(n, nrhs, A, lda, ipiv, B, ldb, info);
}
static void solve_split(int *n, int *nrhs, double *A, int *lda, int *ipiv,
                        double *B, int *ldb, int *info, double *F, double *X) {
  solve_inner(n, nrhs, A, lda, ipiv, B, ldb, info);
  copy_and_clobber(n, nrhs, A, lda, ipiv, B, ldb, F, X);
}
static void solve_cblas_overwrite(int layout, int n, int nrhs, double *A,
                                  int lda, int *ipiv, double *B, int ldb,
                                  int *info, double *F, double *X) {
  cblas_dgesv(layout, n, nrhs, A, lda, ipiv, B, ldb, info);
  copy_and_clobber(&n, &nrhs, A, &lda, ipiv, B, &ldb, F, X);
}
__attribute__((noinline)) static void
call_rtact(int *n, int *nrhs, double *A, double *dA, int *lda, int *ipiv,
           double *B, double *dB, int *ldb, int *info) {
  __enzyme_autodiff((void *)solve, enzyme_runtime_activity, enzyme_const, n,
                    enzyme_const, nrhs, enzyme_dup, A, dA, enzyme_const, lda,
                    enzyme_const, ipiv, enzyme_dup, B, dB, enzyme_const, ldb,
                    enzyme_const, info);
}

static double rnd(unsigned *seed) {
  *seed = *seed * 1103515245u + 12345u;
  return (double)((*seed >> 8) & 0xffff) / 32768.0 - 1.0;
}

static double A0[SZ], B0[SZ], A[SZ], B[SZ], dA[SZ], dB[SZ], dA0[SZ], dB0[SZ];
static double F[SZ], X[SZ], dF[SZ], dX[SZ], wF[SZ], wX[SZ];
static double VA[SZ], VB[SZ], At[SZ], Bt[SZ], F0[SZ], X0[SZ];

static double objective(int cm, int n, int nrhs, double t) {
  int ipiv[MAXDIM + 1], info;
  for (int i = 0; i < SZ; i++) {
    At[i] = A0[i] + t * VA[i];
    Bt[i] = B0[i] + t * VB[i];
  }
  lu_dgesv(cm, n, nrhs, At, LDA, ipiv, Bt, LDB, &info);
  double res = 0.0;
  for (int i = 0; i < SZ; i++)
    res += wF[i] * At[i] + wX[i] * Bt[i];
  return res;
}

// mode 0: Fortran, 1: CBLAS col major, 2: CBLAS row major,
// 3: Fortran with overwritten arguments, 4: Fortran split mode,
// 5: CBLAS col major with overwritten arguments.
// fkind 0: wF == 0, 1: only entry (n-1, n-1) of wF nonzero, 2: dense wF.
static void check(int mode, int n, int nrhs, int fkind) {
  const double h = 1e-6;
  unsigned seed = 61 + 17 * n + 5 * nrhs + 3 * mode + fkind;
  int cm = mode != 2, ipiv[MAXDIM + 1];
  double sc = n > 0 ? 1.0 / sqrt((double)n) : 1.0;
  for (int i = 0; i < SZ; i++) {
    A0[i] = sc * rnd(&seed);
    B0[i] = rnd(&seed);
    wF[i] = fkind == 2 ? sc * rnd(&seed) : 0.0;
    wX[i] = rnd(&seed);
    F[i] = X[i] = 0.0;
  }
  if (fkind == 1 && n > 0)
    wF[lu_idx(cm, n - 1, n - 1, LDA)] = 1.25;
  for (int j = 0; j < n; j++)
    A0[lu_idx(cm, (j + 2) % n, j, LDA)] += 3.0;
  for (int i = 0; i < SZ; i++) {
    A[i] = A0[i];
    B[i] = B0[i];
    dA[i] = mode < 3 ? wF[i] : 0.0;
    dB[i] = mode < 3 ? wX[i] : 0.0;
    dF[i] = wF[i];
    dX[i] = wX[i];
  }
  int nn = n, rr = nrhs, lda = LDA, ldb = LDB, info = -1;
  if (mode == 0)
    __enzyme_autodiff((void *)solve, enzyme_const, &nn, enzyme_const, &rr,
                      enzyme_dup, A, dA, enzyme_const, &lda, enzyme_const, ipiv,
                      enzyme_dup, B, dB, enzyme_const, &ldb, enzyme_const,
                      &info);
  else if (mode == 3)
    __enzyme_autodiff((void *)solve_overwrite, enzyme_const, &nn, enzyme_const,
                      &rr, enzyme_dup, A, dA, enzyme_const, &lda, enzyme_const,
                      ipiv, enzyme_dup, B, dB, enzyme_const, &ldb, enzyme_const,
                      &info, enzyme_dup, F, dF, enzyme_dup, X, dX);
  else if (mode == 4)
    __enzyme_autodiff((void *)solve_split, enzyme_const, &nn, enzyme_const, &rr,
                      enzyme_dup, A, dA, enzyme_const, &lda, enzyme_const, ipiv,
                      enzyme_dup, B, dB, enzyme_const, &ldb, enzyme_const,
                      &info, enzyme_dup, F, dF, enzyme_dup, X, dX);
  else if (mode == 5)
    __enzyme_autodiff((void *)solve_cblas_overwrite, enzyme_const, 102,
                      enzyme_const, n, enzyme_const, nrhs, enzyme_dup, A, dA,
                      enzyme_const, LDA, enzyme_const, ipiv, enzyme_dup, B, dB,
                      enzyme_const, LDB, enzyme_const, &info, enzyme_dup, F, dF,
                      enzyme_dup, X, dX);
  else
    __enzyme_autodiff((void *)solve_cblas, enzyme_const, cm ? 102 : 101,
                      enzyme_const, n, enzyme_const, nrhs, enzyme_dup, A, dA,
                      enzyme_const, LDA, enzyme_const, ipiv, enzyme_dup, B, dB,
                      enzyme_const, LDB, enzyme_const, &info);
  TEST_EQ(info, 0);

  int a_ent = (n <= 5) ? (n + 1) * (n + 1) : 0;
  int b_ent = (n <= 5 && nrhs <= 3) ? (n + 1) * (nrhs + 1) : 0;
  for (int dir = -3; dir < a_ent + b_ent; dir++) {
    int ai = -1, bi = -1;
    if (dir >= 0 && dir < a_ent)
      ai = lu_idx(cm, dir / (n + 1), dir % (n + 1), LDA);
    else if (dir >= a_ent) {
      int k = dir - a_ent;
      bi = lu_idx(cm, k / (nrhs + 1), k % (nrhs + 1), LDB);
    }
    double expected = 0.0;
    for (int i = 0; i < SZ; i++) {
      VA[i] = dir < 0 ? rnd(&seed) : (i == ai ? 1.0 : 0.0);
      VB[i] = dir < 0 ? rnd(&seed) : (i == bi ? 1.0 : 0.0);
      expected += dA[i] * VA[i] + dB[i] * VB[i];
    }
    double fd = (objective(cm, n, nrhs, h) - objective(cm, n, nrhs, -h)) /
                (2 * h);
    TEST_EQ(isfinite(expected), 1);
    APPROX_EQ(expected / (1.0 + __builtin_fabs(fd)),
              fd / (1.0 + __builtin_fabs(fd)), 1e-6);
  }
}

static void check_activity(int n, int nrhs) {
  const double h = 1e-6;
  unsigned seed = 109 + 11 * n + nrhs;
  int ipiv[MAXDIM + 1], nn, rr, lda, ldb, info;
  for (int i = 0; i < SZ; i++) {
    A0[i] = 0.5 * rnd(&seed);
    B0[i] = rnd(&seed);
    wX[i] = rnd(&seed);
  }
  for (int j = 0; j < n; j++)
    A0[lu_idx(1, (j + 2) % n, j, LDA)] += 3.0;
  for (int i = 0; i < SZ; i++) {
    F0[i] = A0[i];
    X0[i] = B0[i];
  }
  lu_dgesv(1, n, nrhs, F0, LDA, ipiv, X0, LDB, &info);

  for (int zeroF = 0; zeroF <= 1; zeroF++) {
    for (int i = 0; i < SZ; i++)
      wF[i] = zeroF ? 0.0 : rnd(&seed);
    for (int actA = 0; actA <= 1; actA++) {
      for (int actB = 0; actB <= 1; actB++) {
        // Static reference.
        for (int i = 0; i < SZ; i++) {
          A[i] = A0[i];
          B[i] = B0[i];
          dA0[i] = actA ? wF[i] : 0.0;
          dB0[i] = actB ? wX[i] : 0.0;
        }
        nn = n; rr = nrhs; lda = LDA; ldb = LDB;
        if (actA && actB)
          __enzyme_autodiff((void *)solve, enzyme_const, &nn, enzyme_const, &rr,
                            enzyme_dup, A, dA0, enzyme_const, &lda,
                            enzyme_const, ipiv, enzyme_dup, B, dB0,
                            enzyme_const, &ldb, enzyme_const, &info);
        else if (actA)
          __enzyme_autodiff((void *)solve, enzyme_const, &nn, enzyme_const, &rr,
                            enzyme_dup, A, dA0, enzyme_const, &lda,
                            enzyme_const, ipiv, enzyme_const, B, enzyme_const,
                            &ldb, enzyme_const, &info);
        else if (actB)
          __enzyme_autodiff((void *)solve, enzyme_const, &nn, enzyme_const, &rr,
                            enzyme_const, A, enzyme_const, &lda, enzyme_const,
                            ipiv, enzyme_dup, B, dB0, enzyme_const, &ldb,
                            enzyme_const, &info);
        else
          __enzyme_autodiff((void *)solve, enzyme_const, &nn, enzyme_const, &rr,
                            enzyme_const, A, enzyme_const, &lda, enzyme_const,
                            ipiv, enzyme_const, B, enzyme_const, &ldb,
                            enzyme_const, &info);

        // Compare the static adjoints with central differences for the active
        // operands.
        if (actA || actB) {
          double wFsave[SZ], wXsave[SZ];
          memcpy(wFsave, wF, sizeof(wF));
          memcpy(wXsave, wX, sizeof(wX));
          if (!actA)
            memset(wF, 0, sizeof(wF));
          if (!actB)
            memset(wX, 0, sizeof(wX));
          for (int dir = 0; dir < 2; dir++) {
            double expected = 0.0;
            for (int i = 0; i < SZ; i++) {
              VA[i] = actA ? rnd(&seed) : 0.0;
              VB[i] = actB ? rnd(&seed) : 0.0;
              expected += dA0[i] * VA[i] + dB0[i] * VB[i];
            }
            double fd = (objective(1, n, nrhs, h) - objective(1, n, nrhs, -h)) /
                        (2 * h);
            TEST_EQ(isfinite(expected), 1);
            APPROX_EQ(expected / (1.0 + __builtin_fabs(fd)),
                      fd / (1.0 + __builtin_fabs(fd)), 1e-6);
          }
          memcpy(wF, wFsave, sizeof(wF));
          memcpy(wX, wXsave, sizeof(wX));
        }

        // Runtime activity: shadow == primal must leave the primal intact.
        for (int i = 0; i < SZ; i++) {
          A[i] = A0[i];
          B[i] = B0[i];
          dA[i] = wF[i];
          dB[i] = wX[i];
        }
        nn = n; rr = nrhs; lda = LDA; ldb = LDB;
        call_rtact(&nn, &rr, A, actA ? dA : A, &lda, ipiv, B, actB ? dB : B,
                   &ldb, &info);
        for (int i = 0; i < SZ; i++) {
          TEST_EQ(isfinite(A[i]), 1);
          TEST_EQ(isfinite(B[i]), 1);
          TEST_EQ(isfinite(dA[i]), 1);
          TEST_EQ(isfinite(dB[i]), 1);
          APPROX_EQ(A[i], F0[i], 1e-12);
          APPROX_EQ(B[i], X0[i], 1e-12);
          if (actA) {
            APPROX_EQ(dA[i], dA0[i], 1e-12);
          } else {
            APPROX_EQ(dA[i], wF[i], 1e-12);
          }
          if (actB) {
            APPROX_EQ(dB[i], dB0[i], 1e-12);
          } else {
            APPROX_EQ(dB[i], wX[i], 1e-12);
          }
        }
      }
    }
  }
}

// Verify NaN inside the n x n block is not skipped by the zero check, while
// NaN in the padding beyond n is ignored.
static void check_nan_and_padding(void) {
  int n = 5, nrhs = 2, lda = LDA, ldb = LDB, info = -1;
  int ipiv[MAXDIM + 1];
  unsigned seed = 211;
  for (int i = 0; i < SZ; i++) {
    A[i] = 0.5 * rnd(&seed);
    B[i] = rnd(&seed);
    dA[i] = 0.0;
    dB[i] = 0.0;
  }
  for (int j = 0; j < n; j++)
    A[lu_idx(1, (j + 2) % n, j, LDA)] += 3.0;
  dA[lu_idx(1, n - 1, n - 1, LDA)] = NAN;
  __enzyme_autodiff((void *)solve, enzyme_const, &n, enzyme_const, &nrhs,
                    enzyme_dup, A, dA, enzyme_const, &lda, enzyme_const, ipiv,
                    enzyme_dup, B, dB, enzyme_const, &ldb, enzyme_const, &info);
  int nans = 0;
  for (int c = 0; c < n; c++)
    for (int r = 0; r < n; r++)
      if (isnan(dA[lu_idx(1, r, c, LDA)]))
        nans++;
  TEST_EQ(nans > 1, 1);

  // NaN in padding only must not affect the n x n result.
  for (int i = 0; i < SZ; i++) {
    A[i] = 0.5 * rnd(&seed);
    B[i] = rnd(&seed);
    dA[i] = NAN;
    dB[i] = 0.0;
  }
  for (int j = 0; j < n; j++) {
    A[lu_idx(1, (j + 2) % n, j, LDA)] += 3.0;
    for (int r = 0; r < n; r++)
      dA[lu_idx(1, r, j, LDA)] = 0.0;
  }
  for (int c = 0; c < nrhs; c++)
    for (int r = 0; r < n; r++)
      dB[lu_idx(1, r, c, LDB)] = rnd(&seed);
  __enzyme_autodiff((void *)solve, enzyme_const, &n, enzyme_const, &nrhs,
                    enzyme_dup, A, dA, enzyme_const, &lda, enzyme_const, ipiv,
                    enzyme_dup, B, dB, enzyme_const, &ldb, enzyme_const, &info);
  for (int c = 0; c < n; c++)
    for (int r = 0; r < n; r++)
      TEST_EQ(isnan(dA[lu_idx(1, r, c, LDA)]), 0);
  TEST_EQ(isnan(dA[lu_idx(1, n, 0, LDA)]), 1);
  TEST_EQ(isnan(dA[lu_idx(1, 0, n, LDA)]), 1);
}

int main(void) {
  const int ns[] = {0, 1, 2, 5, 33, 64, 65, 100};
  const int rhss[] = {0, 1, 3};
  for (int mode = 0; mode < 6; mode++)
    for (int i = 0; i < (int)(sizeof(ns) / sizeof(ns[0])); i++)
      for (int j = 0; j < (int)(sizeof(rhss) / sizeof(rhss[0])); j++)
        for (int fk = 0; fk < 3; fk++) {
          if (fk == 1 && (ns[i] == 0 || ns[i] > 65))
            continue;
          check(mode, ns[i], rhss[j], fk);
        }

  check_activity(0, 1);
  check_activity(1, 1);
  check_activity(5, 1);
  check_activity(5, 3);
  check_activity(65, 1);
  check_activity(65, 3);
  check_nan_and_padding();

  printf("ALL PASSED\n");
  return 0;
}
