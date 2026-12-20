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

extern int enzyme_width, enzyme_runtime_activity;
extern void __enzyme_fwddiff(void *, ...);

static void solve_d(int n, int nrhs, double *A, int lda, int *ipiv, double *B,
                    int ldb, int *info) {
  dgesv_(&n, &nrhs, A, &lda, ipiv, B, &ldb, info);
}
static void solve_z(int n, int nrhs, double _Complex *A, int lda, int *ipiv,
                    double _Complex *B, int ldb, int *info) {
  zgesv_(&n, &nrhs, A, &lda, ipiv, B, &ldb, info);
}
static void solve_cblas(int layout, int n, int nrhs, double *A, int lda,
                        int *ipiv, double *B, int ldb, int *info) {
  cblas_dgesv(layout, n, nrhs, A, lda, ipiv, B, ldb, info);
}
__attribute__((noinline)) static void
call_rtact(int n, int nrhs, double *A, double *dA, int lda, int *ipiv,
           double *B, double *dB, int ldb, int *info) {
  __enzyme_fwddiff((void *)solve_d, enzyme_runtime_activity, enzyme_const, n,
                   enzyme_const, nrhs, enzyme_dup, A, dA, enzyme_const, lda,
                   enzyme_const, ipiv, enzyme_dup, B, dB, enzyme_const, ldb,
                   enzyme_const, info);
}
__attribute__((noinline)) static void
call_rtact_vec(int n, int nrhs, double *A, double *dA0, double *dA1, int lda,
               int *ipiv, double *B, double *dB0, double *dB1, int ldb,
               int *info) {
  __enzyme_fwddiff((void *)solve_d, enzyme_runtime_activity, enzyme_width, 2,
                   enzyme_const, n, enzyme_const, nrhs, enzyme_dup, A, dA0, dA1,
                   enzyme_const, lda, enzyme_const, ipiv, enzyme_dup, B, dB0,
                   dB1, enzyme_const, ldb, enzyme_const, info);
}

enum { MAXDIM = 100, LDA = MAXDIM + 2, LDB = MAXDIM + 3, SZ = 2 * LDB * LDB };

static int ref_solve(int mode, int n, int nrhs, double *A, int *ipiv,
                     double *B) {
  int info;
  if (mode == 3)
    lu_zgesv(1, n, nrhs, (double _Complex *)A, LDA, ipiv, (double _Complex *)B,
             LDB, &info);
  else
    lu_dgesv(mode != 2, n, nrhs, A, LDA, ipiv, B, LDB, &info);
  return info;
}

static double rnd(unsigned *seed) {
  *seed = *seed * 1103515245u + 12345u;
  return (double)((*seed >> 8) & 0xffff) / 32768.0 - 1.0;
}

static double MA[SZ], MB[SZ], A[SZ], B[SZ], dA[SZ], dB[SZ], dA0[SZ], dB0[SZ];
static double A0[SZ], B0[SZ], Ap[SZ], Bp[SZ], Am[SZ], Bm[SZ];

// mode 0: Fortran, 1: CBLAS col major, 2: CBLAS row major, 3: complex Fortran.
static void check(int mode, int n, int nrhs) {
  const double h = 1e-6;
  unsigned seed = 71 + 13 * n + 3 * nrhs + mode;
  int cm = mode != 2, es = mode == 3 ? 2 : 1;
  int ipiv[MAXDIM + 1], ipiv0[MAXDIM + 1], ipivp[MAXDIM + 1], ipivm[MAXDIM + 1];
  double sc = n > 0 ? 1.0 / sqrt((double)n) : 1.0;
  for (int i = 0; i < SZ; i++) {
    MA[i] = sc * rnd(&seed);
    MB[i] = rnd(&seed);
    dA0[i] = sc * rnd(&seed);
    dB0[i] = rnd(&seed);
  }
  for (int j = 0; j < n; j++)
    MA[es * lu_idx(cm, (j + 2) % n, j, LDA)] += 3.0;
  for (int i = 0; i < SZ; i++) {
    A[i] = A0[i] = MA[i];
    B[i] = B0[i] = MB[i];
    dA[i] = dA0[i];
    dB[i] = dB0[i];
    Ap[i] = MA[i] + h * dA0[i];
    Bp[i] = MB[i] + h * dB0[i];
    Am[i] = MA[i] - h * dA0[i];
    Bm[i] = MB[i] - h * dB0[i];
  }
  TEST_EQ(ref_solve(mode, n, nrhs, A0, ipiv0, B0), 0);
  TEST_EQ(ref_solve(mode, n, nrhs, Ap, ipivp, Bp), 0);
  TEST_EQ(ref_solve(mode, n, nrhs, Am, ipivm, Bm), 0);

  int info = -1;
  if (mode == 0)
    __enzyme_fwddiff((void *)solve_d, enzyme_const, n, enzyme_const, nrhs,
                     enzyme_dup, A, dA, enzyme_const, LDA, enzyme_const, ipiv,
                     enzyme_dup, B, dB, enzyme_const, LDB, enzyme_const, &info);
  else if (mode == 3)
    __enzyme_fwddiff((void *)solve_z, enzyme_const, n, enzyme_const, nrhs,
                     enzyme_dup, A, dA, enzyme_const, LDA, enzyme_const, ipiv,
                     enzyme_dup, B, dB, enzyme_const, LDB, enzyme_const, &info);
  else
    __enzyme_fwddiff((void *)solve_cblas, enzyme_const, cm ? 102 : 101,
                     enzyme_const, n, enzyme_const, nrhs, enzyme_dup, A, dA,
                     enzyme_const, LDA, enzyme_const, ipiv, enzyme_dup, B, dB,
                     enzyme_const, LDB, enzyme_const, &info);
  TEST_EQ(info, 0);
  for (int j = 0; j < n; j++) {
    TEST_EQ(ipiv[j], ipiv0[j]);
    TEST_EQ(ipivp[j], ipiv0[j]);
    TEST_EQ(ipivm[j], ipiv0[j]);
  }
  for (int i = 0; i < SZ; i++) {
    double fdA = (Ap[i] - Am[i]) / (2 * h);
    double fdB = (Bp[i] - Bm[i]) / (2 * h);
    TEST_EQ(isfinite(A[i]), 1);
    TEST_EQ(isfinite(B[i]), 1);
    TEST_EQ(isfinite(dA[i]), 1);
    TEST_EQ(isfinite(dB[i]), 1);
    APPROX_EQ(A[i], A0[i], 1e-12 * (1.0 + __builtin_fabs(A0[i])));
    APPROX_EQ(B[i], B0[i], 1e-12 * (1.0 + __builtin_fabs(B0[i])));
    APPROX_EQ(dA[i], fdA, 1e-6 * (1.0 + __builtin_fabs(fdA)));
    APPROX_EQ(dB[i], fdB, 1e-6 * (1.0 + __builtin_fabs(fdB)));
  }
}

static void check_activity(int n, int nrhs) {
  const double h = 1e-6;
  unsigned seed = 97 + 7 * n + nrhs;
  int ipiv[MAXDIM + 1], info;
  for (int i = 0; i < LDB * LDB; i++) {
    MA[i] = 0.5 * rnd(&seed);
    MB[i] = rnd(&seed);
    dA0[i] = rnd(&seed);
    dB0[i] = rnd(&seed);
  }
  for (int j = 0; j < n; j++)
    MA[lu_idx(1, (j + 2) % n, j, LDA)] += 3.0;

  for (int actA = 0; actA <= 1; actA++) {
    for (int actB = 0; actB <= 1; actB++) {
      // Static reference (zero shadow for inactive arg).
      for (int i = 0; i < LDB * LDB; i++) {
        A0[i] = MA[i];
        B0[i] = MB[i];
        Ap[i] = actA ? dA0[i] : 0.0;
        Bp[i] = actB ? dB0[i] : 0.0;
      }
      if (actA && actB)
        __enzyme_fwddiff((void *)solve_d, enzyme_const, n, enzyme_const, nrhs,
                         enzyme_dup, A0, Ap, enzyme_const, LDA, enzyme_const,
                         ipiv, enzyme_dup, B0, Bp, enzyme_const, LDB,
                         enzyme_const, &info);
      else if (actA)
        __enzyme_fwddiff((void *)solve_d, enzyme_const, n, enzyme_const, nrhs,
                         enzyme_dup, A0, Ap, enzyme_const, LDA, enzyme_const,
                         ipiv, enzyme_const, B0, enzyme_const, LDB,
                         enzyme_const, &info);
      else if (actB)
        __enzyme_fwddiff((void *)solve_d, enzyme_const, n, enzyme_const, nrhs,
                         enzyme_const, A0, enzyme_const, LDA, enzyme_const,
                         ipiv, enzyme_dup, B0, Bp, enzyme_const, LDB,
                         enzyme_const, &info);
      else
        __enzyme_fwddiff((void *)solve_d, enzyme_const, n, enzyme_const, nrhs,
                         enzyme_const, A0, enzyme_const, LDA, enzyme_const,
                         ipiv, enzyme_const, B0, enzyme_const, LDB,
                         enzyme_const, &info);

      // Compare the static derivatives with central differences for the active
      // operands.
      for (int i = 0; i < LDB * LDB; i++) {
        A[i] = MA[i] + (actA ? h * dA0[i] : 0.0);
        B[i] = MB[i] + (actB ? h * dB0[i] : 0.0);
        Am[i] = MA[i] - (actA ? h * dA0[i] : 0.0);
        Bm[i] = MB[i] - (actB ? h * dB0[i] : 0.0);
      }
      TEST_EQ(ref_solve(0, n, nrhs, A, ipiv, B), 0);
      TEST_EQ(ref_solve(0, n, nrhs, Am, ipiv, Bm), 0);
      for (int i = 0; i < LDB * LDB; i++) {
        if (actA) {
          double fdA = (A[i] - Am[i]) / (2 * h);
          TEST_EQ(isfinite(Ap[i]), 1);
          APPROX_EQ(Ap[i], fdA, 1e-6 * (1.0 + __builtin_fabs(fdA)));
        }
        if (actB) {
          double fdB = (B[i] - Bm[i]) / (2 * h);
          TEST_EQ(isfinite(Bp[i]), 1);
          APPROX_EQ(Bp[i], fdB, 1e-6 * (1.0 + __builtin_fabs(fdB)));
        }
      }

      // Runtime activity: shadow == primal marks an inactive operand.
      for (int i = 0; i < LDB * LDB; i++) {
        A[i] = MA[i];
        B[i] = MB[i];
        dA[i] = dA0[i];
        dB[i] = dB0[i];
      }
      call_rtact(n, nrhs, A, actA ? dA : A, LDA, ipiv, B, actB ? dB : B, LDB,
                 &info);
      for (int i = 0; i < LDB * LDB; i++) {
        TEST_EQ(isfinite(A[i]), 1);
        TEST_EQ(isfinite(B[i]), 1);
        TEST_EQ(isfinite(dA[i]), 1);
        TEST_EQ(isfinite(dB[i]), 1);
        APPROX_EQ(A[i], A0[i], 1e-12);
        APPROX_EQ(B[i], B0[i], 1e-12);
        if (actA) {
          APPROX_EQ(dA[i], Ap[i], 1e-12);
        } else {
          APPROX_EQ(dA[i], dA0[i], 1e-12);
        }
        if (actB) {
          APPROX_EQ(dB[i], Bp[i], 1e-12);
        } else {
          APPROX_EQ(dB[i], dB0[i], 1e-12);
        }
      }
    }
  }

  // Batched forward with mixed runtime activity across lanes:
  // lane 0 has only B active, lane 1 has only A active.
  for (int i = 0; i < LDB * LDB; i++) {
    A0[i] = MA[i];
    B0[i] = MB[i];
    Am[i] = dA0[i];
    Bm[i] = dB0[i];
  }
  __enzyme_fwddiff((void *)solve_d, enzyme_const, n, enzyme_const, nrhs,
                   enzyme_const, A0, enzyme_const, LDA, enzyme_const, ipiv,
                   enzyme_dup, B0, Bm, enzyme_const, LDB, enzyme_const, &info);
  for (int i = 0; i < LDB * LDB; i++) {
    A0[i] = MA[i];
    B0[i] = MB[i];
  }
  __enzyme_fwddiff((void *)solve_d, enzyme_const, n, enzyme_const, nrhs,
                   enzyme_dup, A0, Am, enzyme_const, LDA, enzyme_const, ipiv,
                   enzyme_const, B0, enzyme_const, LDB, enzyme_const, &info);
  for (int i = 0; i < LDB * LDB; i++) {
    A[i] = MA[i];
    B[i] = MB[i];
    dA[i] = dA0[i];
    dB[i] = dB0[i];
  }
  call_rtact_vec(n, nrhs, A, A, dA, LDA, ipiv, B, dB, B, LDB, &info);
  for (int i = 0; i < LDB * LDB; i++) {
    TEST_EQ(isfinite(dA[i]), 1);
    TEST_EQ(isfinite(dB[i]), 1);
    APPROX_EQ(A[i], A0[i], 1e-12);
    APPROX_EQ(B[i], B0[i], 1e-12);
    APPROX_EQ(dB[i], Bm[i], 1e-12);
    APPROX_EQ(dA[i], Am[i], 1e-12);
  }
}

int main(void) {
  const int ns[] = {0, 1, 2, 5, 33, 64, 65, 100};
  const int rhss[] = {0, 1, 3};
  for (int mode = 0; mode < 4; mode++)
    for (int i = 0; i < (int)(sizeof(ns) / sizeof(ns[0])); i++)
      for (int j = 0; j < (int)(sizeof(rhss) / sizeof(rhss[0])); j++)
        check(mode, ns[i], rhss[j]);

  check_activity(0, 1);
  check_activity(1, 1);
  check_activity(5, 1);
  check_activity(5, 3);
  check_activity(65, 1);
  check_activity(65, 3);

  printf("ALL PASSED\n");
  return 0;
}
