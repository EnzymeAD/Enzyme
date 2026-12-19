// RUN: if [ %llvmver -ge 12 ]; then %clang -O0 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O1 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O3 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme -mllvm -enzyme-inline=1 | %lli - ; fi

// Reverse mode of syrk (symmetric rank-k update):
//   C := alpha * A * A^T + beta * C  (trans == 'N')
//   C := alpha * A^T * A + beta * C  (trans == 'T')
// Tests Fortran, CBLAS ColMajor, and CBLAS RowMajor, upper and lower storage,
// normal and transposed A, padded leading dimensions, alpha == 0, beta == 0/1,
// and runtime activity.

#define ENZ_HEADERS 1
#include "../test_utils.h"
#include <math.h>
#include <string.h>

extern int enzyme_const;
extern int enzyme_dup;
extern int enzyme_runtime_activity;
extern void __enzyme_autodiff(void *, ...);

enum CBLAS_ORDER { CblasRowMajor = 101, CblasColMajor = 102 };
enum CBLAS_TRANSPOSE { CblasNoTrans = 111, CblasTrans = 112 };
enum CBLAS_UPLO { CblasUpper = 121, CblasLower = 122 };
enum CBLAS_SIDE { CblasLeft = 141, CblasRight = 142 };

static int idx_mat(int rowmajor, int r, int c, int ld) {
  return rowmajor ? r * ld + c : c * ld + r;
}

static void ref_dscal(int n, double alpha, double *x, int incx) {
  if (n <= 0 || incx <= 0)
    return;
  for (int i = 0; i < n; i++)
    x[i * incx] *= alpha;
}

static void ref_dsyrk(int rowmajor, int upper, int trans, int n, int k,
                      double alpha, const double *A, int lda, double beta,
                      double *C, int ldc) {
  for (int i = 0; i < n; i++) {
    int j0 = upper ? i : 0;
    int j1 = upper ? n : i + 1;
    for (int j = j0; j < j1; j++) {
      double sum = 0.0;
      if (alpha != 0.0) {
        for (int p = 0; p < k; p++) {
          double aip = trans ? A[idx_mat(rowmajor, p, i, lda)]
                             : A[idx_mat(rowmajor, i, p, lda)];
          double ajp = trans ? A[idx_mat(rowmajor, p, j, lda)]
                             : A[idx_mat(rowmajor, j, p, lda)];
          sum += aip * ajp;
        }
      }
      int cij = idx_mat(rowmajor, i, j, ldc);
      C[cij] = (beta == 0.0 ? 0.0 : beta * C[cij]) + alpha * sum;
    }
  }
}

static void ref_dsymm(int rowmajor, int left, int upper, int m, int n,
                      double alpha, const double *A, int lda, const double *B,
                      int ldb, double beta, double *C, int ldc) {
  int ka = left ? m : n;
  for (int i = 0; i < m; i++) {
    for (int j = 0; j < n; j++) {
      double sum = 0.0;
      if (alpha != 0.0) {
        for (int p = 0; p < ka; p++) {
          int ai = left ? i : p;
          int aj = left ? p : j;
          int ar = upper ? (ai <= aj ? ai : aj) : (ai >= aj ? ai : aj);
          int ac = upper ? (ai <= aj ? aj : ai) : (ai >= aj ? aj : ai);
          double aval = A[idx_mat(rowmajor, ar, ac, lda)];
          double bval = left ? B[idx_mat(rowmajor, p, j, ldb)]
                             : B[idx_mat(rowmajor, i, p, ldb)];
          sum += aval * bval;
        }
      }
      int cij = idx_mat(rowmajor, i, j, ldc);
      C[cij] = (beta == 0.0 ? 0.0 : beta * C[cij]) + alpha * sum;
    }
  }
}

__attribute__((noinline)) void dscal_(const int *n, const double *alpha,
                                      double *x, const int *incx) {
  ref_dscal(*n, *alpha, x, *incx);
}

__attribute__((noinline)) void dsyrk_(const char *uplo, const char *trans,
                                      const int *n, const int *k,
                                      const double *alpha, const double *A,
                                      const int *lda, const double *beta,
                                      double *C, const int *ldc) {
  int upper = (*uplo == 'U' || *uplo == 'u');
  int is_t = (*trans == 'T' || *trans == 't' || *trans == 'C' || *trans == 'c');
  ref_dsyrk(0, upper, is_t, *n, *k, *alpha, A, *lda, *beta, C, *ldc);
}

__attribute__((noinline)) void
dsymm_(const char *side, const char *uplo, const int *m, const int *n,
       const double *alpha, const double *A, const int *lda, const double *B,
       const int *ldb, const double *beta, double *C, const int *ldc) {
  int left = (*side == 'L' || *side == 'l');
  int upper = (*uplo == 'U' || *uplo == 'u');
  ref_dsymm(0, left, upper, *m, *n, *alpha, A, *lda, B, *ldb, *beta, C, *ldc);
}

__attribute__((noinline)) void cblas_dscal(int n, double alpha, double *x,
                                           int incx) {
  ref_dscal(n, alpha, x, incx);
}

__attribute__((noinline)) void
cblas_dsyrk(int order, int uplo, int trans, int n, int k, double alpha,
            const double *A, int lda, double beta, double *C, int ldc) {
  if (order != CblasRowMajor && order != CblasColMajor)
    abort();
  if (uplo != CblasUpper && uplo != CblasLower)
    abort();
  if (trans != CblasNoTrans && trans != CblasTrans)
    abort();
  ref_dsyrk(order == CblasRowMajor, uplo == CblasUpper, trans == CblasTrans, n,
            k, alpha, A, lda, beta, C, ldc);
}

__attribute__((noinline)) void cblas_dsymm(int order, int side, int uplo, int m,
                                           int n, double alpha, const double *A,
                                           int lda, const double *B, int ldb,
                                           double beta, double *C, int ldc) {
  if (order != CblasRowMajor && order != CblasColMajor)
    abort();
  if (side != CblasLeft && side != CblasRight)
    abort();
  if (uplo != CblasUpper && uplo != CblasLower)
    abort();
  ref_dsymm(order == CblasRowMajor, side == CblasLeft, uplo == CblasUpper, m, n,
            alpha, A, lda, B, ldb, beta, C, ldc);
}

static void f_fortran(int uplo_c, int trans_c, int n, int k,
                      const double *alpha, const double *A, int lda,
                      const double *beta, double *C, int ldc) {
  char u = (char)uplo_c;
  char t = (char)trans_c;
  dsyrk_(&u, &t, &n, &k, alpha, A, &lda, beta, C, &ldc);
}

static void f_cblas(int order, int uplo, int trans, int n, int k, double alpha,
                    const double *A, int lda, double beta, double *C, int ldc) {
  cblas_dsyrk(order, uplo, trans, n, k, alpha, A, lda, beta, C, ldc);
}

static void check_case(int is_cblas, int rowmajor, int upper, int trans, int n,
                       int k, int padA, int padC, double alpha, double beta) {
  int rowsA = trans ? k : n;
  int colsA = trans ? n : k;
  int lda = (rowmajor ? colsA : rowsA) + padA;
  int ldc = n + padC;
  int sizeA = (rowmajor ? rowsA : colsA) * lda;
  int sizeC = n * ldc;

  double A[128], dA[128], dA_ref[128];
  double C[128], dC[128], dC_init[128], dC_ref[128];

  for (int i = 0; i < sizeA; i++) {
    A[i] = 0.3 * sin(1.1 * i + 0.4) + 0.1 * ((i % 7) - 3);
    dA[i] = 0.2 * cos(0.7 * i + 0.2);
    dA_ref[i] = dA[i];
  }
  for (int i = 0; i < sizeC; i++) {
    C[i] = 0.5 * sin(0.9 * i + 0.1);
    dC[i] = 0.4 * cos(1.3 * i + 0.5);
    dC_init[i] = dC[i];
    dC_ref[i] = dC[i];
  }

  // Fill unused triangle of dC with a sentinel (or NaN when beta == 0) to
  // verify it is never read or overwritten.
  for (int i = 0; i < n; i++) {
    for (int j = 0; j < n; j++) {
      int in_tri = upper ? (i <= j) : (i >= j);
      if (!in_tri) {
        int idx = idx_mat(rowmajor, i, j, ldc);
        dC[idx] = dC_init[idx] = dC_ref[idx] = 12345.0;
      }
    }
  }

  // Analytical reference:
  //   S_ij = dC_init_stored(i,j) for i != j, and 2 * dC_init(i,i) for i == j
  //   dA_ref += alpha * S * A (trans == 0) or alpha * A * S (trans == 1)
  //   tri(dC_ref) = beta * tri(dC_init)
  for (int i = 0; i < rowsA; i++) {
    for (int j = 0; j < colsA; j++) {
      double acc = 0.0;
      if (alpha != 0.0) {
        for (int p = 0; p < n; p++) {
          int si = trans ? j : i;
          int sj = p;
          int sr = upper ? (si <= sj ? si : sj) : (si >= sj ? si : sj);
          int sc = upper ? (si <= sj ? sj : si) : (si >= sj ? sj : si);
          double s = dC_init[idx_mat(rowmajor, sr, sc, ldc)];
          if (si == sj)
            s *= 2.0;
          double aval = trans ? A[idx_mat(rowmajor, i, p, lda)]
                              : A[idx_mat(rowmajor, p, j, lda)];
          acc += s * aval;
        }
      }
      dA_ref[idx_mat(rowmajor, i, j, lda)] += alpha * acc;
    }
  }
  for (int i = 0; i < n; i++) {
    for (int j = 0; j < n; j++) {
      int in_tri = upper ? (i <= j) : (i >= j);
      if (in_tri) {
        int idx = idx_mat(rowmajor, i, j, ldc);
        dC_ref[idx] = (beta == 0.0) ? 0.0 : beta * dC_init[idx];
      }
    }
  }

  if (is_cblas) {
    int order = rowmajor ? CblasRowMajor : CblasColMajor;
    int uplo = upper ? CblasUpper : CblasLower;
    int tr = trans ? CblasTrans : CblasNoTrans;
    __enzyme_autodiff((void *)f_cblas, enzyme_const, order, enzyme_const, uplo,
                      enzyme_const, tr, enzyme_const, n, enzyme_const, k,
                      enzyme_const, alpha, enzyme_dup, A, dA, enzyme_const, lda,
                      enzyme_const, beta, enzyme_dup, C, dC, enzyme_const, ldc);
  } else {
    int uplo = upper ? 'U' : 'L';
    int tr = trans ? 'T' : 'N';
    __enzyme_autodiff((void *)f_fortran, enzyme_const, uplo, enzyme_const, tr,
                      enzyme_const, n, enzyme_const, k, enzyme_const, &alpha,
                      enzyme_dup, A, dA, enzyme_const, lda, enzyme_const, &beta,
                      enzyme_dup, C, dC, enzyme_const, ldc);
  }

  for (int i = 0; i < sizeA; i++)
    APPROX_EQ(dA[i], dA_ref[i], 1e-10);
  for (int i = 0; i < sizeC; i++)
    APPROX_EQ(dC[i], dC_ref[i], 1e-10);
}

static void check_runtime_activity(void) {
  int n = 4, k = 3, lda = 4, ldc = 4;
  double A[16], A_orig[16], dA[16], C[16], C_ref[16], dC[16];
  for (int i = 0; i < 16; i++) {
    A[i] = A_orig[i] = 0.25 * (i + 1);
    dA[i] = 0.0;
    C[i] = C_ref[i] = 0.1 * (i + 1);
    dC[i] = 0.5 * (i + 1);
  }
  // A is runtime-inactive (dA == A); A must not be overwritten.
  __enzyme_autodiff((void *)f_cblas, enzyme_runtime_activity, enzyme_const,
                    CblasColMajor, enzyme_const, CblasLower, enzyme_const,
                    CblasNoTrans, enzyme_const, n, enzyme_const, k,
                    enzyme_const, 1.5, enzyme_dup, A, A, enzyme_const, lda,
                    enzyme_const, 0.5, enzyme_dup, C, dC, enzyme_const, ldc);
  for (int i = 0; i < 12; i++)
    APPROX_EQ(A[i], A_orig[i], 1e-12);

  // C is runtime-inactive (dC == C); dA must remain zero and C must hold the
  // primal result (not scaled by beta).
  ref_dsyrk(0, 0, 0, n, k, 1.5, A, lda, 0.5, C_ref, ldc);
  for (int i = 0; i < 16; i++)
    C[i] = 0.1 * (i + 1);
  __enzyme_autodiff((void *)f_cblas, enzyme_runtime_activity, enzyme_const,
                    CblasColMajor, enzyme_const, CblasLower, enzyme_const,
                    CblasNoTrans, enzyme_const, n, enzyme_const, k,
                    enzyme_const, 1.5, enzyme_dup, A, dA, enzyme_const, lda,
                    enzyme_const, 0.5, enzyme_dup, C, C, enzyme_const, ldc);
  for (int i = 0; i < 12; i++)
    APPROX_EQ(dA[i], 0.0, 1e-12);
  for (int i = 0; i < 16; i++)
    APPROX_EQ(C[i], C_ref[i], 1e-12);
}

int main(void) {
  double alphas[] = {2.5, 0.0};
  double betas[] = {0.0, 1.0, 0.7};

  for (int ia = 0; ia < 2; ia++) {
    for (int ib = 0; ib < 3; ib++) {
      for (int upper = 0; upper <= 1; upper++) {
        for (int trans = 0; trans <= 1; trans++) {
          // Fortran (column-major), rectangular n=4, k=6 with padding.
          check_case(0, 0, upper, trans, 4, 6, 2, 1, alphas[ia], betas[ib]);
          // CBLAS ColMajor, rectangular n=5, k=3 with padding.
          check_case(1, 0, upper, trans, 5, 3, 1, 2, alphas[ia], betas[ib]);
          // CBLAS RowMajor, rectangular n=4, k=6 with padding.
          check_case(1, 1, upper, trans, 4, 6, 2, 1, alphas[ia], betas[ib]);
          // Edge case n=1, k=3.
          check_case(1, 0, upper, trans, 1, 3, 0, 0, alphas[ia], betas[ib]);
        }
      }
    }
  }
  check_runtime_activity();
  return 0;
}
