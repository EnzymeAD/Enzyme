// RUN: if [ %llvmver -ge 12 ]; then %clang -O0 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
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
extern void __enzyme_autodiff(void *, ...);

enum {
  CblasColMajor = 102,
  CblasNoTrans = 111,
  CblasTrans = 112,
  CblasConjTrans = 113,
  CblasUpper = 121,
  CblasLower = 122,
  CblasNonUnit = 131,
  CblasUnit = 132,
  CblasLeft = 141,
  CblasRight = 142
};

static inline double tri_get(int uplo, int trans, int diag, int r, int c,
                             const double *A, int lda) {
  int i = (trans == CblasNoTrans) ? r : c;
  int j = (trans == CblasNoTrans) ? c : r;
  if (uplo == CblasUpper && i > j)
    return 0.0;
  if (uplo == CblasLower && i < j)
    return 0.0;
  if (diag == CblasUnit && i == j)
    return 1.0;
  return A[i + j * lda];
}

__attribute__((noinline)) void cblas_dcopy(int n, const double *x, int ix,
                                           double *y, int iy) {
  for (int i = 0; i < n; i++)
    y[i * iy] = x[i * ix];
}

__attribute__((noinline)) void cblas_daxpy(int n, double a, const double *x,
                                           int ix, double *y, int iy) {
  for (int i = 0; i < n; i++)
    y[i * iy] += a * x[i * ix];
}

__attribute__((noinline)) void cblas_dscal(int n, double a, double *x, int ix) {
  for (int i = 0; i < n; i++)
    x[i * ix] *= a;
}

__attribute__((noinline)) void cblas_dgemv(int layout, int trans, int m, int n,
                                           double alpha, const double *A,
                                           int lda, const double *x, int ix,
                                           double beta, double *y, int iy) {
  if (layout != CblasColMajor)
    abort();
  if (trans != CblasNoTrans && trans != CblasTrans && trans != CblasConjTrans)
    abort();
  int rows = (trans == CblasNoTrans) ? m : n;
  int cols = (trans == CblasNoTrans) ? n : m;
  for (int i = 0; i < rows; i++) {
    double s = 0.0;
    for (int j = 0; j < cols; j++)
      s += A[(trans == CblasNoTrans) ? (i + j * lda) : (j + i * lda)] *
           x[j * ix];
    y[i * iy] = beta * y[i * iy] + alpha * s;
  }
}

__attribute__((noinline)) void cblas_dtrmv(int layout, int uplo, int trans,
                                           int diag, int n, const double *A,
                                           int lda, double *x, int ix) {
  if (layout != CblasColMajor)
    abort();
  if (trans != CblasNoTrans && trans != CblasTrans && trans != CblasConjTrans)
    abort();
  if (diag != CblasNonUnit && diag != CblasUnit)
    abort();
  double tmp[16] = {0};
  for (int i = 0; i < n; i++)
    for (int j = 0; j < n; j++)
      tmp[i] += tri_get(uplo, trans, diag, i, j, A, lda) * x[j * ix];
  for (int i = 0; i < n; i++)
    x[i * ix] = tmp[i];
}

__attribute__((noinline)) void cblas_dtrmm(int layout, int side, int uplo,
                                           int trans, int diag, int m, int n,
                                           double alpha, const double *A,
                                           int lda, double *B, int ldb) {
  if (layout != CblasColMajor)
    abort();
  if (side != CblasLeft && side != CblasRight)
    abort();
  if (trans != CblasNoTrans && trans != CblasTrans && trans != CblasConjTrans)
    abort();
  if (diag != CblasNonUnit && diag != CblasUnit)
    abort();
  double tmp[64] = {0};
  int k = (side == CblasLeft) ? m : n;
  for (int i = 0; i < m; i++)
    for (int j = 0; j < n; j++) {
      double s = 0.0;
      for (int p = 0; p < k; p++)
        s += (side == CblasLeft)
                 ? tri_get(uplo, trans, diag, i, p, A, lda) * B[p + j * ldb]
                 : B[i + p * ldb] * tri_get(uplo, trans, diag, p, j, A, lda);
      tmp[i + j * m] = alpha * s;
    }
  for (int j = 0; j < n; j++)
    for (int i = 0; i < m; i++)
      B[i + j * ldb] = tmp[i + j * m];
}

__attribute__((noinline)) void
cblas_dgemm(int layout, int ta, int tb, int m, int n, int k, double alpha,
            const double *A, int lda, const double *B, int ldb, double beta,
            double *C, int ldc) {
  if (layout != CblasColMajor)
    abort();
  for (int j = 0; j < n; j++)
    for (int i = 0; i < m; i++) {
      double s = 0.0;
      for (int p = 0; p < k; p++) {
        double a = (ta == CblasNoTrans) ? A[i + p * lda] : A[p + i * lda];
        double b = (tb == CblasNoTrans) ? B[p + j * ldb] : B[j + p * ldb];
        s += a * b;
      }
      C[i + j * ldc] = (beta == 0.0 ? 0.0 : beta * C[i + j * ldc]) + alpha * s;
    }
}

__attribute__((noinline)) void cblas_dtrsm(int layout, int side, int uplo,
                                           int trans, int diag, int m, int n,
                                           double alpha, const double *A,
                                           int lda, double *B, int ldb) {
  if (layout != CblasColMajor)
    abort();
  if (side != CblasLeft && side != CblasRight)
    abort();
  if (trans != CblasNoTrans && trans != CblasTrans && trans != CblasConjTrans)
    abort();
  if (diag != CblasNonUnit && diag != CblasUnit)
    abort();
  int isUpper = (uplo == CblasUpper) == (trans == CblasNoTrans);
  if (side == CblasLeft) {
    for (int j = 0; j < n; j++)
      for (int t = 0; t < m; t++) {
        int i = isUpper ? (m - 1 - t) : t;
        double s = alpha * B[i + j * ldb];
        for (int p = 0; p < t; p++) {
          int q = isUpper ? (m - 1 - p) : p;
          s -= tri_get(uplo, trans, diag, i, q, A, lda) * B[q + j * ldb];
        }
        B[i + j * ldb] = s / tri_get(uplo, trans, diag, i, i, A, lda);
      }
  } else {
    for (int i = 0; i < m; i++)
      for (int t = 0; t < n; t++) {
        int j = isUpper ? t : (n - 1 - t);
        double s = alpha * B[i + j * ldb];
        for (int p = 0; p < t; p++) {
          int q = isUpper ? p : (n - 1 - p);
          s -= B[i + q * ldb] * tri_get(uplo, trans, diag, q, j, A, lda);
        }
        B[i + j * ldb] = s / tri_get(uplo, trans, diag, j, j, A, lda);
      }
  }
}

static void f_trmv(int uplo, int trans, int diag, int n, double *A, double *x) {
  cblas_dtrmv(CblasColMajor, uplo, trans, diag, n, A, n, x, 1);
}

static void f_trmm_ow(int side, int uplo, int trans, int diag, int m, int n,
                      double *A, int lda, double *B, int ldb) {
  cblas_dtrmm(CblasColMajor, side, uplo, trans, diag, m, n, 1.5, A, lda, B,
              ldb);
  A[0] = -999.0;
}

static void f_trsm_ow(int side, int uplo, int trans, int diag, int m, int n,
                      double *A, int lda, double *B, int ldb) {
  cblas_dtrsm(CblasColMajor, side, uplo, trans, diag, m, n, 1.5, A, lda, B,
              ldb);
  A[0] = -999.0;
}

int main(void) {
  const double eps = 1e-6, tol = 1e-6;
  const int uplos[2] = {CblasUpper, CblasLower};
  const int transs[3] = {CblasNoTrans, CblasTrans, CblasConjTrans};
  const int diags[2] = {CblasNonUnit, CblasUnit};
  const int sides[2] = {CblasLeft, CblasRight};

  // trmv with CBLAS i32 enums (exercises transpose(113)).
  for (int iu = 0; iu < 2; iu++)
    for (int it = 0; it < 3; it++)
      for (int id = 0; id < 2; id++) {
        int n = 3;
        double A[9] = {2.1, 0.3, -0.2, 0.4, 1.7, 0.5, -0.1, 0.6, 1.9};
        double x0[3] = {0.7, -1.1, 0.4}, w[3] = {1.2, -0.5, 0.8};
        double x[3], dA[9] = {0}, dx[3];
        memcpy(x, x0, sizeof(x));
        memcpy(dx, w, sizeof(dx));
        __enzyme_autodiff((void *)f_trmv, enzyme_const, uplos[iu], enzyme_const,
                          transs[it], enzyme_const, diags[id], enzyme_const, n,
                          enzyme_dup, A, dA, enzyme_dup, x, dx);
        for (int p = 0; p < 9; p++) {
          double Ap[9], xp[3], xm[3], sp = 0, sm = 0;
          memcpy(Ap, A, sizeof(Ap));
          Ap[p] += eps;
          memcpy(xp, x0, sizeof(xp));
          cblas_dtrmv(CblasColMajor, uplos[iu], transs[it], diags[id], n, Ap, n,
                      xp, 1);
          Ap[p] -= 2 * eps;
          memcpy(xm, x0, sizeof(xm));
          cblas_dtrmv(CblasColMajor, uplos[iu], transs[it], diags[id], n, Ap, n,
                      xm, 1);
          for (int i = 0; i < n; i++) {
            sp += w[i] * xp[i];
            sm += w[i] * xm[i];
          }
          APPROX_EQ(dA[p], (sp - sm) / (2 * eps), tol);
        }
        for (int p = 0; p < n; p++) {
          double xp[3], xm[3], sp = 0, sm = 0;
          memcpy(xp, x0, sizeof(xp));
          xp[p] += eps;
          cblas_dtrmv(CblasColMajor, uplos[iu], transs[it], diags[id], n, A, n,
                      xp, 1);
          memcpy(xm, x0, sizeof(xm));
          xm[p] -= eps;
          cblas_dtrmv(CblasColMajor, uplos[iu], transs[it], diags[id], n, A, n,
                      xm, 1);
          for (int i = 0; i < n; i++) {
            sp += w[i] * xp[i];
            sm += w[i] * xm[i];
          }
          APPROX_EQ(dx[p], (sp - sm) / (2 * eps), tol);
        }
      }

  // trmm & trsm with CblasRight, m != n, padded lda/ldb, and overwritten A.
  for (int is = 0; is < 2; is++)
    for (int iu = 0; iu < 2; iu++)
      for (int it = 0; it < 3; it++)
        for (int id = 0; id < 2; id++) {
          int m = 4, n = 2, k = (sides[is] == CblasLeft) ? m : n;
          int lda = k + 1, ldb = m + 1;
          double A0[30], B0[20], w[20];
          for (int i = 0; i < 30; i++)
            A0[i] = 0.2 * ((i % 7) - 3) + 0.05 * i;
          for (int i = 0; i < k; i++)
            A0[i + i * lda] = 2.0 + 0.3 * i;
          for (int i = 0; i < 20; i++) {
            B0[i] = 0.3 * ((i % 5) - 2) + 0.1;
            w[i] = (i % ldb < m && i / ldb < n) ? (0.4 * ((i % 3) - 1) + 0.25)
                                                : 0.0;
          }
          for (int kind = 0; kind < 2; kind++) {
            double A[30], dA[30] = {0}, B[20], dB[20];
            memcpy(A, A0, sizeof(A));
            memcpy(B, B0, sizeof(B));
            memcpy(dB, w, sizeof(dB));
            dA[0] = 7.0; // zeroed by reverse of A[0] = -999.0 before adjoint
            __enzyme_autodiff(kind == 0 ? (void *)f_trmm_ow : (void *)f_trsm_ow,
                              enzyme_const, sides[is], enzyme_const, uplos[iu],
                              enzyme_const, transs[it], enzyme_const, diags[id],
                              enzyme_const, m, enzyme_const, n, enzyme_dup, A,
                              dA, enzyme_const, lda, enzyme_dup, B, dB,
                              enzyme_const, ldb);
            for (int c = 0; c < k; c++)
              for (int r = 0; r < k; r++) {
                int p = r + c * lda;
                double Ap[30], Bp[20], Bm[20], sp = 0, sm = 0;
                memcpy(Ap, A0, sizeof(Ap));
                Ap[p] += eps;
                memcpy(Bp, B0, sizeof(Bp));
                (kind == 0 ? cblas_dtrmm : cblas_dtrsm)(
                    CblasColMajor, sides[is], uplos[iu], transs[it], diags[id],
                    m, n, 1.5, Ap, lda, Bp, ldb);
                Ap[p] -= 2 * eps;
                memcpy(Bm, B0, sizeof(Bm));
                (kind == 0 ? cblas_dtrmm : cblas_dtrsm)(
                    CblasColMajor, sides[is], uplos[iu], transs[it], diags[id],
                    m, n, 1.5, Ap, lda, Bm, ldb);
                for (int q = 0; q < ldb * n; q++) {
                  sp += w[q] * Bp[q];
                  sm += w[q] * Bm[q];
                }
                APPROX_EQ(dA[p], (sp - sm) / (2 * eps), tol);
              }
            for (int c = 0; c < n; c++)
              for (int r = 0; r < m; r++) {
                int p = r + c * ldb;
                double Bp[20], Bm[20], sp = 0, sm = 0;
                memcpy(Bp, B0, sizeof(Bp));
                Bp[p] += eps;
                (kind == 0 ? cblas_dtrmm : cblas_dtrsm)(
                    CblasColMajor, sides[is], uplos[iu], transs[it], diags[id],
                    m, n, 1.5, A0, lda, Bp, ldb);
                memcpy(Bm, B0, sizeof(Bm));
                Bm[p] -= eps;
                (kind == 0 ? cblas_dtrmm : cblas_dtrsm)(
                    CblasColMajor, sides[is], uplos[iu], transs[it], diags[id],
                    m, n, 1.5, A0, lda, Bm, ldb);
                for (int q = 0; q < ldb * n; q++) {
                  sp += w[q] * Bp[q];
                  sm += w[q] * Bm[q];
                }
                APPROX_EQ(dB[p], (sp - sm) / (2 * eps), tol);
              }
          }
        }
  printf("ALL PASSED\n");
  return 0;
}
