// RUN: if [ %llvmver -ge 12 ]; then %clang -O0 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O1 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O3 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme -mllvm -enzyme-inline=1 | %lli - ; fi

#define ENZ_HEADERS 1
#include "../test_utils.h"
#include <assert.h>
#include <math.h>
#include <string.h>

extern int enzyme_dup, enzyme_const;
extern void __enzyme_fwddiff(void *, ...);

static int scal_calls = 0;

typedef struct {
  double r, i;
} zc;

static inline zc zmul(zc a, zc b) {
  zc c = {a.r * b.r - a.i * b.i, a.r * b.i + a.i * b.r};
  return c;
}
static inline zc zadd(zc a, zc b) {
  zc c = {a.r + b.r, a.i + b.i};
  return c;
}

__attribute__((noinline)) void dscal_(const int *n, const double *a, double *x,
                                      const int *ix) {
  scal_calls++;
  for (int i = 0; i < *n; i++)
    x[i * (*ix)] *= *a;
}

__attribute__((noinline)) void daxpy_(const int *n, const double *a,
                                      const double *x, const int *ix, double *y,
                                      const int *iy) {
  for (int i = 0; i < *n; i++)
    y[i * (*iy)] += (*a) * x[i * (*ix)];
}

__attribute__((noinline)) void dcopy_(const int *n, const double *x,
                                      const int *ix, double *y, const int *iy) {
  for (int i = 0; i < *n; i++)
    y[i * (*iy)] = x[i * (*ix)];
}

__attribute__((noinline)) void
dtrmm_(const char *side, const char *uplo, const char *trans, const char *diag,
       const int *m, const int *n, const double *alpha, const double *A,
       const int *lda, double *B, const int *ldb, int l1, int l2, int l3,
       int l4) {
  (void)side;
  (void)uplo;
  (void)trans;
  (void)diag;
  (void)l1;
  (void)l2;
  (void)l3;
  (void)l4;
  double tmp[16] = {0};
  if (*alpha != 0.0) {
    for (int j = 0; j < *n; j++)
      for (int i = 0; i < *m; i++) {
        double s = 0.0;
        for (int k = i; k < *m; k++)
          s += A[i + k * (*lda)] * B[k + j * (*ldb)];
        tmp[i + j * (*m)] = (*alpha) * s;
      }
  }
  for (int j = 0; j < *n; j++)
    for (int i = 0; i < *m; i++)
      B[i + j * (*ldb)] = tmp[i + j * (*m)];
}

__attribute__((noinline)) void
dtrsm_(const char *side, const char *uplo, const char *trans, const char *diag,
       const int *m, const int *n, const double *alpha, const double *A,
       const int *lda, double *B, const int *ldb, int l1, int l2, int l3,
       int l4) {
  (void)side;
  (void)uplo;
  (void)trans;
  (void)diag;
  (void)l1;
  (void)l2;
  (void)l3;
  (void)l4;
  for (int j = 0; j < *n; j++) {
    for (int i = *m - 1; i >= 0; i--) {
      if (*alpha == 0.0) {
        B[i + j * (*ldb)] = 0.0;
        continue;
      }
      double s = (*alpha) * B[i + j * (*ldb)];
      for (int k = i + 1; k < *m; k++)
        s -= A[i + k * (*lda)] * B[k + j * (*ldb)];
      B[i + j * (*ldb)] = s / A[i + i * (*lda)];
    }
  }
}

__attribute__((noinline)) void
dtrmv_(const char *uplo, const char *trans, const char *diag, const int *n,
       const double *A, const int *lda, double *x, const int *incx, int l1,
       int l2, int l3) {
  (void)uplo;
  (void)trans;
  (void)diag;
  (void)l1;
  (void)l2;
  (void)l3;
  double tmp[16] = {0};
  for (int i = 0; i < *n; i++) {
    double s = 0.0;
    for (int k = i; k < *n; k++)
      s += A[i + k * (*lda)] * x[k * (*incx)];
    tmp[i] = s;
  }
  for (int i = 0; i < *n; i++)
    x[i * (*incx)] = tmp[i];
}

__attribute__((noinline)) void zscal_(const int *n, const zc *a, zc *x,
                                      const int *ix) {
  scal_calls++;
  for (int i = 0; i < *n; i++)
    x[i * (*ix)] = zmul(*a, x[i * (*ix)]);
}

__attribute__((noinline)) void zaxpy_(const int *n, const zc *a, const zc *x,
                                      const int *ix, zc *y, const int *iy) {
  for (int i = 0; i < *n; i++)
    y[i * (*iy)] = zadd(y[i * (*iy)], zmul(*a, x[i * (*ix)]));
}

__attribute__((noinline)) void
ztrmm_(const char *side, const char *uplo, const char *trans, const char *diag,
       const int *m, const int *n, const zc *alpha, const zc *A, const int *lda,
       zc *B, const int *ldb, int l1, int l2, int l3, int l4) {
  (void)side;
  (void)uplo;
  (void)trans;
  (void)diag;
  (void)l1;
  (void)l2;
  (void)l3;
  (void)l4;
  zc tmp[16];
  memset(tmp, 0, sizeof(tmp));
  if (alpha->r != 0.0 || alpha->i != 0.0) {
    for (int j = 0; j < *n; j++)
      for (int i = 0; i < *m; i++) {
        zc s = {0.0, 0.0};
        for (int k = i; k < *m; k++)
          s = zadd(s, zmul(A[i + k * (*lda)], B[k + j * (*ldb)]));
        tmp[i + j * (*m)] = zmul(*alpha, s);
      }
  }
  for (int j = 0; j < *n; j++)
    for (int i = 0; i < *m; i++)
      B[i + j * (*ldb)] = tmp[i + j * (*m)];
}

__attribute__((noinline)) void cblas_dscal(int n, double a, double *x, int ix) {
  scal_calls++;
  for (int i = 0; i < n; i++)
    x[i * ix] *= a;
}

__attribute__((noinline)) void cblas_daxpy(int n, double a, const double *x,
                                           int ix, double *y, int iy) {
  for (int i = 0; i < n; i++)
    y[i * iy] += a * x[i * ix];
}

__attribute__((noinline)) void cblas_dcopy(int n, const double *x, int ix,
                                           double *y, int iy) {
  for (int i = 0; i < n; i++)
    y[i * iy] = x[i * ix];
}

__attribute__((noinline)) void cblas_dtrmm(int layout, int side, int uplo,
                                           int trans, int diag, int m, int n,
                                           double alpha, const double *A,
                                           int lda, double *B, int ldb) {
  (void)layout;
  (void)side;
  (void)uplo;
  (void)trans;
  (void)diag;
  int cm = (layout == 102);
  double tmp[16] = {0};
  if (alpha != 0.0) {
    for (int j = 0; j < n; j++)
      for (int i = 0; i < m; i++) {
        double s = 0.0;
        for (int k = i; k < m; k++)
          s += A[cm ? (i + k * lda) : (i * lda + k)] *
               B[cm ? (k + j * ldb) : (k * ldb + j)];
        tmp[i + j * m] = alpha * s;
      }
  }
  for (int j = 0; j < n; j++)
    for (int i = 0; i < m; i++)
      B[cm ? (i + j * ldb) : (i * ldb + j)] = tmp[i + j * m];
}

static void f_dtrmm(const double *a, const double *A, double *B, int m, int n,
                    int ldb) {
  char s = 'L', u = 'U', t = 'N', d = 'N';
  dtrmm_(&s, &u, &t, &d, &m, &n, a, A, &m, B, &ldb, 1, 1, 1, 1);
}

static void f_dtrsm(const double *a, const double *A, double *B, int m, int n,
                    int ldb) {
  char s = 'L', u = 'U', t = 'N', d = 'N';
  dtrsm_(&s, &u, &t, &d, &m, &n, a, A, &m, B, &ldb, 1, 1, 1, 1);
}

static void f_ztrmm(const zc *a, const zc *A, zc *B, int m, int n, int ldb) {
  char s = 'L', u = 'U', t = 'N', d = 'N';
  ztrmm_(&s, &u, &t, &d, &m, &n, a, A, &m, B, &ldb, 1, 1, 1, 1);
}

static void f_cblas_trmm(int layout, double a, const double *A, int lda,
                         double *B, int ldb, int m, int n) {
  cblas_dtrmm(layout, 141, 121, 111, 131, m, n, a, A, lda, B, ldb);
}

int main(void) {
  int m = 2, n = 2, ldb = 3;
  double A[4] = {2.0, 0.0, 1.0, 3.0};
  double dA[4] = {0.5, 0.0, -0.2, 0.4};
  double B0[6] = {1.0, 2.0, 99.0, -1.0, 0.5, 99.0};

  // Real alpha = 0.0 and -0.0: NaNs in dB must not propagate; padding intact.
  double zeros[2] = {0.0, -0.0};
  for (int zi = 0; zi < 2; zi++) {
    double a = zeros[zi], da = 2.0, B[6], dB[6];
    memcpy(B, B0, sizeof(B));
    for (int i = 0; i < 6; i++)
      dB[i] = (i % ldb < m) ? NAN : 77.0;
    scal_calls = 0;
    __enzyme_fwddiff((void *)f_dtrmm, enzyme_dup, &a, &da, enzyme_const, A,
                     enzyme_dup, B, dB, enzyme_const, m, enzyme_const, n,
                     enzyme_const, ldb);
    assert(scal_calls == 0);
    // dB = da * A * B0
    double exp[4] = {8.0, 12.0, -3.0, 3.0};
    for (int j = 0; j < n; j++) {
      for (int i = 0; i < m; i++)
        APPROX_EQ(dB[i + j * ldb], exp[i + j * m], 1e-12);
      APPROX_EQ(dB[2 + j * ldb], 77.0, 0.0);
    }

    // 5-arg scale-only MatAxpby path via trsm with const alpha = 0, active A, B.
    memcpy(B, B0, sizeof(B));
    for (int i = 0; i < 6; i++)
      dB[i] = (i % ldb < m) ? NAN : 77.0;
    scal_calls = 0;
    __enzyme_fwddiff((void *)f_dtrsm, enzyme_const, &a, enzyme_dup, A, dA,
                     enzyme_dup, B, dB, enzyme_const, m, enzyme_const, n,
                     enzyme_const, ldb);
    assert(scal_calls == 0);
    for (int j = 0; j < n; j++) {
      for (int i = 0; i < m; i++) {
        assert(!isnan(dB[i + j * ldb]));
        APPROX_EQ(dB[i + j * ldb], 0.0, 1e-12);
      }
      APPROX_EQ(dB[2 + j * ldb], 77.0, 0.0);
    }
  }

  // Real alpha = 1.0: skips dscal completely (both 8-arg and 5-arg MatAxpby).
  {
    double a = 1.0, da = 0.0, B[6], dB[6];
    memcpy(B, B0, sizeof(B));
    memcpy(dB, B0, sizeof(dB));
    scal_calls = 0;
    __enzyme_fwddiff((void *)f_dtrmm, enzyme_dup, &a, &da, enzyme_const, A,
                     enzyme_dup, B, dB, enzyme_const, m, enzyme_const, n,
                     enzyme_const, ldb);
    assert(scal_calls == 0);
    double exp[4] = {4.0, 6.0, -1.5, 1.5};
    for (int j = 0; j < n; j++)
      for (int i = 0; i < m; i++)
        APPROX_EQ(dB[i + j * ldb], exp[i + j * m], 1e-12);

    memcpy(B, B0, sizeof(B));
    memcpy(dB, B0, sizeof(dB));
    scal_calls = 0;
    __enzyme_fwddiff((void *)f_dtrsm, enzyme_const, &a, enzyme_dup, A, dA,
                     enzyme_dup, B, dB, enzyme_const, m, enzyme_const, n,
                     enzyme_const, ldb);
    assert(scal_calls == 0);
  }

  // Real alpha = 2.0: calls dscal once per column.
  {
    double a = 2.0, da = 0.5, B[6], dB[6];
    memcpy(B, B0, sizeof(B));
    memcpy(dB, B0, sizeof(dB));
    scal_calls = 0;
    __enzyme_fwddiff((void *)f_dtrmm, enzyme_dup, &a, &da, enzyme_const, A,
                     enzyme_dup, B, dB, enzyme_const, m, enzyme_const, n,
                     enzyme_const, ldb);
    assert(scal_calls == n);
  }

  // Complex ztrmm_: {0, 0} clears NaN, {1, 0} skips zscal, {1, 0.5} calls zscal.
  {
    zc zA[4] = {{2, 0}, {0, 0}, {1, -1}, {3, 0}};
    zc zB0[4] = {{1, 1}, {2, 0}, {-1, 0}, {0, 1}};
    zc za0 = {0, 0}, za1 = {1, 0}, zaG = {1, 0.5}, zda = {0, 1};
    zc zB[4], zdB[4];
    memcpy(zB, zB0, sizeof(zB));
    for (int i = 0; i < 4; i++)
      zdB[i] = (zc){NAN, NAN};
    scal_calls = 0;
    __enzyme_fwddiff((void *)f_ztrmm, enzyme_dup, &za0, &zda, enzyme_const, zA,
                     enzyme_dup, zB, zdB, enzyme_const, m, enzyme_const, n,
                     enzyme_const, m);
    assert(scal_calls == 0);
    for (int i = 0; i < 4; i++) {
      assert(!isnan(zdB[i].r) && !isnan(zdB[i].i));
    }

    memcpy(zB, zB0, sizeof(zB));
    memcpy(zdB, zB0, sizeof(zdB));
    scal_calls = 0;
    __enzyme_fwddiff((void *)f_ztrmm, enzyme_dup, &za1, &zda, enzyme_const, zA,
                     enzyme_dup, zB, zdB, enzyme_const, m, enzyme_const, n,
                     enzyme_const, m);
    assert(scal_calls == 0);

    memcpy(zB, zB0, sizeof(zB));
    memcpy(zdB, zB0, sizeof(zdB));
    scal_calls = 0;
    __enzyme_fwddiff((void *)f_ztrmm, enzyme_dup, &zaG, &zda, enzyme_const, zA,
                     enzyme_dup, zB, zdB, enzyme_const, m, enzyme_const, n,
                     enzyme_const, m);
    assert(scal_calls == 1);
  }

  // Real alpha = 0, dalpha = 0 skips axpy so NaN in B does not poison dB.
  {
    double a = 0.0, da = 0.0, B[4] = {NAN, NAN, NAN, NAN};
    double dB[4] = {NAN, NAN, NAN, NAN};
    scal_calls = 0;
    __enzyme_fwddiff((void *)f_dtrmm, enzyme_dup, &a, &da, enzyme_const, A,
                     enzyme_dup, B, dB, enzyme_const, m, enzyme_const, n,
                     enzyme_const, m);
    assert(scal_calls == 0);
    for (int i = 0; i < 4; i++)
      APPROX_EQ(dB[i], 0.0, 0.0);
  }

  // CBLAS RowMajor alpha = 0 with NaN and padding preserved.
  {
    double Ar[4] = {2.0, 1.0, 0.0, 3.0};
    double Br[6] = {1.0, -1.0, 55.0, 2.0, 0.5, 55.0};
    double dBr[6] = {NAN, NAN, 88.0, NAN, NAN, 88.0};
    scal_calls = 0;
    __enzyme_fwddiff((void *)f_cblas_trmm, enzyme_const, 101, enzyme_dup, 0.0,
                     2.0, enzyme_const, Ar, enzyme_const, 2, enzyme_dup, Br,
                     dBr, enzyme_const, 3, enzyme_const, 2, enzyme_const, 2);
    assert(scal_calls == 0);
    APPROX_EQ(dBr[0], 8.0, 1e-12);
    APPROX_EQ(dBr[1], -3.0, 1e-12);
    APPROX_EQ(dBr[2], 88.0, 0.0);
    APPROX_EQ(dBr[3], 12.0, 1e-12);
    APPROX_EQ(dBr[4], 3.0, 1e-12);
    APPROX_EQ(dBr[5], 88.0, 0.0);
  }

  printf("ALL PASSED\n");
  return 0;
}
