// RUN: if [ %llvmver -ge 12 ]; then %clang -O0 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O1 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O3 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme -mllvm -enzyme-inline=1 | %lli - ; fi

#define ENZ_HEADERS 1
#include "../test_utils.h"
#include <math.h>
#include <string.h>

extern int enzyme_dup, enzyme_const, enzyme_width;
extern void __enzyme_fwddiff(void *, ...);

typedef struct {
  double r, i;
} zc;
static inline zc zadd(zc a, zc b) { return (zc){a.r + b.r, a.i + b.i}; }
static inline zc zsub(zc a, zc b) { return (zc){a.r - b.r, a.i - b.i}; }
static inline zc zmul(zc a, zc b) {
  return (zc){a.r * b.r - a.i * b.i, a.r * b.i + a.i * b.r};
}
static inline zc zconj(zc a) { return (zc){a.r, -a.i}; }
static inline zc zdiv(zc a, zc b) {
  double d = b.r * b.r + b.i * b.i;
  return (zc){(a.r * b.r + a.i * b.i) / d, (a.i * b.r - a.r * b.i) / d};
}

static inline int midx(int cm, int r, int c, int ld) {
  return cm ? (r + c * ld) : (r * ld + c);
}

static void ref_dtrmm(int cm, int lower, int trans, int n, int nrhs,
                      double alpha, const double *A, int lda, double *B,
                      int ldb) {
  double tmp[64];
  for (int i = 0; i < n; i++)
    for (int j = 0; j < nrhs; j++) {
      double s = 0.0;
      for (int k = 0; k < n; k++) {
        int r = trans ? k : i, c = trans ? i : k;
        if ((lower && r < c) || (!lower && r > c))
          continue;
        s += A[midx(cm, r, c, lda)] * B[midx(cm, k, j, ldb)];
      }
      tmp[i * nrhs + j] = alpha * s;
    }
  for (int i = 0; i < n; i++)
    for (int j = 0; j < nrhs; j++)
      B[midx(cm, i, j, ldb)] = tmp[i * nrhs + j];
}

static void ref_dtrsm(int cm, int lower, int trans, int n, int nrhs,
                      double alpha, const double *A, int lda, double *B,
                      int ldb) {
  int effLower = (lower != trans);
  for (int j = 0; j < nrhs; j++)
    for (int t = 0; t < n; t++) {
      int i = effLower ? t : (n - 1 - t);
      double s = alpha * B[midx(cm, i, j, ldb)];
      for (int p = 0; p < t; p++) {
        int k = effLower ? p : (n - 1 - p);
        int r = trans ? k : i, c = trans ? i : k;
        s -= A[midx(cm, r, c, lda)] * B[midx(cm, k, j, ldb)];
      }
      B[midx(cm, i, j, ldb)] = s / A[midx(cm, i, i, lda)];
    }
}

__attribute__((noinline)) void dcopy_(const int *n, const double *x,
                                      const int *ix, double *y, const int *iy) {
  for (int i = 0; i < *n; i++)
    y[i * (*iy)] = x[i * (*ix)];
}
__attribute__((noinline)) void daxpy_(const int *n, const double *a,
                                      const double *x, const int *ix, double *y,
                                      const int *iy) {
  for (int i = 0; i < *n; i++)
    y[i * (*iy)] += (*a) * x[i * (*ix)];
}
__attribute__((noinline)) void dtrmm_(const char *s, const char *u,
                                      const char *t, const char *d,
                                      const int *m, const int *n,
                                      const double *a, const double *A,
                                      const int *lda, double *B, const int *ldb,
                                      int l1, int l2, int l3, int l4) {
  (void)s;
  (void)d;
  (void)l1;
  (void)l2;
  (void)l3;
  (void)l4;
  ref_dtrmm(1, *u == 'L' || *u == 'l', *t != 'N' && *t != 'n', *m, *n, *a, A,
            *lda, B, *ldb);
}
__attribute__((noinline)) void dtrsm_(const char *s, const char *u,
                                      const char *t, const char *d,
                                      const int *m, const int *n,
                                      const double *a, const double *A,
                                      const int *lda, double *B, const int *ldb,
                                      int l1, int l2, int l3, int l4) {
  (void)s;
  (void)d;
  (void)l1;
  (void)l2;
  (void)l3;
  (void)l4;
  ref_dtrsm(1, *u == 'L' || *u == 'l', *t != 'N' && *t != 'n', *m, *n, *a, A,
            *lda, B, *ldb);
}
__attribute__((noinline)) void dpotrs_(const char *u, const int *n,
                                       const int *nrhs, const double *A,
                                       const int *lda, double *B,
                                       const int *ldb, int *info, int l1) {
  (void)l1;
  int lo = (*u == 'L' || *u == 'l');
  ref_dtrsm(1, lo, lo ? 0 : 1, *n, *nrhs, 1.0, A, *lda, B, *ldb);
  ref_dtrsm(1, lo, lo ? 1 : 0, *n, *nrhs, 1.0, A, *lda, B, *ldb);
  *info = 0;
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
__attribute__((noinline)) void cblas_dtrmm(int layout, int s, int u, int t,
                                           int d, int m, int n, double a,
                                           const double *A, int lda, double *B,
                                           int ldb) {
  (void)s;
  (void)d;
  ref_dtrmm(layout == 102, u == 122, t != 111, m, n, a, A, lda, B, ldb);
}
__attribute__((noinline)) void cblas_dtrsm(int layout, int s, int u, int t,
                                           int d, int m, int n, double a,
                                           const double *A, int lda, double *B,
                                           int ldb) {
  (void)s;
  (void)d;
  ref_dtrsm(layout == 102, u == 122, t != 111, m, n, a, A, lda, B, ldb);
}
__attribute__((noinline)) void dtrmv_(const char *u, const char *t,
                                      const char *d, const int *n,
                                      const double *A, const int *lda,
                                      double *x, const int *incx, int l1,
                                      int l2, int l3) {
  (void)d;
  (void)l1;
  (void)l2;
  (void)l3;
  double v[64];
  for (int i = 0; i < *n; i++)
    v[i] = x[i * (*incx)];
  ref_dtrmm(1, *u == 'L' || *u == 'l', *t != 'N' && *t != 'n', *n, 1, 1.0, A,
            *lda, v, *n);
  for (int i = 0; i < *n; i++)
    x[i * (*incx)] = v[i];
}
__attribute__((noinline)) void dtrsv_(const char *u, const char *t,
                                      const char *d, const int *n,
                                      const double *A, const int *lda,
                                      double *x, const int *incx, int l1,
                                      int l2, int l3) {
  (void)d;
  (void)l1;
  (void)l2;
  (void)l3;
  double v[64];
  for (int i = 0; i < *n; i++)
    v[i] = x[i * (*incx)];
  ref_dtrsm(1, *u == 'L' || *u == 'l', *t != 'N' && *t != 'n', *n, 1, 1.0, A,
            *lda, v, *n);
  for (int i = 0; i < *n; i++)
    x[i * (*incx)] = v[i];
}
__attribute__((noinline)) void cblas_dtrmv(int layout, int u, int t, int d,
                                           int n, const double *A, int lda,
                                           double *x, int incx) {
  (void)d;
  int cm = (layout == 102);
  double v[64];
  for (int i = 0; i < n; i++)
    v[i] = x[i * incx];
  ref_dtrmm(cm, u == 122, t != 111, n, 1, 1.0, A, lda, v, cm ? n : 1);
  for (int i = 0; i < n; i++)
    x[i * incx] = v[i];
}
__attribute__((noinline)) void cblas_dtrsv(int layout, int u, int t, int d,
                                           int n, const double *A, int lda,
                                           double *x, int incx) {
  (void)d;
  int cm = (layout == 102);
  double v[64];
  for (int i = 0; i < n; i++)
    v[i] = x[i * incx];
  ref_dtrsm(cm, u == 122, t != 111, n, 1, 1.0, A, lda, v, cm ? n : 1);
  for (int i = 0; i < n; i++)
    x[i * incx] = v[i];
}
__attribute__((noinline)) void cblas_dpotrs(int layout, int u, int n, int nrhs,
                                            const double *A, int lda, double *B,
                                            int ldb, int *info) {
  int cm = (layout == 102), lo = (u == 122);
  ref_dtrsm(cm, lo, lo ? 0 : 1, n, nrhs, 1.0, A, lda, B, ldb);
  ref_dtrsm(cm, lo, lo ? 1 : 0, n, nrhs, 1.0, A, lda, B, ldb);
  *info = 0;
}

static void ref_ztrmm(int lower, int conjT, int n, int nrhs, zc alpha,
                      const zc *A, int lda, zc *B, int ldb) {
  zc tmp[64];
  for (int i = 0; i < n; i++)
    for (int j = 0; j < nrhs; j++) {
      zc s = {0, 0};
      for (int k = 0; k < n; k++) {
        int r = conjT ? k : i, c = conjT ? i : k;
        if ((lower && r < c) || (!lower && r > c))
          continue;
        zc a = conjT ? zconj(A[r + c * lda]) : A[r + c * lda];
        s = zadd(s, zmul(a, B[k + j * ldb]));
      }
      tmp[i * nrhs + j] = zmul(alpha, s);
    }
  for (int i = 0; i < n; i++)
    for (int j = 0; j < nrhs; j++)
      B[i + j * ldb] = tmp[i * nrhs + j];
}

static void ref_ztrsm(int lower, int conjT, int n, int nrhs, zc alpha,
                      const zc *A, int lda, zc *B, int ldb) {
  int effLower = (lower != conjT);
  for (int j = 0; j < nrhs; j++)
    for (int t = 0; t < n; t++) {
      int i = effLower ? t : (n - 1 - t);
      zc s = zmul(alpha, B[i + j * ldb]);
      for (int p = 0; p < t; p++) {
        int k = effLower ? p : (n - 1 - p);
        int r = conjT ? k : i, c = conjT ? i : k;
        zc a = conjT ? zconj(A[r + c * lda]) : A[r + c * lda];
        s = zsub(s, zmul(a, B[k + j * ldb]));
      }
      zc diag = conjT ? zconj(A[i + i * lda]) : A[i + i * lda];
      B[i + j * ldb] = zdiv(s, diag);
    }
}

__attribute__((noinline)) void zcopy_(const int *n, const zc *x, const int *ix,
                                      zc *y, const int *iy) {
  for (int i = 0; i < *n; i++)
    y[i * (*iy)] = x[i * (*ix)];
}
__attribute__((noinline)) void zaxpy_(const int *n, const zc *a, const zc *x,
                                      const int *ix, zc *y, const int *iy) {
  for (int i = 0; i < *n; i++)
    y[i * (*iy)] = zadd(y[i * (*iy)], zmul(*a, x[i * (*ix)]));
}
__attribute__((noinline)) void ztrmm_(const char *s, const char *u,
                                      const char *t, const char *d,
                                      const int *m, const int *n, const zc *a,
                                      const zc *A, const int *lda, zc *B,
                                      const int *ldb, int l1, int l2, int l3,
                                      int l4) {
  (void)s;
  (void)d;
  (void)l1;
  (void)l2;
  (void)l3;
  (void)l4;
  ref_ztrmm(*u == 'L' || *u == 'l', *t == 'C' || *t == 'c', *m, *n, *a, A, *lda,
            B, *ldb);
}
__attribute__((noinline)) void ztrsm_(const char *s, const char *u,
                                      const char *t, const char *d,
                                      const int *m, const int *n, const zc *a,
                                      const zc *A, const int *lda, zc *B,
                                      const int *ldb, int l1, int l2, int l3,
                                      int l4) {
  (void)s;
  (void)d;
  (void)l1;
  (void)l2;
  (void)l3;
  (void)l4;
  ref_ztrsm(*u == 'L' || *u == 'l', *t == 'C' || *t == 'c', *m, *n, *a, A, *lda,
            B, *ldb);
}
__attribute__((noinline)) void ztrmv_(const char *u, const char *t,
                                      const char *d, const int *n, const zc *A,
                                      const int *lda, zc *x, const int *incx,
                                      int l1, int l2, int l3) {
  (void)d;
  (void)l1;
  (void)l2;
  (void)l3;
  zc v[64];
  for (int i = 0; i < *n; i++)
    v[i] = x[i * (*incx)];
  ref_ztrmm(*u == 'L' || *u == 'l', *t == 'C' || *t == 'c', *n, 1, (zc){1, 0},
            A, *lda, v, *n);
  for (int i = 0; i < *n; i++)
    x[i * (*incx)] = v[i];
}
__attribute__((noinline)) void ztrsv_(const char *u, const char *t,
                                      const char *d, const int *n, const zc *A,
                                      const int *lda, zc *x, const int *incx,
                                      int l1, int l2, int l3) {
  (void)d;
  (void)l1;
  (void)l2;
  (void)l3;
  zc v[64];
  for (int i = 0; i < *n; i++)
    v[i] = x[i * (*incx)];
  ref_ztrsm(*u == 'L' || *u == 'l', *t == 'C' || *t == 'c', *n, 1, (zc){1, 0},
            A, *lda, v, *n);
  for (int i = 0; i < *n; i++)
    x[i * (*incx)] = v[i];
}
__attribute__((noinline)) void zpotrs_(const char *u, const int *n,
                                       const int *nrhs, const zc *A,
                                       const int *lda, zc *B, const int *ldb,
                                       int *info, int l1) {
  (void)l1;
  int lo = (*u == 'L' || *u == 'l');
  ref_ztrsm(lo, lo ? 0 : 1, *n, *nrhs, (zc){1, 0}, A, *lda, B, *ldb);
  ref_ztrsm(lo, lo ? 1 : 0, *n, *nrhs, (zc){1, 0}, A, *lda, B, *ldb);
  *info = 0;
}

static void w_dpotrs(int ui, int n, int nrhs, const double *A, int lda,
                     double *B, int ldb) {
  char u = (char)ui;
  int info = 0;
  dpotrs_(&u, &n, &nrhs, A, &lda, B, &ldb, &info, 1);
}
static void w_zpotrs(int ui, int n, int nrhs, const zc *A, int lda, zc *B,
                     int ldb) {
  char u = (char)ui;
  int info = 0;
  zpotrs_(&u, &n, &nrhs, A, &lda, B, &ldb, &info, 1);
}
static void w_cblas(int layout, int u, int n, int nrhs, const double *A,
                    int lda, double *B, int ldb) {
  int info = 0;
  cblas_dpotrs(layout, u, n, nrhs, A, lda, B, ldb, &info);
}

int main(void) {
  const double eps = 1e-6, tol = 1e-6;
  const char uplos[2] = {'L', 'U'};
  const int ns[3] = {0, 1, 3}, nrhss[3] = {0, 1, 3};

  // Real Fortran & CBLAS (ColMajor and RowMajor)
  for (int mode = 0; mode < 3; mode++)
    for (int iu = 0; iu < 2; iu++)
      for (int in = 0; in < 3; in++)
        for (int ir = 0; ir < 3; ir++) {
          int cm = (mode != 2), lo = (iu == 0);
          int n = ns[in], nrhs = nrhss[ir];
          int lda = (n > 0 ? n : 1) + 2;
          int ldb = (cm ? (n > 0 ? n : 1) : (nrhs > 0 ? nrhs : 1)) + 2;
          double A[32], dA[32], B0[32], dB0[32], B[32], dB[32];
          double Ap[32], Am[32], Bp[32], Bm[32];
          for (int i = 0; i < 32; i++) {
            A[i] = dA[i] = NAN;
            B0[i] = dB0[i] = 77.0;
          }
          for (int r = 0; r < n; r++)
            for (int c = 0; c < n; c++) {
              if ((lo && r < c) || (!lo && r > c))
                continue;
              A[midx(cm, r, c, lda)] = (r == c) ? (2.2 + 0.3 * r)
                                                : (0.15 * (r - c) + 0.07 * r);
              dA[midx(cm, r, c, lda)] = 0.2 * (r + 1) - 0.13 * (c + 1);
            }
          for (int r = 0; r < n; r++)
            for (int c = 0; c < nrhs; c++) {
              B0[midx(cm, r, c, ldb)] = 0.5 * (r + 1) - 0.3 * (c + 1);
              dB0[midx(cm, r, c, ldb)] = -0.25 * (r + 2) + 0.4 * c;
            }
          memcpy(B, B0, sizeof(B));
          memcpy(dB, dB0, sizeof(dB));
          if (mode == 0)
            __enzyme_fwddiff((void *)w_dpotrs, enzyme_const, uplos[iu],
                             enzyme_const, n, enzyme_const, nrhs, enzyme_dup, A,
                             dA, enzyme_const, lda, enzyme_dup, B, dB,
                             enzyme_const, ldb);
          else
            __enzyme_fwddiff((void *)w_cblas, enzyme_const, cm ? 102 : 101,
                             enzyme_const, lo ? 122 : 121, enzyme_const, n,
                             enzyme_const, nrhs, enzyme_dup, A, dA,
                             enzyme_const, lda, enzyme_dup, B, dB, enzyme_const,
                             ldb);
          for (int i = 0; i < 32; i++) {
            Ap[i] = isnan(A[i]) ? NAN : A[i] + eps * dA[i];
            Am[i] = isnan(A[i]) ? NAN : A[i] - eps * dA[i];
            Bp[i] = B0[i] + eps * dB0[i];
            Bm[i] = B0[i] - eps * dB0[i];
          }
          int info = 0;
          if (mode == 0) {
            dpotrs_(&uplos[iu], &n, &nrhs, Ap, &lda, Bp, &ldb, &info, 1);
            dpotrs_(&uplos[iu], &n, &nrhs, Am, &lda, Bm, &ldb, &info, 1);
          } else {
            cblas_dpotrs(cm ? 102 : 101, lo ? 122 : 121, n, nrhs, Ap, lda, Bp,
                         ldb, &info);
            cblas_dpotrs(cm ? 102 : 101, lo ? 122 : 121, n, nrhs, Am, lda, Bm,
                         ldb, &info);
          }
          for (int r = 0; r < n; r++)
            for (int c = 0; c < nrhs; c++)
              APPROX_EQ(dB[midx(cm, r, c, ldb)],
                        (Bp[midx(cm, r, c, ldb)] - Bm[midx(cm, r, c, ldb)]) /
                            (2 * eps),
                        tol);

          // Const A path
          if (mode == 0 && n == 3 && nrhs == 3) {
            memcpy(B, B0, sizeof(B));
            memcpy(dB, dB0, sizeof(dB));
            __enzyme_fwddiff((void *)w_dpotrs, enzyme_const, uplos[iu],
                             enzyme_const, n, enzyme_const, nrhs, enzyme_const,
                             A, enzyme_const, lda, enzyme_dup, B, dB,
                             enzyme_const, ldb);
            memcpy(Bp, dB0, sizeof(Bp));
            dpotrs_(&uplos[iu], &n, &nrhs, A, &lda, Bp, &ldb, &info, 1);
            for (int r = 0; r < n; r++)
              for (int c = 0; c < nrhs; c++)
                APPROX_EQ(dB[r + c * ldb], Bp[r + c * ldb], 1e-12);
          }
        }

  // Complex zpotrs_ (L and U, padded lda/ldb)
  for (int iu = 0; iu < 2; iu++) {
    int lo = (iu == 0), n = 3, nrhs = 2, lda = 5, ldb = 4;
    zc A[32], dA[32], B0[16], dB0[16], B[16], dB[16], Ap[32], Am[32], Bp[16],
        Bm[16];
    for (int i = 0; i < 32; i++)
      A[i] = dA[i] = (zc){NAN, NAN};
    for (int i = 0; i < 16; i++)
      B0[i] = dB0[i] = (zc){0, 0};
    for (int r = 0; r < n; r++)
      for (int c = 0; c < n; c++) {
        if ((lo && r < c) || (!lo && r > c))
          continue;
        A[r + c * lda] = (r == c) ? (zc){2.4 + 0.2 * r, 0.0}
                                  : (zc){0.15 * (r + 1), -0.1 * (c + 1)};
        dA[r + c * lda] = (r == c) ? (zc){0.2 * (r + 1), 0.0}
                                   : (zc){-0.1 * r + 0.05, 0.12 * (c + 1)};
      }
    for (int r = 0; r < n; r++)
      for (int c = 0; c < nrhs; c++) {
        B0[r + c * ldb] = (zc){0.4 * (r + 1), -0.3 * (c + 1)};
        dB0[r + c * ldb] = (zc){-0.2 * (c + 1), 0.35 * (r + 1)};
      }
    memcpy(B, B0, sizeof(B));
    memcpy(dB, dB0, sizeof(dB));
    __enzyme_fwddiff((void *)w_zpotrs, enzyme_const, uplos[iu], enzyme_const, n,
                     enzyme_const, nrhs, enzyme_dup, A, dA, enzyme_const, lda,
                     enzyme_dup, B, dB, enzyme_const, ldb);
    for (int i = 0; i < 32; i++) {
      Ap[i] = isnan(A[i].r) ? A[i]
                            : (zc){A[i].r + eps * dA[i].r,
                                   A[i].i + eps * dA[i].i};
      Am[i] = isnan(A[i].r) ? A[i]
                            : (zc){A[i].r - eps * dA[i].r,
                                   A[i].i - eps * dA[i].i};
    }
    for (int i = 0; i < 16; i++) {
      Bp[i] = (zc){B0[i].r + eps * dB0[i].r, B0[i].i + eps * dB0[i].i};
      Bm[i] = (zc){B0[i].r - eps * dB0[i].r, B0[i].i - eps * dB0[i].i};
    }
    int info = 0;
    zpotrs_(&uplos[iu], &n, &nrhs, Ap, &lda, Bp, &ldb, &info, 1);
    zpotrs_(&uplos[iu], &n, &nrhs, Am, &lda, Bm, &ldb, &info, 1);
    for (int r = 0; r < n; r++)
      for (int c = 0; c < nrhs; c++) {
        APPROX_EQ(dB[r + c * ldb].r,
                  (Bp[r + c * ldb].r - Bm[r + c * ldb].r) / (2 * eps), tol);
        APPROX_EQ(dB[r + c * ldb].i,
                  (Bp[r + c * ldb].i - Bm[r + c * ldb].i) / (2 * eps), tol);
      }
  }

  printf("ALL PASSED\n");
  return 0;
}
