// clang-format off
// RUN: if [ %llvmver -ge 12 ]; then %clang -O0 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O1 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O3 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme -mllvm -enzyme-inline=1 | %lli - ; fi
// clang-format on

#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern void __enzyme_autodiff(void *, ...);
extern void __enzyme_fwddiff(void *, ...);
extern int enzyme_const, enzyme_dup;

typedef struct {
  double r, i;
} z128;

typedef struct {
  float r, i;
} c64;

static z128 zmake(double r, double i) {
  z128 z = {r, i};
  return z;
}
static z128 zadd(z128 a, z128 b) { return zmake(a.r + b.r, a.i + b.i); }
static z128 zsub(z128 a, z128 b) { return zmake(a.r - b.r, a.i - b.i); }
static z128 zmul(z128 a, z128 b) {
  return zmake(a.r * b.r - a.i * b.i, a.r * b.i + a.i * b.r);
}
static z128 zdiv(z128 a, z128 b) {
  double d = b.r * b.r + b.i * b.i;
  return zmake((a.r * b.r + a.i * b.i) / d, (a.i * b.r - a.r * b.i) / d);
}
static z128 zconj(z128 a) { return zmake(a.r, -a.i); }
static z128 zscale(double s, z128 a) { return zmake(s * a.r, s * a.i); }
static int ziszero(z128 a) { return a.r == 0.0 && a.i == 0.0; }

static c64 cmake(float r, float i) {
  c64 z = {r, i};
  return z;
}
static c64 cadd(c64 a, c64 b) { return cmake(a.r + b.r, a.i + b.i); }
static c64 csub(c64 a, c64 b) { return cmake(a.r - b.r, a.i - b.i); }
static c64 cmul(c64 a, c64 b) {
  return cmake(a.r * b.r - a.i * b.i, a.r * b.i + a.i * b.r);
}
static c64 cdiv(c64 a, c64 b) {
  float d = b.r * b.r + b.i * b.i;
  return cmake((a.r * b.r + a.i * b.i) / d, (a.i * b.r - a.r * b.i) / d);
}
static c64 cconj(c64 a) { return cmake(a.r, -a.i); }
static c64 cscale(float s, c64 a) { return cmake(s * a.r, s * a.i); }
static int ciszero(c64 a) { return a.r == 0.0f && a.i == 0.0f; }

static int is_lower(char u) { return u == 'L' || u == 'l'; }
static int is_left(char s) { return s == 'L' || s == 'l'; }
static int trans_code(char t) {
  if (t == 'C' || t == 'c')
    return 2;
  if (t == 'T' || t == 't')
    return 1;
  return 0;
}
static int cblas_trans_code(int t) {
  if (t == 113)
    return 2;
  if (t == 112)
    return 1;
  return 0;
}
static int idx2(int cm, int r, int c, int ld) {
  return cm ? (r + c * ld) : (r * ld + c);
}

// Reference complex double BLAS / LAPACK kernels.
static void ref_zcopy(int n, const z128 *x, int ix, z128 *y, int iy) {
  int ox = ix < 0 ? (1 - n) * ix : 0;
  int oy = iy < 0 ? (1 - n) * iy : 0;
  for (int i = 0; i < n; i++)
    y[oy + i * iy] = x[ox + i * ix];
}
static void ref_zaxpy(int n, z128 a, const z128 *x, int ix, z128 *y, int iy) {
  int ox = ix < 0 ? (1 - n) * ix : 0;
  int oy = iy < 0 ? (1 - n) * iy : 0;
  for (int i = 0; i < n; i++)
    y[oy + i * iy] = zadd(y[oy + i * iy], zmul(a, x[ox + i * ix]));
}
static void ref_zlacpy(int cm, char uplo, int m, int n, const z128 *A, int lda,
                       z128 *B, int ldb) {
  int lo = is_lower(uplo), up = (uplo == 'U' || uplo == 'u');
  for (int j = 0; j < n; j++)
    for (int i = 0; i < m; i++) {
      if (lo && i < j)
        continue;
      if (up && i > j)
        continue;
      B[idx2(cm, i, j, ldb)] = A[idx2(cm, i, j, lda)];
    }
}
static z128 read_ztri(int cm, int lo, int tc, const z128 *A, int lda, int i,
                      int j) {
  int r = tc ? j : i, c = tc ? i : j;
  if (lo ? (r < c) : (r > c))
    return zmake(0.0, 0.0);
  z128 v = A[idx2(cm, r, c, lda)];
  return tc == 2 ? zconj(v) : v;
}
static void ref_zhemm(int cm, int left, int lo, int m, int n, z128 alpha,
                      const z128 *A, int lda, const z128 *B, int ldb, z128 beta,
                      z128 *C, int ldc) {
  for (int j = 0; j < n; j++)
    for (int i = 0; i < m; i++) {
      z128 s = zmake(0.0, 0.0);
      if (left) {
        for (int k = 0; k < m; k++) {
          z128 a;
          if (i == k) {
            a = zmake(A[idx2(cm, i, i, lda)].r, 0.0);
          } else if (lo ? (i > k) : (i < k)) {
            a = A[idx2(cm, i, k, lda)];
          } else {
            a = zconj(A[idx2(cm, k, i, lda)]);
          }
          s = zadd(s, zmul(a, B[idx2(cm, k, j, ldb)]));
        }
      } else {
        for (int k = 0; k < n; k++) {
          z128 a;
          if (k == j) {
            a = zmake(A[idx2(cm, j, j, lda)].r, 0.0);
          } else if (lo ? (k > j) : (k < j)) {
            a = A[idx2(cm, k, j, lda)];
          } else {
            a = zconj(A[idx2(cm, j, k, lda)]);
          }
          s = zadd(s, zmul(B[idx2(cm, i, k, ldb)], a));
        }
      }
      int id = idx2(cm, i, j, ldc);
      z128 term = zmul(alpha, s);
      C[id] = ziszero(beta) ? term : zadd(term, zmul(beta, C[id]));
    }
}
static void ref_zher2k(int cm, int lo, int tc, int n, int k, z128 alpha,
                       const z128 *A, int lda, const z128 *B, int ldb,
                       double beta, z128 *C, int ldc) {
  for (int j = 0; j < n; j++)
    for (int i = 0; i < n; i++) {
      if (lo ? (i < j) : (i > j))
        continue;
      z128 s1 = zmake(0.0, 0.0), s2 = zmake(0.0, 0.0);
      for (int p = 0; p < k; p++) {
        z128 ai =
            tc == 0 ? A[idx2(cm, i, p, lda)] : zconj(A[idx2(cm, p, i, lda)]);
        z128 bj =
            tc == 0 ? zconj(B[idx2(cm, j, p, ldb)]) : B[idx2(cm, p, j, ldb)];
        z128 bi =
            tc == 0 ? B[idx2(cm, i, p, ldb)] : zconj(B[idx2(cm, p, i, ldb)]);
        z128 aj =
            tc == 0 ? zconj(A[idx2(cm, j, p, lda)]) : A[idx2(cm, p, j, lda)];
        s1 = zadd(s1, zmul(ai, bj));
        s2 = zadd(s2, zmul(bi, aj));
      }
      z128 term = zadd(zmul(alpha, s1), zmul(zconj(alpha), s2));
      int id = idx2(cm, i, j, ldc);
      z128 base = beta == 0.0 ? zmake(0.0, 0.0) : zscale(beta, C[id]);
      z128 out = zadd(term, base);
      if (i == j)
        out.i = 0.0;
      C[id] = out;
    }
}
static void ref_zgemm(int cm, int tA, int tB, int m, int n, int k, z128 alpha,
                      const z128 *A, int lda, const z128 *B, int ldb, z128 beta,
                      z128 *C, int ldc) {
  for (int j = 0; j < n; j++)
    for (int i = 0; i < m; i++) {
      z128 s = zmake(0.0, 0.0);
      for (int p = 0; p < k; p++) {
        int ar = tA ? p : i, ac = tA ? i : p;
        int br = tB ? j : p, bc = tB ? p : j;
        z128 a = A[idx2(cm, ar, ac, lda)];
        z128 b = B[idx2(cm, br, bc, ldb)];
        if (tA == 2)
          a = zconj(a);
        if (tB == 2)
          b = zconj(b);
        s = zadd(s, zmul(a, b));
      }
      int id = idx2(cm, i, j, ldc);
      z128 term = zmul(alpha, s);
      C[id] = ziszero(beta) ? term : zadd(term, zmul(beta, C[id]));
    }
}
static void ref_ztrsv(int cm, int lo, int tc, int n, const z128 *A, int lda,
                      z128 *x, int ix) {
  int ox = ix < 0 ? (1 - n) * ix : 0;
  int opLo = (lo != (tc != 0));
  for (int step = 0; step < n; step++) {
    int i = opLo ? step : (n - 1 - step);
    z128 s = x[ox + i * ix];
    int p0 = opLo ? 0 : (i + 1), p1 = opLo ? i : n;
    for (int p = p0; p < p1; p++)
      s = zsub(s, zmul(read_ztri(cm, lo, tc, A, lda, i, p), x[ox + p * ix]));
    x[ox + i * ix] = zdiv(s, read_ztri(cm, lo, tc, A, lda, i, i));
  }
}
static void ref_ztrmv(int cm, int lo, int tc, int n, const z128 *A, int lda,
                      z128 *x, int ix) {
  int ox = ix < 0 ? (1 - n) * ix : 0;
  z128 *t = (z128 *)malloc((size_t)(n > 0 ? n : 1) * sizeof(z128));
  for (int i = 0; i < n; i++)
    t[i] = x[ox + i * ix];
  for (int i = 0; i < n; i++) {
    z128 s = zmake(0.0, 0.0);
    for (int j = 0; j < n; j++)
      s = zadd(s, zmul(read_ztri(cm, lo, tc, A, lda, i, j), t[j]));
    x[ox + i * ix] = s;
  }
  free(t);
}
static void ref_ztrsm(int cm, int left, int lo, int tc, int m, int n,
                      z128 alpha, const z128 *A, int lda, z128 *B, int ldb) {
  for (int j = 0; j < n; j++)
    for (int i = 0; i < m; i++)
      B[idx2(cm, i, j, ldb)] = zmul(alpha, B[idx2(cm, i, j, ldb)]);
  int opLo = (lo != (tc != 0));
  if (left) {
    for (int j = 0; j < n; j++)
      for (int step = 0; step < m; step++) {
        int i = opLo ? step : (m - 1 - step);
        z128 s = B[idx2(cm, i, j, ldb)];
        int p0 = opLo ? 0 : (i + 1), p1 = opLo ? i : m;
        for (int p = p0; p < p1; p++)
          s = zsub(s, zmul(read_ztri(cm, lo, tc, A, lda, i, p),
                           B[idx2(cm, p, j, ldb)]));
        B[idx2(cm, i, j, ldb)] = zdiv(s, read_ztri(cm, lo, tc, A, lda, i, i));
      }
  } else {
    for (int i = 0; i < m; i++)
      for (int step = 0; step < n; step++) {
        int j = (!opLo) ? step : (n - 1 - step);
        z128 s = B[idx2(cm, i, j, ldb)];
        int p0 = (!opLo) ? 0 : (j + 1), p1 = (!opLo) ? j : n;
        for (int p = p0; p < p1; p++)
          s = zsub(s, zmul(B[idx2(cm, i, p, ldb)],
                           read_ztri(cm, lo, tc, A, lda, p, j)));
        B[idx2(cm, i, j, ldb)] = zdiv(s, read_ztri(cm, lo, tc, A, lda, j, j));
      }
  }
}
static void ref_ztrmm(int cm, int left, int lo, int tc, int m, int n,
                      z128 alpha, const z128 *A, int lda, z128 *B, int ldb) {
  z128 *T = (z128 *)malloc((size_t)(m * n > 0 ? m * n : 1) * sizeof(z128));
  for (int j = 0; j < n; j++)
    for (int i = 0; i < m; i++)
      T[i + j * m] = B[idx2(cm, i, j, ldb)];
  for (int j = 0; j < n; j++)
    for (int i = 0; i < m; i++) {
      z128 s = zmake(0.0, 0.0);
      if (left)
        for (int k = 0; k < m; k++)
          s = zadd(s, zmul(read_ztri(cm, lo, tc, A, lda, i, k), T[k + j * m]));
      else
        for (int k = 0; k < n; k++)
          s = zadd(s, zmul(T[i + k * m], read_ztri(cm, lo, tc, A, lda, k, j)));
      B[idx2(cm, i, j, ldb)] = zmul(alpha, s);
    }
  free(T);
}
static void ref_zpotrf(int cm, int lo, int n, z128 *A, int lda, int *info) {
  *info = 0;
  for (int j = 0; j < n; j++) {
    double s = A[idx2(cm, j, j, lda)].r;
    for (int k = 0; k < j; k++) {
      int r = lo ? j : k, c = lo ? k : j;
      z128 v = A[idx2(cm, r, c, lda)];
      s -= v.r * v.r + v.i * v.i;
    }
    if (!(s > 0.0)) {
      *info = j + 1;
      return;
    }
    double ljj = sqrt(s);
    A[idx2(cm, j, j, lda)] = zmake(ljj, 0.0);
    for (int i = j + 1; i < n; i++) {
      int r = lo ? i : j, c = lo ? j : i;
      z128 t = A[idx2(cm, r, c, lda)];
      for (int k = 0; k < j; k++) {
        int ri = lo ? i : k, ci = lo ? k : i;
        int rj = lo ? j : k, cj = lo ? k : j;
        z128 vi = A[idx2(cm, ri, ci, lda)];
        z128 vj = A[idx2(cm, rj, cj, lda)];
        // Lower: A[i,j] -= L[i,k] * conj(L[j,k])
        // Upper: A[j,i] -= conj(U[k,j]) * U[k,i]
        t = zsub(t, zmul(vi, zconj(vj)));
      }
      A[idx2(cm, r, c, lda)] = zscale(1.0 / ljj, t);
    }
  }
}
static void ref_zpotrs(int cm, int lo, int n, int nrhs, const z128 *A, int lda,
                       z128 *B, int ldb) {
  z128 one = zmake(1.0, 0.0);
  if (lo) {
    ref_ztrsm(cm, 1, 1, 0, n, nrhs, one, A, lda, B, ldb);
    ref_ztrsm(cm, 1, 1, 2, n, nrhs, one, A, lda, B, ldb);
  } else {
    ref_ztrsm(cm, 1, 0, 2, n, nrhs, one, A, lda, B, ldb);
    ref_ztrsm(cm, 1, 0, 0, n, nrhs, one, A, lda, B, ldb);
  }
}

// Reference complex float kernels (Fortran ColMajor).
static c64 read_ctri(int lo, int tc, const c64 *A, int lda, int i, int j) {
  int r = tc ? j : i, c = tc ? i : j;
  if (lo ? (r < c) : (r > c))
    return cmake(0.0f, 0.0f);
  c64 v = A[r + c * lda];
  return tc == 2 ? cconj(v) : v;
}
static void ref_ccopy(int n, const c64 *x, int ix, c64 *y, int iy) {
  int ox = ix < 0 ? (1 - n) * ix : 0;
  int oy = iy < 0 ? (1 - n) * iy : 0;
  for (int i = 0; i < n; i++)
    y[oy + i * iy] = x[ox + i * ix];
}
static void ref_caxpy(int n, c64 a, const c64 *x, int ix, c64 *y, int iy) {
  int ox = ix < 0 ? (1 - n) * ix : 0;
  int oy = iy < 0 ? (1 - n) * iy : 0;
  for (int i = 0; i < n; i++)
    y[oy + i * iy] = cadd(y[oy + i * iy], cmul(a, x[ox + i * ix]));
}
static void ref_chemm(int left, int lo, int m, int n, c64 alpha, const c64 *A,
                      int lda, const c64 *B, int ldb, c64 beta, c64 *C,
                      int ldc) {
  for (int j = 0; j < n; j++)
    for (int i = 0; i < m; i++) {
      c64 s = cmake(0.0f, 0.0f);
      if (left) {
        for (int k = 0; k < m; k++) {
          c64 a = (i == k) ? cmake(A[i + i * lda].r, 0.0f)
                           : ((lo ? (i > k) : (i < k)) ? A[i + k * lda]
                                                       : cconj(A[k + i * lda]));
          s = cadd(s, cmul(a, B[k + j * ldb]));
        }
      } else {
        for (int k = 0; k < n; k++) {
          c64 a = (k == j) ? cmake(A[j + j * lda].r, 0.0f)
                           : ((lo ? (k > j) : (k < j)) ? A[k + j * lda]
                                                       : cconj(A[j + k * lda]));
          s = cadd(s, cmul(B[i + k * ldb], a));
        }
      }
      c64 term = cmul(alpha, s);
      C[i + j * ldc] =
          ciszero(beta) ? term : cadd(term, cmul(beta, C[i + j * ldc]));
    }
}
static void ref_cher2k(int lo, int tc, int n, int k, c64 alpha, const c64 *A,
                       int lda, const c64 *B, int ldb, float beta, c64 *C,
                       int ldc) {
  for (int j = 0; j < n; j++)
    for (int i = 0; i < n; i++) {
      if (lo ? (i < j) : (i > j))
        continue;
      c64 s1 = cmake(0.0f, 0.0f), s2 = cmake(0.0f, 0.0f);
      for (int p = 0; p < k; p++) {
        c64 ai = tc == 0 ? A[i + p * lda] : cconj(A[p + i * lda]);
        c64 bj = tc == 0 ? cconj(B[j + p * ldb]) : B[p + j * ldb];
        c64 bi = tc == 0 ? B[i + p * ldb] : cconj(B[p + i * ldb]);
        c64 aj = tc == 0 ? cconj(A[j + p * lda]) : A[p + j * lda];
        s1 = cadd(s1, cmul(ai, bj));
        s2 = cadd(s2, cmul(bi, aj));
      }
      c64 term = cadd(cmul(alpha, s1), cmul(cconj(alpha), s2));
      c64 base =
          beta == 0.0f ? cmake(0.0f, 0.0f) : cscale(beta, C[i + j * ldc]);
      c64 out = cadd(term, base);
      if (i == j)
        out.i = 0.0f;
      C[i + j * ldc] = out;
    }
}
static void ref_cgemm(int tA, int tB, int m, int n, int k, c64 alpha,
                      const c64 *A, int lda, const c64 *B, int ldb, c64 beta,
                      c64 *C, int ldc) {
  for (int j = 0; j < n; j++)
    for (int i = 0; i < m; i++) {
      c64 s = cmake(0.0f, 0.0f);
      for (int p = 0; p < k; p++) {
        c64 a = A[(tA ? p : i) + (tA ? i : p) * lda];
        c64 b = B[(tB ? j : p) + (tB ? p : j) * ldb];
        if (tA == 2)
          a = cconj(a);
        if (tB == 2)
          b = cconj(b);
        s = cadd(s, cmul(a, b));
      }
      c64 term = cmul(alpha, s);
      C[i + j * ldc] =
          ciszero(beta) ? term : cadd(term, cmul(beta, C[i + j * ldc]));
    }
}
static void ref_ctrsv(int lo, int tc, int n, const c64 *A, int lda, c64 *x,
                      int ix) {
  int ox = ix < 0 ? (1 - n) * ix : 0;
  int opLo = (lo != (tc != 0));
  for (int step = 0; step < n; step++) {
    int i = opLo ? step : (n - 1 - step);
    c64 s = x[ox + i * ix];
    int p0 = opLo ? 0 : (i + 1), p1 = opLo ? i : n;
    for (int p = p0; p < p1; p++)
      s = csub(s, cmul(read_ctri(lo, tc, A, lda, i, p), x[ox + p * ix]));
    x[ox + i * ix] = cdiv(s, read_ctri(lo, tc, A, lda, i, i));
  }
}
static void ref_ctrmv(int lo, int tc, int n, const c64 *A, int lda, c64 *x,
                      int ix) {
  int ox = ix < 0 ? (1 - n) * ix : 0;
  c64 *t = (c64 *)malloc((size_t)(n > 0 ? n : 1) * sizeof(c64));
  for (int i = 0; i < n; i++)
    t[i] = x[ox + i * ix];
  for (int i = 0; i < n; i++) {
    c64 s = cmake(0.0f, 0.0f);
    for (int j = 0; j < n; j++)
      s = cadd(s, cmul(read_ctri(lo, tc, A, lda, i, j), t[j]));
    x[ox + i * ix] = s;
  }
  free(t);
}
static void ref_ctrsm(int left, int lo, int tc, int m, int n, c64 alpha,
                      const c64 *A, int lda, c64 *B, int ldb) {
  for (int j = 0; j < n; j++)
    for (int i = 0; i < m; i++)
      B[i + j * ldb] = cmul(alpha, B[i + j * ldb]);
  int opLo = (lo != (tc != 0));
  if (left) {
    for (int j = 0; j < n; j++)
      for (int step = 0; step < m; step++) {
        int i = opLo ? step : (m - 1 - step);
        c64 s = B[i + j * ldb];
        int p0 = opLo ? 0 : (i + 1), p1 = opLo ? i : m;
        for (int p = p0; p < p1; p++)
          s = csub(s, cmul(read_ctri(lo, tc, A, lda, i, p), B[p + j * ldb]));
        B[i + j * ldb] = cdiv(s, read_ctri(lo, tc, A, lda, i, i));
      }
  } else {
    for (int i = 0; i < m; i++)
      for (int step = 0; step < n; step++) {
        int j = (!opLo) ? step : (n - 1 - step);
        c64 s = B[i + j * ldb];
        int p0 = (!opLo) ? 0 : (j + 1), p1 = (!opLo) ? j : n;
        for (int p = p0; p < p1; p++)
          s = csub(s, cmul(B[i + p * ldb], read_ctri(lo, tc, A, lda, p, j)));
        B[i + j * ldb] = cdiv(s, read_ctri(lo, tc, A, lda, j, j));
      }
  }
}
static void ref_ctrmm(int left, int lo, int tc, int m, int n, c64 alpha,
                      const c64 *A, int lda, c64 *B, int ldb) {
  c64 *T = (c64 *)malloc((size_t)(m * n > 0 ? m * n : 1) * sizeof(c64));
  for (int j = 0; j < n; j++)
    for (int i = 0; i < m; i++)
      T[i + j * m] = B[i + j * ldb];
  for (int j = 0; j < n; j++)
    for (int i = 0; i < m; i++) {
      c64 s = cmake(0.0f, 0.0f);
      if (left)
        for (int k = 0; k < m; k++)
          s = cadd(s, cmul(read_ctri(lo, tc, A, lda, i, k), T[k + j * m]));
      else
        for (int k = 0; k < n; k++)
          s = cadd(s, cmul(T[i + k * m], read_ctri(lo, tc, A, lda, k, j)));
      B[i + j * ldb] = cmul(alpha, s);
    }
  free(T);
}
static void ref_cpotrf(int lo, int n, c64 *A, int lda, int *info) {
  *info = 0;
  for (int j = 0; j < n; j++) {
    float s = A[j + j * lda].r;
    for (int k = 0; k < j; k++) {
      int r = lo ? j : k, c = lo ? k : j;
      c64 v = A[r + c * lda];
      s -= v.r * v.r + v.i * v.i;
    }
    if (!(s > 0.0f)) {
      *info = j + 1;
      return;
    }
    float ljj = sqrtf(s);
    A[j + j * lda] = cmake(ljj, 0.0f);
    for (int i = j + 1; i < n; i++) {
      int r = lo ? i : j, c = lo ? j : i;
      c64 t = A[r + c * lda];
      for (int k = 0; k < j; k++) {
        int ri = lo ? i : k, ci = lo ? k : i;
        int rj = lo ? j : k, cj = lo ? k : j;
        t = csub(t, cmul(A[ri + ci * lda], cconj(A[rj + cj * lda])));
      }
      A[r + c * lda] = cscale(1.0f / ljj, t);
    }
  }
}
static void ref_cpotrs(int lo, int n, int nrhs, const c64 *A, int lda, c64 *B,
                       int ldb) {
  c64 one = cmake(1.0f, 0.0f);
  if (lo) {
    ref_ctrsm(1, 1, 0, n, nrhs, one, A, lda, B, ldb);
    ref_ctrsm(1, 1, 2, n, nrhs, one, A, lda, B, ldb);
  } else {
    ref_ctrsm(1, 0, 2, n, nrhs, one, A, lda, B, ldb);
    ref_ctrsm(1, 0, 0, n, nrhs, one, A, lda, B, ldb);
  }
}

// Fortran symbols (z and c).
__attribute__((noinline)) void zcopy_(const int *n, const z128 *x,
                                      const int *ix, z128 *y, const int *iy) {
  ref_zcopy(*n, x, *ix, y, *iy);
}
__attribute__((noinline)) void zaxpy_(const int *n, const z128 *a,
                                      const z128 *x, const int *ix, z128 *y,
                                      const int *iy) {
  ref_zaxpy(*n, *a, x, *ix, y, *iy);
}
__attribute__((noinline)) void zlacpy_(const char *u, const int *m,
                                       const int *n, const z128 *A,
                                       const int *lda, z128 *B, const int *ldb,
                                       int l1) {
  (void)l1;
  ref_zlacpy(1, *u, *m, *n, A, *lda, B, *ldb);
}
__attribute__((noinline)) void
zhemm_(const char *s, const char *u, const int *m, const int *n, const z128 *a,
       const z128 *A, const int *lda, const z128 *B, const int *ldb,
       const z128 *b, z128 *C, const int *ldc, int l1, int l2) {
  (void)l1;
  (void)l2;
  ref_zhemm(1, is_left(*s), is_lower(*u), *m, *n, *a, A, *lda, B, *ldb, *b, C,
            *ldc);
}
__attribute__((noinline)) void
zher2k_(const char *u, const char *t, const int *n, const int *k, const z128 *a,
        const z128 *A, const int *lda, const z128 *B, const int *ldb,
        const double *b, z128 *C, const int *ldc, int l1, int l2) {
  (void)l1;
  (void)l2;
  ref_zher2k(1, is_lower(*u), trans_code(*t), *n, *k, *a, A, *lda, B, *ldb, *b,
             C, *ldc);
}
__attribute__((noinline)) void
zgemm_(const char *ta, const char *tb, const int *m, const int *n, const int *k,
       const z128 *a, const z128 *A, const int *lda, const z128 *B,
       const int *ldb, const z128 *b, z128 *C, const int *ldc, int l1, int l2) {
  (void)l1;
  (void)l2;
  ref_zgemm(1, trans_code(*ta), trans_code(*tb), *m, *n, *k, *a, A, *lda, B,
            *ldb, *b, C, *ldc);
}
__attribute__((noinline)) void ztrsv_(const char *u, const char *t,
                                      const char *d, const int *n,
                                      const z128 *A, const int *lda, z128 *x,
                                      const int *ix, int l1, int l2, int l3) {
  (void)d;
  (void)l1;
  (void)l2;
  (void)l3;
  ref_ztrsv(1, is_lower(*u), trans_code(*t), *n, A, *lda, x, *ix);
}
__attribute__((noinline)) void ztrmv_(const char *u, const char *t,
                                      const char *d, const int *n,
                                      const z128 *A, const int *lda, z128 *x,
                                      const int *ix, int l1, int l2, int l3) {
  (void)d;
  (void)l1;
  (void)l2;
  (void)l3;
  ref_ztrmv(1, is_lower(*u), trans_code(*t), *n, A, *lda, x, *ix);
}
__attribute__((noinline)) void
ztrsm_(const char *s, const char *u, const char *t, const char *d, const int *m,
       const int *n, const z128 *a, const z128 *A, const int *lda, z128 *B,
       const int *ldb, int l1, int l2, int l3, int l4) {
  (void)d;
  (void)l1;
  (void)l2;
  (void)l3;
  (void)l4;
  ref_ztrsm(1, is_left(*s), is_lower(*u), trans_code(*t), *m, *n, *a, A, *lda,
            B, *ldb);
}
__attribute__((noinline)) void
ztrmm_(const char *s, const char *u, const char *t, const char *d, const int *m,
       const int *n, const z128 *a, const z128 *A, const int *lda, z128 *B,
       const int *ldb, int l1, int l2, int l3, int l4) {
  (void)d;
  (void)l1;
  (void)l2;
  (void)l3;
  (void)l4;
  ref_ztrmm(1, is_left(*s), is_lower(*u), trans_code(*t), *m, *n, *a, A, *lda,
            B, *ldb);
}
__attribute__((noinline)) void zpotrf_(const char *u, const int *n, z128 *A,
                                       const int *lda, int *info, int l1) {
  (void)l1;
  ref_zpotrf(1, is_lower(*u), *n, A, *lda, info);
}
__attribute__((noinline)) void zpotrs_(const char *u, const int *n,
                                       const int *nrhs, const z128 *A,
                                       const int *lda, z128 *B, const int *ldb,
                                       int *info, int l1) {
  (void)l1;
  *info = 0;
  ref_zpotrs(1, is_lower(*u), *n, *nrhs, A, *lda, B, *ldb);
}

__attribute__((noinline)) void ccopy_(const int *n, const c64 *x, const int *ix,
                                      c64 *y, const int *iy) {
  ref_ccopy(*n, x, *ix, y, *iy);
}
__attribute__((noinline)) void caxpy_(const int *n, const c64 *a, const c64 *x,
                                      const int *ix, c64 *y, const int *iy) {
  ref_caxpy(*n, *a, x, *ix, y, *iy);
}
__attribute__((noinline)) void
chemm_(const char *s, const char *u, const int *m, const int *n, const c64 *a,
       const c64 *A, const int *lda, const c64 *B, const int *ldb, const c64 *b,
       c64 *C, const int *ldc, int l1, int l2) {
  (void)l1;
  (void)l2;
  ref_chemm(is_left(*s), is_lower(*u), *m, *n, *a, A, *lda, B, *ldb, *b, C,
            *ldc);
}
__attribute__((noinline)) void
cher2k_(const char *u, const char *t, const int *n, const int *k, const c64 *a,
        const c64 *A, const int *lda, const c64 *B, const int *ldb,
        const float *b, c64 *C, const int *ldc, int l1, int l2) {
  (void)l1;
  (void)l2;
  ref_cher2k(is_lower(*u), trans_code(*t), *n, *k, *a, A, *lda, B, *ldb, *b, C,
             *ldc);
}
__attribute__((noinline)) void
cgemm_(const char *ta, const char *tb, const int *m, const int *n, const int *k,
       const c64 *a, const c64 *A, const int *lda, const c64 *B, const int *ldb,
       const c64 *b, c64 *C, const int *ldc, int l1, int l2) {
  (void)l1;
  (void)l2;
  ref_cgemm(trans_code(*ta), trans_code(*tb), *m, *n, *k, *a, A, *lda, B, *ldb,
            *b, C, *ldc);
}
__attribute__((noinline)) void ctrsv_(const char *u, const char *t,
                                      const char *d, const int *n, const c64 *A,
                                      const int *lda, c64 *x, const int *ix,
                                      int l1, int l2, int l3) {
  (void)d;
  (void)l1;
  (void)l2;
  (void)l3;
  ref_ctrsv(is_lower(*u), trans_code(*t), *n, A, *lda, x, *ix);
}
__attribute__((noinline)) void ctrmv_(const char *u, const char *t,
                                      const char *d, const int *n, const c64 *A,
                                      const int *lda, c64 *x, const int *ix,
                                      int l1, int l2, int l3) {
  (void)d;
  (void)l1;
  (void)l2;
  (void)l3;
  ref_ctrmv(is_lower(*u), trans_code(*t), *n, A, *lda, x, *ix);
}
__attribute__((noinline)) void
ctrsm_(const char *s, const char *u, const char *t, const char *d, const int *m,
       const int *n, const c64 *a, const c64 *A, const int *lda, c64 *B,
       const int *ldb, int l1, int l2, int l3, int l4) {
  (void)d;
  (void)l1;
  (void)l2;
  (void)l3;
  (void)l4;
  ref_ctrsm(is_left(*s), is_lower(*u), trans_code(*t), *m, *n, *a, A, *lda, B,
            *ldb);
}
__attribute__((noinline)) void
ctrmm_(const char *s, const char *u, const char *t, const char *d, const int *m,
       const int *n, const c64 *a, const c64 *A, const int *lda, c64 *B,
       const int *ldb, int l1, int l2, int l3, int l4) {
  (void)d;
  (void)l1;
  (void)l2;
  (void)l3;
  (void)l4;
  ref_ctrmm(is_left(*s), is_lower(*u), trans_code(*t), *m, *n, *a, A, *lda, B,
            *ldb);
}
__attribute__((noinline)) void cpotrf_(const char *u, const int *n, c64 *A,
                                       const int *lda, int *info, int l1) {
  (void)l1;
  ref_cpotrf(is_lower(*u), *n, A, *lda, info);
}
__attribute__((noinline)) void cpotrs_(const char *u, const int *n,
                                       const int *nrhs, const c64 *A,
                                       const int *lda, c64 *B, const int *ldb,
                                       int *info, int l1) {
  (void)l1;
  *info = 0;
  ref_cpotrs(is_lower(*u), *n, *nrhs, A, *lda, B, *ldb);
}

__attribute__((noinline)) void dscal_(const int *n, const double *a, double *x,
                                      const int *ix) {
  for (int i = 0; i < *n; i++)
    x[i * (*ix)] *= *a;
}
__attribute__((noinline)) void sscal_(const int *n, const float *a, float *x,
                                      const int *ix) {
  for (int i = 0; i < *n; i++)
    x[i * (*ix)] *= *a;
}
__attribute__((noinline)) void cblas_dscal(int n, double a, double *x, int ix) {
  for (int i = 0; i < n; i++)
    x[i * ix] *= a;
}
__attribute__((noinline)) void cblas_sscal(int n, float a, float *x, int ix) {
  for (int i = 0; i < n; i++)
    x[i * ix] *= a;
}

// CBLAS symbols (z).
__attribute__((noinline)) void cblas_zcopy(int n, const z128 *x, int ix,
                                           z128 *y, int iy) {
  ref_zcopy(n, x, ix, y, iy);
}
__attribute__((noinline)) void cblas_zaxpy(int n, const z128 *a, const z128 *x,
                                           int ix, z128 *y, int iy) {
  ref_zaxpy(n, *a, x, ix, y, iy);
}
__attribute__((noinline)) void cblas_zlacpy(int lay, int u, int m, int n,
                                            const z128 *A, int lda, z128 *B,
                                            int ldb) {
  char cu = u == 122 ? 'L' : (u == 121 ? 'U' : 'A');
  ref_zlacpy(lay == 102, cu, m, n, A, lda, B, ldb);
}
__attribute__((noinline)) void cblas_zhemm(int lay, int s, int u, int m, int n,
                                           const z128 *a, const z128 *A,
                                           int lda, const z128 *B, int ldb,
                                           const z128 *b, z128 *C, int ldc) {
  ref_zhemm(lay == 102, s == 141, u == 122, m, n, *a, A, lda, B, ldb, *b, C,
            ldc);
}
__attribute__((noinline)) void cblas_zher2k(int lay, int u, int t, int n, int k,
                                            const z128 *a, const z128 *A,
                                            int lda, const z128 *B, int ldb,
                                            double b, z128 *C, int ldc) {
  ref_zher2k(lay == 102, u == 122, cblas_trans_code(t), n, k, *a, A, lda, B,
             ldb, b, C, ldc);
}
__attribute__((noinline)) void cblas_zgemm(int lay, int ta, int tb, int m,
                                           int n, int k, const z128 *a,
                                           const z128 *A, int lda,
                                           const z128 *B, int ldb,
                                           const z128 *b, z128 *C, int ldc) {
  ref_zgemm(lay == 102, cblas_trans_code(ta), cblas_trans_code(tb), m, n, k, *a,
            A, lda, B, ldb, *b, C, ldc);
}
__attribute__((noinline)) void cblas_ztrsv(int lay, int u, int t, int d, int n,
                                           const z128 *A, int lda, z128 *x,
                                           int ix) {
  (void)d;
  ref_ztrsv(lay == 102, u == 122, cblas_trans_code(t), n, A, lda, x, ix);
}
__attribute__((noinline)) void cblas_ztrmv(int lay, int u, int t, int d, int n,
                                           const z128 *A, int lda, z128 *x,
                                           int ix) {
  (void)d;
  ref_ztrmv(lay == 102, u == 122, cblas_trans_code(t), n, A, lda, x, ix);
}
__attribute__((noinline)) void cblas_ztrsm(int lay, int s, int u, int t, int d,
                                           int m, int n, const z128 *a,
                                           const z128 *A, int lda, z128 *B,
                                           int ldb) {
  (void)d;
  ref_ztrsm(lay == 102, s == 141, u == 122, cblas_trans_code(t), m, n, *a, A,
            lda, B, ldb);
}
__attribute__((noinline)) void cblas_ztrmm(int lay, int s, int u, int t, int d,
                                           int m, int n, const z128 *a,
                                           const z128 *A, int lda, z128 *B,
                                           int ldb) {
  (void)d;
  ref_ztrmm(lay == 102, s == 141, u == 122, cblas_trans_code(t), m, n, *a, A,
            lda, B, ldb);
}
__attribute__((noinline)) void cblas_zpotrf(int lay, int u, int n, z128 *A,
                                            int lda, int *info) {
  ref_zpotrf(lay == 102, u == 122, n, A, lda, info);
}
__attribute__((noinline)) void cblas_zpotrs(int lay, int u, int n, int nrhs,
                                            const z128 *A, int lda, z128 *B,
                                            int ldb, int *info) {
  *info = 0;
  ref_zpotrs(lay == 102, u == 122, n, nrhs, A, lda, B, ldb);
}

// Differentiated wrappers.
static void f_zpotrf_f(int uplo_i, int n, z128 *A, int lda) {
  char uplo = (char)uplo_i;
  int info = 0;
  zpotrf_(&uplo, &n, A, &lda, &info, 1);
}
static void f_cpotrf_f(int uplo_i, int n, c64 *A, int lda) {
  char uplo = (char)uplo_i;
  int info = 0;
  cpotrf_(&uplo, &n, A, &lda, &info, 1);
}
static void f_zpotrf_c(int lay, int uplo, int n, z128 *A, int lda) {
  int info = 0;
  cblas_zpotrf(lay, uplo, n, A, lda, &info);
}
static void f_zpotrs_f(int uplo_i, int n, int nrhs, const z128 *A, int lda,
                       z128 *B, int ldb) {
  char uplo = (char)uplo_i;
  int info = 0;
  zpotrs_(&uplo, &n, &nrhs, A, &lda, B, &ldb, &info, 1);
}
static void f_cpotrs_f(int uplo_i, int n, int nrhs, const c64 *A, int lda,
                       c64 *B, int ldb) {
  char uplo = (char)uplo_i;
  int info = 0;
  cpotrs_(&uplo, &n, &nrhs, A, &lda, B, &ldb, &info, 1);
}
static void f_zpotrs_c(int lay, int uplo, int n, int nrhs, const z128 *A,
                       int lda, z128 *B, int ldb) {
  int info = 0;
  cblas_zpotrs(lay, uplo, n, nrhs, A, lda, B, ldb, &info);
}
static void f_zpotrs_c_ow(int lay, int uplo, int n, int nrhs, z128 *A, int lda,
                          z128 *B, int ldb, z128 *out, int ldout) {
  int info = 0;
  cblas_zpotrs(lay, uplo, n, nrhs, A, lda, B, ldb, &info);
  cblas_zlacpy(lay, 0, n, nrhs, B, ldb, out, ldout);
  B[0].r = 0.0;
  B[0].i = 0.0;
  A[0].r = 0.0;
  A[0].i = 0.0;
}
static void f_zposv_f(int uplo_i, int n, int nrhs, z128 *A, int lda, z128 *B,
                      int ldb) {
  char uplo = (char)uplo_i;
  int info = 0;
  zpotrf_(&uplo, &n, A, &lda, &info, 1);
  zpotrs_(&uplo, &n, &nrhs, A, &lda, B, &ldb, &info, 1);
}
static void f_zposv_c(int lay, int uplo, int n, int nrhs, z128 *A, int lda,
                      z128 *B, int ldb) {
  int info = 0;
  cblas_zpotrf(lay, uplo, n, A, lda, &info);
  cblas_zpotrs(lay, uplo, n, nrhs, A, lda, B, ldb, &info);
}

// Deterministic PRNG.
static uint64_t g_rng = 0x9e3779b97f4a7c15ULL;
static double randu(void) {
  g_rng ^= g_rng >> 12;
  g_rng ^= g_rng << 25;
  g_rng ^= g_rng >> 27;
  uint64_t v = g_rng * 0x2545F4914F6CDD1DULL;
  return ((double)(v >> 11) * (1.0 / 9007199254740992.0)) * 2.0 - 1.0;
}
static z128 randz(void) { return zmake(randu(), randu()); }

// Build a well-conditioned Hermitian positive definite matrix in `uplo`
// triangle, with NaN in the unreferenced triangle and nonzero Im(diag) if
// requested.
static void fill_hpd_z(int cm, int lo, int n, z128 *A, int lda, int poisonNan,
                       int nonzeroDiagIm) {
  z128 *M = (z128 *)malloc((size_t)n * n * sizeof(z128));
  for (int i = 0; i < n * n; i++)
    M[i] = zscale(0.15, randz());
  for (int i = 0; i < lda * n; i++)
    A[i] = poisonNan ? zmake(NAN, NAN) : zmake(0.0, 0.0);
  for (int j = 0; j < n; j++)
    for (int i = 0; i < n; i++) {
      if (lo ? (i < j) : (i > j))
        continue;
      z128 s = zmake(0.0, 0.0);
      for (int k = 0; k < n; k++)
        s = zadd(s, zmul(M[i + k * n], zconj(M[j + k * n])));
      if (i == j)
        s = zmake(s.r + (double)n * 0.5 + 2.0, nonzeroDiagIm ? 3.25 : 0.0);
      A[idx2(cm, i, j, lda)] = s;
    }
  free(M);
}

static void fill_tri_z(int cm, int lo, int n, z128 *A, int lda, int poisonNan) {
  for (int i = 0; i < lda * n; i++)
    A[i] = poisonNan ? zmake(NAN, NAN) : zmake(0.0, 0.0);
  for (int j = 0; j < n; j++)
    for (int i = 0; i < n; i++) {
      if (lo ? (i < j) : (i > j))
        continue;
      A[idx2(cm, i, j, lda)] = randz();
    }
}

static double ztri_inner(int cm, int lo, int n, const z128 *A, int lda,
                         const z128 *B, int ldb) {
  double s = 0.0;
  for (int j = 0; j < n; j++)
    for (int i = 0; i < n; i++) {
      if (lo ? (i < j) : (i > j))
        continue;
      z128 a = A[idx2(cm, i, j, lda)];
      z128 b = B[idx2(cm, i, j, ldb)];
      s += a.r * b.r + a.i * b.i;
    }
  return s;
}

static double zmat_inner(int cm, int m, int n, const z128 *A, int lda,
                         const z128 *B, int ldb) {
  double s = 0.0;
  for (int j = 0; j < n; j++)
    for (int i = 0; i < m; i++) {
      z128 a = A[idx2(cm, i, j, lda)];
      z128 b = B[idx2(cm, i, j, ldb)];
      s += a.r * b.r + a.i * b.i;
    }
  return s;
}

static void test_potrf_z_one(int api, int lay, int lo, int n, int lda) {
  size_t sz = (size_t)lda * n;
  z128 *A0 = (z128 *)malloc(sz * sizeof(z128));
  z128 *dA_in = (z128 *)malloc(sz * sizeof(z128));
  z128 *adj_in = (z128 *)malloc(sz * sizeof(z128));
  z128 *Af = (z128 *)malloc(sz * sizeof(z128));
  z128 *dAf = (z128 *)malloc(sz * sizeof(z128));
  z128 *Ar = (z128 *)malloc(sz * sizeof(z128));
  z128 *dAr = (z128 *)malloc(sz * sizeof(z128));

  int cm = (api == 0) ? 1 : (lay == 102);
  fill_hpd_z(cm, lo, n, A0, lda, /*poisonNan=*/1, /*nonzeroDiagIm=*/1);
  fill_tri_z(cm, lo, n, dA_in, lda, /*poisonNan=*/1);
  fill_tri_z(cm, lo, n, adj_in, lda, /*poisonNan=*/1);
  // Deliberately put nonzero imaginary parts on diagonal of tangent & adjoint.
  for (int i = 0; i < n; i++) {
    dA_in[idx2(cm, i, i, lda)].i = 1.7 + 0.1 * i;
    adj_in[idx2(cm, i, i, lda)].i = -2.3 - 0.05 * i;
  }

  memcpy(Af, A0, sz * sizeof(z128));
  memcpy(dAf, dA_in, sz * sizeof(z128));
  if (api == 0) {
    char cu = lo ? 'L' : 'U';
    __enzyme_fwddiff((void *)f_zpotrf_f, enzyme_const, cu, enzyme_const, n,
                     enzyme_dup, Af, dAf, enzyme_const, lda);
  } else {
    int iu = lo ? 122 : 121;
    __enzyme_fwddiff((void *)f_zpotrf_c, enzyme_const, lay, enzyme_const, iu,
                     enzyme_const, n, enzyme_dup, Af, dAf, enzyme_const, lda);
  }

  // Forward mode must produce zero imaginary part on diagonal.
  for (int i = 0; i < n; i++) {
    z128 v = dAf[idx2(cm, i, i, lda)];
    assert(isfinite(v.r) && fabs(v.i) < 1e-14);
  }

  // Finite-difference check on forward mode for small n.
  if (n <= 8) {
    double eps = 1e-6;
    z128 *Ap = (z128 *)malloc(sz * sizeof(z128));
    z128 *Am = (z128 *)malloc(sz * sizeof(z128));
    for (size_t idx = 0; idx < sz; idx++) {
      Ap[idx] = A0[idx];
      Am[idx] = A0[idx];
    }
    for (int j = 0; j < n; j++)
      for (int i = 0; i < n; i++) {
        if (lo ? (i < j) : (i > j))
          continue;
        int k = idx2(cm, i, j, lda);
        Ap[k] = zadd(A0[k], zscale(eps, dA_in[k]));
        Am[k] = zsub(A0[k], zscale(eps, dA_in[k]));
      }
    int info1 = 0, info2 = 0;
    ref_zpotrf(cm, lo, n, Ap, lda, &info1);
    ref_zpotrf(cm, lo, n, Am, lda, &info2);
    assert(info1 == 0 && info2 == 0);
    for (int j = 0; j < n; j++)
      for (int i = 0; i < n; i++) {
        if (lo ? (i < j) : (i > j))
          continue;
        int k = idx2(cm, i, j, lda);
        z128 fd = zscale(0.5 / eps, zsub(Ap[k], Am[k]));
        double err = hypot(dAf[k].r - fd.r, dAf[k].i - fd.i);
        assert(err < 1e-6);
      }
    free(Ap);
    free(Am);
  }

  // Reverse mode.
  memcpy(Ar, A0, sz * sizeof(z128));
  memcpy(dAr, adj_in, sz * sizeof(z128));
  if (api == 0) {
    char cu = lo ? 'L' : 'U';
    __enzyme_autodiff((void *)f_zpotrf_f, enzyme_const, cu, enzyme_const, n,
                      enzyme_dup, Ar, dAr, enzyme_const, lda);
  } else {
    int iu = lo ? 122 : 121;
    __enzyme_autodiff((void *)f_zpotrf_c, enzyme_const, lay, enzyme_const, iu,
                      enzyme_const, n, enzyme_dup, Ar, dAr, enzyme_const, lda);
  }

  // Reverse mode must produce real diagonal (Im == 0) and finite entries.
  for (int i = 0; i < n; i++) {
    z128 v = dAr[idx2(cm, i, i, lda)];
    assert(isfinite(v.r) && fabs(v.i) < 1e-14);
  }

  // Exact adjoint identity: <dAf, adj_in> == <dAr, dA_in>.
  double lhs = ztri_inner(cm, lo, n, dAf, lda, adj_in, lda);
  double rhs = ztri_inner(cm, lo, n, dAr, lda, dA_in, lda);
  double scale = fabs(lhs) + fabs(rhs) + 1.0;
  if (!(fabs(lhs - rhs) <= 1e-9 * scale)) {
    fprintf(stderr,
            "potrf_z FAIL api=%d lay=%d lo=%d n=%d lda=%d: lhs=%.12g rhs=%.12g "
            "diff=%.3e\n",
            api, lay, lo, n, lda, lhs, rhs, fabs(lhs - rhs));
    abort();
  }

  free(A0);
  free(dA_in);
  free(adj_in);
  free(Af);
  free(dAf);
  free(Ar);
  free(dAr);
}

static void test_potrf_c_one(int lo, int n, int lda) {
  size_t sz = (size_t)lda * n;
  z128 *Az = (z128 *)malloc(sz * sizeof(z128));
  fill_hpd_z(1, lo, n, Az, lda, 0, 1);
  c64 *A0 = (c64 *)malloc(sz * sizeof(c64));
  c64 *dA_in = (c64 *)malloc(sz * sizeof(c64));
  c64 *adj_in = (c64 *)malloc(sz * sizeof(c64));
  c64 *Af = (c64 *)malloc(sz * sizeof(c64));
  c64 *dAf = (c64 *)malloc(sz * sizeof(c64));
  c64 *Ar = (c64 *)malloc(sz * sizeof(c64));
  c64 *dAr = (c64 *)malloc(sz * sizeof(c64));
  for (size_t i = 0; i < sz; i++) {
    A0[i] = cmake((float)Az[i].r, (float)Az[i].i);
    dA_in[i] = cmake((float)randu(), (float)randu());
    adj_in[i] = cmake((float)randu(), (float)randu());
  }
  memcpy(Af, A0, sz * sizeof(c64));
  memcpy(dAf, dA_in, sz * sizeof(c64));
  char cu = lo ? 'L' : 'U';
  __enzyme_fwddiff((void *)f_cpotrf_f, enzyme_const, cu, enzyme_const, n,
                   enzyme_dup, Af, dAf, enzyme_const, lda);
  memcpy(Ar, A0, sz * sizeof(c64));
  memcpy(dAr, adj_in, sz * sizeof(c64));
  __enzyme_autodiff((void *)f_cpotrf_f, enzyme_const, cu, enzyme_const, n,
                    enzyme_dup, Ar, dAr, enzyme_const, lda);
  double lhs = 0.0, rhs = 0.0;
  for (int j = 0; j < n; j++)
    for (int i = 0; i < n; i++) {
      if (lo ? (i < j) : (i > j))
        continue;
      int k = i + j * lda;
      lhs += (double)dAf[k].r * adj_in[k].r + (double)dAf[k].i * adj_in[k].i;
      rhs += (double)dAr[k].r * dA_in[k].r + (double)dAr[k].i * dA_in[k].i;
    }
  double scale = fabs(lhs) + fabs(rhs) + 1.0;
  if (!(fabs(lhs - rhs) <= 1e-4 * scale)) {
    fprintf(stderr, "potrf_c FAIL lo=%d n=%d: lhs=%.9g rhs=%.9g\n", lo, n, lhs,
            rhs);
    abort();
  }
  free(Az);
  free(A0);
  free(dA_in);
  free(adj_in);
  free(Af);
  free(dAf);
  free(Ar);
  free(dAr);
}

static void test_potrs_z_one(int api, int lay, int lo, int n, int nrhs,
                             int activeA, int overwrite) {
  int cm = (api == 0) ? 1 : (lay == 102);
  int lda = n + 2;
  int ldb = (cm ? n : nrhs) + 3;
  size_t szA = (size_t)lda * n;
  size_t szB = (size_t)ldb * (cm ? nrhs : n);

  z128 *A0 = (z128 *)malloc(szA * sizeof(z128));
  z128 *dA_in = (z128 *)malloc(szA * sizeof(z128));
  z128 *B0 = (z128 *)malloc(szB * sizeof(z128));
  z128 *dB_in = (z128 *)malloc(szB * sizeof(z128));
  z128 *adj_B = (z128 *)malloc(szB * sizeof(z128));
  z128 *adj_A0 = (z128 *)malloc(szA * sizeof(z128));

  // Build triangular factor (with nonzero Im(diag) to test general complex
  // triangular potrs Wirtinger adjoint, and NaN in unreferenced triangle).
  fill_tri_z(cm, lo, n, A0, lda, /*poisonNan=*/1);
  for (int i = 0; i < n; i++) {
    int k = idx2(cm, i, i, lda);
    A0[k] = zmake(fabs(A0[k].r) + 2.5, 0.4 * randu());
  }
  fill_tri_z(cm, lo, n, dA_in, lda, /*poisonNan=*/1);
  fill_tri_z(cm, lo, n, adj_A0, lda, /*poisonNan=*/1);
  for (size_t i = 0; i < szB; i++) {
    B0[i] = randz();
    dB_in[i] = randz();
    adj_B[i] = randz();
  }

  z128 *Af = (z128 *)malloc(szA * sizeof(z128));
  z128 *Bf = (z128 *)malloc(szB * sizeof(z128));
  z128 *dBf = (z128 *)malloc(szB * sizeof(z128));
  z128 *Ar = (z128 *)malloc(szA * sizeof(z128));
  z128 *dAr = (z128 *)malloc(szA * sizeof(z128));
  z128 *Br = (z128 *)malloc(szB * sizeof(z128));
  z128 *dBr = (z128 *)malloc(szB * sizeof(z128));
  z128 *OutF = (z128 *)malloc(szB * sizeof(z128));
  z128 *dOutF = (z128 *)malloc(szB * sizeof(z128));
  z128 *OutR = (z128 *)malloc(szB * sizeof(z128));
  z128 *dOutR = (z128 *)malloc(szB * sizeof(z128));

  memcpy(Af, A0, szA * sizeof(z128));
  memcpy(Bf, B0, szB * sizeof(z128));
  memcpy(dBf, dB_in, szB * sizeof(z128));
  memcpy(Ar, A0, szA * sizeof(z128));
  memcpy(dAr, adj_A0, szA * sizeof(z128));
  memcpy(Br, B0, szB * sizeof(z128));
  memcpy(dBr, adj_B, szB * sizeof(z128));

  if (overwrite) {
    int iu = lo ? 122 : 121;
    z128 *dAf = (z128 *)malloc(szA * sizeof(z128));
    memcpy(dAf, dA_in, szA * sizeof(z128));
    memset(OutF, 0, szB * sizeof(z128));
    memset(dOutF, 0, szB * sizeof(z128));
    memset(OutR, 0, szB * sizeof(z128));
    memcpy(dOutR, adj_B, szB * sizeof(z128));
    memset(dBr, 0, szB * sizeof(z128));
    __enzyme_fwddiff((void *)f_zpotrs_c_ow, enzyme_const, lay, enzyme_const, iu,
                     enzyme_const, n, enzyme_const, nrhs, enzyme_dup, Af, dAf,
                     enzyme_const, lda, enzyme_dup, Bf, dBf, enzyme_const, ldb,
                     enzyme_dup, OutF, dOutF, enzyme_const, ldb);
    __enzyme_autodiff((void *)f_zpotrs_c_ow, enzyme_const, lay, enzyme_const,
                      iu, enzyme_const, n, enzyme_const, nrhs, enzyme_dup, Ar,
                      dAr, enzyme_const, lda, enzyme_dup, Br, dBr, enzyme_const,
                      ldb, enzyme_dup, OutR, dOutR, enzyme_const, ldb);
    double lhs = zmat_inner(cm, n, nrhs, dOutF, ldb, adj_B, ldb) +
                 ztri_inner(cm, lo, n, dAf, lda, adj_A0, lda);
    double rhs = ztri_inner(cm, lo, n, dAr, lda, dA_in, lda) +
                 zmat_inner(cm, n, nrhs, dBr, ldb, dB_in, ldb);
    free(dAf);
    double scale = fabs(lhs) + fabs(rhs) + 1.0;
    if (!(fabs(lhs - rhs) <= 1e-9 * scale)) {
      fprintf(stderr,
              "potrs_ow FAIL lay=%d lo=%d n=%d nrhs=%d: lhs=%.12g rhs=%.12g\n",
              lay, lo, n, nrhs, lhs, rhs);
      abort();
    }
  } else {
    if (api == 0) {
      char cu = lo ? 'L' : 'U';
      if (activeA) {
        __enzyme_fwddiff((void *)f_zpotrs_f, enzyme_const, cu, enzyme_const, n,
                         enzyme_const, nrhs, enzyme_dup, Af, dA_in,
                         enzyme_const, lda, enzyme_dup, Bf, dBf, enzyme_const,
                         ldb);
        __enzyme_autodiff((void *)f_zpotrs_f, enzyme_const, cu, enzyme_const, n,
                          enzyme_const, nrhs, enzyme_dup, Ar, dAr, enzyme_const,
                          lda, enzyme_dup, Br, dBr, enzyme_const, ldb);
      } else {
        __enzyme_fwddiff((void *)f_zpotrs_f, enzyme_const, cu, enzyme_const, n,
                         enzyme_const, nrhs, enzyme_const, Af, enzyme_const,
                         lda, enzyme_dup, Bf, dBf, enzyme_const, ldb);
        __enzyme_autodiff((void *)f_zpotrs_f, enzyme_const, cu, enzyme_const, n,
                          enzyme_const, nrhs, enzyme_const, Ar, enzyme_const,
                          lda, enzyme_dup, Br, dBr, enzyme_const, ldb);
      }
    } else {
      int iu = lo ? 122 : 121;
      if (activeA) {
        __enzyme_fwddiff((void *)f_zpotrs_c, enzyme_const, lay, enzyme_const,
                         iu, enzyme_const, n, enzyme_const, nrhs, enzyme_dup,
                         Af, dA_in, enzyme_const, lda, enzyme_dup, Bf, dBf,
                         enzyme_const, ldb);
        __enzyme_autodiff((void *)f_zpotrs_c, enzyme_const, lay, enzyme_const,
                          iu, enzyme_const, n, enzyme_const, nrhs, enzyme_dup,
                          Ar, dAr, enzyme_const, lda, enzyme_dup, Br, dBr,
                          enzyme_const, ldb);
      } else {
        __enzyme_fwddiff((void *)f_zpotrs_c, enzyme_const, lay, enzyme_const,
                         iu, enzyme_const, n, enzyme_const, nrhs, enzyme_const,
                         Af, enzyme_const, lda, enzyme_dup, Bf, dBf,
                         enzyme_const, ldb);
        __enzyme_autodiff((void *)f_zpotrs_c, enzyme_const, lay, enzyme_const,
                          iu, enzyme_const, n, enzyme_const, nrhs, enzyme_const,
                          Ar, enzyme_const, lda, enzyme_dup, Br, dBr,
                          enzyme_const, ldb);
      }
    }

    // Finite-difference check on forward mode.
    double eps = 1e-6;
    z128 *Ap = (z128 *)malloc(szA * sizeof(z128));
    z128 *Am = (z128 *)malloc(szA * sizeof(z128));
    z128 *Bp = (z128 *)malloc(szB * sizeof(z128));
    z128 *Bm = (z128 *)malloc(szB * sizeof(z128));
    memcpy(Ap, A0, szA * sizeof(z128));
    memcpy(Am, A0, szA * sizeof(z128));
    if (activeA) {
      for (int j = 0; j < n; j++)
        for (int i = 0; i < n; i++) {
          if (lo ? (i < j) : (i > j))
            continue;
          int k = idx2(cm, i, j, lda);
          Ap[k] = zadd(A0[k], zscale(eps, dA_in[k]));
          Am[k] = zsub(A0[k], zscale(eps, dA_in[k]));
        }
    }
    for (size_t i = 0; i < szB; i++) {
      Bp[i] = zadd(B0[i], zscale(eps, dB_in[i]));
      Bm[i] = zsub(B0[i], zscale(eps, dB_in[i]));
    }
    ref_zpotrs(cm, lo, n, nrhs, Ap, lda, Bp, ldb);
    ref_zpotrs(cm, lo, n, nrhs, Am, lda, Bm, ldb);
    for (int j = 0; j < nrhs; j++)
      for (int i = 0; i < n; i++) {
        int k = idx2(cm, i, j, ldb);
        z128 fd = zscale(0.5 / eps, zsub(Bp[k], Bm[k]));
        double err = hypot(dBf[k].r - fd.r, dBf[k].i - fd.i);
        assert(err < 1e-6);
      }
    free(Ap);
    free(Am);
    free(Bp);
    free(Bm);

    // Exact adjoint identity.
    double lhs = zmat_inner(cm, n, nrhs, dBf, ldb, adj_B, ldb) +
                 (activeA ? ztri_inner(cm, lo, n, dA_in, lda, adj_A0, lda) : 0);
    double rhs = zmat_inner(cm, n, nrhs, dBr, ldb, dB_in, ldb) +
                 (activeA ? ztri_inner(cm, lo, n, dAr, lda, dA_in, lda) : 0);
    double scale = fabs(lhs) + fabs(rhs) + 1.0;
    if (!(fabs(lhs - rhs) <= 1e-9 * scale)) {
      fprintf(stderr,
              "potrs_z FAIL api=%d lay=%d lo=%d n=%d nrhs=%d actA=%d: "
              "lhs=%.12g rhs=%.12g\n",
              api, lay, lo, n, nrhs, activeA, lhs, rhs);
      abort();
    }
  }

  free(A0);
  free(dA_in);
  free(B0);
  free(dB_in);
  free(adj_B);
  free(adj_A0);
  free(Af);
  free(Bf);
  free(dBf);
  free(Ar);
  free(dAr);
  free(Br);
  free(dBr);
  free(OutF);
  free(dOutF);
  free(OutR);
  free(dOutR);
}

static void test_potrs_c_one(int lo, int n, int nrhs) {
  int lda = n + 1, ldb = n + 2;
  size_t szA = (size_t)lda * n, szB = (size_t)ldb * nrhs;
  c64 *A0 = (c64 *)malloc(szA * sizeof(c64));
  c64 *dA_in = (c64 *)malloc(szA * sizeof(c64));
  c64 *B0 = (c64 *)malloc(szB * sizeof(c64));
  c64 *dB_in = (c64 *)malloc(szB * sizeof(c64));
  c64 *adj_B = (c64 *)malloc(szB * sizeof(c64));
  c64 *Af = (c64 *)malloc(szA * sizeof(c64));
  c64 *Bf = (c64 *)malloc(szB * sizeof(c64));
  c64 *dBf = (c64 *)malloc(szB * sizeof(c64));
  c64 *Ar = (c64 *)malloc(szA * sizeof(c64));
  c64 *dAr = (c64 *)calloc(szA, sizeof(c64));
  c64 *Br = (c64 *)malloc(szB * sizeof(c64));
  c64 *dBr = (c64 *)malloc(szB * sizeof(c64));
  for (int j = 0; j < n; j++)
    for (int i = 0; i < n; i++) {
      int k = i + j * lda;
      A0[k] = cmake((float)randu(), (float)randu());
      if (i == j)
        A0[k] = cmake(fabsf(A0[k].r) + 2.5f, 0.0f);
      dA_in[k] = cmake((float)randu(), (float)randu());
    }
  for (size_t i = 0; i < szB; i++) {
    B0[i] = cmake((float)randu(), (float)randu());
    dB_in[i] = cmake((float)randu(), (float)randu());
    adj_B[i] = cmake((float)randu(), (float)randu());
  }
  memcpy(Af, A0, szA * sizeof(c64));
  memcpy(Bf, B0, szB * sizeof(c64));
  memcpy(dBf, dB_in, szB * sizeof(c64));
  memcpy(Ar, A0, szA * sizeof(c64));
  memcpy(Br, B0, szB * sizeof(c64));
  memcpy(dBr, adj_B, szB * sizeof(c64));
  char cu = lo ? 'L' : 'U';
  __enzyme_fwddiff((void *)f_cpotrs_f, enzyme_const, cu, enzyme_const, n,
                   enzyme_const, nrhs, enzyme_dup, Af, dA_in, enzyme_const, lda,
                   enzyme_dup, Bf, dBf, enzyme_const, ldb);
  __enzyme_autodiff((void *)f_cpotrs_f, enzyme_const, cu, enzyme_const, n,
                    enzyme_const, nrhs, enzyme_dup, Ar, dAr, enzyme_const, lda,
                    enzyme_dup, Br, dBr, enzyme_const, ldb);
  double lhs = 0.0, rhs = 0.0;
  for (int j = 0; j < nrhs; j++)
    for (int i = 0; i < n; i++) {
      int k = i + j * ldb;
      lhs += (double)dBf[k].r * adj_B[k].r + (double)dBf[k].i * adj_B[k].i;
      rhs += (double)dBr[k].r * dB_in[k].r + (double)dBr[k].i * dB_in[k].i;
    }
  for (int j = 0; j < n; j++)
    for (int i = 0; i < n; i++) {
      if (lo ? (i < j) : (i > j))
        continue;
      int k = i + j * lda;
      rhs += (double)dAr[k].r * dA_in[k].r + (double)dAr[k].i * dA_in[k].i;
    }
  double scale = fabs(lhs) + fabs(rhs) + 1.0;
  if (!(fabs(lhs - rhs) <= 1e-4 * scale)) {
    fprintf(stderr, "potrs_c FAIL lo=%d n=%d nrhs=%d: lhs=%.9g rhs=%.9g\n", lo,
            n, nrhs, lhs, rhs);
    abort();
  }
  free(A0);
  free(dA_in);
  free(B0);
  free(dB_in);
  free(adj_B);
  free(Af);
  free(Bf);
  free(dBf);
  free(Ar);
  free(dAr);
  free(Br);
  free(dBr);
}

// Composed potrf + potrs (HPD linear solve A \ B) forward & reverse check.
static void test_posv_z_one(int api, int lay, int lo, int n, int nrhs) {
  int cm = (api == 0) ? 1 : (lay == 102);
  int lda = n + 1;
  int ldb = (cm ? n : nrhs) + 2;
  size_t szA = (size_t)lda * n;
  size_t szB = (size_t)ldb * (cm ? nrhs : n);
  z128 *A0 = (z128 *)malloc(szA * sizeof(z128));
  z128 *dA_in = (z128 *)malloc(szA * sizeof(z128));
  z128 *B0 = (z128 *)malloc(szB * sizeof(z128));
  z128 *dB_in = (z128 *)malloc(szB * sizeof(z128));
  z128 *adj_B = (z128 *)malloc(szB * sizeof(z128));
  z128 *Af = (z128 *)malloc(szA * sizeof(z128));
  z128 *dAf = (z128 *)malloc(szA * sizeof(z128));
  z128 *Bf = (z128 *)malloc(szB * sizeof(z128));
  z128 *dBf = (z128 *)malloc(szB * sizeof(z128));
  z128 *Ar = (z128 *)malloc(szA * sizeof(z128));
  z128 *dAr = (z128 *)calloc(szA, sizeof(z128));
  z128 *Br = (z128 *)malloc(szB * sizeof(z128));
  z128 *dBr = (z128 *)malloc(szB * sizeof(z128));

  fill_hpd_z(cm, lo, n, A0, lda, /*poisonNan=*/1, /*nonzeroDiagIm=*/1);
  fill_tri_z(cm, lo, n, dA_in, lda, /*poisonNan=*/1);
  for (size_t i = 0; i < szB; i++) {
    B0[i] = randz();
    dB_in[i] = randz();
    adj_B[i] = randz();
  }
  memcpy(Af, A0, szA * sizeof(z128));
  memcpy(dAf, dA_in, szA * sizeof(z128));
  memcpy(Bf, B0, szB * sizeof(z128));
  memcpy(dBf, dB_in, szB * sizeof(z128));
  memcpy(Ar, A0, szA * sizeof(z128));
  memcpy(Br, B0, szB * sizeof(z128));
  memcpy(dBr, adj_B, szB * sizeof(z128));
  if (api == 0) {
    char cu = lo ? 'L' : 'U';
    __enzyme_fwddiff((void *)f_zposv_f, enzyme_const, cu, enzyme_const, n,
                     enzyme_const, nrhs, enzyme_dup, Af, dAf, enzyme_const, lda,
                     enzyme_dup, Bf, dBf, enzyme_const, ldb);
    __enzyme_autodiff((void *)f_zposv_f, enzyme_const, cu, enzyme_const, n,
                      enzyme_const, nrhs, enzyme_dup, Ar, dAr, enzyme_const,
                      lda, enzyme_dup, Br, dBr, enzyme_const, ldb);
  } else {
    int iu = lo ? 122 : 121;
    __enzyme_fwddiff((void *)f_zposv_c, enzyme_const, lay, enzyme_const, iu,
                     enzyme_const, n, enzyme_const, nrhs, enzyme_dup, Af, dAf,
                     enzyme_const, lda, enzyme_dup, Bf, dBf, enzyme_const, ldb);
    __enzyme_autodiff((void *)f_zposv_c, enzyme_const, lay, enzyme_const, iu,
                      enzyme_const, n, enzyme_const, nrhs, enzyme_dup, Ar, dAr,
                      enzyme_const, lda, enzyme_dup, Br, dBr, enzyme_const,
                      ldb);
  }

  double lhs = zmat_inner(cm, n, nrhs, dBf, ldb, adj_B, ldb);
  double rhs = ztri_inner(cm, lo, n, dAr, lda, dA_in, lda) +
               zmat_inner(cm, n, nrhs, dBr, ldb, dB_in, ldb);
  double scale = fabs(lhs) + fabs(rhs) + 1.0;
  if (!(fabs(lhs - rhs) <= 1e-9 * scale)) {
    fprintf(stderr,
            "posv_z FAIL api=%d lay=%d lo=%d n=%d nrhs=%d: lhs=%.12g "
            "rhs=%.12g\n",
            api, lay, lo, n, nrhs, lhs, rhs);
    abort();
  }

  free(A0);
  free(dA_in);
  free(B0);
  free(dB_in);
  free(adj_B);
  free(Af);
  free(dAf);
  free(Bf);
  free(dBf);
  free(Ar);
  free(dAr);
  free(Br);
  free(dBr);
}

int main(void) {
  // 1. zpotrf: Fortran, CBLAS ColMajor (102), CBLAS RowMajor (101); U & L;
  //    n = 1, 4, 65, 130 (multi-block Murray path) with non-minimal lda.
  int potrf_ns[] = {1, 4, 65, 130};
  for (int ni = 0; ni < 4; ni++) {
    int n = potrf_ns[ni];
    int lda = n + 3;
    for (int lo = 0; lo <= 1; lo++) {
      test_potrf_z_one(0, 0, lo, n, lda);
      test_potrf_z_one(1, 102, lo, n, lda);
      test_potrf_z_one(1, 101, lo, n, lda);
    }
  }

  // 2. cpotrf (float complex): U & L, n = 4, 65.
  for (int lo = 0; lo <= 1; lo++) {
    test_potrf_c_one(lo, 4, 6);
    test_potrf_c_one(lo, 65, 67);
  }

  // 3. zpotrs: Fortran, CBLAS ColMajor & RowMajor; U & L;
  //    nrhs == 1 (trsv/trmv), nrhs < n, nrhs == n, nrhs > n (her2k + refl);
  //    active A+B, active B-only, and overwritten A & B.
  int potrs_cases[][2] = {{1, 1}, {4, 1}, {4, 3}, {4, 4}, {4, 6}};
  for (int ci = 0; ci < 5; ci++) {
    int n = potrs_cases[ci][0], nrhs = potrs_cases[ci][1];
    for (int lo = 0; lo <= 1; lo++) {
      for (int actA = 0; actA <= 1; actA++) {
        test_potrs_z_one(0, 0, lo, n, nrhs, actA, 0);
        test_potrs_z_one(1, 102, lo, n, nrhs, actA, 0);
        test_potrs_z_one(1, 101, lo, n, nrhs, actA, 0);
      }
      test_potrs_z_one(1, 102, lo, n, nrhs, 1, 1);
      test_potrs_z_one(1, 101, lo, n, nrhs, 1, 1);
    }
  }

  // 4. cpotrs (float complex): U & L, nrhs <= n and nrhs > n.
  for (int lo = 0; lo <= 1; lo++) {
    test_potrs_c_one(lo, 4, 1);
    test_potrs_c_one(lo, 4, 3);
    test_potrs_c_one(lo, 4, 6);
  }

  // 5. Composed zpotrf + zpotrs (HPD solve A \ B).
  int posv_nrhs[] = {1, 3, 6};
  for (int ri = 0; ri < 3; ri++) {
    for (int lo = 0; lo <= 1; lo++) {
      test_posv_z_one(0, 0, lo, 4, posv_nrhs[ri]);
      test_posv_z_one(1, 102, lo, 4, posv_nrhs[ri]);
      test_posv_z_one(1, 101, lo, 4, posv_nrhs[ri]);
    }
  }

  printf("ALL COMPLEX POTRF/POTRS TESTS PASSED\n");
  return 0;
}
