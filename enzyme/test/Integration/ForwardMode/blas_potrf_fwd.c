// RUN: if [ %llvmver -ge 12 ]; then %clang -O0 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern void __enzyme_fwddiff(void *, ...);
extern int enzyme_const, enzyme_dup;

typedef struct {
  double r, i;
} c128;
typedef struct {
  float r, i;
} c64;

static c128 z_mk(double r, double i) {
  c128 z = {r, i};
  return z;
}
static c128 z_add(c128 a, c128 b) { return z_mk(a.r + b.r, a.i + b.i); }
static c128 z_sub(c128 a, c128 b) { return z_mk(a.r - b.r, a.i - b.i); }
static c128 z_mul(c128 a, c128 b) {
  return z_mk(a.r * b.r - a.i * b.i, a.r * b.i + a.i * b.r);
}
static c128 z_div(c128 a, c128 b) {
  double d = b.r * b.r + b.i * b.i;
  return z_mk((a.r * b.r + a.i * b.i) / d, (a.i * b.r - a.r * b.i) / d);
}
static c128 z_conj(c128 a) { return z_mk(a.r, -a.i); }
static double z_abs(c128 a) { return hypot(a.r, a.i); }

static c64 c_mk(float r, float i) {
  c64 z = {r, i};
  return z;
}
static c64 c_add(c64 a, c64 b) { return c_mk(a.r + b.r, a.i + b.i); }
static c64 c_sub(c64 a, c64 b) { return c_mk(a.r - b.r, a.i - b.i); }
static c64 c_mul(c64 a, c64 b) {
  return c_mk(a.r * b.r - a.i * b.i, a.r * b.i + a.i * b.r);
}
static c64 c_div(c64 a, c64 b) {
  float d = b.r * b.r + b.i * b.i;
  return c_mk((a.r * b.r + a.i * b.i) / d, (a.i * b.r - a.r * b.i) / d);
}
static c64 c_conj(c64 a) { return c_mk(a.r, -a.i); }
static float c_abs(c64 a) { return hypotf(a.r, a.i); }

static int is_lower(char u) { return u == 'L' || u == 'l'; }
static int is_nt(char t) { return t == 'N' || t == 'n'; }
static int is_conj(char t) { return t == 'C' || t == 'c'; }
static int is_left(char s) { return s == 'L' || s == 'l'; }

// Real double stubs (column-major).
__attribute__((noinline)) void
dgemm_(const char *ta, const char *tb, const int *m, const int *n, const int *k,
       const double *alpha, const double *A, const int *lda, const double *B,
       const int *ldb, const double *beta, double *C, const int *ldc, int l1,
       int l2) {
  (void)l1;
  (void)l2;
  int tA = !is_nt(*ta), tB = !is_nt(*tb);
  for (int j = 0; j < *n; j++)
    for (int i = 0; i < *m; i++) {
      double s = 0.0;
      for (int p = 0; p < *k; p++)
        s += (tA ? A[p + i * (*lda)] : A[i + p * (*lda)]) *
             (tB ? B[j + p * (*ldb)] : B[p + j * (*ldb)]);
      C[i + j * (*ldc)] = (*alpha) * s + (*beta) * C[i + j * (*ldc)];
    }
}
__attribute__((noinline)) void dtrsm_(const char *side, const char *uplo,
                                      const char *trans, const char *diag,
                                      const int *m, const int *n,
                                      const double *alpha, const double *A,
                                      const int *lda, double *B, const int *ldb,
                                      int l1, int l2, int l3, int l4) {
  (void)diag;
  (void)l1;
  (void)l2;
  (void)l3;
  (void)l4;
  int lo = is_lower(*uplo), tr = !is_nt(*trans);
  for (int j = 0; j < *n; j++)
    for (int i = 0; i < *m; i++)
      B[i + j * (*ldb)] *= (*alpha);
  if (is_left(*side)) {
    assert(lo != tr);
    for (int j = 0; j < *n; j++)
      for (int i = 0; i < *m; i++) {
        double s = B[i + j * (*ldb)];
        for (int p = 0; p < i; p++)
          s -= (tr ? A[p + i * (*lda)] : A[i + p * (*lda)]) * B[p + j * (*ldb)];
        B[i + j * (*ldb)] = s / A[i + i * (*lda)];
      }
  } else {
    assert(lo == tr);
    for (int i = 0; i < *m; i++)
      for (int j = 0; j < *n; j++) {
        double s = B[i + j * (*ldb)];
        for (int p = 0; p < j; p++)
          s -= B[i + p * (*ldb)] * (tr ? A[j + p * (*lda)] : A[p + j * (*lda)]);
        B[i + j * (*ldb)] = s / A[j + j * (*lda)];
      }
  }
}
__attribute__((noinline)) void
dsyr2k_(const char *uplo, const char *trans, const int *n, const int *k,
        const double *alpha, const double *A, const int *lda, const double *B,
        const int *ldb, const double *beta, double *C, const int *ldc, int l1,
        int l2) {
  (void)l1;
  (void)l2;
  int lo = is_lower(*uplo), tr = !is_nt(*trans);
  for (int j = 0; j < *n; j++)
    for (int i = 0; i < *n; i++) {
      if (lo ? (i < j) : (i > j))
        continue;
      double s = 0.0;
      for (int p = 0; p < *k; p++) {
        double ai = tr ? A[p + i * (*lda)] : A[i + p * (*lda)];
        double aj = tr ? A[p + j * (*lda)] : A[j + p * (*lda)];
        double bi = tr ? B[p + i * (*ldb)] : B[i + p * (*ldb)];
        double bj = tr ? B[p + j * (*ldb)] : B[j + p * (*ldb)];
        s += ai * bj + bi * aj;
      }
      C[i + j * (*ldc)] = (*alpha) * s + (*beta) * C[i + j * (*ldc)];
    }
}
__attribute__((noinline)) void dpotrf_(const char *uplo, const int *n,
                                       double *A, const int *lda, int *info,
                                       int l1) {
  (void)l1;
  int lo = is_lower(*uplo);
  *info = 0;
  for (int j = 0; j < *n; j++) {
    double s = A[j + j * (*lda)];
    for (int k = 0; k < j; k++) {
      double v = lo ? A[j + k * (*lda)] : A[k + j * (*lda)];
      s -= v * v;
    }
    if (!(s > 0.0)) {
      *info = j + 1;
      return;
    }
    double ljj = sqrt(s);
    A[j + j * (*lda)] = ljj;
    for (int i = j + 1; i < *n; i++) {
      double t = lo ? A[i + j * (*lda)] : A[j + i * (*lda)];
      for (int k = 0; k < j; k++)
        t -= (lo ? A[i + k * (*lda)] : A[k + i * (*lda)]) *
             (lo ? A[j + k * (*lda)] : A[k + j * (*lda)]);
      if (lo)
        A[i + j * (*lda)] = t / ljj;
      else
        A[j + i * (*lda)] = t / ljj;
    }
  }
}

// Single-precision real stubs.
__attribute__((noinline)) void
sgemm_(const char *ta, const char *tb, const int *m, const int *n, const int *k,
       const float *alpha, const float *A, const int *lda, const float *B,
       const int *ldb, const float *beta, float *C, const int *ldc, int l1,
       int l2) {
  (void)l1;
  (void)l2;
  int tA = !is_nt(*ta), tB = !is_nt(*tb);
  for (int j = 0; j < *n; j++)
    for (int i = 0; i < *m; i++) {
      float s = 0.0f;
      for (int p = 0; p < *k; p++)
        s += (tA ? A[p + i * (*lda)] : A[i + p * (*lda)]) *
             (tB ? B[j + p * (*ldb)] : B[p + j * (*ldb)]);
      C[i + j * (*ldc)] = (*alpha) * s + (*beta) * C[i + j * (*ldc)];
    }
}
__attribute__((noinline)) void strsm_(const char *side, const char *uplo,
                                      const char *trans, const char *diag,
                                      const int *m, const int *n,
                                      const float *alpha, const float *A,
                                      const int *lda, float *B, const int *ldb,
                                      int l1, int l2, int l3, int l4) {
  (void)diag;
  (void)l1;
  (void)l2;
  (void)l3;
  (void)l4;
  int lo = is_lower(*uplo), tr = !is_nt(*trans);
  for (int j = 0; j < *n; j++)
    for (int i = 0; i < *m; i++)
      B[i + j * (*ldb)] *= (*alpha);
  if (is_left(*side)) {
    for (int j = 0; j < *n; j++)
      for (int i = 0; i < *m; i++) {
        float s = B[i + j * (*ldb)];
        for (int p = 0; p < i; p++)
          s -= (tr ? A[p + i * (*lda)] : A[i + p * (*lda)]) * B[p + j * (*ldb)];
        B[i + j * (*ldb)] = s / A[i + i * (*lda)];
      }
  } else {
    for (int i = 0; i < *m; i++)
      for (int j = 0; j < *n; j++) {
        float s = B[i + j * (*ldb)];
        for (int p = 0; p < j; p++)
          s -= B[i + p * (*ldb)] * (tr ? A[j + p * (*lda)] : A[p + j * (*lda)]);
        B[i + j * (*ldb)] = s / A[j + j * (*lda)];
      }
  }
}
__attribute__((noinline)) void
ssyr2k_(const char *uplo, const char *trans, const int *n, const int *k,
        const float *alpha, const float *A, const int *lda, const float *B,
        const int *ldb, const float *beta, float *C, const int *ldc, int l1,
        int l2) {
  (void)l1;
  (void)l2;
  int lo = is_lower(*uplo), tr = !is_nt(*trans);
  for (int j = 0; j < *n; j++)
    for (int i = 0; i < *n; i++) {
      if (lo ? (i < j) : (i > j))
        continue;
      float s = 0.0f;
      for (int p = 0; p < *k; p++) {
        float ai = tr ? A[p + i * (*lda)] : A[i + p * (*lda)];
        float aj = tr ? A[p + j * (*lda)] : A[j + p * (*lda)];
        float bi = tr ? B[p + i * (*ldb)] : B[i + p * (*ldb)];
        float bj = tr ? B[p + j * (*ldb)] : B[j + p * (*ldb)];
        s += ai * bj + bi * aj;
      }
      C[i + j * (*ldc)] = (*alpha) * s + (*beta) * C[i + j * (*ldc)];
    }
}
__attribute__((noinline)) void spotrf_(const char *uplo, const int *n, float *A,
                                       const int *lda, int *info, int l1) {
  (void)l1;
  int lo = is_lower(*uplo);
  *info = 0;
  for (int j = 0; j < *n; j++) {
    float s = A[j + j * (*lda)];
    for (int k = 0; k < j; k++) {
      float v = lo ? A[j + k * (*lda)] : A[k + j * (*lda)];
      s -= v * v;
    }
    if (!(s > 0.0f)) {
      *info = j + 1;
      return;
    }
    float ljj = sqrtf(s);
    A[j + j * (*lda)] = ljj;
    for (int i = j + 1; i < *n; i++) {
      float t = lo ? A[i + j * (*lda)] : A[j + i * (*lda)];
      for (int k = 0; k < j; k++)
        t -= (lo ? A[i + k * (*lda)] : A[k + i * (*lda)]) *
             (lo ? A[j + k * (*lda)] : A[k + j * (*lda)]);
      if (lo)
        A[i + j * (*lda)] = t / ljj;
      else
        A[j + i * (*lda)] = t / ljj;
    }
  }
}

// Complex double stubs (column-major). zher2k_ beta is real double*.
__attribute__((noinline)) void zgemm_(const char *ta, const char *tb,
                                      const int *m, const int *n, const int *k,
                                      const c128 *alpha, const c128 *A,
                                      const int *lda, const c128 *B,
                                      const int *ldb, const c128 *beta, c128 *C,
                                      const int *ldc, int l1, int l2) {
  (void)l1;
  (void)l2;
  for (int j = 0; j < *n; j++)
    for (int i = 0; i < *m; i++) {
      c128 s = z_mk(0.0, 0.0);
      for (int p = 0; p < *k; p++) {
        c128 a = is_nt(*ta) ? A[i + p * (*lda)] : A[p + i * (*lda)];
        c128 b = is_nt(*tb) ? B[p + j * (*ldb)] : B[j + p * (*ldb)];
        if (is_conj(*ta))
          a = z_conj(a);
        if (is_conj(*tb))
          b = z_conj(b);
        s = z_add(s, z_mul(a, b));
      }
      C[i + j * (*ldc)] =
          z_add(z_mul(*alpha, s), z_mul(*beta, C[i + j * (*ldc)]));
    }
}
__attribute__((noinline)) void ztrsm_(const char *side, const char *uplo,
                                      const char *trans, const char *diag,
                                      const int *m, const int *n,
                                      const c128 *alpha, const c128 *A,
                                      const int *lda, c128 *B, const int *ldb,
                                      int l1, int l2, int l3, int l4) {
  (void)diag;
  (void)l1;
  (void)l2;
  (void)l3;
  (void)l4;
  int lo = is_lower(*uplo), tr = !is_nt(*trans), cj = is_conj(*trans);
  for (int j = 0; j < *n; j++)
    for (int i = 0; i < *m; i++)
      B[i + j * (*ldb)] = z_mul(B[i + j * (*ldb)], *alpha);
  if (is_left(*side)) {
    for (int j = 0; j < *n; j++)
      for (int i = 0; i < *m; i++) {
        c128 s = B[i + j * (*ldb)];
        for (int p = 0; p < i; p++) {
          c128 a = tr ? A[p + i * (*lda)] : A[i + p * (*lda)];
          s = z_sub(s, z_mul(cj ? z_conj(a) : a, B[p + j * (*ldb)]));
        }
        c128 d = A[i + i * (*lda)];
        B[i + j * (*ldb)] = z_div(s, cj ? z_conj(d) : d);
      }
  } else {
    for (int i = 0; i < *m; i++)
      for (int j = 0; j < *n; j++) {
        c128 s = B[i + j * (*ldb)];
        for (int p = 0; p < j; p++) {
          c128 a = tr ? A[j + p * (*lda)] : A[p + j * (*lda)];
          s = z_sub(s, z_mul(B[i + p * (*ldb)], cj ? z_conj(a) : a));
        }
        c128 d = A[j + j * (*lda)];
        B[i + j * (*ldb)] = z_div(s, cj ? z_conj(d) : d);
      }
  }
}
__attribute__((noinline)) void
zher2k_(const char *uplo, const char *trans, const int *n, const int *k,
        const c128 *alpha, const c128 *A, const int *lda, const c128 *B,
        const int *ldb, const double *beta, c128 *C, const int *ldc, int l1,
        int l2) {
  (void)l1;
  (void)l2;
  int lo = is_lower(*uplo), tr = !is_nt(*trans);
  c128 ca = z_conj(*alpha);
  for (int j = 0; j < *n; j++)
    for (int i = 0; i < *n; i++) {
      if (lo ? (i < j) : (i > j))
        continue;
      c128 s = z_mk(0.0, 0.0);
      for (int p = 0; p < *k; p++) {
        if (!tr) {
          c128 t1 = z_mul(*alpha,
                          z_mul(A[i + p * (*lda)], z_conj(B[j + p * (*ldb)])));
          c128 t2 =
              z_mul(ca, z_mul(B[i + p * (*ldb)], z_conj(A[j + p * (*lda)])));
          s = z_add(s, z_add(t1, t2));
        } else {
          c128 t1 = z_mul(*alpha,
                          z_mul(z_conj(A[p + i * (*lda)]), B[p + j * (*ldb)]));
          c128 t2 =
              z_mul(ca, z_mul(z_conj(B[p + i * (*ldb)]), A[p + j * (*lda)]));
          s = z_add(s, z_add(t1, t2));
        }
      }
      c128 old = C[i + j * (*ldc)];
      c128 v = z_mk(s.r + (*beta) * old.r, s.i + (*beta) * old.i);
      C[i + j * (*ldc)] = (i == j) ? z_mk(v.r, 0.0) : v;
    }
}
__attribute__((noinline)) void zpotrf_(const char *uplo, const int *n, c128 *A,
                                       const int *lda, int *info, int l1) {
  (void)l1;
  int lo = is_lower(*uplo);
  *info = 0;
  for (int j = 0; j < *n; j++) {
    double s = A[j + j * (*lda)].r;
    for (int k = 0; k < j; k++) {
      c128 v = lo ? A[j + k * (*lda)] : A[k + j * (*lda)];
      s -= v.r * v.r + v.i * v.i;
    }
    if (!(s > 0.0)) {
      *info = j + 1;
      return;
    }
    double ljj = sqrt(s);
    A[j + j * (*lda)] = z_mk(ljj, 0.0);
    for (int i = j + 1; i < *n; i++) {
      c128 t = lo ? A[i + j * (*lda)] : A[j + i * (*lda)];
      for (int k = 0; k < j; k++) {
        c128 vi = lo ? A[i + k * (*lda)] : A[k + i * (*lda)];
        c128 vj = lo ? A[j + k * (*lda)] : A[k + j * (*lda)];
        t = z_sub(t, z_mul(vi, z_conj(vj)));
      }
      c128 q = z_mk(t.r / ljj, t.i / ljj);
      if (lo)
        A[i + j * (*lda)] = q;
      else
        A[j + i * (*lda)] = q;
    }
  }
}

// Complex float stubs.
__attribute__((noinline)) void cgemm_(const char *ta, const char *tb,
                                      const int *m, const int *n, const int *k,
                                      const c64 *alpha, const c64 *A,
                                      const int *lda, const c64 *B,
                                      const int *ldb, const c64 *beta, c64 *C,
                                      const int *ldc, int l1, int l2) {
  (void)l1;
  (void)l2;
  for (int j = 0; j < *n; j++)
    for (int i = 0; i < *m; i++) {
      c64 s = c_mk(0.0f, 0.0f);
      for (int p = 0; p < *k; p++) {
        c64 a = is_nt(*ta) ? A[i + p * (*lda)] : A[p + i * (*lda)];
        c64 b = is_nt(*tb) ? B[p + j * (*ldb)] : B[j + p * (*ldb)];
        if (is_conj(*ta))
          a = c_conj(a);
        if (is_conj(*tb))
          b = c_conj(b);
        s = c_add(s, c_mul(a, b));
      }
      C[i + j * (*ldc)] =
          c_add(c_mul(*alpha, s), c_mul(*beta, C[i + j * (*ldc)]));
    }
}
__attribute__((noinline)) void
ctrsm_(const char *side, const char *uplo, const char *trans, const char *diag,
       const int *m, const int *n, const c64 *alpha, const c64 *A,
       const int *lda, c64 *B, const int *ldb, int l1, int l2, int l3, int l4) {
  (void)diag;
  (void)l1;
  (void)l2;
  (void)l3;
  (void)l4;
  int lo = is_lower(*uplo), tr = !is_nt(*trans), cj = is_conj(*trans);
  for (int j = 0; j < *n; j++)
    for (int i = 0; i < *m; i++)
      B[i + j * (*ldb)] = c_mul(B[i + j * (*ldb)], *alpha);
  if (is_left(*side)) {
    for (int j = 0; j < *n; j++)
      for (int i = 0; i < *m; i++) {
        c64 s = B[i + j * (*ldb)];
        for (int p = 0; p < i; p++) {
          c64 a = tr ? A[p + i * (*lda)] : A[i + p * (*lda)];
          s = c_sub(s, c_mul(cj ? c_conj(a) : a, B[p + j * (*ldb)]));
        }
        c64 d = A[i + i * (*lda)];
        B[i + j * (*ldb)] = c_div(s, cj ? c_conj(d) : d);
      }
  } else {
    for (int i = 0; i < *m; i++)
      for (int j = 0; j < *n; j++) {
        c64 s = B[i + j * (*ldb)];
        for (int p = 0; p < j; p++) {
          c64 a = tr ? A[j + p * (*lda)] : A[p + j * (*lda)];
          s = c_sub(s, c_mul(B[i + p * (*ldb)], cj ? c_conj(a) : a));
        }
        c64 d = A[j + j * (*lda)];
        B[i + j * (*ldb)] = c_div(s, cj ? c_conj(d) : d);
      }
  }
}
__attribute__((noinline)) void cher2k_(const char *uplo, const char *trans,
                                       const int *n, const int *k,
                                       const c64 *alpha, const c64 *A,
                                       const int *lda, const c64 *B,
                                       const int *ldb, const float *beta,
                                       c64 *C, const int *ldc, int l1, int l2) {
  (void)l1;
  (void)l2;
  int lo = is_lower(*uplo), tr = !is_nt(*trans);
  c64 ca = c_conj(*alpha);
  for (int j = 0; j < *n; j++)
    for (int i = 0; i < *n; i++) {
      if (lo ? (i < j) : (i > j))
        continue;
      c64 s = c_mk(0.0f, 0.0f);
      for (int p = 0; p < *k; p++) {
        if (!tr) {
          c64 t1 = c_mul(*alpha,
                         c_mul(A[i + p * (*lda)], c_conj(B[j + p * (*ldb)])));
          c64 t2 =
              c_mul(ca, c_mul(B[i + p * (*ldb)], c_conj(A[j + p * (*lda)])));
          s = c_add(s, c_add(t1, t2));
        } else {
          c64 t1 = c_mul(*alpha,
                         c_mul(c_conj(A[p + i * (*lda)]), B[p + j * (*ldb)]));
          c64 t2 =
              c_mul(ca, c_mul(c_conj(B[p + i * (*ldb)]), A[p + j * (*lda)]));
          s = c_add(s, c_add(t1, t2));
        }
      }
      c64 old = C[i + j * (*ldc)];
      c64 v = c_mk(s.r + (*beta) * old.r, s.i + (*beta) * old.i);
      C[i + j * (*ldc)] = (i == j) ? c_mk(v.r, 0.0f) : v;
    }
}
__attribute__((noinline)) void cpotrf_(const char *uplo, const int *n, c64 *A,
                                       const int *lda, int *info, int l1) {
  (void)l1;
  int lo = is_lower(*uplo);
  *info = 0;
  for (int j = 0; j < *n; j++) {
    float s = A[j + j * (*lda)].r;
    for (int k = 0; k < j; k++) {
      c64 v = lo ? A[j + k * (*lda)] : A[k + j * (*lda)];
      s -= v.r * v.r + v.i * v.i;
    }
    if (!(s > 0.0f)) {
      *info = j + 1;
      return;
    }
    float ljj = sqrtf(s);
    A[j + j * (*lda)] = c_mk(ljj, 0.0f);
    for (int i = j + 1; i < *n; i++) {
      c64 t = lo ? A[i + j * (*lda)] : A[j + i * (*lda)];
      for (int k = 0; k < j; k++) {
        c64 vi = lo ? A[i + k * (*lda)] : A[k + i * (*lda)];
        c64 vj = lo ? A[j + k * (*lda)] : A[k + j * (*lda)];
        t = c_sub(t, c_mul(vi, c_conj(vj)));
      }
      c64 q = c_mk(t.r / ljj, t.i / ljj);
      if (lo)
        A[i + j * (*lda)] = q;
      else
        A[j + i * (*lda)] = q;
    }
  }
}

static void call_d(int u, int n, double *A, int lda, int *info) {
  char cu = (char)u;
  dpotrf_(&cu, &n, A, &lda, info, 1);
}
static void call_s(int u, int n, float *A, int lda, int *info) {
  char cu = (char)u;
  spotrf_(&cu, &n, A, &lda, info, 1);
}
static void call_z(int u, int n, c128 *A, int lda, int *info) {
  char cu = (char)u;
  zpotrf_(&cu, &n, A, &lda, info, 1);
}
static void call_c(int u, int n, c64 *A, int lda, int *info) {
  char cu = (char)u;
  cpotrf_(&cu, &n, A, &lda, info, 1);
}

static double det_val(int s) {
  unsigned x = (unsigned)(s * 2654435761u + 1013904223u);
  return ((double)(x % 1001) / 500.0 - 1.0) * 0.2;
}

static void test_double(int n, char uplo) {
  int lo = is_lower(uplo), lda = n + 3;
  size_t sz = (size_t)(lda * (n > 0 ? n : 1));
  double *A0 = malloc(sz * sizeof(double));
  double *A = malloc(sz * sizeof(double));
  double *dA0 = malloc(sz * sizeof(double));
  double *dA = malloc(sz * sizeof(double));
  for (size_t i = 0; i < sz; i++) {
    A0[i] = NAN;
    dA0[i] = NAN;
  }
  for (int j = 0; j < n; j++)
    for (int i = 0; i < n; i++) {
      if (lo ? (i < j) : (i > j))
        continue;
      int a = i > j ? i : j, b = i > j ? j : i;
      A0[i + j * lda] = (i == j) ? (n * 0.5 + 3.0 + det_val(i * 13))
                                 : det_val(a * 97 + b * 31);
      dA0[i + j * lda] = det_val(a * 53 + b * 17 + 7);
    }
  memcpy(A, A0, sz * sizeof(double));
  memcpy(dA, dA0, sz * sizeof(double));
  int info = -1;
  __enzyme_fwddiff((void *)call_d, enzyme_const, (int)uplo, enzyme_const, n,
                   enzyme_dup, A, dA, enzyme_const, lda, enzyme_const, &info);
  assert(info == 0);
  for (int j = 0; j < n; j++)
    for (int i = 0; i < lda; i++) {
      if (i >= n || (lo ? (i < j) : (i > j))) {
        assert(isnan(dA[i + j * lda]));
        continue;
      }
      double rec = 0.0;
      int lim = i < j ? i : j;
      for (int k = 0; k <= lim; k++) {
        if (lo)
          rec += dA[i + k * lda] * A[j + k * lda] +
                 A[i + k * lda] * dA[j + k * lda];
        else
          rec += dA[k + i * lda] * A[k + j * lda] +
                 A[k + i * lda] * dA[k + j * lda];
      }
      assert(fabs(rec - dA0[i + j * lda]) < 1e-10);
    }
  free(A0);
  free(A);
  free(dA0);
  free(dA);
}

static void test_z(int n, char uplo) {
  int lo = is_lower(uplo), lda = n + 2;
  size_t sz = (size_t)(lda * (n > 0 ? n : 1));
  c128 *A0 = malloc(sz * sizeof(c128));
  c128 *A = malloc(sz * sizeof(c128));
  c128 *dA0 = malloc(sz * sizeof(c128));
  c128 *dA = malloc(sz * sizeof(c128));
  for (size_t i = 0; i < sz; i++) {
    A0[i] = z_mk(NAN, NAN);
    dA0[i] = z_mk(NAN, NAN);
  }
  for (int j = 0; j < n; j++)
    for (int i = 0; i < n; i++) {
      if (lo ? (i < j) : (i > j))
        continue;
      if (i == j) {
        A0[i + j * lda] = z_mk(n * 0.6 + 4.0 + det_val(i * 19), 77.0);
        dA0[i + j * lda] = z_mk(det_val(i * 29 + 3), 55.0);
      } else {
        A0[i + j * lda] =
            z_mk(det_val(i * 71 + j * 23), det_val(i * 41 + j * 11));
        dA0[i + j * lda] =
            z_mk(det_val(i * 61 + j * 37), det_val(i * 83 + j * 5));
      }
    }
  memcpy(A, A0, sz * sizeof(c128));
  memcpy(dA, dA0, sz * sizeof(c128));
  int info = -1;
  __enzyme_fwddiff((void *)call_z, enzyme_const, (int)uplo, enzyme_const, n,
                   enzyme_dup, A, dA, enzyme_const, lda, enzyme_const, &info);
  assert(info == 0);
  for (int j = 0; j < n; j++)
    for (int i = 0; i < lda; i++) {
      if (i >= n || (lo ? (i < j) : (i > j))) {
        assert(isnan(dA[i + j * lda].r) && isnan(dA[i + j * lda].i));
        continue;
      }
      if (i == j)
        assert(dA[i + j * lda].i == 0.0);
      c128 rec = z_mk(0.0, 0.0);
      int lim = i < j ? i : j;
      for (int k = 0; k <= lim; k++) {
        if (lo) {
          rec = z_add(rec, z_mul(dA[i + k * lda], z_conj(A[j + k * lda])));
          rec = z_add(rec, z_mul(A[i + k * lda], z_conj(dA[j + k * lda])));
        } else {
          rec = z_add(rec, z_mul(z_conj(dA[k + i * lda]), A[k + j * lda]));
          rec = z_add(rec, z_mul(z_conj(A[k + i * lda]), dA[k + j * lda]));
        }
      }
      c128 expv = (i == j) ? z_mk(dA0[i + j * lda].r, 0.0) : dA0[i + j * lda];
      assert(z_abs(z_sub(rec, expv)) < 1e-10);
    }
  free(A0);
  free(A);
  free(dA0);
  free(dA);
}

static void test_float_and_cfloat(void) {
  int n = 67, lda = 69;
  for (int iu = 0; iu < 2; iu++) {
    char u = iu ? 'U' : 'L';
    int lo = is_lower(u);
    float *A = calloc((size_t)(lda * n), sizeof(float));
    float *dA = calloc((size_t)(lda * n), sizeof(float));
    float *dA0 = calloc((size_t)(lda * n), sizeof(float));
    c64 *CA = calloc((size_t)(lda * n), sizeof(c64));
    c64 *CdA = calloc((size_t)(lda * n), sizeof(c64));
    c64 *CdA0 = calloc((size_t)(lda * n), sizeof(c64));
    for (int j = 0; j < n; j++)
      for (int i = 0; i < n; i++) {
        if (lo ? (i < j) : (i > j))
          continue;
        A[i + j * lda] = (i == j) ? 20.0f : (float)det_val(i * 19 + j * 7);
        dA[i + j * lda] = dA0[i + j * lda] = (float)det_val(i * 11 + j * 23);
        CA[i + j * lda] = (i == j) ? c_mk(20.0f, 9.0f)
                                   : c_mk((float)det_val(i * 13 + j * 5),
                                          (float)det_val(i * 3 + j * 29));
        CdA[i + j * lda] = CdA0[i + j * lda] = c_mk(
            (float)det_val(i * 31 + j * 2), (float)det_val(i * 7 + j * 41));
      }
    int info = -1;
    __enzyme_fwddiff((void *)call_s, enzyme_const, (int)u, enzyme_const, n,
                     enzyme_dup, A, dA, enzyme_const, lda, enzyme_const, &info);
    assert(info == 0);
    __enzyme_fwddiff((void *)call_c, enzyme_const, (int)u, enzyme_const, n,
                     enzyme_dup, CA, CdA, enzyme_const, lda, enzyme_const,
                     &info);
    assert(info == 0);
    for (int j = 0; j < n; j++)
      for (int i = 0; i < n; i++) {
        if (lo ? (i < j) : (i > j))
          continue;
        float r = 0.0f;
        c64 cr = c_mk(0.0f, 0.0f);
        int lim = i < j ? i : j;
        for (int k = 0; k <= lim; k++) {
          if (lo) {
            r += dA[i + k * lda] * A[j + k * lda] +
                 A[i + k * lda] * dA[j + k * lda];
            cr = c_add(cr, c_mul(CdA[i + k * lda], c_conj(CA[j + k * lda])));
            cr = c_add(cr, c_mul(CA[i + k * lda], c_conj(CdA[j + k * lda])));
          } else {
            r += dA[k + i * lda] * A[k + j * lda] +
                 A[k + i * lda] * dA[k + j * lda];
            cr = c_add(cr, c_mul(c_conj(CdA[k + i * lda]), CA[k + j * lda]));
            cr = c_add(cr, c_mul(c_conj(CA[k + i * lda]), CdA[k + j * lda]));
          }
        }
        assert(fabsf(r - dA0[i + j * lda]) < 1e-4f);
        c64 ce = (i == j) ? c_mk(CdA0[i + j * lda].r, 0.0f) : CdA0[i + j * lda];
        assert(c_abs(c_sub(cr, ce)) < 1e-4f);
      }
    free(A);
    free(dA);
    free(dA0);
    free(CA);
    free(CdA);
    free(CdA0);
  }
}

static void test_non_spd(void) {
  double A[4] = {-1.0, 0.0, 0.0, 1.0};
  double dA[4] = {1.5, 2.5, 3.5, 4.5};
  int info = 0;
  __enzyme_fwddiff((void *)call_d, enzyme_const, (int)'L', enzyme_const, 2,
                   enzyme_dup, A, dA, enzyme_const, 2, enzyme_const, &info);
  assert(info == 1);
  assert(dA[0] == 1.5 && dA[1] == 2.5 && dA[2] == 3.5 && dA[3] == 4.5);
}

int main(void) {
  int sizes[] = {0, 1, 2, 5, 32, 33, 64, 65};
  for (int s = 0; s < 8; s++) {
    test_double(sizes[s], 'L');
    test_double(sizes[s], 'U');
    test_z(sizes[s], 'L');
    test_z(sizes[s], 'U');
  }
  test_float_and_cfloat();
  test_non_spd();
  printf("ALL PASSED\n");
  return 0;
}
