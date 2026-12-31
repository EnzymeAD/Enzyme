// RUN: if [ %llvmver -ge 12 ]; then %clang -O0 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O1 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O3 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme -mllvm -enzyme-inline=1 | %lli - ; fi

// Forward mode of CBLAS complex gemm (cblas_zgemm / cblas_cgemm), where alpha
// and beta are passed by const void* pointer rather than by value.

#include "../test_utils.h"

extern int enzyme_runtime_activity;
void __enzyme_fwddiff(void *, ...);

typedef struct {
  double re, im;
} c64;

typedef struct {
  float re, im;
} c32;

static c64 c64_add(c64 a, c64 b) { return (c64){a.re + b.re, a.im + b.im}; }
static c64 c64_mul(c64 a, c64 b) {
  return (c64){a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re};
}
static c64 c64_conj(c64 a) { return (c64){a.re, -a.im}; }

static c32 c32_add(c32 a, c32 b) { return (c32){a.re + b.re, a.im + b.im}; }
static c32 c32_mul(c32 a, c32 b) {
  return (c32){a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re};
}
static c32 c32_conj(c32 a) { return (c32){a.re, -a.im}; }

static c64 mat_get64(int layout, const c64 *M, int ld, int r, int c, int tr) {
  int rr = (tr == 111) ? r : c;
  int cc = (tr == 111) ? c : r;
  c64 v = (layout == 101) ? M[rr * ld + cc] : M[rr + cc * ld];
  return (tr == 113) ? c64_conj(v) : v;
}

static c32 mat_get32(int layout, const c32 *M, int ld, int r, int c, int tr) {
  int rr = (tr == 111) ? r : c;
  int cc = (tr == 111) ? c : r;
  c32 v = (layout == 101) ? M[rr * ld + cc] : M[rr + cc * ld];
  return (tr == 113) ? c32_conj(v) : v;
}

__attribute__((noinline)) void cblas_zgemm(int layout, int transa, int transb,
                                           int m, int n, int k,
                                           const void *alpha_p,
                                           const void *A_p, int lda,
                                           const void *B_p, int ldb,
                                           const void *beta_p, void *C_p,
                                           int ldc) {
  c64 alpha = *(const c64 *)alpha_p;
  c64 beta = *(const c64 *)beta_p;
  const c64 *A = (const c64 *)A_p;
  const c64 *B = (const c64 *)B_p;
  c64 *C = (c64 *)C_p;
  for (int i = 0; i < m; i++) {
    for (int j = 0; j < n; j++) {
      c64 sum = {0.0, 0.0};
      for (int p = 0; p < k; p++) {
        c64 a = mat_get64(layout, A, lda, i, p, transa);
        c64 b = mat_get64(layout, B, ldb, p, j, transb);
        sum = c64_add(sum, c64_mul(a, b));
      }
      int idx = (layout == 101) ? (i * ldc + j) : (i + j * ldc);
      c64 c_old = (beta.re == 0.0 && beta.im == 0.0)
                      ? (c64){0.0, 0.0}
                      : c64_mul(beta, C[idx]);
      C[idx] = c64_add(c_old, c64_mul(alpha, sum));
    }
  }
}

__attribute__((noinline)) void cblas_cgemm(int layout, int transa, int transb,
                                           int m, int n, int k,
                                           const void *alpha_p,
                                           const void *A_p, int lda,
                                           const void *B_p, int ldb,
                                           const void *beta_p, void *C_p,
                                           int ldc) {
  c32 alpha = *(const c32 *)alpha_p;
  c32 beta = *(const c32 *)beta_p;
  const c32 *A = (const c32 *)A_p;
  const c32 *B = (const c32 *)B_p;
  c32 *C = (c32 *)C_p;
  for (int i = 0; i < m; i++) {
    for (int j = 0; j < n; j++) {
      c32 sum = {0.0f, 0.0f};
      for (int p = 0; p < k; p++) {
        c32 a = mat_get32(layout, A, lda, i, p, transa);
        c32 b = mat_get32(layout, B, ldb, p, j, transb);
        sum = c32_add(sum, c32_mul(a, b));
      }
      int idx = (layout == 101) ? (i * ldc + j) : (i + j * ldc);
      c32 c_old = (beta.re == 0.0f && beta.im == 0.0f)
                      ? (c32){0.0f, 0.0f}
                      : c32_mul(beta, C[idx]);
      C[idx] = c32_add(c_old, c32_mul(alpha, sum));
    }
  }
}

__attribute__((noinline)) void cblas_zscal(int n, const void *alpha_p,
                                           void *x_p, int incx) {
  if (n <= 0 || incx <= 0)
    return;
  c64 a = *(const c64 *)alpha_p;
  c64 *x = (c64 *)x_p;
  for (int i = 0; i < n; i++)
    x[i * incx] = c64_mul(a, x[i * incx]);
}

__attribute__((noinline)) void cblas_cscal(int n, const void *alpha_p,
                                           void *x_p, int incx) {
  if (n <= 0 || incx <= 0)
    return;
  c32 a = *(const c32 *)alpha_p;
  c32 *x = (c32 *)x_p;
  for (int i = 0; i < n; i++)
    x[i * incx] = c32_mul(a, x[i * incx]);
}

__attribute__((noinline)) void cblas_zaxpy(int n, const void *alpha_p,
                                           const void *x_p, int incx,
                                           void *y_p, int incy) {
  if (n <= 0)
    return;
  c64 a = *(const c64 *)alpha_p;
  const c64 *x = (const c64 *)x_p;
  c64 *y = (c64 *)y_p;
  for (int i = 0; i < n; i++) {
    int ix = incx >= 0 ? i * incx : (n - 1 - i) * -incx;
    int iy = incy >= 0 ? i * incy : (n - 1 - i) * -incy;
    y[iy] = c64_add(y[iy], c64_mul(a, x[ix]));
  }
}

__attribute__((noinline)) void cblas_caxpy(int n, const void *alpha_p,
                                           const void *x_p, int incx,
                                           void *y_p, int incy) {
  if (n <= 0)
    return;
  c32 a = *(const c32 *)alpha_p;
  const c32 *x = (const c32 *)x_p;
  c32 *y = (c32 *)y_p;
  for (int i = 0; i < n; i++) {
    int ix = incx >= 0 ? i * incx : (n - 1 - i) * -incx;
    int iy = incy >= 0 ? i * incy : (n - 1 - i) * -incy;
    y[iy] = c32_add(y[iy], c32_mul(a, x[ix]));
  }
}

static void wrap_zgemm(int layout, int ta, int tb, int m, int n, int k,
                       const c64 *alpha, const c64 *A, int lda, const c64 *B,
                       int ldb, const c64 *beta, c64 *C, int ldc) {
  cblas_zgemm(layout, ta, tb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

static void wrap_cgemm(int layout, int ta, int tb, int m, int n, int k,
                       const c32 *alpha, const c32 *A, int lda, const c32 *B,
                       int ldb, const c32 *beta, c32 *C, int ldc) {
  cblas_cgemm(layout, ta, tb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

static void check_zgemm_case(int layout, int ta, int tb, c64 alpha, c64 dalpha,
                             c64 beta, c64 dbeta, int rt_alpha, int rt_beta,
                             int rt_A, int rt_B) {
  int m = 2, n = 3, k = 2;
  int lda = (layout == 101) ? ((ta == 111) ? k : m) : ((ta == 111) ? m : k);
  int ldb = (layout == 101) ? ((tb == 111) ? n : k) : ((tb == 111) ? k : n);
  int ldc = (layout == 101) ? n : m;
  c64 A[6], dA[6], B[6], dB[6], C[6], dC[6];
  c64 C_p[6], C_m[6], A_p[6], A_m[6], B_p[6], B_m[6];
  for (int i = 0; i < 6; i++) {
    A[i] = (c64){0.3 * (i + 1), -0.2 * (i + 2)};
    dA[i] = (c64){-0.15 * (i + 1), 0.25 * (i + 1)};
    B[i] = (c64){-0.4 + 0.2 * i, 0.35 - 0.1 * i};
    dB[i] = (c64){0.1 + 0.12 * i, -0.05 * (i + 3)};
    C[i] = (c64){0.5 - 0.1 * i, 0.2 + 0.15 * i};
    dC[i] = (beta.re == 0.0 && beta.im == 0.0)
                ? (c64){__builtin_nan(""), __builtin_nan("")}
                : (c64){-0.2 + 0.07 * i, 0.3 - 0.04 * i};
  }
  double eps = 1e-6;
  c64 al_p = {alpha.re + (rt_alpha ? eps * dalpha.re : 0.0),
              alpha.im + (rt_alpha ? eps * dalpha.im : 0.0)};
  c64 al_m = {alpha.re - (rt_alpha ? eps * dalpha.re : 0.0),
              alpha.im - (rt_alpha ? eps * dalpha.im : 0.0)};
  c64 be_p = {beta.re + (rt_beta ? eps * dbeta.re : 0.0),
              beta.im + (rt_beta ? eps * dbeta.im : 0.0)};
  c64 be_m = {beta.re - (rt_beta ? eps * dbeta.re : 0.0),
              beta.im - (rt_beta ? eps * dbeta.im : 0.0)};
  for (int i = 0; i < 6; i++) {
    A_p[i] = (c64){A[i].re + (rt_A ? eps * dA[i].re : 0.0),
                   A[i].im + (rt_A ? eps * dA[i].im : 0.0)};
    A_m[i] = (c64){A[i].re - (rt_A ? eps * dA[i].re : 0.0),
                   A[i].im - (rt_A ? eps * dA[i].im : 0.0)};
    B_p[i] = (c64){B[i].re + (rt_B ? eps * dB[i].re : 0.0),
                   B[i].im + (rt_B ? eps * dB[i].im : 0.0)};
    B_m[i] = (c64){B[i].re - (rt_B ? eps * dB[i].re : 0.0),
                   B[i].im - (rt_B ? eps * dB[i].im : 0.0)};
    c64 dc_eff = (beta.re == 0.0 && beta.im == 0.0) ? (c64){0.0, 0.0} : dC[i];
    C_p[i] = (c64){C[i].re + eps * dc_eff.re, C[i].im + eps * dc_eff.im};
    C_m[i] = (c64){C[i].re - eps * dc_eff.re, C[i].im - eps * dc_eff.im};
  }
  cblas_zgemm(layout, ta, tb, m, n, k, &al_p, A_p, lda, B_p, ldb, &be_p, C_p,
              ldc);
  cblas_zgemm(layout, ta, tb, m, n, k, &al_m, A_m, lda, B_m, ldb, &be_m, C_m,
              ldc);

  const c64 *dal_arg = rt_alpha ? &dalpha : &alpha;
  const c64 *dbe_arg = rt_beta ? &dbeta : &beta;
  const c64 *dA_arg = rt_A ? dA : A;
  const c64 *dB_arg = rt_B ? dB : B;

  __enzyme_fwddiff((void *)wrap_zgemm, enzyme_runtime_activity,
                   enzyme_const, layout, enzyme_const, ta, enzyme_const, tb,
                   enzyme_const, m, enzyme_const, n, enzyme_const, k,
                   enzyme_dup, &alpha, dal_arg, enzyme_dup, A, dA_arg,
                   enzyme_const, lda, enzyme_dup, B, dB_arg, enzyme_const, ldb,
                   enzyme_dup, &beta, dbe_arg, enzyme_dup, C, dC, enzyme_const,
                   ldc);

  for (int i = 0; i < m * n; i++) {
    double fd_re = (C_p[i].re - C_m[i].re) / (2.0 * eps);
    double fd_im = (C_p[i].im - C_m[i].im) / (2.0 * eps);
    APPROX_EQ(dC[i].re, fd_re, 1e-5);
    APPROX_EQ(dC[i].im, fd_im, 1e-5);
  }
}

static void check_cgemm(void) {
  int layout = 102, ta = 113, tb = 111, m = 2, n = 2, k = 2;
  c32 alpha = {1.2f, -0.4f}, dalpha = {0.3f, 0.5f};
  c32 beta = {-0.5f, 0.8f}, dbeta = {0.2f, -0.1f};
  c32 A[4] = {{1.0f, 0.5f}, {-0.3f, 0.7f}, {0.4f, -0.2f}, {0.8f, 0.1f}};
  c32 dA[4] = {{0.2f, -0.1f}, {0.5f, 0.3f}, {-0.4f, 0.2f}, {0.1f, -0.3f}};
  c32 B[4] = {{0.6f, -0.4f}, {0.2f, 0.9f}, {-0.7f, 0.3f}, {0.5f, -0.6f}};
  c32 dB[4] = {{-0.3f, 0.4f}, {0.1f, -0.2f}, {0.6f, 0.1f}, {-0.2f, 0.5f}};
  c32 C[4] = {{0.3f, 0.2f}, {-0.1f, 0.4f}, {0.7f, -0.5f}, {-0.2f, 0.3f}};
  c32 dC[4] = {{0.4f, -0.3f}, {0.2f, 0.1f}, {-0.5f, 0.2f}, {0.3f, -0.4f}};

  c32 C_p[4], C_m[4], A_p[4], A_m[4], B_p[4], B_m[4];
  float eps = 1e-3f;
  c32 al_p = {alpha.re + eps * dalpha.re, alpha.im + eps * dalpha.im};
  c32 al_m = {alpha.re - eps * dalpha.re, alpha.im - eps * dalpha.im};
  c32 be_p = {beta.re + eps * dbeta.re, beta.im + eps * dbeta.im};
  c32 be_m = {beta.re - eps * dbeta.re, beta.im - eps * dbeta.im};
  for (int i = 0; i < 4; i++) {
    A_p[i] = (c32){A[i].re + eps * dA[i].re, A[i].im + eps * dA[i].im};
    A_m[i] = (c32){A[i].re - eps * dA[i].re, A[i].im - eps * dA[i].im};
    B_p[i] = (c32){B[i].re + eps * dB[i].re, B[i].im + eps * dB[i].im};
    B_m[i] = (c32){B[i].re - eps * dB[i].re, B[i].im - eps * dB[i].im};
    C_p[i] = (c32){C[i].re + eps * dC[i].re, C[i].im + eps * dC[i].im};
    C_m[i] = (c32){C[i].re - eps * dC[i].re, C[i].im - eps * dC[i].im};
  }
  cblas_cgemm(layout, ta, tb, m, n, k, &al_p, A_p, 2, B_p, 2, &be_p, C_p, 2);
  cblas_cgemm(layout, ta, tb, m, n, k, &al_m, A_m, 2, B_m, 2, &be_m, C_m, 2);

  __enzyme_fwddiff((void *)wrap_cgemm, enzyme_const, layout, enzyme_const, ta,
                   enzyme_const, tb, enzyme_const, m, enzyme_const, n,
                   enzyme_const, k, enzyme_dup, &alpha, &dalpha, enzyme_dup, A,
                   dA, enzyme_const, 2, enzyme_dup, B, dB, enzyme_const, 2,
                   enzyme_dup, &beta, &dbeta, enzyme_dup, C, dC, enzyme_const,
                   2);

  for (int i = 0; i < 4; i++) {
    double fd_re = (C_p[i].re - C_m[i].re) / (2.0 * eps);
    double fd_im = (C_p[i].im - C_m[i].im) / (2.0 * eps);
    APPROX_EQ(dC[i].re, fd_re, 1e-3);
    APPROX_EQ(dC[i].im, fd_im, 1e-3);
  }
}

int main(void) {
  int layouts[2] = {101, 102};
  int trans[3] = {111, 112, 113};
  c64 alpha = {1.3, -0.7}, dalpha = {-0.4, 0.9};
  c64 beta_nz = {-0.6, 0.5}, beta_z = {0.0, 0.0};
  c64 dbeta = {0.2, -0.8};

  for (int li = 0; li < 2; li++) {
    for (int tai = 0; tai < 3; tai++) {
      for (int tbi = 0; tbi < 3; tbi++) {
        check_zgemm_case(layouts[li], trans[tai], trans[tbi], alpha, dalpha,
                         beta_nz, dbeta, 1, 1, 1, 1);
      }
    }
  }
  // beta = 0 with NaN in dC and selective runtime activity on alpha/beta/A/B
  for (int mask = 0; mask < 16; mask++) {
    check_zgemm_case(102, 111, 113, alpha, dalpha, beta_nz, dbeta,
                     (mask >> 0) & 1, (mask >> 1) & 1, (mask >> 2) & 1,
                     (mask >> 3) & 1);
    check_zgemm_case(101, 113, 112, alpha, dalpha, beta_z, dbeta,
                     (mask >> 0) & 1, (mask >> 1) & 1, (mask >> 2) & 1,
                     (mask >> 3) & 1);
  }
  check_cgemm();
  return 0;
}
