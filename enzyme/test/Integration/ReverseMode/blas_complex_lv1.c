// clang-format off
// RUN: if [ %llvmver -ge 12 ]; then %clang -O0 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O1 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O3 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme -mllvm -enzyme-inline=1 | %lli - ; fi
// clang-format on

// Forward and reverse mode of complex Level-1 BLAS:
// scal (zscal_/cblas_zscal/cblas_cscal), rscal
// (zdscal_/cblas_zdscal/cblas_csscal), axpy, axpby, dotu_sub, dotc_sub, dotu,
// dotc, and nrm2 (dznrm2_/cblas_dznrm2/cblas_scnrm2).

#include "../blas_complex_inline.h"

extern int enzyme_runtime_activity;
void __enzyme_autodiff(void *, ...);
double __enzyme_autodiff_d(void *, ...) __asm__("__enzyme_autodiff");
void __enzyme_fwddiff(void *, ...);
double __enzyme_fwddiff_d(void *, ...) __asm__("__enzyme_fwddiff");
double _Complex __enzyme_fwddiff_z(void *, ...) __asm__("__enzyme_fwddiff");

static int at(int i, int n, int inc) { return blas_at(i, n, inc); }

// Wrappers for differentiation.
static void w_zscal_f(int n, const c64 *a, c64 *x, int incx) {
  zscal_(&n, a, x, &incx);
}
static void w_zscal_c(int n, const c64 *a, c64 *x, int incx) {
  cblas_zscal(n, a, x, incx);
}
static void w_zdscal_f(int n, const double *a, c64 *x, int incx) {
  zdscal_(&n, a, x, &incx);
}
static void w_zdscal_c(int n, double a, c64 *x, int incx) {
  cblas_zdscal(n, a, x, incx);
}
static void w_zaxpy_f(int n, const c64 *a, const c64 *x, int incx, c64 *y,
                      int incy) {
  zaxpy_(&n, a, x, &incx, y, &incy);
}
static void w_zaxpy_c(int n, const c64 *a, const c64 *x, int incx, c64 *y,
                      int incy) {
  cblas_zaxpy(n, a, x, incx, y, incy);
}
static void w_zaxpby_f(int n, const c64 *a, const c64 *x, int incx,
                       const c64 *b, c64 *y, int incy) {
  zaxpby_(&n, a, x, &incx, b, y, &incy);
}
static void w_zaxpby_c(int n, const c64 *a, const c64 *x, int incx,
                       const c64 *b, c64 *y, int incy) {
  cblas_zaxpby(n, a, x, incx, b, y, incy);
}
static void w_zdotu_sub(int n, const c64 *x, int incx, const c64 *y, int incy,
                        c64 *r) {
  cblas_zdotu_sub(n, x, incx, y, incy, r);
}
static void w_zdotc_sub(int n, const c64 *x, int incx, const c64 *y, int incy,
                        c64 *r) {
  cblas_zdotc_sub(n, x, incx, y, incy, r);
}
static double w_zdotu_f_loss(int n, const c64 *x, int incx, const c64 *y,
                             int incy, double wr, double wi) {
  double _Complex r = zdotu_(&n, x, &incx, y, &incy);
  return wr * __real__ r + wi * __imag__ r;
}
static double w_zdotc_f_loss(int n, const c64 *x, int incx, const c64 *y,
                             int incy, double wr, double wi) {
  double _Complex r = zdotc_(&n, x, &incx, y, &incy);
  return wr * __real__ r + wi * __imag__ r;
}
static double _Complex w_zdotu_f_val(int n, const c64 *x, int incx,
                                     const c64 *y, int incy) {
  return zdotu_(&n, x, &incx, y, &incy);
}
static double _Complex w_zdotc_f_val(int n, const c64 *x, int incx,
                                     const c64 *y, int incy) {
  return zdotc_(&n, x, &incx, y, &incy);
}
static double w_dznrm2_f(int n, const c64 *x, int incx) {
  return dznrm2_(&n, x, &incx);
}
static double w_dznrm2_c(int n, const c64 *x, int incx) {
  return cblas_dznrm2(n, x, incx);
}
static float w_scnrm2_c(int n, const c32 *x, int incx) {
  return cblas_scnrm2(n, x, incx);
}

static void test_scal(void) {
  c64 alphas[3] = {{1.4, -0.8}, {1.0, 0.0}, {0.0, 0.0}};
  for (int ai = 0; ai < 3; ai++) {
    for (int incx = 1; incx <= 2; incx++) {
      for (int cblas = 0; cblas < 2; cblas++) {
        int n = 4;
        c64 a = alphas[ai], da = {0.1, -0.2};
        c64 x[8], dx[8], x0[8], dx0[8];
        for (int i = 0; i < 8; i++) {
          x0[i] = x[i] = (c64){0.3 * (i + 1), -0.4 * (i + 2)};
          dx0[i] = dx[i] = (c64){-0.2 + 0.15 * i, 0.5 - 0.1 * i};
        }
        if (cblas)
          __enzyme_autodiff((void *)w_zscal_c, enzyme_const, n, enzyme_dup, &a,
                            &da, enzyme_dup, x, dx, enzyme_const, incx);
        else
          __enzyme_autodiff((void *)w_zscal_f, enzyme_const, n, enzyme_dup, &a,
                            &da, enzyme_dup, x, dx, enzyme_const, incx);
        c64 exp_da = {0.1, -0.2};
        for (int i = 0; i < n; i++) {
          exp_da =
              c64_add(exp_da, c64_mul(c64_conj(x0[i * incx]), dx0[i * incx]));
          c64 exp_dx = c64_mul(c64_conj(a), dx0[i * incx]);
          APPROX_EQ(dx[i * incx].re, exp_dx.re, 1e-12);
          APPROX_EQ(dx[i * incx].im, exp_dx.im, 1e-12);
        }
        APPROX_EQ(da.re, exp_da.re, 1e-12);
        APPROX_EQ(da.im, exp_da.im, 1e-12);
      }
    }
  }
}

static void test_rscal(void) {
  double alphas[3] = {1.75, 1.0, 0.0};
  for (int ai = 0; ai < 3; ai++) {
    for (int incx = 1; incx <= 2; incx++) {
      int n = 4;
      double a = alphas[ai], da_f = 0.25;
      c64 x[8], dx[8], x0[8], dx0[8];
      for (int i = 0; i < 8; i++) {
        x0[i] = x[i] = (c64){0.4 * (i + 1), -0.3 * (i + 1)};
        dx0[i] = dx[i] = (c64){0.2 - 0.1 * i, 0.6 + 0.05 * i};
      }
      // Fortran reverse
      __enzyme_autodiff((void *)w_zdscal_f, enzyme_const, n, enzyme_dup, &a,
                        &da_f, enzyme_dup, x, dx, enzyme_const, incx);
      double exp_da = 0.0;
      for (int i = 0; i < n; i++) {
        exp_da += x0[i * incx].re * dx0[i * incx].re +
                  x0[i * incx].im * dx0[i * incx].im;
        APPROX_EQ(dx[i * incx].re, a * dx0[i * incx].re, 1e-12);
        APPROX_EQ(dx[i * incx].im, a * dx0[i * incx].im, 1e-12);
      }
      APPROX_EQ(da_f, 0.25 + exp_da, 1e-12);

      // CBLAS reverse (real alpha passed by value -> enzyme_out!)
      for (int i = 0; i < 8; i++) {
        x[i] = x0[i];
        dx[i] = dx0[i];
      }
      double da_c =
          __enzyme_autodiff_d((void *)w_zdscal_c, enzyme_const, n, enzyme_out,
                              a, enzyme_dup, x, dx, enzyme_const, incx);
      APPROX_EQ(da_c, exp_da, 1e-12);
      for (int i = 0; i < n; i++) {
        APPROX_EQ(dx[i * incx].re, a * dx0[i * incx].re, 1e-12);
        APPROX_EQ(dx[i * incx].im, a * dx0[i * incx].im, 1e-12);
      }

      // Forward mode (both Fortran and CBLAS)
      double da_fwd = -0.6;
      for (int cblas = 0; cblas < 2; cblas++) {
        for (int i = 0; i < 8; i++) {
          x[i] = x0[i];
          dx[i] = dx0[i];
        }
        if (cblas)
          __enzyme_fwddiff((void *)w_zdscal_c, enzyme_const, n, enzyme_dup, a,
                           da_fwd, enzyme_dup, x, dx, enzyme_const, incx);
        else
          __enzyme_fwddiff((void *)w_zdscal_f, enzyme_const, n, enzyme_dup, &a,
                           &da_fwd, enzyme_dup, x, dx, enzyme_const, incx);
        for (int i = 0; i < n; i++) {
          APPROX_EQ(dx[i * incx].re,
                    a * dx0[i * incx].re + da_fwd * x0[i * incx].re, 1e-12);
          APPROX_EQ(dx[i * incx].im,
                    a * dx0[i * incx].im + da_fwd * x0[i * incx].im, 1e-12);
        }
      }
    }
  }
}

static void test_axpy_axpby(void) {
  int incs[4] = {1, 2, -1, -2};
  c64 alpha = {1.2, -0.7};
  c64 betas[2] = {{-0.5, 0.9}, {0.0, 0.0}};
  for (int ix = 0; ix < 4; ix++) {
    for (int iy = 0; iy < 4; iy++) {
      int n = 4, incx = incs[ix], incy = incs[iy];
      for (int cblas = 0; cblas < 2; cblas++) {
        // axpy reverse
        c64 da = {0.0, 0.0};
        c64 x[8], dx[8], y[8], dy[8], dy0[8];
        for (int i = 0; i < 8; i++) {
          x[i] = (c64){0.2 * (i + 1), 0.3 * (i - 2)};
          dx[i] = (c64){0.1, -0.1};
          y[i] = (c64){-0.4 + 0.1 * i, 0.5 - 0.2 * i};
          dy0[i] = dy[i] = (c64){0.7 - 0.15 * i, -0.3 + 0.25 * i};
        }
        if (cblas)
          __enzyme_autodiff((void *)w_zaxpy_c, enzyme_const, n, enzyme_dup,
                            &alpha, &da, enzyme_dup, x, dx, enzyme_const, incx,
                            enzyme_dup, y, dy, enzyme_const, incy);
        else
          __enzyme_autodiff((void *)w_zaxpy_f, enzyme_const, n, enzyme_dup,
                            &alpha, &da, enzyme_dup, x, dx, enzyme_const, incx,
                            enzyme_dup, y, dy, enzyme_const, incy);
        c64 exp_da = {0.0, 0.0};
        for (int i = 0; i < n; i++) {
          int px = at(i, n, incx), py = at(i, n, incy);
          exp_da = c64_add(exp_da, c64_mul(c64_conj(x[px]), dy0[py]));
          c64 exp_dx =
              c64_add((c64){0.1, -0.1}, c64_mul(c64_conj(alpha), dy0[py]));
          APPROX_EQ(dx[px].re, exp_dx.re, 1e-12);
          APPROX_EQ(dx[px].im, exp_dx.im, 1e-12);
        }
        APPROX_EQ(da.re, exp_da.re, 1e-12);
        APPROX_EQ(da.im, exp_da.im, 1e-12);

        // axpby reverse (both beta != 0 and beta == 0)
        for (int bi = 0; bi < 2; bi++) {
          c64 beta = betas[bi], dalpha = {0.0, 0.0}, dbeta = {0.0, 0.0};
          c64 y0[8];
          for (int i = 0; i < 8; i++) {
            dx[i] = (c64){0.0, 0.0};
            y0[i] = y[i] = (c64){-0.4 + 0.1 * i, 0.5 - 0.2 * i};
            dy[i] = dy0[i];
          }
          if (cblas)
            __enzyme_autodiff((void *)w_zaxpby_c, enzyme_const, n, enzyme_dup,
                              &alpha, &dalpha, enzyme_dup, x, dx, enzyme_const,
                              incx, enzyme_dup, &beta, &dbeta, enzyme_dup, y,
                              dy, enzyme_const, incy);
          else
            __enzyme_autodiff((void *)w_zaxpby_f, enzyme_const, n, enzyme_dup,
                              &alpha, &dalpha, enzyme_dup, x, dx, enzyme_const,
                              incx, enzyme_dup, &beta, &dbeta, enzyme_dup, y,
                              dy, enzyme_const, incy);
          c64 exp_db = {0.0, 0.0};
          for (int i = 0; i < n; i++) {
            int px = at(i, n, incx), py = at(i, n, incy);
            exp_db = c64_add(exp_db, c64_mul(c64_conj(y0[py]), dy0[py]));
            c64 exp_dx = c64_mul(c64_conj(alpha), dy0[py]);
            c64 exp_dy = c64_mul(c64_conj(beta), dy0[py]);
            APPROX_EQ(dx[px].re, exp_dx.re, 1e-12);
            APPROX_EQ(dx[px].im, exp_dx.im, 1e-12);
            APPROX_EQ(dy[py].re, exp_dy.re, 1e-12);
            APPROX_EQ(dy[py].im, exp_dy.im, 1e-12);
          }
          APPROX_EQ(dalpha.re, exp_da.re, 1e-12);
          APPROX_EQ(dalpha.im, exp_da.im, 1e-12);
          APPROX_EQ(dbeta.re, exp_db.re, 1e-12);
          APPROX_EQ(dbeta.im, exp_db.im, 1e-12);
        }
      }
    }
  }
}

static void test_dots(void) {
  int incs[4] = {1, 2, -1, -2};
  for (int ix = 0; ix < 4; ix++) {
    for (int iy = 0; iy < 4; iy++) {
      int n = 4, incx = incs[ix], incy = incs[iy];
      c64 x[8], y[8], dx[8], dy[8], dx_in[8], dy_in[8];
      for (int i = 0; i < 8; i++) {
        x[i] = (c64){0.3 * (i + 1), -0.5 + 0.2 * i};
        y[i] = (c64){-0.2 + 0.4 * i, 0.7 - 0.15 * i};
        dx_in[i] = (c64){0.15 * (i + 1), 0.25 * (i - 1)};
        dy_in[i] = (c64){-0.3 + 0.1 * i, 0.4 - 0.05 * i};
      }

      // 1. cblas_zdotu_sub & cblas_zdotc_sub reverse + forward (with runtime
      // activity)
      for (int is_conj = 0; is_conj < 2; is_conj++) {
        for (int mask = 0; mask < 8; mask++) {
          int rx = mask & 1, ry = (mask >> 1) & 1, rr = (mask >> 2) & 1;
          c64 r = {0.0, 0.0}, dr = {0.8, -0.6};
          for (int i = 0; i < 8; i++) {
            dx[i] = (c64){0.05, -0.05};
            dy[i] = (c64){-0.02, 0.03};
          }
          if (is_conj)
            __enzyme_autodiff(
                (void *)w_zdotc_sub, enzyme_runtime_activity, enzyme_const, n,
                enzyme_dup, x, rx ? dx : x, enzyme_const, incx, enzyme_dup, y,
                ry ? dy : y, enzyme_const, incy, enzyme_dup, &r, rr ? &dr : &r);
          else
            __enzyme_autodiff(
                (void *)w_zdotu_sub, enzyme_runtime_activity, enzyme_const, n,
                enzyme_dup, x, rx ? dx : x, enzyme_const, incx, enzyme_dup, y,
                ry ? dy : y, enzyme_const, incy, enzyme_dup, &r, rr ? &dr : &r);
          if (rr) {
            APPROX_EQ(dr.re, 0.0, 1e-12);
            APPROX_EQ(dr.im, 0.0, 1e-12);
          }
          c64 dr0 = {0.8, -0.6};
          for (int i = 0; i < n; i++) {
            int px = at(i, n, incx), py = at(i, n, incy);
            c64 edx = {0.05, -0.05}, edy = {-0.02, 0.03};
            if (rr && rx) {
              c64 t = is_conj ? c64_mul(c64_conj(dr0), y[py])
                              : c64_mul(dr0, c64_conj(y[py]));
              edx = c64_add(edx, t);
            }
            if (rr && ry) {
              c64 t =
                  is_conj ? c64_mul(dr0, x[px]) : c64_mul(dr0, c64_conj(x[px]));
              edy = c64_add(edy, t);
            }
            if (rx) {
              APPROX_EQ(dx[px].re, edx.re, 1e-12);
              APPROX_EQ(dx[px].im, edx.im, 1e-12);
            }
            if (ry) {
              APPROX_EQ(dy[py].re, edy.re, 1e-12);
              APPROX_EQ(dy[py].im, edy.im, 1e-12);
            }
          }

          // Forward mode (incoming dr = NaN to verify clean overwrite!)
          r = (c64){0.0, 0.0};
          dr = (c64){__builtin_nan(""), __builtin_nan("")};
          if (is_conj)
            __enzyme_fwddiff((void *)w_zdotc_sub, enzyme_runtime_activity,
                             enzyme_const, n, enzyme_dup, x, rx ? dx_in : x,
                             enzyme_const, incx, enzyme_dup, y, ry ? dy_in : y,
                             enzyme_const, incy, enzyme_dup, &r, rr ? &dr : &r);
          else
            __enzyme_fwddiff((void *)w_zdotu_sub, enzyme_runtime_activity,
                             enzyme_const, n, enzyme_dup, x, rx ? dx_in : x,
                             enzyme_const, incx, enzyme_dup, y, ry ? dy_in : y,
                             enzyme_const, incy, enzyme_dup, &r, rr ? &dr : &r);
          if (rr) {
            c64 edr = {0.0, 0.0};
            for (int i = 0; i < n; i++) {
              int px = at(i, n, incx), py = at(i, n, incy);
              if (rx) {
                c64 xv = is_conj ? c64_conj(dx_in[px]) : dx_in[px];
                edr = c64_add(edr, c64_mul(xv, y[py]));
              }
              if (ry) {
                c64 xv = is_conj ? c64_conj(x[px]) : x[px];
                edr = c64_add(edr, c64_mul(xv, dy_in[py]));
              }
            }
            APPROX_EQ(dr.re, edr.re, 1e-12);
            APPROX_EQ(dr.im, edr.im, 1e-12);
          }
        }
      }
    }
  }

  // 2. Fortran value-returning zdotu_ / zdotc_ (double _Complex = {double,
  // double})
  int n = 4;
  c64 x[4] = {{1.0, 2.0}, {-0.5, 0.75}, {0.25, -1.5}, {2.0, 0.5}};
  c64 y[4] = {{-1.0, 0.5}, {0.8, 1.2}, {-0.3, -0.4}, {0.6, -0.9}};
  c64 dx[4], dy[4];
  double wr = 0.7, wi = -1.3;
  for (int is_conj = 0; is_conj < 2; is_conj++) {
    memset(dx, 0, sizeof(dx));
    memset(dy, 0, sizeof(dy));
    if (is_conj)
      __enzyme_autodiff((void *)w_zdotc_f_loss, enzyme_const, n, enzyme_dup, x,
                        dx, enzyme_const, 1, enzyme_dup, y, dy, enzyme_const, 1,
                        enzyme_const, wr, enzyme_const, wi);
    else
      __enzyme_autodiff((void *)w_zdotu_f_loss, enzyme_const, n, enzyme_dup, x,
                        dx, enzyme_const, 1, enzyme_dup, y, dy, enzyme_const, 1,
                        enzyme_const, wr, enzyme_const, wi);
    c64 dr0 = {wr, wi};
    for (int i = 0; i < n; i++) {
      c64 edx =
          is_conj ? c64_mul(c64_conj(dr0), y[i]) : c64_mul(dr0, c64_conj(y[i]));
      c64 edy = is_conj ? c64_mul(dr0, x[i]) : c64_mul(dr0, c64_conj(x[i]));
      APPROX_EQ(dx[i].re, edx.re, 1e-12);
      APPROX_EQ(dx[i].im, edx.im, 1e-12);
      APPROX_EQ(dy[i].re, edy.re, 1e-12);
      APPROX_EQ(dy[i].im, edy.im, 1e-12);
    }
    // Forward value return
    c64 dxf[4] = {{0.2, -0.1}, {0.4, 0.3}, {-0.5, 0.2}, {0.1, -0.4}};
    c64 dyf[4] = {{-0.3, 0.2}, {0.1, -0.5}, {0.6, 0.1}, {-0.2, 0.3}};
    double _Complex drf =
        is_conj ? __enzyme_fwddiff_z((void *)w_zdotc_f_val, enzyme_const, n,
                                     enzyme_dup, x, dxf, enzyme_const, 1,
                                     enzyme_dup, y, dyf, enzyme_const, 1)
                : __enzyme_fwddiff_z((void *)w_zdotu_f_val, enzyme_const, n,
                                     enzyme_dup, x, dxf, enzyme_const, 1,
                                     enzyme_dup, y, dyf, enzyme_const, 1);
    c64 edr = {0.0, 0.0};
    for (int i = 0; i < n; i++) {
      c64 a = is_conj ? c64_conj(dxf[i]) : dxf[i];
      c64 b = is_conj ? c64_conj(x[i]) : x[i];
      edr = c64_add(edr, c64_add(c64_mul(a, y[i]), c64_mul(b, dyf[i])));
    }
    APPROX_EQ(__real__ drf, edr.re, 1e-12);
    APPROX_EQ(__imag__ drf, edr.im, 1e-12);
  }
}

static void test_nrm2(void) {
  for (int incx = 1; incx <= 2; incx++) {
    for (int cblas = 0; cblas < 2; cblas++) {
      int n = 4;
      c64 x[8], dx[8], dxf[8];
      for (int i = 0; i < 8; i++) {
        x[i] = (c64){0.3 * (i + 1), -0.4 * (i + 2)};
        dx[i] = (c64){0.0, 0.0};
        dxf[i] = (c64){-0.2 + 0.1 * i, 0.3 - 0.05 * i};
      }
      double nrm = cblas_dznrm2(n, x, incx);
      // Reverse nonzero
      if (cblas)
        __enzyme_autodiff((void *)w_dznrm2_c, enzyme_const, n, enzyme_dup, x,
                          dx, enzyme_const, incx);
      else
        __enzyme_autodiff((void *)w_dznrm2_f, enzyme_const, n, enzyme_dup, x,
                          dx, enzyme_const, incx);
      for (int i = 0; i < n; i++) {
        APPROX_EQ(dx[i * incx].re, x[i * incx].re / nrm, 1e-12);
        APPROX_EQ(dx[i * incx].im, x[i * incx].im / nrm, 1e-12);
      }
      // Forward nonzero
      double df =
          cblas ? __enzyme_fwddiff_d((void *)w_dznrm2_c, enzyme_const, n,
                                     enzyme_dup, x, dxf, enzyme_const, incx)
                : __enzyme_fwddiff_d((void *)w_dznrm2_f, enzyme_const, n,
                                     enzyme_dup, x, dxf, enzyme_const, incx);
      double re_dot = 0.0;
      for (int i = 0; i < n; i++)
        re_dot += x[i * incx].re * dxf[i * incx].re +
                  x[i * incx].im * dxf[i * incx].im;
      APPROX_EQ(df, re_dot / nrm, 1e-12);

      // Zero vector -> derivative must be 0.0 (not NaN) in both modes!
      memset(x, 0, sizeof(x));
      memset(dx, 0, sizeof(dx));
      if (cblas)
        __enzyme_autodiff((void *)w_dznrm2_c, enzyme_const, n, enzyme_dup, x,
                          dx, enzyme_const, incx);
      else
        __enzyme_autodiff((void *)w_dznrm2_f, enzyme_const, n, enzyme_dup, x,
                          dx, enzyme_const, incx);
      for (int i = 0; i < n; i++) {
        APPROX_EQ(dx[i * incx].re, 0.0, 1e-12);
        APPROX_EQ(dx[i * incx].im, 0.0, 1e-12);
      }
      double df0 =
          cblas ? __enzyme_fwddiff_d((void *)w_dznrm2_c, enzyme_const, n,
                                     enzyme_dup, x, dxf, enzyme_const, incx)
                : __enzyme_fwddiff_d((void *)w_dznrm2_f, enzyme_const, n,
                                     enzyme_dup, x, dxf, enzyme_const, incx);
      APPROX_EQ(df0, 0.0, 1e-12);
    }
  }

  // Single precision scnrm2
  c32 xs[2] = {{3.0f, 4.0f}, {0.0f, 0.0f}}, dxs[2] = {{0, 0}, {0, 0}};
  __enzyme_autodiff((void *)w_scnrm2_c, enzyme_const, 2, enzyme_dup, xs, dxs,
                    enzyme_const, 1);
  APPROX_EQ(dxs[0].re, 0.6f, 1e-5);
  APPROX_EQ(dxs[0].im, 0.8f, 1e-5);
}

int main(void) {
  test_scal();
  test_rscal();
  test_axpy_axpby();
  test_dots();
  test_nrm2();
  return 0;
}
