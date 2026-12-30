#ifndef ENZYME_TEST_BLAS_COMPLEX_INLINE_H
#define ENZYME_TEST_BLAS_COMPLEX_INLINE_H

#include "test_utils.h"

typedef struct {
  double re, im;
} c64;

typedef struct {
  float re, im;
} c32;

static inline int blas_at(int i, int n, int inc) {
  return inc >= 0 ? i * inc : (n - 1 - i) * -inc;
}

static inline c64 c64_add(c64 a, c64 b) {
  return (c64){a.re + b.re, a.im + b.im};
}
static inline c64 c64_sub(c64 a, c64 b) {
  return (c64){a.re - b.re, a.im - b.im};
}
static inline c64 c64_mul(c64 a, c64 b) {
  return (c64){a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re};
}
static inline c64 c64_conj(c64 a) { return (c64){a.re, -a.im}; }
static inline c64 c64_scale(c64 a, double s) {
  return (c64){a.re * s, a.im * s};
}
static inline c64 c64_div(c64 a, c64 b) {
  double d = b.re * b.re + b.im * b.im;
  return (c64){(a.re * b.re + a.im * b.im) / d,
               (a.im * b.re - a.re * b.im) / d};
}

static inline c32 c32_add(c32 a, c32 b) {
  return (c32){a.re + b.re, a.im + b.im};
}
static inline c32 c32_sub(c32 a, c32 b) {
  return (c32){a.re - b.re, a.im - b.im};
}
static inline c32 c32_mul(c32 a, c32 b) {
  return (c32){a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re};
}
static inline c32 c32_conj(c32 a) { return (c32){a.re, -a.im}; }
static inline c32 c32_scale(c32 a, float s) {
  return (c32){a.re * s, a.im * s};
}
static inline c32 c32_div(c32 a, c32 b) {
  float d = b.re * b.re + b.im * b.im;
  return (c32){(a.re * b.re + a.im * b.im) / d,
               (a.im * b.re - a.re * b.im) / d};
}

// Reference real Level-1 BLAS (used by realABI helpers for complex rules).
__attribute__((noinline)) void dcopy_(const int *n, const double *x,
                                      const int *incx, double *y,
                                      const int *incy) {
  for (int i = 0; i < *n; i++)
    y[blas_at(i, *n, *incy)] = x[blas_at(i, *n, *incx)];
}
__attribute__((noinline)) void cblas_dcopy(int n, const double *x, int incx,
                                           double *y, int incy) {
  dcopy_(&n, x, &incx, y, &incy);
}
__attribute__((noinline)) void scopy_(const int *n, const float *x,
                                      const int *incx, float *y,
                                      const int *incy) {
  for (int i = 0; i < *n; i++)
    y[blas_at(i, *n, *incy)] = x[blas_at(i, *n, *incx)];
}
__attribute__((noinline)) void cblas_scopy(int n, const float *x, int incx,
                                           float *y, int incy) {
  scopy_(&n, x, &incx, y, &incy);
}

__attribute__((noinline)) void dscal_(const int *n, const double *a, double *x,
                                      const int *incx) {
  if (*n <= 0 || *incx <= 0)
    return;
  for (int i = 0; i < *n; i++)
    x[i * (*incx)] *= *a;
}
__attribute__((noinline)) void cblas_dscal(int n, double a, double *x,
                                           int incx) {
  dscal_(&n, &a, x, &incx);
}
__attribute__((noinline)) void sscal_(const int *n, const float *a, float *x,
                                      const int *incx) {
  if (*n <= 0 || *incx <= 0)
    return;
  for (int i = 0; i < *n; i++)
    x[i * (*incx)] *= *a;
}
__attribute__((noinline)) void cblas_sscal(int n, float a, float *x, int incx) {
  sscal_(&n, &a, x, &incx);
}

__attribute__((noinline)) void daxpy_(const int *n, const double *a,
                                      const double *x, const int *incx,
                                      double *y, const int *incy) {
  for (int i = 0; i < *n; i++)
    y[blas_at(i, *n, *incy)] += (*a) * x[blas_at(i, *n, *incx)];
}
__attribute__((noinline)) void cblas_daxpy(int n, double a, const double *x,
                                           int incx, double *y, int incy) {
  daxpy_(&n, &a, x, &incx, y, &incy);
}
__attribute__((noinline)) void saxpy_(const int *n, const float *a,
                                      const float *x, const int *incx, float *y,
                                      const int *incy) {
  for (int i = 0; i < *n; i++)
    y[blas_at(i, *n, *incy)] += (*a) * x[blas_at(i, *n, *incx)];
}
__attribute__((noinline)) void cblas_saxpy(int n, float a, const float *x,
                                           int incx, float *y, int incy) {
  saxpy_(&n, &a, x, &incx, y, &incy);
}

__attribute__((noinline)) double ddot_(const int *n, const double *x,
                                       const int *incx, const double *y,
                                       const int *incy) {
  double s = 0.0;
  for (int i = 0; i < *n; i++)
    s += x[blas_at(i, *n, *incx)] * y[blas_at(i, *n, *incy)];
  return s;
}
__attribute__((noinline)) double cblas_ddot(int n, const double *x, int incx,
                                            const double *y, int incy) {
  return ddot_(&n, x, &incx, y, &incy);
}
__attribute__((noinline)) float sdot_(const int *n, const float *x,
                                      const int *incx, const float *y,
                                      const int *incy) {
  float s = 0.0f;
  for (int i = 0; i < *n; i++)
    s += x[blas_at(i, *n, *incx)] * y[blas_at(i, *n, *incy)];
  return s;
}
__attribute__((noinline)) float cblas_sdot(int n, const float *x, int incx,
                                           const float *y, int incy) {
  return sdot_(&n, x, &incx, y, &incy);
}

// Reference complex Level-1 BLAS (noinline so Enzyme matches the BLAS symbols).
__attribute__((noinline)) void
zcopy_(const int *n, const c64 *x, const int *incx, c64 *y, const int *incy) {
  for (int i = 0; i < *n; i++)
    y[blas_at(i, *n, *incy)] = x[blas_at(i, *n, *incx)];
}
__attribute__((noinline)) void cblas_zcopy(int n, const void *x, int incx,
                                           void *y, int incy) {
  zcopy_(&n, (const c64 *)x, &incx, (c64 *)y, &incy);
}
__attribute__((noinline)) void
ccopy_(const int *n, const c32 *x, const int *incx, c32 *y, const int *incy) {
  for (int i = 0; i < *n; i++)
    y[blas_at(i, *n, *incy)] = x[blas_at(i, *n, *incx)];
}
__attribute__((noinline)) void cblas_ccopy(int n, const void *x, int incx,
                                           void *y, int incy) {
  ccopy_(&n, (const c32 *)x, &incx, (c32 *)y, &incy);
}

__attribute__((noinline)) void zscal_(const int *n, const c64 *a, c64 *x,
                                      const int *incx) {
  if (*n <= 0 || *incx <= 0)
    return;
  for (int i = 0; i < *n; i++)
    x[i * (*incx)] = c64_mul(*a, x[i * (*incx)]);
}
__attribute__((noinline)) void cblas_zscal(int n, const void *a, void *x,
                                           int incx) {
  zscal_(&n, (const c64 *)a, (c64 *)x, &incx);
}
__attribute__((noinline)) void cscal_(const int *n, const c32 *a, c32 *x,
                                      const int *incx) {
  if (*n <= 0 || *incx <= 0)
    return;
  for (int i = 0; i < *n; i++)
    x[i * (*incx)] = c32_mul(*a, x[i * (*incx)]);
}
__attribute__((noinline)) void cblas_cscal(int n, const void *a, void *x,
                                           int incx) {
  cscal_(&n, (const c32 *)a, (c32 *)x, &incx);
}

__attribute__((noinline)) void zdscal_(const int *n, const double *a, c64 *x,
                                       const int *incx) {
  if (*n <= 0 || *incx <= 0)
    return;
  for (int i = 0; i < *n; i++) {
    x[i * (*incx)].re *= *a;
    x[i * (*incx)].im *= *a;
  }
}
__attribute__((noinline)) void cblas_zdscal(int n, double a, void *x,
                                            int incx) {
  zdscal_(&n, &a, (c64 *)x, &incx);
}
__attribute__((noinline)) void csscal_(const int *n, const float *a, c32 *x,
                                       const int *incx) {
  if (*n <= 0 || *incx <= 0)
    return;
  for (int i = 0; i < *n; i++) {
    x[i * (*incx)].re *= *a;
    x[i * (*incx)].im *= *a;
  }
}
__attribute__((noinline)) void cblas_csscal(int n, float a, void *x, int incx) {
  csscal_(&n, &a, (c32 *)x, &incx);
}

__attribute__((noinline)) void zaxpy_(const int *n, const c64 *a, const c64 *x,
                                      const int *incx, c64 *y,
                                      const int *incy) {
  for (int i = 0; i < *n; i++) {
    int ix = blas_at(i, *n, *incx), iy = blas_at(i, *n, *incy);
    y[iy] = c64_add(y[iy], c64_mul(*a, x[ix]));
  }
}
__attribute__((noinline)) void cblas_zaxpy(int n, const void *a, const void *x,
                                           int incx, void *y, int incy) {
  zaxpy_(&n, (const c64 *)a, (const c64 *)x, &incx, (c64 *)y, &incy);
}
__attribute__((noinline)) void caxpy_(const int *n, const c32 *a, const c32 *x,
                                      const int *incx, c32 *y,
                                      const int *incy) {
  for (int i = 0; i < *n; i++) {
    int ix = blas_at(i, *n, *incx), iy = blas_at(i, *n, *incy);
    y[iy] = c32_add(y[iy], c32_mul(*a, x[ix]));
  }
}
__attribute__((noinline)) void cblas_caxpy(int n, const void *a, const void *x,
                                           int incx, void *y, int incy) {
  caxpy_(&n, (const c32 *)a, (const c32 *)x, &incx, (c32 *)y, &incy);
}

__attribute__((noinline)) void zaxpby_(const int *n, const c64 *a, const c64 *x,
                                       const int *incx, const c64 *b, c64 *y,
                                       const int *incy) {
  for (int i = 0; i < *n; i++) {
    int ix = blas_at(i, *n, *incx), iy = blas_at(i, *n, *incy);
    c64 by =
        (b->re == 0.0 && b->im == 0.0) ? (c64){0.0, 0.0} : c64_mul(*b, y[iy]);
    y[iy] = c64_add(c64_mul(*a, x[ix]), by);
  }
}
__attribute__((noinline)) void cblas_zaxpby(int n, const void *a, const void *x,
                                            int incx, const void *b, void *y,
                                            int incy) {
  zaxpby_(&n, (const c64 *)a, (const c64 *)x, &incx, (const c64 *)b, (c64 *)y,
          &incy);
}

__attribute__((noinline)) void cblas_zdotu_sub(int n, const void *x, int incx,
                                               const void *y, int incy,
                                               void *res) {
  c64 s = {0.0, 0.0};
  const c64 *xp = (const c64 *)x;
  const c64 *yp = (const c64 *)y;
  for (int i = 0; i < n; i++)
    s = c64_add(s, c64_mul(xp[blas_at(i, n, incx)], yp[blas_at(i, n, incy)]));
  *(c64 *)res = s;
}
__attribute__((noinline)) void cblas_zdotc_sub(int n, const void *x, int incx,
                                               const void *y, int incy,
                                               void *res) {
  c64 s = {0.0, 0.0};
  const c64 *xp = (const c64 *)x;
  const c64 *yp = (const c64 *)y;
  for (int i = 0; i < n; i++)
    s = c64_add(
        s, c64_mul(c64_conj(xp[blas_at(i, n, incx)]), yp[blas_at(i, n, incy)]));
  *(c64 *)res = s;
}
__attribute__((noinline)) void cblas_cdotu_sub(int n, const void *x, int incx,
                                               const void *y, int incy,
                                               void *res) {
  c32 s = {0.0f, 0.0f};
  const c32 *xp = (const c32 *)x;
  const c32 *yp = (const c32 *)y;
  for (int i = 0; i < n; i++)
    s = c32_add(s, c32_mul(xp[blas_at(i, n, incx)], yp[blas_at(i, n, incy)]));
  *(c32 *)res = s;
}
__attribute__((noinline)) void cblas_cdotc_sub(int n, const void *x, int incx,
                                               const void *y, int incy,
                                               void *res) {
  c32 s = {0.0f, 0.0f};
  const c32 *xp = (const c32 *)x;
  const c32 *yp = (const c32 *)y;
  for (int i = 0; i < n; i++)
    s = c32_add(
        s, c32_mul(c32_conj(xp[blas_at(i, n, incx)]), yp[blas_at(i, n, incy)]));
  *(c32 *)res = s;
}

__attribute__((noinline)) double _Complex zdotu_(const int *n, const c64 *x,
                                                 const int *incx, const c64 *y,
                                                 const int *incy) {
  c64 r;
  cblas_zdotu_sub(*n, x, *incx, y, *incy, &r);
  return r.re + r.im * 1.0i;
}
__attribute__((noinline)) double _Complex zdotc_(const int *n, const c64 *x,
                                                 const int *incx, const c64 *y,
                                                 const int *incy) {
  c64 r;
  cblas_zdotc_sub(*n, x, *incx, y, *incy, &r);
  return r.re + r.im * 1.0i;
}

__attribute__((noinline)) double dznrm2_(const int *n, const c64 *x,
                                         const int *incx) {
  if (*n <= 0 || *incx <= 0)
    return 0.0;
  double s = 0.0;
  for (int i = 0; i < *n; i++) {
    c64 v = x[i * (*incx)];
    s += v.re * v.re + v.im * v.im;
  }
  return __builtin_sqrt(s);
}
__attribute__((noinline)) double cblas_dznrm2(int n, const void *x, int incx) {
  return dznrm2_(&n, (const c64 *)x, &incx);
}
__attribute__((noinline)) float cblas_scnrm2(int n, const void *x, int incx) {
  if (n <= 0 || incx <= 0)
    return 0.0f;
  float s = 0.0f;
  const c32 *xp = (const c32 *)x;
  for (int i = 0; i < n; i++) {
    c32 v = xp[i * incx];
    s += v.re * v.re + v.im * v.im;
  }
  return __builtin_sqrtf(s);
}

#endif // ENZYME_TEST_BLAS_COMPLEX_INLINE_H
