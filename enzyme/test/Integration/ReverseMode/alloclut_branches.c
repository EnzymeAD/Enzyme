// RUN: %clang -std=c11 -O0 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -
// RUN: %clang -std=c11 -O1 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -
// RUN: %clang -std=c11 -O2 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -
// RUN: %clang -std=c11 -O3 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -
// RUN: %clang -std=c11 -O0 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -enzyme-inline=1 -S | %lli -
// RUN: %clang -std=c11 -O1 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -enzyme-inline=1 -S | %lli -
// RUN: %clang -std=c11 -O2 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -enzyme-inline=1 -S | %lli -
// RUN: %clang -std=c11 -O3 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -enzyme-inline=1 -S | %lli -

#include <stdbool.h>
#include <stddef.h>
#include <stdlib.h>

#include "../test_utils.h"

extern double __enzyme_autodiff(void *, ...);

__attribute__((noinline))
static void fill(double *g, double x) {
  g[0] = x;
  g[1] = x * x;
}

static inline __attribute__((always_inline)) void
contract(double *__restrict__ out, size_t out_len,
         const double *__restrict__ g, const size_t *__restrict__ idx,
         bool first) {
  if (first) {
    for (size_t n = 0; n < out_len; n++) {
      out[n] = g[idx[2 * n]] * g[idx[2 * n + 1]];
    }
  } else {
    for (size_t n = 0; n < out_len; n++) {
      out[n] += g[idx[2 * n]] * g[idx[2 * n + 1]];
    }
  }
}

// Regression test for https://github.com/EnzymeAD/Enzyme/issues/4019:
// Two mutually exclusive inner loops inside an outer loop both load from the
// same array alloca `g`. Loop-invariant alloca caching must snapshot `g` per
// (alloca, preheader) rather than sharing one cache keyed only by the alloca.
__attribute__((noinline))
static void f_branches(const double *__restrict__ x, size_t x_len,
                       const size_t *__restrict__ idx,
                       double *__restrict__ out, size_t out_len) {
  double g[2] = {1.0, 1.0};
  bool first = true;
  for (size_t p = 0; p < x_len; p++) {
    fill(g, x[p]);
    contract(out, out_len, g, idx, first);
    first = false;
  }
}

// Dynamic outer-loop variant (with early `continue`).
__attribute__((noinline))
static void f_branches_continue(const double *__restrict__ x, size_t x_len,
                                const size_t *__restrict__ idx,
                                double *__restrict__ out, size_t out_len) {
  double g[2] = {1.0, 1.0};
  bool first = true;
  for (size_t p = 0; p < x_len; p++) {
    if (x[p] < 0.0)
      continue;
    fill(g, x[p]);
    contract(out, out_len, g, idx, first);
    first = false;
  }
}

// Two sequential inner loops in the same outer iteration with an intervening
// overwrite of `g`.
__attribute__((noinline))
static void f_sequential_overwrite(const double *__restrict__ x,
                                   const double *__restrict__ y, size_t len,
                                   const size_t *__restrict__ idx,
                                   double *__restrict__ out, size_t out_len) {
  double g[2] = {1.0, 1.0};
  for (size_t p = 0; p < len; p++) {
    fill(g, x[p]);
    for (size_t n = 0; n < out_len; n++) {
      out[n] += g[idx[2 * n]] * g[idx[2 * n + 1]];
    }
    fill(g, y[p]);
    for (size_t n = 0; n < out_len; n++) {
      out[n] += g[idx[2 * n]] * g[idx[2 * n + 1]];
    }
  }
}

// Two loops at different nesting depths reading the same array alloca `g`.
__attribute__((noinline))
static void f_different_depths(double a, const double *__restrict__ x,
                               size_t x_len, const size_t *__restrict__ idx,
                               double *__restrict__ out, size_t out_len) {
  double g[2] = {1.0, 1.0};
  fill(g, a);
  for (size_t n = 0; n < out_len; n++) {
    out[n] = g[idx[2 * n]] * g[idx[2 * n + 1]];
  }
  for (size_t p = 0; p < x_len; p++) {
    fill(g, x[p]);
    for (size_t n = 0; n < out_len; n++) {
      out[n] += g[idx[2 * n]] * g[idx[2 * n + 1]];
    }
  }
}

int main(void) {
  const size_t x_len = 20;
  const size_t out_len = 3;
  size_t idx[6] = {0, 1, 0, 1, 0, 1};

  // 1. Mutually exclusive branches in a static loop.
  {
    double *x = (double *)calloc(x_len, sizeof(double));
    double *dx = (double *)calloc(x_len, sizeof(double));
    for (size_t i = 0; i < x_len; i++)
      x[i] = 0.5 + 0.05 * (double)i;
    double out[3] = {0.0, 0.0, 0.0};
    double dout[3] = {1.0, 1.0, 1.0};

    __enzyme_autodiff((void *)f_branches, enzyme_dup, x, dx, x_len,
                      enzyme_const, idx, enzyme_dup, out, dout, out_len);
    for (size_t i = 0; i < x_len; i++) {
      APPROX_EQ(dx[i], 9.0 * x[i] * x[i], 1e-10);
    }
    free(x);
    free(dx);
  }

  // 2. Mutually exclusive branches with `continue` (dynamic loop).
  {
    double *x = (double *)calloc(x_len, sizeof(double));
    double *dx = (double *)calloc(x_len, sizeof(double));
    for (size_t i = 0; i < x_len; i++)
      x[i] = (i == 0 || i == 5) ? -1.0 : (0.5 + 0.05 * (double)i);
    double out[3] = {0.0, 0.0, 0.0};
    double dout[3] = {1.0, 1.0, 1.0};

    __enzyme_autodiff((void *)f_branches_continue, enzyme_dup, x, dx, x_len,
                      enzyme_const, idx, enzyme_dup, out, dout, out_len);
    for (size_t i = 0; i < x_len; i++) {
      double expected = (x[i] < 0.0) ? 0.0 : (9.0 * x[i] * x[i]);
      APPROX_EQ(dx[i], expected, 1e-10);
    }
    free(x);
    free(dx);
  }

  // 3. Sequential inner loops with intervening overwrite of `g`.
  {
    double *x = (double *)calloc(x_len, sizeof(double));
    double *dx = (double *)calloc(x_len, sizeof(double));
    double *y = (double *)calloc(x_len, sizeof(double));
    double *dy = (double *)calloc(x_len, sizeof(double));
    for (size_t i = 0; i < x_len; i++) {
      x[i] = 0.5 + 0.05 * (double)i;
      y[i] = 1.5 + 0.03 * (double)i;
    }
    double out[3] = {0.0, 0.0, 0.0};
    double dout[3] = {1.0, 1.0, 1.0};

    __enzyme_autodiff((void *)f_sequential_overwrite, enzyme_dup, x, dx,
                      enzyme_dup, y, dy, x_len, enzyme_const, idx, enzyme_dup,
                      out, dout, out_len);
    for (size_t i = 0; i < x_len; i++) {
      APPROX_EQ(dx[i], 9.0 * x[i] * x[i], 1e-10);
      APPROX_EQ(dy[i], 9.0 * y[i] * y[i], 1e-10);
    }
    free(x);
    free(dx);
    free(y);
    free(dy);
  }

  // 4. Loops at different nesting depths reading the same alloca `g`.
  {
    double a = 0.7;
    double *x = (double *)calloc(x_len, sizeof(double));
    double *dx = (double *)calloc(x_len, sizeof(double));
    for (size_t i = 0; i < x_len; i++)
      x[i] = 0.5 + 0.05 * (double)i;
    double out[3] = {0.0, 0.0, 0.0};
    double dout[3] = {1.0, 1.0, 1.0};

    double da = __enzyme_autodiff((void *)f_different_depths, a, enzyme_dup, x,
                                  dx, x_len, enzyme_const, idx, enzyme_dup, out,
                                  dout, out_len);
    APPROX_EQ(da, 9.0 * a * a, 1e-10);
    for (size_t i = 0; i < x_len; i++) {
      APPROX_EQ(dx[i], 9.0 * x[i] * x[i], 1e-10);
    }
    free(x);
    free(dx);
  }

  return 0;
}
