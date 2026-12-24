// RUN: %clang -std=c11 -O0 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -
// RUN: %clang -std=c11 -O1 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -
// RUN: %clang -std=c11 -O2 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -
// RUN: %clang -std=c11 -O3 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -
// RUN: %clang -std=c11 -O0 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -enzyme-inline=1 -S | %lli -
// RUN: %clang -std=c11 -O1 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -enzyme-inline=1 -S | %lli -
// RUN: %clang -std=c11 -O2 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -enzyme-inline=1 -S | %lli -
// RUN: %clang -std=c11 -O3 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -enzyme-inline=1 -S | %lli -

#define ENZ_HEADERS 1
#include "../test_utils.h"

extern int enzyme_dup, enzyme_const, enzyme_tape, enzyme_nofree;
void __enzyme_augmentfwd(void *, ...);
void __enzyme_reverse(void *, ...);

// 1. Loop with data-dependent branches (issue #4307).
__attribute__((noinline))
static void f_branch(const double *x, int n, double *out) {
  double s = 0;
  for (int i = 0; i < n; i++) {
    double v = x[i];
    if (v < 0.6)
      v = v * v;
    else if (v < 0.9)
      v = v * v * v;
    else if (v < 1.1)
      v = 2 * v;
    s += v;
  }
  *out = s;
}

// 2. Nested dynamic loop (reverse allocates loopLimit cache).
__attribute__((noinline))
static void f_dynloop(const double *x, int n, double *out) {
  double s = 0;
  for (int i = 0; i < n; i++) {
    double v = x[i];
    while (v > 0.25) {
      v = v * 0.5;
      s += v * v;
    }
  }
  *out = s;
}

// 3. Temporary heap allocation with guaranteed free (backwards-only shadow).
__attribute__((noinline))
static void f_bshadow(const double *x, int n, double *out) {
  double *tmp = (double *)malloc(n * sizeof(double));
  for (int i = 0; i < n; i++)
    tmp[i] = x[i] * x[i];
  double s = 0;
  for (int i = 0; i < n; i++)
    s += tmp[i];
  free(tmp);
  *out = s;
}

// 4. Temporary heap allocation inside a loop (rematerialized shadow in loop).
__attribute__((noinline))
static void f_bshadow_loop(const double *x, int n, int m, double *out) {
  double s = 0;
  for (int j = 0; j < m; j++) {
    double *tmp = (double *)malloc(n * sizeof(double));
    for (int i = 0; i < n; i++)
      tmp[i] = x[i] * (j + 1);
    for (int i = 0; i < n; i++)
      s += tmp[i] * tmp[i];
    free(tmp);
  }
  *out = s;
}

// 5. Conditionally escaping heap allocation (tape-owned shadow).
static double *g_escaped;

__attribute__((noinline))
static void f_tapeshadow(const double *x, int n, int do_free, double *out) {
  double *tmp = (double *)malloc(n * sizeof(double));
  for (int i = 0; i < n; i++)
    tmp[i] = x[i] * x[i];
  double s = 0;
  for (int i = 0; i < n; i++)
    s += tmp[i];
  if (do_free)
    free(tmp);
  else
    g_escaped = tmp;
  *out = s;
}

int main(void) {
  // 1. f_branch
  {
    const int n = 8;
    double x[8], dx[8], out, dout;
    void *tape = NULL;
    for (int i = 0; i < n; i++)
      x[i] = 0.5 + 0.25 * (i % 4);
    __enzyme_augmentfwd((void *)f_branch, enzyme_dup, x, dx, enzyme_const, n,
                        enzyme_dup, &out, &dout, enzyme_tape, &tape);
    for (int k = 0; k < 2; k++) {
      for (int i = 0; i < n; i++)
        dx[i] = 0.0;
      dout = 1.0;
      if (k == 0)
        __enzyme_reverse((void *)f_branch, enzyme_dup, x, dx, enzyme_const, n,
                         enzyme_dup, &out, &dout, enzyme_nofree, enzyme_tape,
                         &tape);
      else
        __enzyme_reverse((void *)f_branch, enzyme_dup, x, dx, enzyme_const, n,
                         enzyme_dup, &out, &dout, enzyme_tape, &tape);
      APPROX_EQ(dx[0], 1.0, 1e-10);
      APPROX_EQ(dx[1], 1.6875, 1e-10);
      APPROX_EQ(dx[2], 2.0, 1e-10);
      APPROX_EQ(dx[3], 1.0, 1e-10);
    }
  }

  // 2. f_dynloop
  {
    const int n = 4;
    double x[4] = {1.0, 1.1, 1.2, 1.3}, dx[4], out, dout;
    void *tape = NULL;
    __enzyme_augmentfwd((void *)f_dynloop, enzyme_dup, x, dx, enzyme_const, n,
                        enzyme_dup, &out, &dout, enzyme_tape, &tape);
    for (int k = 0; k < 2; k++) {
      for (int i = 0; i < n; i++)
        dx[i] = 0.0;
      dout = 1.0;
      if (k == 0)
        __enzyme_reverse((void *)f_dynloop, enzyme_dup, x, dx, enzyme_const, n,
                         enzyme_dup, &out, &dout, enzyme_nofree, enzyme_tape,
                         &tape);
      else
        __enzyme_reverse((void *)f_dynloop, enzyme_dup, x, dx, enzyme_const, n,
                         enzyme_dup, &out, &dout, enzyme_tape, &tape);
      // 2 halvings for 1.0 -> (x/2)^2 + (x/4)^2 = 5/16 x^2, d/dx = 5/8 x
      APPROX_EQ(dx[0], 0.625, 1e-10);
      // 3 halvings for 1.1 -> (1/4 + 1/16 + 1/64) x^2 = 21/64 x^2, d/dx = 21/32 x
      APPROX_EQ(dx[1], 21.0 / 32.0 * 1.1, 1e-10);
    }
  }

  // 3. f_bshadow
  {
    const int n = 4;
    double x[4] = {1.0, 2.0, 3.0, 4.0}, dx[4], out, dout;
    void *tape = NULL;
    __enzyme_augmentfwd((void *)f_bshadow, enzyme_dup, x, dx, enzyme_const, n,
                        enzyme_dup, &out, &dout, enzyme_tape, &tape);
    for (int k = 0; k < 2; k++) {
      for (int i = 0; i < n; i++)
        dx[i] = 0.0;
      dout = 1.0;
      if (k == 0)
        __enzyme_reverse((void *)f_bshadow, enzyme_dup, x, dx, enzyme_const, n,
                         enzyme_dup, &out, &dout, enzyme_nofree, enzyme_tape,
                         &tape);
      else
        __enzyme_reverse((void *)f_bshadow, enzyme_dup, x, dx, enzyme_const, n,
                         enzyme_dup, &out, &dout, enzyme_tape, &tape);
      for (int i = 0; i < n; i++)
        APPROX_EQ(dx[i], 2.0 * (1 + i), 1e-10);
    }
  }

  // 4. f_bshadow_loop
  {
    const int n = 4, m = 4;
    double x[4] = {1.0, 2.0, 3.0, 4.0}, dx[4], out, dout;
    void *tape = NULL;
    __enzyme_augmentfwd((void *)f_bshadow_loop, enzyme_dup, x, dx, enzyme_const,
                        n, enzyme_const, m, enzyme_dup, &out, &dout,
                        enzyme_tape, &tape);
    for (int k = 0; k < 2; k++) {
      for (int i = 0; i < n; i++)
        dx[i] = 0.0;
      dout = 1.0;
      if (k == 0)
        __enzyme_reverse((void *)f_bshadow_loop, enzyme_dup, x, dx,
                         enzyme_const, n, enzyme_const, m, enzyme_dup, &out,
                         &dout, enzyme_nofree, enzyme_tape, &tape);
      else
        __enzyme_reverse((void *)f_bshadow_loop, enzyme_dup, x, dx,
                         enzyme_const, n, enzyme_const, m, enzyme_dup, &out,
                         &dout, enzyme_tape, &tape);
      // sum_{j=1}^4 j^2 = 30 -> d/dx_i = 60 x_i
      for (int i = 0; i < n; i++)
        APPROX_EQ(dx[i], 60.0 * (1 + i), 1e-10);
    }
  }

  // 5. f_tapeshadow
  {
    const int n = 4;
    double x[4] = {1.0, 2.0, 3.0, 4.0}, dx[4], out, dout;
    void *tape = NULL;
    __enzyme_augmentfwd((void *)f_tapeshadow, enzyme_dup, x, dx, enzyme_const,
                        n, enzyme_const, 1, enzyme_dup, &out, &dout,
                        enzyme_tape, &tape);
    for (int k = 0; k < 2; k++) {
      for (int i = 0; i < n; i++)
        dx[i] = 0.0;
      dout = 1.0;
      if (k == 0)
        __enzyme_reverse((void *)f_tapeshadow, enzyme_dup, x, dx, enzyme_const,
                         n, enzyme_const, 1, enzyme_dup, &out, &dout,
                         enzyme_nofree, enzyme_tape, &tape);
      else
        __enzyme_reverse((void *)f_tapeshadow, enzyme_dup, x, dx, enzyme_const,
                         n, enzyme_const, 1, enzyme_dup, &out, &dout,
                         enzyme_tape, &tape);
      for (int i = 0; i < n; i++)
        APPROX_EQ(dx[i], 2.0 * (1 + i), 1e-10);
    }
  }

  return 0;
}
