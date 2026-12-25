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
double __enzyme_augmentfwd_f64(void *, ...);
double __enzyme_reverse_f64(void *, ...);

__attribute__((noinline))
static void square(double *w, int n) {
  for (int i = 0; i < n; i++)
    w[i] = w[i] * w[i];
}

static void f_square(double *w, int n) { square(w, n); }

__attribute__((noinline))
static double rec(double x, int n) {
  if (n > 0) {
    double r1 = rec(x * x, n - 1);
    double r2 = rec(r1, n - 1);
    return r1 * r2;
  }
  return x * x;
}

static double f_rec(double x, int n) { return rec(x, n); }

__attribute__((noinline, const))
static double iter_sq(double x, int n) {
  for (int i = 0; i < n; i++)
    x = x * x;
  return x;
}

static void f_readnone(double *w, int n) { *w = iter_sq(*w, n); }

int main(void) {
  // 1. Reusing one tape across enzyme_nofree and freeing reverse for a
  //    non-inlined callee with a loop cache (issue #4308).
  {
    const int n = 4;
    double w[4] = {1.0, 2.0, 3.0, 4.0};
    double dw[4] = {0.0, 0.0, 0.0, 0.0};
    void *tape = NULL;

    __enzyme_augmentfwd((void *)f_square, enzyme_dup, w, dw, enzyme_const, n,
                        enzyme_tape, &tape);

    for (int k = 0; k < 2; k++) {
      for (int i = 0; i < n; i++)
        dw[i] = 1.0;
      if (k == 0)
        __enzyme_reverse((void *)f_square, enzyme_dup, w, dw, enzyme_const, n,
                         enzyme_nofree, enzyme_tape, &tape);
      else
        __enzyme_reverse((void *)f_square, enzyme_dup, w, dw, enzyme_const, n,
                         enzyme_tape, &tape);
      for (int i = 0; i < n; i++)
        APPROX_EQ(dw[i], 2.0 * (1 + i), 1e-10);
    }
  }

  // 2. Non-inlined recursive callee with heap-allocated tape.
  {
    void *tape = NULL;
    __enzyme_augmentfwd_f64((void *)f_rec, 2.0, enzyme_const, 1, enzyme_tape,
                            &tape);
    double d1 = __enzyme_reverse_f64((void *)f_rec, 2.0, enzyme_const, 1,
                                     enzyme_nofree, enzyme_tape, &tape);
    double d2 = __enzyme_reverse_f64((void *)f_rec, 2.0, enzyme_const, 1,
                                     enzyme_tape, &tape);
    // rec(x, 1) = (x^4) * (x^4)^2 = x^12, d/dx at x=2 is 12 * 2^11 = 24576.
    APPROX_EQ(d1, 24576.0, 1e-6);
    APPROX_EQ(d2, 24576.0, 1e-6);
  }

  // 3. Non-inlined readnone callee running in combined mode inside nofree.
  {
    double w = 2.0, dw = 0.0;
    void *tape = NULL;
    __enzyme_augmentfwd((void *)f_readnone, enzyme_dup, &w, &dw, enzyme_const,
                        2, enzyme_tape, &tape);
    dw = 1.0;
    __enzyme_reverse((void *)f_readnone, enzyme_dup, &w, &dw, enzyme_const, 2,
                     enzyme_nofree, enzyme_tape, &tape);
    APPROX_EQ(dw, 32.0, 1e-10);
    dw = 1.0;
    __enzyme_reverse((void *)f_readnone, enzyme_dup, &w, &dw, enzyme_const, 2,
                     enzyme_tape, &tape);
    APPROX_EQ(dw, 32.0, 1e-10);
  }

  return 0;
}
