// Regression test for WAW hazard checking in legalCombinedForwardReverse:
// Reverse mode must not defer a write-only subcall into the reverse sweep when
// a subsequent store or later loop iteration overwrites the same memory.

// RUN: %clang -std=c11 -O0 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -
// RUN: %clang -std=c11 -O1 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -
// RUN: %clang -std=c11 -O2 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -
// RUN: %clang -std=c11 -O3 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -
// RUN: %clang -std=c11 -O0 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -enzyme-inline=1 -S | %lli -
// RUN: %clang -std=c11 -O1 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -enzyme-inline=1 -S | %lli -
// RUN: %clang -std=c11 -O2 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -enzyme-inline=1 -S | %lli -
// RUN: %clang -std=c11 -O3 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -enzyme-inline=1 -S | %lli -

#include "../test_utils.h"

extern void __enzyme_autodiff(void *, ...);
extern int enzyme_dup;

__attribute__((noinline))
void write_sq(const double *restrict x, double *restrict out) {
  out[0] = (*x) * (*x);
  out[1] = 2.0 * (*x);
}

__attribute__((noinline))
void f_waw(const double *restrict x, double *restrict out) {
  write_sq(x, out);
  out[0] = 5.0;
}

__attribute__((noinline))
void f_waw_loop(const double *restrict x, double *restrict out, int n) {
  for (int i = 0; i < n; i++) {
    write_sq(&x[i], out);
  }
}

int main(void) {
  double x = 3.0, dx = 0.0;
  double out[2] = {0.0, 0.0};
  double dout[2] = {1.0, 1.0};
  __enzyme_autodiff((void *)f_waw, enzyme_dup, &x, &dx, enzyme_dup, out, dout);
  APPROX_EQ(out[0], 5.0, 1e-10);
  APPROX_EQ(out[1], 6.0, 1e-10);
  APPROX_EQ(dx, 2.0, 1e-10);

  double xs[3] = {2.0, 3.0, 4.0};
  double dxs[3] = {0.0, 0.0, 0.0};
  double lout[2] = {0.0, 0.0};
  double ldout[2] = {1.0, 1.0};
  __enzyme_autodiff((void *)f_waw_loop, enzyme_dup, xs, dxs, enzyme_dup, lout,
                    ldout, 3);
  APPROX_EQ(lout[0], 16.0, 1e-10);
  APPROX_EQ(lout[1], 8.0, 1e-10);
  APPROX_EQ(dxs[0], 0.0, 1e-10);
  APPROX_EQ(dxs[1], 0.0, 1e-10);
  APPROX_EQ(dxs[2], 10.0, 1e-10);

  return 0;
}
