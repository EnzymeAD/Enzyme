// Regression test for non-float MemTransferInst in legalCombinedForwardReverse:
// Reverse mode must not defer a subcall that writes pointer/mixed struct fields
// into memory copied by a subsequent memcpy into a duplicated output.

// RUN: %clang -std=c11 -O0 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -
// RUN: %clang -std=c11 -O1 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -
// RUN: %clang -std=c11 -O2 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -
// RUN: %clang -std=c11 -O3 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -
// RUN: %clang -std=c11 -O0 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -enzyme-inline=1 -S | %lli -
// RUN: %clang -std=c11 -O1 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -enzyme-inline=1 -S | %lli -
// RUN: %clang -std=c11 -O2 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -enzyme-inline=1 -S | %lli -
// RUN: %clang -std=c11 -O3 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -enzyme-inline=1 -S | %lli -

#include "../test_utils.h"
#include <string.h>

extern void __enzyme_autodiff(void *, ...);
extern int enzyme_dup;

struct Mixed {
  double *p;
  double v;
};

__attribute__((noinline))
void write_mixed(double *restrict x, struct Mixed *restrict out) {
  out[0].p = x;
  out[0].v = (*x) * (*x);
  out[1].p = x;
  out[1].v = 2.0 * (*x);
}

__attribute__((noinline))
void f_mixed_memcpy(double *restrict x, struct Mixed *restrict tmp,
                    struct Mixed *restrict out) {
  write_mixed(x, tmp);
  memcpy(out, tmp, 2 * sizeof(struct Mixed));
}

int main(void) {
  double x = 3.0, dx = 0.0;
  struct Mixed tmp[2] = {{0, 0.0}, {0, 0.0}};
  struct Mixed dtmp[2] = {{0, 0.0}, {0, 0.0}};
  struct Mixed out[2] = {{0, 0.0}, {0, 0.0}};
  struct Mixed dout[2] = {{0, 1.0}, {0, 1.0}};
  __enzyme_autodiff((void *)f_mixed_memcpy, enzyme_dup, &x, &dx, enzyme_dup,
                    tmp, dtmp, enzyme_dup, out, dout);
  if (out[0].p != &x || out[1].p != &x)
    abort();
  if (dout[0].p != &dx || dout[1].p != &dx)
    abort();
  APPROX_EQ(out[0].v, 9.0, 1e-10);
  APPROX_EQ(out[1].v, 6.0, 1e-10);
  APPROX_EQ(dx, 8.0, 1e-10);
  return 0;
}
