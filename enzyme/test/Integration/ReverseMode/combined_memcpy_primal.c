// Regression test for https://github.com/EnzymeAD/Enzyme/issues/4058:
// Reverse mode must not defer an out-of-line call and a subsequent memcpy into
// the reverse sweep when a forward loop reads the memcpy destination to compute
// a duplicated output.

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
extern int enzyme_const;

#define NX 7
#define N 84

__attribute__((noinline))
void clobber_stack(void) {
  volatile double buf[512];
  for (int i = 0; i < 512; i++)
    buf[i] = 1234.0;
}

__attribute__((noinline))
void chunk(double *poly) {
  poly[54] = poly[1] * poly[10];
  poly[55] = poly[2] * poly[11];
  poly[56] = poly[3] * poly[12];
  poly[57] = poly[1] * poly[25];
  poly[58] = poly[2] * poly[25];
  poly[59] = poly[3] * poly[25];
  poly[60] = poly[1] * poly[13];
  poly[61] = poly[2] * poly[14];
  poly[62] = poly[3] * poly[15];
  poly[63] = poly[4] * poly[16];
  poly[64] = poly[1] * poly[26];
  poly[65] = poly[2] * poly[26];
  poly[66] = poly[3] * poly[26];
  poly[67] = poly[4] * poly[26];
  poly[68] = poly[1] * poly[17];
  poly[69] = poly[2] * poly[18];
  poly[70] = poly[3] * poly[19];
  poly[71] = poly[4] * poly[20];
  poly[72] = poly[5] * poly[21];
  poly[73] = poly[1] * poly[27];
  poly[74] = poly[2] * poly[27];
  poly[75] = poly[3] * poly[27];
  poly[76] = poly[4] * poly[27];
  poly[77] = poly[5] * poly[27];
  poly[78] = poly[1] * poly[22];
  poly[79] = poly[2] * poly[23];
  poly[80] = poly[3] * poly[24];
  poly[81] = poly[4] * poly[25];
}

__attribute__((noinline))
void f(const double *x, const double *w, double *res) {
  double poly1[N];
  double poly2[N + 1];
  double *p2 = poly2 + 1;
  poly2[0] = 0.0;
  memset(poly1, 0, sizeof(poly1));
  memcpy(poly1, x, NX * sizeof(double));
  chunk(poly1);
  memcpy(p2, poly1, sizeof(poly1));
  *res += w[N] * poly2[0];
  for (int i = 0; i < N; i++) {
    *res += w[i] * p2[i];
  }
}

int main(void) {
  double x[NX] = {0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1};
  double w[N + 1];
  for (int i = 0; i <= N; i++)
    w[i] = 0.5;

  double p = 0.0;
  f(x, w, &p);

  clobber_stack();

  double dx[NX] = {0};
  double res = 0.0;
  double dres = 1.0;
  __enzyme_autodiff((void *)f, enzyme_dup, x, dx, enzyme_const, w, enzyme_dup,
                    &res, &dres);

  APPROX_EQ(p, 2.8, 1e-10);
  APPROX_EQ(res, 2.8, 1e-10);
  for (int i = 0; i < NX; i++)
    APPROX_EQ(dx[i], 0.5, 1e-10);

  return 0;
}
