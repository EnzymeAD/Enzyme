// RUN: %clang -std=c11 -O0 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -
// RUN: %clang -std=c11 -O1 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -
// RUN: %clang -std=c11 -O2 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -
// RUN: %clang -std=c11 -O3 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -
// RUN: %clang -std=c11 -O1 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -enzyme-inline=1 -S | %lli -
// RUN: %clang -std=c11 -O2 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -enzyme-inline=1 -S | %lli -
// RUN: %clang -std=c11 -O2 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -enzyme-loop-invariant-cache=0 -enzyme-inline=1 -S | %lli -

#include "../test_utils.h"

extern void __enzyme_autodiff(void *, ...);

#define NI 9
#define NJ 7

// The loads of q at (j, i), (j - 1, i), (j, i - 1) and (j - 2, i + 1) read the
// same memory at shifted iterations. The caller overwrites q, so they are
// cached.
__attribute__((noinline)) void stencil(const double *restrict q,
                                       const int *restrict mask,
                                       double *restrict out, int ni, int nj) {
  for (int j = 2; j < nj; j++)
    for (int i = 1; i < ni - 1; i++) {
      double r = q[j * NI + i] * q[(j - 1) * NI + i] * q[j * NI + i - 1];
      if (mask[j * NI + i])
        r *= q[(j - 2) * NI + i + 1];
      out[j * NI + i] = r;
    }
}

double fn(double *q, int *mask, double *out, int ni, int nj) {
  stencil(q, mask, out, ni, nj);
  double sum = 0;
  for (int k = 0; k < NI * NJ; k++) {
    sum += out[k];
    q[k] = 0;
  }
  return sum;
}

int main() {
  double q[NI * NJ], q0[NI * NJ], dq[NI * NJ], expected[NI * NJ];
  double out[NI * NJ], dout[NI * NJ];
  int mask[NI * NJ];
  for (int k = 0; k < NI * NJ; k++) {
    q0[k] = 1.0 + 0.125 * (k % 11);
    q[k] = q0[k];
    dq[k] = 0;
    expected[k] = 0;
    out[k] = 0;
    dout[k] = 0;
    mask[k] = (k % 3) != 0;
  }

  __enzyme_autodiff((void *)fn, enzyme_dup, q, dq, enzyme_const, mask,
                    enzyme_dup, out, dout, enzyme_const, NI, enzyme_const, NJ);

  for (int j = 2; j < NJ; j++)
    for (int i = 1; i < NI - 1; i++) {
      double a = q0[j * NI + i], b = q0[(j - 1) * NI + i],
             c = q0[j * NI + i - 1];
      double d = mask[j * NI + i] ? q0[(j - 2) * NI + i + 1] : 1.0;
      expected[j * NI + i] += b * c * d;
      expected[(j - 1) * NI + i] += a * c * d;
      expected[j * NI + i - 1] += a * b * d;
      if (mask[j * NI + i])
        expected[(j - 2) * NI + i + 1] += a * b * c;
    }

  for (int k = 0; k < NI * NJ; k++)
    APPROX_EQ(dq[k], expected[k], 1e-9);
  return 0;
}
