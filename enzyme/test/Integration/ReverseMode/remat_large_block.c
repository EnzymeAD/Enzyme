// Regression test for Enzyme issue #4063: reverse mode differentiation of a
// single basic block with many loads and stores to a stack array passed to an
// out-of-line consumer.

// RUN: %clang -std=c11 -O0 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -
// RUN: %clang -std=c11 -O1 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -
// RUN: %clang -std=c11 -O2 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -
// RUN: %clang -std=c11 -O3 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -

#include "../test_utils.h"

extern void __enzyme_autodiff(void *, ...);

#define N_IN 8
#define N_MONOS 512

__attribute__((noinline)) static double consume(const double *mono) {
  double s = 0.0;
  for (int i = 0; i < N_MONOS; ++i)
    s += mono[i] * (1.0 + 0.001 * i);
  return s;
}

#define STEP1(k) mono[(k)] = mono[(k) & 7] * mono[(k) >> 1];
#define STEP4(k) STEP1(k) STEP1((k) + 1) STEP1((k) + 2) STEP1((k) + 3)
#define STEP16(k) STEP4(k) STEP4((k) + 4) STEP4((k) + 8) STEP4((k) + 12)
#define STEP64(k) STEP16(k) STEP16((k) + 16) STEP16((k) + 32) STEP16((k) + 48)

static double f_monomials(const double *r) {
  double mono[N_MONOS] = {0.0};
  for (int i = 0; i < N_IN; ++i)
    mono[i] = r[i];

  STEP4(8)
  STEP4(12)
  STEP16(16)
  STEP16(32)
  STEP16(48)
  STEP64(64)
  STEP64(128)
  STEP64(192)
  STEP64(256)
  STEP64(320)
  STEP64(384)
  STEP64(448)

  return consume(mono);
}

static void reference_grad(const double *r, double *dr) {
  double mono[N_MONOS];
  double dmono[N_MONOS];
  for (int i = 0; i < N_IN; ++i)
    mono[i] = r[i];
  for (int k = N_IN; k < N_MONOS; ++k)
    mono[k] = mono[k & 7] * mono[k >> 1];

  for (int i = 0; i < N_MONOS; ++i)
    dmono[i] = 1.0 + 0.001 * i;
  for (int k = N_MONOS - 1; k >= N_IN; --k) {
    int a = k & 7;
    int b = k >> 1;
    dmono[a] += dmono[k] * mono[b];
    dmono[b] += dmono[k] * mono[a];
  }
  for (int i = 0; i < N_IN; ++i)
    dr[i] = dmono[i];
}

int main(void) {
  double r[N_IN], dr[N_IN], ref[N_IN];
  for (int i = 0; i < N_IN; ++i) {
    r[i] = 0.75 + 0.04 * i;
    dr[i] = 0.0;
  }

  reference_grad(r, ref);
  __enzyme_autodiff((void *)f_monomials, enzyme_dup, r, dr);

  for (int i = 0; i < N_IN; ++i)
    APPROX_EQ(dr[i], ref[i], 1e-9);
  return 0;
}
