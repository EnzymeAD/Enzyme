// RUN: %clang -std=c11 -O1 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -
// RUN: %clang -std=c11 -O2 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -
// RUN: %clang -std=c11 -O3 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -
// RUN: %clang -std=c11 -O1 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme --enzyme-inline=1 -S | %lli -
// RUN: %clang -std=c11 -O2 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme --enzyme-inline=1 -S | %lli -
// RUN: %clang -std=c11 -O3 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme --enzyme-inline=1 -S | %lli -

// The reverse function of a split-mode derivative replays the control flow of
// the forward pass to record which predecessor each block was entered from.
// Here that control flow branches on `mask`, a local array which the reverse
// pass rematerializes for each iteration of the outer loop. The replay must
// fill `mask` as well, rather than only the rematerialization doing so.
// https://github.com/EnzymeAD/Enzyme/issues/3953

#include "../test_utils.h"

#define N 4
#define P 2
#define STEPS 3

void __enzyme_autodiff(void *, ...);
int enzyme_const, enzyme_dup;

double wet[P * N];
int idx[P * N];
// Written by the functions below and read back by them, which requires the
// predecessor of the read to be known in the reverse pass.
double flag[P * N];

// Not inlined, and called in a loop, hence differentiated in split mode.
#define INLOOP(NAME, ALLOC, FILL, FREE)                                        \
  __attribute__((noinline)) static double NAME(const double *x) {              \
    double J = 0;                                                              \
    for (int p = 0; p < P; p++) {                                              \
      ALLOC;                                                                   \
      FILL;                                                                    \
      for (int d = 0; d < N; d++) {                                            \
        int kc = idx[p * N + d];                                               \
        double out = 0;                                                        \
        flag[p * N + d] = 0;                                                   \
        if (mask[kc] == 1.0) {                                                 \
          out = x[p * N + d] * x[p * N + d];                                   \
          flag[p * N + d] = 1;                                                 \
        } else if (wet[p * N + d] < 0.5) {                                     \
          out = 3 * x[p * N + d];                                              \
          flag[p * N + d] = 2;                                                 \
        }                                                                      \
        J += flag[p * N + d] * out;                                            \
      }                                                                        \
      FREE;                                                                    \
    }                                                                          \
    return J;                                                                  \
  }                                                                            \
  double cost_##NAME(const double *x, int nsteps) {                            \
    double J = 0;                                                              \
    for (int step = 0; step < nsteps; step++)                                  \
      J += NAME(x);                                                            \
    return J;                                                                  \
  }

#define FILL_STORE                                                             \
  for (int k = 0; k < N; k++) {                                                \
    mask[k] = wet[p * N + k] > 0 ? 1 : 0;                                      \
  }

#define FILL_MEMSET                                                            \
  memset(mask, 0, sizeof(double) * N);                                         \
  for (int k = 0; k < N; k++) {                                                \
    if (wet[p * N + k] > 0)                                                    \
      mask[k] = 1;                                                             \
  }

INLOOP(inloop_store, double mask[N], FILL_STORE, (void)0)
INLOOP(inloop_memset, double mask[N], FILL_MEMSET, (void)0)

// As above, except that no branch depends on `mask`: the replay instead caches
// a value loaded from it, as the value of `flag` which the reverse pass uses.
__attribute__((noinline)) static double inloop_value(const double *x) {
  double J = 0;
  for (int p = 0; p < P; p++) {
    double mask[N];
    FILL_STORE;
    for (int d = 0; d < N; d++) {
      int kc = idx[p * N + d];
      double out = x[p * N + d];
      flag[p * N + d] = mask[kc];
      if (wet[p * N + d] > 0.75) {
        out = x[p * N + d] * x[p * N + d];
        flag[p * N + d] = 1;
      } else if (wet[p * N + d] < 0.25) {
        out = 3 * x[p * N + d];
        flag[p * N + d] = 2;
      }
      J += flag[p * N + d] * out;
    }
  }
  return J;
}
double cost_inloop_value(const double *x, int nsteps) {
  double J = 0;
  for (int step = 0; step < nsteps; step++)
    J += inloop_value(x);
  return J;
}

void init(double *x, double *dx) {
  for (int i = 0; i < P * N; i++) {
    x[i] = 0.5 + 0.1 * i;
    dx[i] = 0;
  }
}

void check(const double *x, const double *dx) {
  for (int p = 0; p < P; p++)
    for (int d = 0; d < N; d++) {
      int i = p * N + d;
      double expected = 0;
      if (wet[p * N + idx[i]] > 0)
        expected = 2 * x[i];
      else if (wet[i] < 0.5)
        expected = 2 * 3;
      printf("dx[%d]=%f expected=%f\n", i, dx[i], STEPS * expected);
      APPROX_EQ(dx[i], STEPS * expected, 1e-10);
    }
}

void check_value(const double *x, const double *dx) {
  for (int p = 0; p < P; p++)
    for (int d = 0; d < N; d++) {
      int i = p * N + d;
      double expected = wet[p * N + idx[i]] > 0;
      if (wet[i] > 0.75)
        expected = 2 * x[i];
      else if (wet[i] < 0.25)
        expected = 2 * 3;
      printf("dx[%d]=%f expected=%f\n", i, dx[i], STEPS * expected);
      APPROX_EQ(dx[i], STEPS * expected, 1e-10);
    }
}

int main() {
  double x[P * N], dx[P * N];
  for (int i = 0; i < P * N; i++) {
    wet[i] = (i % 3) != 0;
    idx[i] = (i * 3 + 1) % N;
  }

  init(x, dx);
  __enzyme_autodiff((void *)cost_inloop_store, enzyme_dup, x, dx, enzyme_const,
                    STEPS);
  check(x, dx);

  init(x, dx);
  __enzyme_autodiff((void *)cost_inloop_memset, enzyme_dup, x, dx, enzyme_const,
                    STEPS);
  check(x, dx);

  for (int i = 0; i < P * N; i++)
    wet[i] = 0.5 * (i % 3);
  init(x, dx);
  __enzyme_autodiff((void *)cost_inloop_value, enzyme_dup, x, dx, enzyme_const,
                    STEPS);
  check_value(x, dx);
  return 0;
}
