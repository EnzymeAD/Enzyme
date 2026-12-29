// RUN: rm -rf %t && mkdir %t
// RUN: %poseidon_clang -O2 -poseidon-profile-generate -poseidon-cache=%t/cg %s -lm -o %t/gen
// RUN: env POSEIDON_PROFILE_DIR=%t/prof %t/gen | FileCheck --check-prefixes=OUT,SAME %s
// RUN: ls %t/prof | FileCheck --check-prefix=PROFILES %s
// RUN: %poseidon_clang -O2 -poseidon-profile-use=%t/prof -poseidon-early-prune -poseidon-cost-model=%host_cost_model -poseidon-enable-algebraic=0 -poseidon-cache=%t/c %s -lm -poseidon-print -o %t/use 2>&1 | FileCheck --check-prefix=USE %s
// RUN: %t/use | FileCheck --check-prefix=OUT %s
// RUN: %clang -O2 -I%poseidon_profile_inc %loadClangEnzyme %s -lm -o %t/plain
// RUN: %t/plain | FileCheck --check-prefixes=OUT,SAME %s
// RUN: not %clang -O1 -gline-tables-only -S -I%poseidon_profile_inc %loadClangEnzyme -mllvm -poseidon-profile-use=%S/../../Inputs/unrelated_site_profile -mllvm -poseidon-early-prune -DERRORS %s -o /dev/null 2>&1 | FileCheck --check-prefix=ERRORS %s

// A C call passes a float as a double and a short as an int, and the function
// gets them in its own types, with poseidon_tau after the function or last and
// with either list. A target given twice, or without a value, is an error.

#include <math.h>
#include <stdio.h>

extern int enzyme_const, poseidon_tau;
double __poseidon_optimize(void *, ...);

double mix(float a, short k) { return k < 0 ? exp(-a * a) + a : a; }

double poly(const double *x, float s, short k) {
  return s * x[0] * x[0] + sin(x[2 + k]);
}

double wave(const double *x, float s, short k) {
  return exp(-s * x[0]) * cos(x[2 + k]);
}

int main(void) {
  double x[3] = {0.3, 0.7, 1.1};
  volatile float f = 0.3f;
  volatile short n = -1;
  float s = f;
  short k = n;

  // Scalars alone.
  double m0 = __poseidon_optimize((void *)mix, poseidon_tau, 1e-3, s, k);
  double m1 = __poseidon_optimize((void *)mix, s, k, poseidon_tau, 1e-3);
  // The function's own arguments.
  double p0 = __poseidon_optimize((void *)poly, poseidon_tau, 1e-4, x, s, k);
  double p1 = __poseidon_optimize((void *)poly, x, s, k, poseidon_tau, 1e-4);
  // An explicit list.
  double w0 = __poseidon_optimize((void *)wave, poseidon_tau, 1e-5,
                                  enzyme_const, x, s, k);
  double w1 = __poseidon_optimize((void *)wave, enzyme_const, x, s, k,
                                  poseidon_tau, 1e-5);
  printf("%d %d %d\n", m0 == m1, p0 == p1, w0 == w1);
  printf("%.3f %.3f %.3f\n", m0, p0, w0);
  printf("as written: %d %d %d\n", m0 == mix(s, k), p0 == poly(x, s, k),
         w0 == wave(x, s, k));

#ifdef ERRORS
  // ERRORS-DAG: call_target_position.c:[[@LINE+1]]:{{[0-9]+}}: error: Poseidon: this call of poly gives its accuracy target twice, each time after poseidon_tau; give it once
  m0 += __poseidon_optimize((void *)poly, poseidon_tau, 1e-4, x, s, k,
                            poseidon_tau, 1e-4);
  // ERRORS-DAG: call_target_position.c:[[@LINE+1]]:{{[0-9]+}}: error: Poseidon: this call of wave gives its accuracy target twice, each time after poseidon_tau; give it once
  m0 += __poseidon_optimize((void *)wave, poseidon_tau, 1e-5, enzyme_const, x,
                            s, k, poseidon_tau, 1e-5);
  // ERRORS-DAG: call_target_position.c:[[@LINE+1]]:{{[0-9]+}}: error: Poseidon: the accuracy target of poly must be a compile-time floating-point constant (a literal, a macro or a constant expression)
  m0 += __poseidon_optimize((void *)poly, poseidon_tau, x, s, k);
  // ERRORS-DAG: call_target_position.c:[[@LINE+1]]:{{[0-9]+}}: error: Poseidon: poseidon_tau without a value
  m0 += __poseidon_optimize((void *)poly, x, s, k, poseidon_tau);
  printf("%g\n", m0);
  // ERRORS: 4 errors generated.
#endif
  return 0;
}

// OUT: 1 1 1
// OUT-NEXT: 1.214 0.671 0.699
// SAME-NEXT: as written: 1 1 1

// PROFILES: mix.fpprofile
// PROFILES-NEXT: poly.poseidon.main.0.fpprofile
// PROFILES-NEXT: poly.poseidon.main.1.fpprofile
// PROFILES-NEXT: wave.fpprofile
// PROFILES-NOT: {{.}}

// USE-COUNT-2: [poseidon] site poly at its call in main: accuracy target 0.0001
// USE: [poseidon] preprocess_poly.poseidon.main.0: tau=1.000000e-04
// USE: [poseidon] pin: poly.poseidon.main.0:P0=All FP64(0%) + FP32(100%)
// USE: [poseidon] preprocess_poly.poseidon.main.1: tau=1.000000e-04
// USE: [poseidon] pin: poly.poseidon.main.1:P0=All FP64(0%) + FP32(100%)
// USE: [poseidon] preprocess_mix: tau=1.000000e-03
// USE: [poseidon] pin: mix:P0=All FP64(0%) + FP32(100%)
// USE: [poseidon] mix: same body and target as an earlier site; reusing its solve (preprocess_mix)
// USE: [poseidon] preprocess_wave: tau=1.000000e-05
// USE: [poseidon] pin: wave:P0=All FP64(0%) + FP32(100%)
// USE: [poseidon] wave: same body and target as an earlier site; reusing its solve (preprocess_wave)
