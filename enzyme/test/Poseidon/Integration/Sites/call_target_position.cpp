// RUN: rm -rf %t && mkdir %t
// RUN: %poseidon_clangxx -O2 -poseidon-profile-generate -poseidon-cache=%t/cg %s -o %t/gen
// RUN: env POSEIDON_PROFILE_DIR=%t/prof %t/gen | FileCheck --check-prefix=OUT %s
// RUN: ls %t/prof | FileCheck --check-prefix=PROFILES %s
// RUN: %poseidon_clangxx -O2 -poseidon-profile-use=%t/prof -poseidon-early-prune -poseidon-cost-model=%host_cost_model -poseidon-enable-algebraic=0 -poseidon-cache=%t/c %s -poseidon-print -o %t/use 2>&1 | FileCheck --check-prefix=USE %s
// RUN: %t/use | FileCheck --check-prefix=OUT %s
// RUN: %clang -x c++ -O2 -I%poseidon_profile_inc %loadClangEnzyme %s -lstdc++ -lm -o %t/plain
// RUN: %t/plain | FileCheck --check-prefix=OUT %s
// RUN: not %clang -x c++ -O1 -gline-tables-only -S -I%poseidon_profile_inc %loadClangEnzyme -mllvm -poseidon-profile-use=%S/../../Inputs/unrelated_site_profile -mllvm -poseidon-early-prune -DERRORS %s -o /dev/null 2>&1 | FileCheck --check-prefix=ERRORS %s

// poseidon_tau and its value may stand after the function, between two
// arguments or last, in either list: the site, its profile, its target and its
// result are the same. Given twice, or without a value, it is an error.

#include <cmath>
#include <cstdio>

int enzyme_dup, enzyme_const, poseidon_tau;
template <typename R, typename... T> R __poseidon_optimize(void *, T...);

double sum(const double *x, int n) {
  double s = 0;
  for (int i = 0; i < n; ++i)
    s += 0.5 * x[i] * x[i] + std::sin(x[i]);
  return s;
}

double damp(const double *x, double t) { return std::exp(-x[0] * t) * x[1]; }

double hyp(double x, double y) { return std::sqrt(x * x + y * y); }

int main() {
  const int n = 64;
  static double x[n], dx[n];
  for (int i = 0; i < n; ++i)
    x[i] = 0.5 + 0.01 * i;

  // The function's own arguments.
  double a0 =
      __poseidon_optimize<double>((void *)sum, poseidon_tau, 1e-4, x, n);
  double a1 =
      __poseidon_optimize<double>((void *)sum, x, poseidon_tau, 1e-4, n);
  double a2 =
      __poseidon_optimize<double>((void *)sum, x, n, poseidon_tau, 1e-4);
  // Scalars alone.
  double h0 =
      __poseidon_optimize<double>((void *)hyp, poseidon_tau, 1e-3, x[1], x[2]);
  double h1 =
      __poseidon_optimize<double>((void *)hyp, x[1], poseidon_tau, 1e-3, x[2]);
  double h2 =
      __poseidon_optimize<double>((void *)hyp, x[1], x[2], poseidon_tau, 1e-3);
  // An explicit list, the target also between a marker and what it marks.
  double e0 = __poseidon_optimize<double>((void *)damp, poseidon_tau, 1e-5,
                                          enzyme_dup, x, dx, 2.0);
  double e1 = __poseidon_optimize<double>((void *)damp, enzyme_dup,
                                          poseidon_tau, 1e-5, x, dx, 2.0);
  double e2 = __poseidon_optimize<double>((void *)damp, enzyme_dup, x, dx, 2.0,
                                          poseidon_tau, 1e-5);
  printf("%d %d %d\n", a0 == a1 && a1 == a2, h0 == h1 && h1 == h2,
         e0 == e1 && e1 == e2);
  printf("%.3f %.3f %.3f\n", a0, h0, e0);

#ifdef ERRORS
  // ERRORS-DAG: call_target_position.cpp:[[@LINE+1]]:{{[0-9]+}}: error: Poseidon: this call of sum(double const*, int) gives its accuracy target twice, each time after poseidon_tau; give it once
  a0 += __poseidon_optimize<double>((void *)sum, poseidon_tau, 1e-4, x, n,
                                    poseidon_tau, 1e-4);
  // ERRORS-DAG: call_target_position.cpp:[[@LINE+1]]:{{[0-9]+}}: error: Poseidon: this call of damp(double const*, double) gives its accuracy target twice, each time after poseidon_tau; give it once
  a0 += __poseidon_optimize<double>((void *)damp, poseidon_tau, 1e-5,
                                    enzyme_const, x, 2.0, poseidon_tau, 1e-5);
  // ERRORS-DAG: call_target_position.cpp:[[@LINE+1]]:{{[0-9]+}}: error: Poseidon: the accuracy target of sum(double const*, int) must be a compile-time floating-point constant (a literal, a macro or a constant expression)
  a0 += __poseidon_optimize<double>((void *)sum, poseidon_tau, x, n);
  // ERRORS-DAG: call_target_position.cpp:[[@LINE+1]]:{{[0-9]+}}: error: Poseidon: poseidon_tau without a value
  a0 += __poseidon_optimize<double>((void *)sum, x, n, poseidon_tau);
  // ERRORS-DAG: call_target_position.cpp:[[@LINE+1]]:{{[0-9]+}}: error: Poseidon: poseidon_tau without a value
  a0 += __poseidon_optimize<double>((void *)damp, enzyme_const, x, 2.0,
                                    poseidon_tau);
  printf("%g\n", a0);
  // ERRORS: 5 errors generated.
#endif
}

// OUT: 1 1 1
// OUT-NEXT: 68.131 0.728 0.188

// PROFILES: _Z3hypdd.fpprofile
// PROFILES-NEXT: _Z3sumPKdi.poseidon.main.0.fpprofile
// PROFILES-NEXT: _Z3sumPKdi.poseidon.main.1.fpprofile
// PROFILES-NEXT: _Z3sumPKdi.poseidon.main.2.fpprofile
// PROFILES-NEXT: _Z4dampPKdd.fpprofile
// PROFILES-NOT: {{.}}

// USE-COUNT-3: [poseidon] site sum(double const*, int) at its call in main: accuracy target 0.0001
// USE: [poseidon] preprocess__Z3sumPKdi.poseidon.main.0: tau=1.000000e-04
// USE: [poseidon] pin: _Z3sumPKdi.poseidon.main.0:P0=All FP64(0%) + FP32(100%)
// USE: [poseidon] preprocess__Z3sumPKdi.poseidon.main.1: tau=1.000000e-04
// USE: [poseidon] pin: _Z3sumPKdi.poseidon.main.1:P0=All FP64(0%) + FP32(100%)
// USE: [poseidon] preprocess__Z3sumPKdi.poseidon.main.2: tau=1.000000e-04
// USE: [poseidon] pin: _Z3sumPKdi.poseidon.main.2:P0=All FP64(0%) + FP32(100%)
// USE: [poseidon] preprocess__Z3hypdd: tau=1.000000e-03
// USE: [poseidon] pin: _Z3hypdd:P0=All FP64(0%) + FP32(100%)
// USE-COUNT-2: [poseidon] _Z3hypdd: same body and target as an earlier site; reusing its solve (preprocess__Z3hypdd)
// USE: [poseidon] preprocess__Z4dampPKdd: tau=1.000000e-05
// USE: [poseidon] pin: _Z4dampPKdd:P0=All FP64(0%) + FP32(100%)
// USE-COUNT-2: [poseidon] _Z4dampPKdd: same body and target as an earlier site; reusing its solve (preprocess__Z4dampPKdd)
