// RUN: rm -rf %t && mkdir %t
// RUN: %poseidon_clangxx -std=c++20 -O2 -DA=1e-6 -DB=1e-9 -poseidon-profile-generate -poseidon-cache=%t/cg %s -o %t/gen
// RUN: env POSEIDON_PROFILE_DIR=%t/prof %t/gen
// RUN: ls %t/prof | FileCheck --check-prefix=PROFILES %s
// RUN: %poseidon_clangxx -std=c++20 -O2 -DA=1e-9 -DB=1e-6 -poseidon-profile-use=%t/prof -poseidon-early-prune -poseidon-tau=1e-3 -poseidon-cost-model=%host_cost_model -poseidon-enable-algebraic=0 -poseidon-cache=%t/c -poseidon-print %s -o %t/use 2>&1 | FileCheck --check-prefix=USE --implicit-check-not='did not contain' %s

// A target the caller takes as a template argument is left out of the name of
// the call's copy, wherever the call gives it, so a compile with other targets
// finds its profile.

#include <cstdio>

int poseidon_tau;
template <typename R, typename... T> R __poseidon_optimize(void *, T...);

void pressure(const double *d, double *p) {
  double J = (1 + d[0]) * (1 + d[3]) - d[1] * d[2];
  *p = -J * (J - 1);
}

template <auto t> void viaFirst(const double *d, double *p) {
  __poseidon_optimize<void>((void *)pressure, poseidon_tau, t, d, p);
}

template <auto t> void viaLast(const double *d, double *p) {
  __poseidon_optimize<void>((void *)pressure, d, p, poseidon_tau, t);
}

int main() {
  double d[4] = {1e-3, 2e-4, -3e-4, 5e-4}, p[4];
  viaFirst<A>(d, p);
  viaFirst<B>(d, p + 1);
  viaLast<A>(d, p + 2);
  viaLast<B>(d, p + 3);
  printf("%g %g %g %g\n", p[0], p[1], p[2], p[3]);
}

// PROFILES: _Z8pressurePKdPd.poseidon._Z7viaLastITnDaL_Z3tauEEvPKdPd.0.fpprofile
// PROFILES-NEXT: _Z8pressurePKdPd.poseidon._Z7viaLastITnDaL_Z3tauEEvPKdPd.1.fpprofile
// PROFILES-NEXT: _Z8pressurePKdPd.poseidon._Z8viaFirstITnDaL_Z3tauEEvPKdPd.0.fpprofile
// PROFILES-NEXT: _Z8pressurePKdPd.poseidon._Z8viaFirstITnDaL_Z3tauEEvPKdPd.1.fpprofile

// USE-DAG: preprocess__Z8pressurePKdPd.poseidon._Z8viaFirstITnDaL_Z3tauEEvPKdPd.0: the site's own accuracy target 1.000000e-09 overrides
// USE-DAG: preprocess__Z8pressurePKdPd.poseidon._Z8viaFirstITnDaL_Z3tauEEvPKdPd.1: the site's own accuracy target 1.000000e-06 overrides
// USE-DAG: preprocess__Z8pressurePKdPd.poseidon._Z7viaLastITnDaL_Z3tauEEvPKdPd.0: the site's own accuracy target 1.000000e-09 overrides
// USE-DAG: preprocess__Z8pressurePKdPd.poseidon._Z7viaLastITnDaL_Z3tauEEvPKdPd.1: the site's own accuracy target 1.000000e-06 overrides
