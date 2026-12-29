// RUN: rm -rf %t
// RUN: %clang++ -O2 -S -emit-llvm %loadClangEnzyme -mllvm -poseidon-profile-generate -mllvm -poseidon-cache=%t %s -o - | FileCheck --check-prefix=GEN --implicit-check-not=__enzyme %s
// RUN: %clang++ -O2 -S -emit-llvm %loadClangEnzyme -mllvm -poseidon-profile-use=%S/../../Inputs/unrelated_site_profile -mllvm -poseidon-tau=1e-6 -mllvm -poseidon-cache=%t %s -o - 2>&1 | FileCheck --check-prefix=USE %s

// plugin_alone.c in C++, with a site at one call.

template <typename R, typename... T> R __poseidon_optimize(void *, T...);

template <typename T> __attribute__((noinline)) T poly(T x) {
  return (x * x + 1) * x;
}

double caller(double x) {
  return __poseidon_optimize<double>((void *)poly<double>, x);
}

// GEN: call {{.*}}@__poseidon_log_value(
// GEN: call {{.*}}@__poseidon_log_grad(
// USE: warning: Poseidon: no profile at {{.*}}.fpprofile
// USE: define {{.*}}double @_Z6callerd(
