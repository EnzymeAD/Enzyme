// RUN: rm -rf %t
// RUN: %clang -O2 -S -emit-llvm %loadClangEnzyme -mllvm -poseidon-profile-generate -mllvm -poseidon-cache=%t %s -o - | FileCheck --check-prefix=GEN --implicit-check-not=__enzyme %s
// RUN: %clang -O2 -S -emit-llvm %loadClangEnzyme -mllvm -poseidon-profile-use=%S/../../Inputs/unrelated_site_profile -mllvm -poseidon-tau=1e-6 -mllvm -poseidon-cache=%t %s -o - 2>&1 | FileCheck --check-prefix=USE %s

// Enzyme's clang plugin and a Poseidon flag are all a C compile takes: the
// header comes with the plugin.

#include <poseidon/poseidon.h>

__attribute__((poseidon_optimize)) double poly(double x) {
  return (x * x + 1.0) * x;
}

// GEN: call {{.*}}@__poseidon_log_value(
// GEN: call {{.*}}@__poseidon_log_grad(
// USE: warning: Poseidon: no profile at {{.*}}/poly.fpprofile
// USE: define {{.*}}double @poly(
