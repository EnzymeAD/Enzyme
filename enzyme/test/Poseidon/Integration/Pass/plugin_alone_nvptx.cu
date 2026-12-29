// REQUIRES: nvptx-registered-target
// Without a CUDA toolkit clang takes the PTX version from the command line.
// DEFINE: %{clang} = %clang -x cuda --cuda-device-only --cuda-gpu-arch=sm_90 -Xclang -target-feature -Xclang +ptx78 -nocudainc -nocudalib -O2 -S %loadClangEnzyme %s -o -
// DEFINE: %{use} = -mllvm -poseidon-profile-use=%S/../../Inputs/unrelated_site_profile -mllvm -poseidon-cache=%t
// RUN: rm -rf %t
// RUN: %{clang} %{use} 2>&1 | FileCheck --check-prefixes=SITE,STATEMENT %s
// RUN: %{clang} %{use} -ffp-contract=off | FileCheck --check-prefix=OFF --implicit-check-not=fma.rn %s
// RUN: %{clang} %{use} -ffast-math | FileCheck --check-prefix=FAST %s
// RUN: %{clang} | FileCheck --check-prefix=FAST %s

// plugin_alone.c for a CUDA device: under a profile action, CUDA's default to
// contract across statements becomes contraction within one. A mode the command
// line asks for stays, and so does every compile without a profile action.

#include <poseidon/poseidon.h>

__attribute__((poseidon_optimize)) __attribute__((global)) void
k(double *y, const double *x) {
  double t = x[0] * x[0];
  y[0] = t + 1.0;
  y[1] = x[1] * x[1] + 2.0;
}

// SITE: warning: Poseidon: no profile at {{.*}}/_Z1kPdPKd.fpprofile
// STATEMENT-LABEL: .entry _Z1kPdPKd(
// STATEMENT: mul.rn.f64
// STATEMENT: add.rn.f64 {{.*}}, 0d3FF0000000000000;
// STATEMENT: fma.rn.f64 {{.*}}, 0d4000000000000000;
// OFF-LABEL: .entry _Z1kPdPKd(
// FAST-LABEL: .entry _Z1kPdPKd(
// FAST: fma.rn.f64 {{.*}}, 0d3FF0000000000000;
// FAST: fma.rn.f64 {{.*}}, 0d4000000000000000;
