// DEFINE: %{cc} = %poseidon_clangxx -O2 -fno-math-errno -poseidon-cost-model=%host_cost_model
// RUN: rm -rf %t && split-file %s %t
// RUN: %{cc} -poseidon-profile-generate -poseidon-cache=%t/c %t/planck.cpp -o %t/gen
// RUN: env POSEIDON_PROFILE_DIR=%t/prof %t/gen
// RUN: env FAKE_HERBIE_DIR=%t %{cc} -poseidon-profile-use=%t/prof -poseidon-tau=1e-6 -poseidon-herbie-binary=%S/../Inputs/fake-herbie.sh -poseidon-cache=%t/u -poseidon-explain=%t/explain -c %t/planck.cpp -o %t/use.o
// RUN: %poseidon_explain --all %t/explain | FileCheck %s

// The run reaches x = 1e-15, where e^x - 1 is 0 in FP32 and the rewrite divides
// by 0 as well. No uniform sample of [1e-15, 1] comes near it, so a candidate
// is also evaluated at the ends of the profiled ranges.

// CHECK: with Poseidon: {{.*}}applied nothing
// CHECK: rejected algebraic {{.*}} v0 / (v0 + 1e+03 - 1e+03)
// CHECK-NEXT: it returns a non-finite value at an end of a profiled range where the exact result is finite
// CHECK-NEXT: rejected precision {{.*}} All FP64(0%) + FP32(100%)
// CHECK-NEXT: it returns a non-finite value at a sampled input where the exact result is finite

//--- planck.cpp
#include <cmath>

__attribute__((poseidon_optimize)) void planck(const double *x, double *b,
                                               int n) {
  for (int i = 0; i < n; ++i)
    b[i] = x[i] / (std::exp(x[i]) - 1.0);
}

int main() {
  double x[64], b[64];
  for (int i = 0; i < 64; ++i)
    x[i] = i ? i / 63.0 : 1e-15;
  planck(x, b, 64);
}

//--- results.json
{"tests": [
  {"bits": 64, "name": "0", "status": "imp-start", "time": 1.0, "start": 0.5, "end": 0.25,
   "output": "(/.f64 v0 (-.f64 (+.f64 v0 #s(literal 1000 binary64)) #s(literal 1000 binary64)))",
   "cost-accuracy": [[1.0, 0.5], [0.5, 0.25], []]}]}
