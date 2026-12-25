// DEFINE: %{cc} = %poseidon_clangxx -O2 -fno-math-errno -ffp-contract=off -poseidon-cost-model=%host_cost_model
// RUN: rm -rf %t && split-file %s %t
// RUN: %{cc} -poseidon-profile-generate -poseidon-cache=%t/c %t/sums.cpp -o %t/gen
// RUN: env POSEIDON_PROFILE_DIR=%t/prof %t/gen
// RUN: env FAKE_HERBIE_DIR=%t %{cc} -poseidon-profile-use=%t/prof -poseidon-tau=1e-6 -poseidon-herbie-binary=%S/../../Inputs/fake-herbie.sh -poseidon-cache=%t/u -poseidon-print -c %t/sums.cpp -o %t/use.o 2>&1 | FileCheck %s

// `Funcs` converts the square root the three sums share and the one of `c`
// alone. With `c` rewritten it converts the shared one, whether `a` is rewritten
// too or not, and the two prices come from one simplified copy of the function:
// the price that counts `a` still counts its FP64 operations.

// CHECK: precision candidate 'Funcs FP64(0%) + FP32(100%)': initial=1.600000e+01 cand=1.500000e+01
// CHECK-NEXT: precision candidate 'Funcs FP64(0%) + FP32(100%)': initial=3.600000e+01 cand=3.500000e+01

//--- sums.cpp
__attribute__((poseidon_optimize)) void sums(const double *x, double *out,
                                             int n) {
  double a = 0.0, b = 0.0, c = 0.0;
  for (int i = 0; i < n; ++i) {
    if (x[i] == 0.0)
      continue;
    double s = __builtin_sqrt(x[i] + 1.0);
    a += s * s / s * s / s;
    b += s * x[i];
    c += s * __builtin_sqrt(x[i]) / s;
  }
  out[0] = a;
  out[1] = b;
  out[2] = c;
}

int main() {
  double x[64], out[3];
  for (int i = 0; i < 64; ++i)
    x[i] = i % 8 ? 1.0 + i / 64.0 : 0.0;
  sums(x, out, 64);
}

//--- results.json
{"tests": [
  {"bits": 64, "name": "0", "status": "ex-start", "time": 1.0, "start": 0.5, "end": 0.25,
   "output": "(+.f64 v1 (sqrt.f64 (+.f64 v0 #s(literal 1000000001/1000000000 binary64))))",
   "cost-accuracy": [[1.0, 0.5], [0.75, 0.25], []]},
  {"bits": 64, "name": "4", "status": "ex-start", "time": 1.0, "start": 0.5, "end": 0.25,
   "output": "(+.f64 v3 (sqrt.f64 (+.f64 v0 #s(literal 1/1000000000000 binary64))))",
   "cost-accuracy": [[1.0, 0.5], [0.75, 0.25], []]}]}
