// DEFINE: %{dot} = %poseidon_clangxx -O2 -g -poseidon-profile-use=%t/prof -poseidon-tau=5e-11 \
// DEFINE:   -poseidon-enable-algebraic=0 -poseidon-cost-model=%host_cost_model -poseidon-cache=%t/dc \
// DEFINE:   -poseidon-print -DTAU=5e-11 %s
// RUN: rm -rf %t && mkdir %t
// RUN: %poseidon_clangxx -O2 -g -poseidon-profile-generate -poseidon-cache=%t/dc %s -o %t/gen
// RUN: env POSEIDON_PROFILE_DIR=%t/prof %t/gen
// RUN: FileCheck --check-prefix=PROF %s < %t/prof/_Z3dotPKdS0_Pdii.fpprofile
// RUN: %{dot} -o %t/opt 2>&1 | FileCheck --check-prefix=SOLVE %s
// RUN: %t/opt | FileCheck --check-prefix=ERR %s
// RUN: %{dot} -poseidon-error-sum=squares -poseidon-explain=%t/dot-squares -o %t/opt-squares 2>&1 | FileCheck --check-prefix=DOT-SQUARES %s
// RUN: FileCheck --check-prefix=DOT-SQUARES-JSON %s < %t/dot-squares/_Z3dotPKdS0_Pdii.explain.json
// RUN: %t/opt-squares | FileCheck --check-prefix=ERR %s
// RUN: %{dot} -poseidon-error-sum=absolute -poseidon-explain=%t/dot-absolute -o %t/opt-absolute 2>&1 | FileCheck --check-prefix=DOT-ABSOLUTE %s
// RUN: FileCheck --check-prefix=DOT-ABSOLUTE-JSON %s < %t/dot-absolute/_Z3dotPKdS0_Pdii.explain.json
// RUN: %t/opt-absolute | FileCheck --check-prefix=ERR-ABSOLUTE %s

// Each output is a 64-term dot product plus a product p of four inputs.
// Narrowing p's multiplies (FP64 30% + FP32 70%) rounds one value per output,
// the dot product 64 independent partial sums. A profile with the squared sums
// sums squared errors, and the narrowing, which measures 4.4e-10, is refused at
// 5e-11.

#include <cmath>
#include <cstdio>

constexpr int n = 512, k = 64;

__attribute__((poseidon_optimize)) void dot(const double *x, const double *w,
                                            double *y, int n, int k) {
  for (int i = 0; i < n; ++i) {
    double acc = 0.0;
#pragma clang loop unroll(disable) vectorize(disable)
    for (int j = 0; j < k; ++j)
      acc += w[j] * x[i * k + j];
    double p = x[i * k] * x[i * k + 1] * x[i * k + 2] * x[i * k + 3];
    y[i] = acc + p * w[0];
  }
}

__attribute__((noinline)) void reference(const double *x, const double *w,
                                         double *y, int n, int k) {
  for (int i = 0; i < n; ++i) {
    double acc = 0.0;
#pragma clang loop unroll(disable) vectorize(disable)
    for (int j = 0; j < k; ++j)
      acc += w[j] * x[i * k + j];
    double p = x[i * k] * x[i * k + 1] * x[i * k + 2] * x[i * k + 3];
    y[i] = acc + p * w[0];
  }
}

static double x[n * k], w[k], y[n], r[n];

int main() {
  unsigned s = 12345;
  auto next = [&s] {
    s = s * 1103515245u + 12345u;
    return 0.5 + 0.5 * ((s >> 8) & 0xffffff) / 16777216.0;
  };
  for (double &v : x)
    v = next();
  for (double &v : w)
    v = next();
  dot(x, w, y, n, k);
  reference(x, w, r, n, k);
#ifdef TAU
  double num = 0.0, den = 0.0;
  for (int i = 0; i < n; ++i) {
    num += (y[i] - r[i]) * (y[i] - r[i]);
    den += r[i] * r[i];
  }
  double rel = std::sqrt(num / den);
  printf("relative error %.2e %s the target\n", rel,
         rel <= TAU ? "within" : "ABOVE");
#endif
}

// PROF: {{^}}0{{$}}
// PROF: SumSqGrad = 1.0434558885{{[0-9]+}}e+02
// PROF-NEXT: SumSqSens = 3.6372672733{{[0-9]+}}e+01
// PROF-NEXT: SumSqSensSubnormal = 0.00000000000000000e+00
// PROF-NEXT: Exec = 512
// PROF: {{^}}4{{$}}
// PROF: SumSqGrad = 3.5990405341{{[0-9]+}}e+04
// PROF-NEXT: SumSqSens = 1.5421053491{{[0-9]+}}e+07
// PROF-NEXT: SumSqSensSubnormal = 0.00000000000000000e+00
// PROF-NEXT: Exec = 32768
// PROF-NOT: {{^}}5{{$}}
// SOLVE: Initial AccuracyCost: 5.545200e-29
// SOLVE: {{^}}---------------------------{{$}}
// SOLVE-NEXT: 1.412603e-09		-3.072000e+03		All FP64(0%) + FP32(100%)
// SOLVE-NEXT: 1.516270e-13		-2.048000e+03		All FP64(30%) + FP32(70%)
// SOLVE-NOT: Applying solution
// SOLVE: [poseidon] preprocess__Z3dotPKdS0_Pdii_poseidon_body: tau=5.000000e-11 S=1.612859e+07 A0=5.545200e-29 selected cost=0.000000e+00 accCost=0.000000e+00 rel=1.854217e-18
// SOLVE-NEXT: [poseidon] preprocess__Z3dotPKdS0_Pdii_poseidon_body: memory traffic not priced, the cost model has no stream rows; the arithmetic decides
// SOLVE-NEXT: [poseidon] pin: {{$}}
// SOLVE-NOT: Applying solution
// SOLVE: [poseidon] no rewrite applied for preprocess__Z3dotPKdS0_Pdii_poseidon_body; calling original body _Z3dotPKdS0_Pdii_poseidon_body (bit-transparent no-op)
// ERR: {{^}}relative error 0.00e+00 within the target{{$}}
// DOT-SQUARES-NOT: Solving the DP
// DOT-SQUARES: [poseidon] Cache entry for preprocess__Z3dotPKdS0_Pdii_poseidon_body found. Loaded DP tables from cache.
// DOT-SQUARES: [poseidon] preprocess__Z3dotPKdS0_Pdii_poseidon_body: tau=5.000000e-11 S=1.612859e+07 A0=5.545200e-29 selected cost=0.000000e+00 accCost=0.000000e+00 rel=1.854217e-18
// DOT-SQUARES-NOT: Applying solution
// DOT-SQUARES: [poseidon] pin: {{$}}
// DOT-SQUARES-JSON: "target": {
// DOT-SQUARES-JSON-NEXT: "cost_model": "{{.*}}/cm_cpu_host.csv",
// DOT-SQUARES-JSON-NEXT: "error_sum": "squares",
// DOT-SQUARES-JSON-NEXT: "from_cache": true,
// DOT-ABSOLUTE: Initial AccuracyCost: 7.162260e-15
// DOT-ABSOLUTE: {{^}}---------------------------{{$}}
// DOT-ABSOLUTE-NEXT: 6.773624e-04		-3.072000e+03		All FP64(0%) + FP32(100%)
// DOT-ABSOLUTE-NEXT: 6.395481e-06		-2.048000e+03		All FP64(30%) + FP32(70%)
// DOT-ABSOLUTE: [poseidon] Solving the DP for preprocess__Z3dotPKdS0_Pdii_poseidon_body.
// DOT-ABSOLUTE: [poseidon] preprocess__Z3dotPKdS0_Pdii_poseidon_body: tau=5.000000e-11 S=6.124344e+05 A0=7.162260e-15 selected cost=-1.470588e-02 accCost=6.395481e-06 rel=1.044272e-11
// DOT-ABSOLUTE: [poseidon] Applying solution for precision change All FP64(30%) + FP32(70%) (#1)
// DOT-ABSOLUTE-NEXT: [poseidon] pin: _Z3dotPKdS0_Pdii:P0=All FP64(30%) + FP32(70%){{$}}
// DOT-ABSOLUTE-JSON: "target": {
// DOT-ABSOLUTE-JSON-NEXT: "cost_model": "{{.*}}/cm_cpu_host.csv",
// DOT-ABSOLUTE-JSON-NEXT: "error_sum": "absolute",
// DOT-ABSOLUTE-JSON-NEXT: "selector": "dp",
// ERR-ABSOLUTE: {{^}}relative error 4.42e-10 ABOVE the target{{$}}
