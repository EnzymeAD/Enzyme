// DEFINE: %{gpu} = %opt %newLoadEnzyme -passes="poseidon,poseidon-finalize" %S/../../../Inputs/expansion_two_components/ds_fms.ll \
// DEFINE:   -poseidon-profile-use=%S/../../../Inputs/expansion_two_components -poseidon-enable-algebraic=false \
// DEFINE:   -poseidon-precision-tier-step=100 -poseidon-precision-three-tier=false -poseidon-cost-budget=-1e-9 -poseidon-early-prune -poseidon-print -S 2>&1
// RUN: rm -rf %t && split-file %s %t
// RUN: cat %host_cost_model %t/rows.csv > %t/host.csv
// RUN: cat %cost_models/cm_sm_120_synthetic.csv %t/rows.csv > %t/gpu.csv

// The conversions in integer and FP32 arithmetic against the instructions they
// replace: the same bits, but for the payload of a NaN, on a million values
// that FP32 rounds to zero, below its normal range, in it or to an infinity. A
// zero keeps its sign, and the low component of a split may be off by one in
// the last place below the normal range.
// RUN: sed 's/@f64_/@int_/' %t/conversions.ll > %t/int.ll
// RUN: env POSEIDON_COST_MODEL=%t/host.csv %opt %newLoadEnzyme -load-pass-plugin=%poseidon_test_programs/poseidon-test-expansion-match%shlibext -passes="lower-conversions" -S %t/int.ll -o %t/lowered.ll
// RUN: FileCheck --check-prefix=IR --implicit-check-not='fptrunc double' --implicit-check-not='fpext float' %s < %t/lowered.ll
// RUN: %clang++ -std=c++17 -O2 -ffp-contract=off %t/harness.cpp -x ir %t/conversions.ll %t/lowered.ll -o %t/run
// RUN: %t/run | FileCheck --check-prefix=OUT %s

// IR: define {{.*}} @int_split(
// IR: call { float, float } @__poseidon_pair_split_integer(double
// IR-NOT: call
// IR: ret void
// IR: define {{.*}} @int_join(
// The operands of the addition are swapped, as Reassociate may leave them.
// IR: call double @__poseidon_pair_join_integer(float %hi, float %lo)

// OUT: narrow 0, widen 0, split 0, join 0 differ
// OUT-NEXT: 0x0p+0: 0x0p+0 0x0p+0 (0x0p+0, 0x0p+0) 0x0p+0
// OUT-NEXT: -0x0p+0: -0x0p+0 -0x0p+0 (-0x0p+0, 0x0p+0) -0x0p+0

// A two-component candidate is cheaper with these rows, and its boundary leaves
// the FP64 unit.
// RUN: %{gpu} -poseidon-cost-model=%cost_models/cm_sm_120_synthetic.csv -poseidon-cache=%t/fp64 | FileCheck --check-prefixes=SITE,UNIT %s
// RUN: %{gpu} -poseidon-cost-model=%t/gpu.csv -poseidon-cache=%t/integer | FileCheck --check-prefixes=SITE,INTEGER %s

// SITE: precision candidate 'All FP64(0%) + Expansion2(100%)': initial=2.564000e+03
// UNIT-SAME: cand=2.130000e+03
// INTEGER-SAME: cand=8.500000e+01
// SITE-LABEL: define {{.*}} @preprocess_fms_body(
// UNIT: fptrunc double
// INTEGER-NOT: {{fptrunc double|fpext float|(fadd|fsub) double}}
// INTEGER: ret void

//--- rows.csv
fpext_float_to_double_integer,float,0.5
fptrunc_double_to_float_integer,double,0.5
pair_split_integer,double,1
pair_join_integer,float,1
//--- conversions.ll
define float @f64_narrow(double %v) {
  %r = fptrunc double %v to float
  ret float %r
}

define double @f64_widen(float %v) {
  %r = fpext float %v to double
  ret double %r
}

define void @f64_split(double %v, ptr %p) {
  %hi = fptrunc double %v to float
  %back = fpext float %hi to double
  %rest = fsub double %v, %back
  %lo = fptrunc double %rest to float
  store float %hi, ptr %p
  %p.lo = getelementptr float, ptr %p, i64 1
  store float %lo, ptr %p.lo
  ret void
}

define double @f64_join(float %hi, float %lo) {
  %wide.hi = fpext float %hi to double, !poseidon.pair.high !0
  %wide.lo = fpext float %lo to double
  %r = fadd double %wide.lo, %wide.hi, !poseidon.pair.join !0
  ret double %r
}

!0 = !{}
//--- harness.cpp
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>

struct Pair {
  float High, Low;
};
extern "C" {
float f64_narrow(double);
float int_narrow(double);
double f64_widen(float);
double int_widen(float);
void f64_split(double, Pair *);
void int_split(double, Pair *);
double f64_join(float, float);
double int_join(float, float);
}

static bool same(double A, double B) {
  return std::isnan(A) ? std::isnan(B) : !memcmp(&A, &B, sizeof(A));
}

static long Narrow, Widen, Split, Join;

static void check(double V) {
  const float N = f64_narrow(V);
  Narrow += !same(N, int_narrow(V));
  Widen += !same(f64_widen(N), int_widen(N));
  // The rest of a value FP32 does not hold is a NaN.
  Pair P, Q;
  f64_split(V, &P);
  int_split(V, &Q);
  if (std::isinf(P.High))
    P.Low = NAN;
  const bool Near = std::fabs(P.Low) < FLT_MIN
                        ? std::fabs(P.Low - Q.Low) <= 0x1p-149f
                        : same(P.Low, Q.Low);
  Split += !same(P.High, Q.High) || !Near;
  // Also from a power of two, where a sum below it has a smaller spacing.
  const float Power =
      std::isfinite(N) && N ? std::ldexp(1.0f, std::ilogb(N)) : N;
  if (std::fabs(N) < FLT_MIN)
    P.Low = std::copysign(0.0f, N);
  Join += !same(f64_join(P.High, P.Low), int_join(P.High, P.Low)) ||
          !same(f64_join(Power, P.Low / 2), int_join(Power, P.Low / 2));
}

int main() {
  // Ties to even both ways, a rounding up to a power of two, and the bounds.
  for (double V : {0x1p-150, 0x1.8p-149, 0x1.4p-148, 0x1.ffffffp-127, 0x1p-127,
                   1.0, 0x1.000001p0, 0x1.000003p0, 0x1.ffffffp0,
                   0x1p-126, double(FLT_MAX), 0x1.fffffefffffffp127,
                   0x1.ffffffp127, 1e300, double(INFINITY), double(NAN)}) {
    check(V);
    check(-V);
  }
  uint64_t State = 1;
  for (int I = 0; I < 1000000; ++I) {
    State = State * 6364136223846793005ull + 1442695040888963407ull;
    const double Mantissa = 1.0 + double(State >> 12) * 0x1p-52;
    check(std::ldexp(I % 2 ? Mantissa : -Mantissa, I % 288 - 158));
  }
  printf("narrow %ld, widen %ld, split %ld, join %ld differ\n", Narrow, Widen,
         Split, Join);
  for (double V : {0.0, -0.0}) {
    Pair P;
    int_split(V, &P);
    printf("%a: %a %a (%a, %a) %a\n", V, int_narrow(V), int_widen(V), P.High,
           P.Low, int_join(P.High, P.Low));
  }
}
