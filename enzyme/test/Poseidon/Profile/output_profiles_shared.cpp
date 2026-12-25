// RUN: rm -rf %t && mkdir %t
// RUN: %poseidon_clangxx -O2 -poseidon-profile-generate -poseidon-cache=%t/c %s -o %t/gen
// RUN: env POSEIDON_PROFILE_DIR=%t/prof %t/gen
// RUN: ls %t/prof | count 3
// RUN: grep -l Outputs %t/prof/* | FileCheck %s
// RUN: not env POSEIDON_PROFILE_DIR=%t/prof POSEIDON_PROFILE_OUTPUT=0 %t/gen 2>&1 | FileCheck --check-prefix=SHARED %s

// A run cannot seed one output of a call alone when the program passes the
// shadows, so the profile does not announce several outputs, or when another
// output lies in the same object, which stops the run.

#define TWO_OUTPUTS(name)                                                      \
  __attribute__((noinline)) void name(const double *x, double *a, double *b) { \
    *a = 1e6 * (*x + 2.0);                                                     \
    *b = 1e-6 / (*x + 3.0);                                                    \
  }
TWO_OUTPUTS(apart)
TWO_OUTPUTS(together)
TWO_OUTPUTS(given)

template <typename R, typename... T> R __poseidon_optimize(void *, T...);
int enzyme_const, enzyme_dup;

int main(int argc, char **) {
  double x = argc, a, b, da = 1.0, db = 1.0;
  __poseidon_optimize<void>((void *)apart, &x, &a, &b);
  double sum = a + b;
  struct {
    double a, b;
  } s;
  __poseidon_optimize<void>((void *)together, &x, &s.a, &s.b);
  sum += s.a + s.b;
  __poseidon_optimize<void>((void *)given, enzyme_const, &x, enzyme_dup, &a,
                            &da, enzyme_dup, &b, &db);
  return !(sum + a + b > 0.0);
}

// CHECK: _Z5apartPKdPdS1_
// CHECK-NEXT: _Z8togetherPKdPdS1_
// SHARED: together(double const*, double*, double*) at call 1 in main writes two of its outputs into the allocation at {{.*}}. Allocate the two outputs separately.
