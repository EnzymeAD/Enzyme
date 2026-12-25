// DEFINE: %{use} = %poseidon_clang -O2 -poseidon-profile-use=%t/prof -poseidon-early-prune -poseidon-tau=1e-6 -poseidon-cost-model=%host_cost_model -poseidon-enable-algebraic=0 -poseidon-cache=%t/c -c %s -o /dev/null
// RUN: rm -rf %t && mkdir %t
// RUN: %poseidon_clang -O2 -poseidon-profile-generate -poseidon-cache=%t/c %s -o %t/gen
// RUN: env POSEIDON_PROFILE_DIR=%t/prof %t/gen
// RUN: %{use} 2>&1 | count 0
// RUN: %{use} -DRENAMED 2>&1 | count 0
// RUN: %{use} -DVALUE="z * (y + x[0])" 2>&1 | count 0
// RUN: %{use} -O0 2>&1 | count 0
// RUN: %{use} -g -Rpass-analysis=poseidon -DVALUE="z * (y + x[0])" 2>&1 | FileCheck --check-prefix=RANGES %s
// RUN: %{use} -g -Rpass-analysis=poseidon -O0 2>&1 | FileCheck --check-prefix=RANGES %s
// RUN: not %{use} -DVALUE="(x[0] + z) * y" 2>&1 | FileCheck %s
// RUN: not %{use} -DVALUE="(x[0] + 3.0) * z" 2>&1 | FileCheck %s
// RUN: not %{use} -DVALUE="(x[0] + y) * (x[0] + y)" 2>&1 | FileCheck %s
// RUN: not %{use} -DVALUE="(x[1] + y) * z" 2>&1 | FileCheck %s
// RUN: not %{use} -DVALUE="(out[0] + y) * z" 2>&1 | FileCheck %s

// A profile is refused once an operation takes another operand: an argument, a
// constant, another operation, another element or another array. It holds after
// an edit that leaves the operations and their operands as they were, and at
// another -O level, and a factor then keeps the range it was recorded with.
// RANGES: Poseidon profile of {{.*}}: y in [0.6, 0.6], z in [1.7, 1.7]; 1 executions
// CHECK: Poseidon: the profile of preprocess_f_poseidon_body was recorded against a different canonical form

#include <stdlib.h>

#ifndef VALUE
#define VALUE (x[0] + y) * z
#endif
#ifdef RENAMED
#define y offset
#define z scale
#endif

__attribute__((poseidon_optimize)) void f(const double *x, double y, double z,
                                          double *out, int *calls) {
#ifdef RENAMED
  ++*calls;
#endif
  out[0] = VALUE;
}

int main(void) {
  double *x = (double *)malloc(2 * sizeof(double));
  double *out = (double *)malloc(sizeof(double));
  int calls = 0;
  x[0] = 0.3;
  x[1] = 0.7;
  out[0] = 0.1;
  f(x, 0.6, 1.7, out, &calls);
  return out[0] > 2.0;
}
