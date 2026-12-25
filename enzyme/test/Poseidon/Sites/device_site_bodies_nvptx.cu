// REQUIRES: nvptx-device-profiler
// DEFINE: %{gen} = %clang -x cuda --cuda-device-only --cuda-gpu-arch=%gpu_arch -nocudainc -nocudalib -O2 -S -emit-llvm %loadClangEnzyme -mllvm -poseidon-profile-generate
// RUN: rm -rf %t && mkdir %t
// RUN: %{gen} -mllvm -poseidon-cache=%t/c %s -o - | FileCheck %s

// What the body of a device site may hold: a field with an annotation, past
// which the walk that sizes a pointer's shadow has to look.

template <typename R, typename... T>
__attribute__((device)) R __poseidon_optimize(void *, T...);

struct state {
  double sum;
  __attribute__((annotate("field"))) double parts[2];
};

__attribute__((device, noinline)) void split(const double *x, state *s) {
  s->parts[1] = x[0] * x[1];
  s->sum = x[1] + x[0];
}

__attribute__((global)) void annotated_field(const double *x, state *s) {
  __poseidon_optimize<void>((void *)split, x, s);
}

// CHECK-LABEL: @_Z15annotated_fieldPKdP5state(
// CHECK-DAG: alloca [16 x i8]
// CHECK-DAG: alloca [24 x i8]
