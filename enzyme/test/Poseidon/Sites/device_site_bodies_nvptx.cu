// REQUIRES: nvptx-device-profiler
// DEFINE: %{gen} = %clang -x cuda --cuda-device-only --cuda-gpu-arch=%gpu_arch -nocudainc -nocudalib -O2 -S -emit-llvm %loadClangEnzyme -mllvm -poseidon-profile-generate
// RUN: rm -rf %t && mkdir %t
// RUN: %{gen} -mllvm -poseidon-cache=%t/c %s -o - | FileCheck %s

// What the body of a device site may hold: a field with an annotation, past
// which the walk that sizes a pointer's shadow has to look, and functions of
// the device library that are no operations of the site.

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

extern "C" __attribute__((device)) int __nv_min(int a, int b) {
  return a < b ? a : b;
}
extern "C" __attribute__((device)) double __nv_rsqrt(double x) {
  return 1.0 / __builtin_sqrt(x);
}

__attribute__((poseidon_optimize)) __attribute__((global)) void
library(double *y, const double *x, int n) {
  int i = __nv_min(__nvvm_read_ptx_sreg_tid_x(), n);
  y[i] = __nv_rsqrt(x[i]) * x[i];
}

// CHECK-LABEL: @_Z15annotated_fieldPKdP5state(
// CHECK-DAG: alloca [16 x i8]
// CHECK-DAG: alloca [24 x i8]

// CHECK-LABEL: @_Z7libraryPdPKdi(
// CHECK: call void @__poseidon_device_log_value(ptr {{.*}}, i64 0, double {{%.+}}, i64 2,
// CHECK-NOT: call void @__poseidon_device_log_value(
// CHECK: {{^}}}
