// REQUIRES: cuda-toolkit
// RUN: rm -rf %t && mkdir %t
// RUN: %clang -x cuda --cuda-device-only --cuda-gpu-arch=%gpu_arch -nocudainc -nocudalib -O3 -S -emit-llvm %loadClangEnzyme -mllvm -poseidon-profile-generate -mllvm -poseidon-cache=%t/cache -mllvm -poseidon-print %s -o %t/gen.ll 2> %t/gen.err
// RUN: FileCheck --check-prefix=GEN %s < %t/gen.err
// RUN: FileCheck --check-prefix=PROBES %s < %t/gen.ll

// A call site is everything the call runs: the callee `element` of the called
// function, which the inliner leaves a call, is folded into the site and
// profiled there, also where the call passes scalars alone and needs no
// shadow. A recursive callee is folded once (reported).

#define DEVICE __attribute__((device))

template <typename R, typename... T> DEVICE R __poseidon_optimize(void *, T...);
DEVICE int poseidon_tau;

DEVICE __attribute__((noinline)) void element(const double *x, double *y) {
  double v = x[0];
  y[0] = (v * v + 3.0) * v + 1.0 / (v + 2.0);
}

DEVICE double series(int k, double v) {
  return k <= 0 ? 1.0 : v * series(k - 1, v) / k - series(k - 2, v);
}

DEVICE __attribute__((noinline)) double cube(double v) { return v * v * v; }

DEVICE double scalar(double v) { return cube(v); }

DEVICE void point(const double *x, double *y) { element(x, y); }

DEVICE void deep(int n, const double *x, double *y) {
  y[0] = series(n, x[0]);
}

__attribute__((global)) void k(double *x, int n) {
  double a[1] = {x[0]}, v[1], w[1];
  __poseidon_optimize<void>((void *)point, poseidon_tau, 1e-10, a, v);
  __poseidon_optimize<void>((void *)deep, poseidon_tau, 1e-10, n, a, w);
  x[1] = v[0] + w[0];
  x[2] = __poseidon_optimize<double>((void *)scalar, poseidon_tau, 1e-10, x[0]);
}

// GEN: warning: Poseidon: deep(int, double const*, double*) at call 1 in k(double*, int) calls series(int, double), which the pass cannot fold into the site; the floating-point work it does is neither profiled nor rewritten
// GEN: [poseidon] point(double const*, double*) at call 0 in k(double*, int): 2 shadow object(s), output(s) 1
// GEN-NEXT: [poseidon] deep(int, double const*, double*) at call 1 in k(double*, int): 2 shadow object(s), output(s) 2
// GEN: 1 warning generated when compiling for {{.*}}

// The two products of `cube`, logged as the site of `scalar`.
// PROBES: define {{.*}} @_Z1kPdi(
// PROBES-COUNT-2: call void @__poseidon_device_log_value({{.*}} @poseidon.site.preprocess__Z6scalard to ptr)

// The four operations of `element` (two FMAs log three operands), logged in
// the profiled copy of `point`, which calls `element` no more.
// PROBES: define internal {{.*}} @diffepreprocess__Z5pointPKdPd.poseidon._Z1kPdi.0(
// PROBES-NOT: call {{.*}}@_Z7elementPKdPd(
// PROBES: call void @__poseidon_device_log_value(ptr addrspacecast (ptr addrspace(1) @poseidon.site.preprocess__Z5pointPKdPd.poseidon._Z1kPdi.0 to ptr), i64 0, double %{{[0-9]+}}, i64 3,
// PROBES-NOT: call {{.*}}@_Z7elementPKdPd(
// PROBES: call void @__poseidon_device_log_value(ptr addrspacecast (ptr addrspace(1) @poseidon.site.preprocess__Z5pointPKdPd.poseidon._Z1kPdi.0 to ptr), i64 1, double %{{[0-9]+}}, i64 2,
// PROBES-NOT: call {{.*}}@_Z7elementPKdPd(
// PROBES: call void @__poseidon_device_log_value(ptr addrspacecast (ptr addrspace(1) @poseidon.site.preprocess__Z5pointPKdPd.poseidon._Z1kPdi.0 to ptr), i64 2, double %{{[0-9]+}}, i64 2,
// PROBES-NOT: call {{.*}}@_Z7elementPKdPd(
// PROBES: call void @__poseidon_device_log_value(ptr addrspacecast (ptr addrspace(1) @poseidon.site.preprocess__Z5pointPKdPd.poseidon._Z1kPdi.0 to ptr), i64 3, double %{{[0-9]+}}, i64 3,
// PROBES-NOT: call {{.*}}@_Z7elementPKdPd(
// PROBES-NOT: @poseidon.site.preprocess__Z5pointPKdPd.poseidon._Z1kPdi.0 to ptr), i64 4,
// PROBES: {{^}}}

// One body of `series` in `deep`, with the two calls it makes.
// PROBES: define internal {{.*}} @diffepreprocess__Z4deepiPKdPd.poseidon._Z1kPdi.1(
// PROBES-COUNT-2: call {{.*}} @_Z6seriesid(
// PROBES-NOT: call {{.*}} @_Z6seriesid(
// PROBES: {{^}}}
