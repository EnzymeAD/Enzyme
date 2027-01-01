// RUN: rm -rf %t && mkdir %t
// RUN: %clang -x c++ -std=c++17 -O1 -S -emit-llvm %s -o %t/plain.ll
// RUN: FileCheck --check-prefix=PLAIN %s < %t/plain.ll
// RUN: %clang -x c++ -std=c++17 -O1 -S -emit-llvm %loadClangEnzyme -mllvm -poseidon-profile-use=%S/../../Inputs/unrelated_site_profile -mllvm -poseidon-print %s -o /dev/null 2>&1 | FileCheck %s
// RUN: not %clang -x c++ -std=c++17 -O1 -S -emit-llvm %loadClangEnzyme -mllvm -poseidon-profile-use=%S/../../Inputs/unrelated_site_profile -DBAD=0 %s -o /dev/null 2>&1 | FileCheck --check-prefix=ZERO %s
// RUN: not %clang -x c++ -std=c++17 -O1 -S -emit-llvm %loadClangEnzyme -mllvm -poseidon-profile-use=%S/../../Inputs/unrelated_site_profile "-DBAD=-1e-7" %s -o /dev/null 2>&1 | FileCheck --check-prefix=NEG %s
// RUN: not %clang -x c++ -std=c++17 -O1 -S -emit-llvm %loadClangEnzyme -mllvm -poseidon-profile-use=%S/../../Inputs/unrelated_site_profile "-DBAD=__builtin_inf()" %s -o /dev/null 2>&1 | FileCheck --check-prefix=INF %s
// RUN: not %clang -x c++ -std=c++17 -O1 -S -emit-llvm %loadClangEnzyme -mllvm -poseidon-profile-use=%S/../../Inputs/unrelated_site_profile -DTWO %s -o /dev/null 2>&1 | FileCheck --check-prefix=TWO %s
// RUN: not %clang -x c++ -std=c++17 -O1 -S -emit-llvm %loadClangEnzyme -mllvm -poseidon-profile-use=%S/../../Inputs/unrelated_site_profile -DDEPENDENT %s -o /dev/null 2>&1 | FileCheck --check-prefix=DEPENDENT %s
// RUN: not %clang -x c++ -std=c++17 -fsyntax-only %loadClangEnzyme -DSCOPED %s 2>&1 | FileCheck --check-prefix=SCOPED %s
// From LLVM 22 an sm_120 compile needs the PTX version of a CUDA installation.
// RUN: %if cuda-toolkit %{ %clang -x cuda --cuda-device-only --cuda-gpu-arch=%gpu_arch -nocudainc -nocudalib -O1 -S -emit-llvm %loadClangEnzyme -mllvm -poseidon-profile-use=%S/../../Inputs/unrelated_site_profile -mllvm -poseidon-print %s -o %t/k.ll 2>&1 | FileCheck --check-prefix=CUDA %s %}

// poseidon_optimize(t) takes a literal, a macro or a constant expression, which
// may depend on a template parameter; a target that is not a positive finite
// number is an error at the attribute or, for one a template computes, one
// naming the function, as are other annotation arguments. Without the plugin
// the source compiles. The same on a kernel, in the device compilation of a
// CUDA source (CUDA).

#define MY_TOL 1e-7
constexpr double kTol = 2.5e-9;

__attribute__((poseidon_optimize(1e-6))) double lit(const double *x) { return x[0] * x[0] + x[1]; }
__attribute__((poseidon_optimize(MY_TOL))) double mac(const double *x) { return x[0] * x[1] + x[0]; }
__attribute__((poseidon_optimize(kTol))) double cexpr(const double *x) { return x[1] * x[1] - x[0]; }
__attribute__((poseidon_optimize)) double bare(const double *x) { return x[1] * x[0] - x[1]; }

struct Body {
  __attribute__((poseidon_optimize(kTol * 2))) double member(const double *x);
};
double Body::member(const double *x) { return x[0] * x[0] - x[1]; }

template <typename T> __attribute__((poseidon_optimize(4e-4))) T tmpl(const T *x) { return x[0] * x[1] - x[0]; }
template float tmpl<float>(const float *);

template <typename T> constexpr double kTolOf = sizeof(T) == 4 ? 3e-4 : 0.0;
template <typename T> __attribute__((poseidon_optimize(kTolOf<T>))) T dep(const T *x) { return x[1] * x[1] + x[0]; }
template float dep<float>(const float *);
#ifdef DEPENDENT
template double dep<double>(const double *);
#endif

[[poseidon::optimize]] double cxx(const double *x) { return x[1] * x[1] * x[0]; }
[[poseidon_optimize(kTol)]] double cxxTarget(const double *x) { return x[0] * x[0] * x[1]; }

#ifdef __CUDA__
__attribute__((poseidon_optimize(1e-6))) __attribute__((global)) void lit(double *x) { x[0] = x[0] * x[0] + x[1]; }
__attribute__((poseidon_optimize(MY_TOL))) __attribute__((global)) void mac(double *x) { x[0] = x[0] * x[1] + x[1]; }
#endif
#ifdef BAD
__attribute__((poseidon_optimize(BAD))) double bad(const double *x) { return x[0] * x[0]; }
#endif
#ifdef SCOPED
[[poseidon::optimize(1e-6)]] double scoped(const double *x) { return x[0] * x[0]; }
#endif
#ifdef TWO
__attribute__((annotate("poseidon_optimize", 1e-7, 2.0))) double two(const double *x) { return x[0] * x[0]; }
#endif

// PLAIN-NOT: @llvm.global.annotations
// PLAIN: define {{.*}}double @_Z3litPKd(

// CHECK: [poseidon] site lit(double const*): accuracy target 1e-06
// CHECK: [poseidon] site mac(double const*): accuracy target 1e-07
// CHECK: [poseidon] site cexpr(double const*): accuracy target 2.5e-09
// CHECK-NOT: site bare(double const*): accuracy target
// CHECK: [poseidon] site Body::member(double const*): accuracy target 5e-09
// CHECK: [poseidon] site float tmpl<float>(float const*): accuracy target 0.0004
// CHECK: [poseidon] site float dep<float>(float const*): accuracy target 0.0003
// CHECK-NOT: site cxx(double const*): accuracy target
// CHECK: [poseidon] site cxxTarget(double const*): accuracy target 2.5e-09
// CHECK: warning: Poseidon: no profile at {{.*}}/_Z3cxxPKd.fpprofile:

// CUDA: [poseidon] site lit(double*): accuracy target 1e-06
// CUDA: [poseidon] site mac(double*): accuracy target 1e-07

// ZERO: target.cpp:[[@LINE-26]]:16: error: 'poseidon_optimize' attribute requires a positive finite accuracy target
// NEG: target.cpp:[[@LINE-27]]:16: error: 'poseidon_optimize' attribute requires a positive finite accuracy target
// INF: target.cpp:[[@LINE-28]]:16: error: 'poseidon_optimize' attribute requires a positive finite accuracy target
// DEPENDENT: error: {{.*}}Poseidon: double dep<double>(double const*) carries the accuracy target 0, which is not a positive finite number
// SCOPED: target.cpp:[[@LINE-27]]:3: error: 'poseidon::optimize' attribute takes no accuracy target; use 'poseidon_optimize'
// TWO: error: {{.*}}Poseidon: two(double const*) carries a Poseidon annotation whose arguments are not one accuracy target
