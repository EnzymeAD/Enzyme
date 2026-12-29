// REQUIRES: cuda-toolkit
// From LLVM 22 an sm_120 compile needs the PTX version of a CUDA installation.
// RUN: rm -rf %t && mkdir %t
// RUN: %clang -x cuda -std=c++20 --cuda-device-only --cuda-gpu-arch=%gpu_arch -nocudainc -nocudalib -O1 -S -emit-llvm -I%poseidon_profile_inc %loadClangEnzyme -mllvm -poseidon-profile-use=%S/../../Inputs/unrelated_site_profile -DA=1e-6 -DB=1e-9 -DCA=4517329193108106637 -DCB=4472406533629990549 %s -o /dev/null 2>&1 | FileCheck %s
// RUN: %clang -x cuda -std=c++20 --cuda-device-only --cuda-gpu-arch=%gpu_arch -nocudainc -nocudalib -O1 -S -emit-llvm -I%poseidon_profile_inc %loadClangEnzyme -mllvm -poseidon-profile-use=%S/../../Inputs/unrelated_site_profile -DA=1e-12 -DB=1e-3 -DCA=4427486594234968593 -DCB=4562254508917369340 %s -o /dev/null 2>&1 | FileCheck %s

// The profile of a call does not depend on a target its caller takes as a
// template argument (a value, inside a type, or a double's bits CA/CB in an
// integer): both compiles, with other targets A and B, look for the same
// profiles. An integer argument whose digits contain a target's is no target.

__attribute__((device)) int poseidon_tau;
template <typename R, typename... T>
__attribute__((device)) R __poseidon_optimize(void *, T...);

#define CAT(a, b) CAT_(a, b)
#define CAT_(a, b) a##b

template <auto t> struct Tolerance {
  static constexpr double value = t;
};

template <unsigned long code> struct Code {
  static constexpr double value = __builtin_bit_cast(double, code);
};

__attribute__((device)) double sq(const double *x) { return x[0] * x[0] + 1.0; }

template <auto t, int n> __attribute__((device)) double scaled(double x) {
  return n * __poseidon_optimize<double>((void *)sq, poseidon_tau, t, &x);
}

template <typename tag> __attribute__((device)) double tagged(double x) {
  return __poseidon_optimize<double>((void *)sq, poseidon_tau, tag::value, &x);
}

template <unsigned long code, int n>
__attribute__((device)) double coded(double x) {
  return n * __poseidon_optimize<double>((void *)sq, poseidon_tau,
                                         Code<code>::value, &x);
}

template <unsigned long long code>
__attribute__((device)) double wide(double x) {
  return __poseidon_optimize<double>((void *)sq, poseidon_tau,
                                     Code<code>::value, &x);
}

template <unsigned long code, unsigned long other>
__attribute__((device)) double pair(double x) {
  return __poseidon_optimize<double>((void *)sq, poseidon_tau,
                                     Code<code>::value, &x);
}

__attribute__((global)) void k(double *x) {
  x[0] = scaled<A, 1>(x[0]);
  x[1] = scaled<A, 2>(x[1]);
  x[2] = scaled<B, 2>(x[2]);
  x[3] = tagged<Tolerance<A>>(x[3]);
  x[4] = scaled<(float)A, 3>(x[4]);
  x[5] = coded<CA, 1>(x[5]);
  x[6] = coded<CA, 2>(x[6]);
  x[7] = coded<CB, 2>(x[7]);
  x[8] = tagged<Code<CA>>(x[8]);
  x[9] = wide<CA>(x[9]);
  x[10] = pair<CA, CAT(CAT(1, CA), ul)>(x[10]);
}

// CHECK-DAG: warning: Poseidon: no profile at {{.*}}/_Z2sqPKd.poseidon._Z6scaledITnDaL_Z3tauELi1EEdd.0.fpprofile:
// CHECK-DAG: warning: Poseidon: no profile at {{.*}}/_Z2sqPKd.poseidon._Z6scaledITnDaL_Z3tauELi2EEdd.0.fpprofile:
// CHECK-DAG: warning: Poseidon: no profile at {{.*}}/_Z2sqPKd.poseidon._Z6scaledITnDaL_Z3tauELi2EEdd.1.fpprofile:
// CHECK-DAG: warning: Poseidon: no profile at {{.*}}/_Z2sqPKd.poseidon._Z6taggedI9ToleranceIL_Z3tauEEEdd.0.fpprofile:
// CHECK-DAG: warning: Poseidon: no profile at {{.*}}/_Z2sqPKd.poseidon._Z6scaledITnDaL_Z3tauELi3EEdd.0.fpprofile:
// CHECK-DAG: warning: Poseidon: no profile at {{.*}}/_Z2sqPKd.poseidon._Z5codedIL_Z3tauELi1EEdd.0.fpprofile:
// CHECK-DAG: warning: Poseidon: no profile at {{.*}}/_Z2sqPKd.poseidon._Z5codedIL_Z3tauELi2EEdd.0.fpprofile:
// CHECK-DAG: warning: Poseidon: no profile at {{.*}}/_Z2sqPKd.poseidon._Z5codedIL_Z3tauELi2EEdd.1.fpprofile:
// CHECK-DAG: warning: Poseidon: no profile at {{.*}}/_Z2sqPKd.poseidon._Z6taggedI4CodeIL_Z3tauEEEdd.0.fpprofile:
// CHECK-DAG: warning: Poseidon: no profile at {{.*}}/_Z2sqPKd.poseidon._Z4wideIL_Z3tauEEdd.0.fpprofile:
// CHECK-DAG: warning: Poseidon: no profile at {{.*}}/_Z2sqPKd.poseidon._Z4pairIL_Z3tauELm1{{[0-9]+}}EEdd.0.fpprofile:
