// REQUIRES: x86_64-linux
// DEFINE: %{options} =
// DEFINE: %{clang} = %clang -x c++ --target=x86_64-unknown-linux-gnu %{options} -S -emit-llvm %loadClangEnzyme %s
// DEFINE: %{same} = %{clang} -o %t/plain.ll && %{clang} -mllvm -poseidon-profile-use=%S/../../Inputs/unrelated_site_profile -mllvm -poseidon-cache=%t/c -o %t/left.ll && diff %t/plain.ll %t/left.ll
// RUN: rm -rf %t && mkdir %t

// What an option adds to the pipeline reaches a module whose sites are all left
// alone as it reaches a build without a profile.

// REDEFINE: %{options} = -O2 -march=x86-64-v3 -fno-math-errno -fveclib=libmvec
// RUN: %{same}
// RUN: FileCheck --check-prefix=VECLIB %s < %t/left.ll

// REDEFINE: %{options} = -O2 -fsanitize=thread
// RUN: %{same}
// REDEFINE: %{options} = -O0 -fsanitize=thread
// RUN: %{same}
// REDEFINE: %{options} = -O2 -flto -fsanitize=thread
// RUN: %{same}

extern "C" double sin(double);

__attribute__((poseidon_optimize)) double energy(double x, double y) {
  return ((x * y + 0.3) * x + y * y) * x + x * x * y;
}

void other(double *__restrict y, const double *__restrict x, int n) {
  for (int i = 0; i < n; ++i)
    y[i] = sin(x[i]);
}

// VECLIB: call <4 x double> @_ZGVdN4v_sin(
