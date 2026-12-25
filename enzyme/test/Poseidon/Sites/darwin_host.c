// RUN: %clang --target=arm64-apple-macosx14.0 -Xclang -target-sdk-version=14.0 -O1 -S -emit-llvm %loadClangEnzyme -mllvm -poseidon-profile-use=%S/../Inputs/unrelated_site_profile %s -o /dev/null 2>&1 | FileCheck %s

// Clang records the version of Apple's SDK in the module flag that holds the
// version of CUDA's. Such a module is no host half of a CUDA compile.

// CHECK: darwin_host.c:[[@LINE+1]]:{{[0-9]+}}: warning: Poseidon: no profile at
__attribute__((poseidon_optimize)) double square(double x) { return x * x; }
