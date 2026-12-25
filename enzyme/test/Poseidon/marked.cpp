// RUN: %clang -O1 %s -S -emit-llvm -o - %newLoadClangEnzyme | %opt %OPnewLoadEnzyme -passes="poseidon" -disable-output 2>&1 | FileCheck %s --implicit-check-not=warning

__attribute__((poseidon_optimize)) double square(double x) { return x * x; }

template <typename T> [[poseidon::optimize]] T cube(T x) { return x * x * x; }

double plain(double x) { return cube(x) + 1; }

// CHECK-DAG: warning: {{.*}}in function _Z6squared{{.*}}marked poseidon_optimize
// CHECK-DAG: warning: {{.*}}in function _Z4cubeIdET_S0_{{.*}}marked poseidon_optimize
