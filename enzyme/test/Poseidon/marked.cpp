// REQUIRES: clangenzyme
// RUN: %clang %O0TBAA %s -S -emit-llvm -o - %newLoadClangEnzyme | FileCheck %s

__attribute__((poseidon_optimize)) double square(double x) { return x * x; }

template <typename T> [[poseidon::optimize]] T cube(T x) { return x * x * x; }

[[poseidon_optimize]] double twice(double x) { return x + x; }

double plain(double x) { return cube(x) + 1; }

// CHECK: @[[MARK:.+]] = {{.*}} c"poseidon_optimize\00"
// CHECK: @llvm.global.annotations = appending global [3 x {{.*}}@_Z6squared, {{[^@]*}}@[[MARK]], {{.*}}@_Z5twiced, {{[^@]*}}@[[MARK]], {{.*}}@_Z4cubeIdET_S0_, {{[^@]*}}@[[MARK]],
