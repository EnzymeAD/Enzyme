// RUN: %clang -O1 %s -S -emit-llvm -o - %newLoadClangEnzyme | %opt %newLoadEnzyme -passes="poseidon" -disable-output 2>&1 | FileCheck %s --implicit-check-not=warning

#include <poseidon/poseidon.h>

POSEIDON_OPTIMIZE double square(double x) { return x * x; }

double cube(double x) { return x * x * x; }

// CHECK: warning: {{.*}}square is marked with POSEIDON_OPTIMIZE
