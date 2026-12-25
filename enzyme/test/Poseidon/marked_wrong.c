// RUN: not %clang -fsyntax-only %s %newLoadClangEnzyme 2>&1 | FileCheck %s

// CHECK: warning: 'poseidon_optimize' attribute only applies to functions
__attribute__((poseidon_optimize)) int x;

// CHECK: error: 'poseidon_optimize' attribute takes no arguments
__attribute__((poseidon_optimize(1))) int f(void) { return 0; }
