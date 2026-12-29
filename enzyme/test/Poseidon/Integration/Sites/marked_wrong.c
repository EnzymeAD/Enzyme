// RUN: not %clang -fsyntax-only %loadClangEnzyme %s 2>&1 | FileCheck %s

extern double tol;

// CHECK: :[[@LINE+1]]:16: warning: 'poseidon_optimize' attribute only applies to functions
__attribute__((poseidon_optimize)) int x;

// CHECK: :[[@LINE+1]]:34: error: 'poseidon_optimize' attribute requires parameter 1 to be a constant expression
__attribute__((poseidon_optimize(tol))) double notConstant(double x) { return x * x; }

// CHECK: :[[@LINE+1]]:16: error: 'poseidon_optimize' attribute requires a positive finite accuracy target
__attribute__((poseidon_optimize(0))) double zero(double x) { return x * x; }

// CHECK: :[[@LINE+1]]:16: error: 'poseidon_optimize' attribute requires a positive finite accuracy target
__attribute__((poseidon_optimize(-1e-6))) double negative(double x) { return x * x; }

// CHECK: :[[@LINE+1]]:16: error: 'poseidon_optimize' attribute takes no more than 1 argument
__attribute__((poseidon_optimize(1e-6, 2))) double two(double x) { return x * x; }
