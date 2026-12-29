// REQUIRES: clangenzyme
// RUN: %clang -std=c2x -fsyntax-only %s %newLoadClangEnzyme -Xclang -verify

[[poseidon_optimize]] int x; // expected-warning {{'poseidon_optimize' attribute only applies to functions}}

__attribute__((poseidon_optimize(1))) int f(void) { return 0; } // expected-error {{'poseidon_optimize' attribute takes no arguments}}
