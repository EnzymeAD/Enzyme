// REQUIRES: lld
// Under ThinLTO, the shadow of a global that other object files can see is a
// zero-initialized common symbol named <name>_shadow. Each object file that
// differentiates through the global emits it, and the linker merges them into
// one shadow, which the program can also read and seed by name.

// state is defined in the LIB object and only declared in the main object.
// Both objects differentiate a write to state, and the main object seeds the
// shared shadow before each gradient: d/dx = 2 x * seed.
// RUN: if [ %llvmver -ge 20 ]; then %clang -std=c11 -O2 -flto=thin %loadClangEnzyme -c %s -o %t.main.o; fi
// RUN: if [ %llvmver -ge 20 ]; then %clang -std=c11 -O2 -flto=thin %loadClangEnzyme -DLIB -c %s -o %t.lib.o; fi
// RUN: if [ %llvmver -ge 20 ]; then %clang -O2 -flto=thin %linkLLDEnzyme %t.main.o %t.lib.o -o %t && %t | FileCheck %s; fi
// RUN: if [ %llvmver -ge 20 ]; then llvm-nm %t | FileCheck %s --check-prefix=NM; fi
// CHECK: main 6.000000
// CHECK: lib 10.000000
// NM: {{[0-9a-f]+}} B state_shadow

// A strong definition of the shadow in the program prevails over the common
// symbols.
// RUN: if [ %llvmver -ge 20 ]; then %clang -std=c11 -O2 -flto=thin %loadClangEnzyme -DDEFINE_SHADOW -c %s -o %t.def.o; fi
// RUN: if [ %llvmver -ge 20 ]; then %clang -O2 -flto=thin %linkLLDEnzyme %t.main.o %t.lib.o %t.def.o -o %t.def && %t.def | FileCheck %s; fi
// RUN: if [ %llvmver -ge 20 ]; then llvm-nm %t.def | FileCheck %s --check-prefix=DEF; fi
// DEF: {{[0-9a-f]+}} B state_shadow

double __enzyme_autodiff(void *, ...);

// The noinline calls keep the shadow of state from being localized to an
// alloca in the combined reverse pass. state is read as well as written: a
// variable that is only written is internalized by the thin link, and its
// stores are then inactive. state is zero-initialized and main sets state[0],
// since a nonzero initializer only gets the common shadow when type analysis
// types all of its bytes.
#if defined(LIB)
double state[4];
__attribute__((noinline)) void step_lib(double x) {
  state[1] = state[0] * x * x;
}
void run_lib(double x) { step_lib(x); }
// noinline: importing grad_lib into main would expose an __enzyme_autodiff
// call that main did not request imports for at pre-link.
__attribute__((noinline)) double grad_lib(double x) {
  return __enzyme_autodiff((void *)run_lib, x);
}
#elif defined(DEFINE_SHADOW)
double state_shadow[4] __attribute__((aligned(64)));
#else
#include <stdio.h>
extern double state[4];
extern double state_shadow[4];
double grad_lib(double x);
__attribute__((noinline)) void step_main(double x) {
  state[1] = state[0] * x * x;
}
void run_main(double x) { step_main(x); }
int main() {
  state[0] = 1.0;
  state_shadow[1] = 3.0;
  printf("main %f\n", __enzyme_autodiff((void *)run_main, 1.0));
  state_shadow[1] = 5.0;
  printf("lib %f\n", grad_lib(1.0));
  return 0;
}
#endif
