// REQUIRES: lld
// Under ThinLTO, two object files that make the same registration for a
// function a third one defines (here both register h as inactive) share its
// carrier, and the link keeps one registry: no duplicate symbol, and the
// module that differentiates still sees h as inactive.

// RUN: if [ %llvmver -ge 20 ]; then %clang -std=c11 -O2 -flto=thin %loadClangEnzyme -DUSER_A -c %s -S -emit-llvm -o - | FileCheck %s --check-prefix=PRELINK; fi
// PRELINK-DAG: define weak_odr void @__enzyme_thinlto_registry()
// PRELINK-DAG: define linkonce_odr void @__enzyme_thinlto_registry.__enzyme_inactivefn.h()

// h triples y, so d/dx f is 6 only if h is inactive, and 18 otherwise.
// RUN: if [ %llvmver -ge 20 ]; then %clang -std=c11 -O2 -flto=thin %loadClangEnzyme -c %s -o %t.main.o; fi
// RUN: if [ %llvmver -ge 20 ]; then %clang -std=c11 -O2 -flto=thin %loadClangEnzyme -DDEFINE_F -c %s -o %t.f.o; fi
// RUN: if [ %llvmver -ge 20 ]; then %clang -std=c11 -O2 -flto=thin %loadClangEnzyme -DUSER_A -c %s -o %t.a.o; fi
// RUN: if [ %llvmver -ge 20 ]; then %clang -std=c11 -O2 -flto=thin %loadClangEnzyme -DUSER_B -c %s -o %t.b.o; fi
// RUN: if [ %llvmver -ge 20 ]; then %clang -O2 -flto=thin %linkLLDEnzyme %t.main.o %t.f.o %t.a.o %t.b.o -o %t && %t | FileCheck %s; fi
// CHECK: 6.000000

#if defined(DEFINE_F)
__attribute__((noinline)) void h(double *y) { *y = *y * 3.0; }
double f(double x) {
  double y = x * x;
  h(&y);
  return y;
}
#elif defined(USER_A)
void h(double *);
void *__enzyme_inactivefn_h_a = (void *)h;
#elif defined(USER_B)
void h(double *);
void *__enzyme_inactivefn_h_b = (void *)h;
#else
#include <stdio.h>
double f(double);
double __enzyme_autodiff(void *, double);
int main(void) {
  printf("%f\n", __enzyme_autodiff((void *)f, 3.0));
  return 0;
}
#endif
