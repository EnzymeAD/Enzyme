// REQUIRES: lld
// The program seeds and reads the derivative with respect to a global through
// the variable <name>_shadow it defines, also when the link inlines every use
// of the global into the differentiated function and, for full LTO,
// internalizes both variables.
// RUN: if [ %llvmver -ge 20 ]; then %clang -std=c11 -O2 -flto=full %loadClangEnzyme -c %s -o %t.main.o; fi
// RUN: if [ %llvmver -ge 20 ]; then %clang -std=c11 -O2 -flto=full %loadClangEnzyme -DLIB -c %s -o %t.lib.o; fi
// RUN: if [ %llvmver -ge 20 ]; then %clang -O2 -flto=full %linkLLDEnzyme %t.main.o %t.lib.o -o %t && %t | FileCheck %s; fi
// RUN: if [ %llvmver -ge 20 ]; then %clang -std=c11 -O2 -flto=thin %loadClangEnzyme -c %s -o %t.thin.main.o; fi
// RUN: if [ %llvmver -ge 20 ]; then %clang -std=c11 -O2 -flto=thin %loadClangEnzyme -DLIB -c %s -o %t.thin.lib.o; fi
// RUN: if [ %llvmver -ge 20 ]; then %clang -O2 -flto=thin %linkLLDEnzyme %t.thin.main.o %t.thin.lib.o -o %t.thin && %t.thin | FileCheck %s; fi
// CHECK: 3.000000

#if defined(LIB)
double fac = 2.0;
double square_times_fac(double x) { return x * x * fac; }
#else
#include <stdio.h>
extern double fac;
double fac_shadow = 0.0;
double square_times_fac(double x);
double __enzyme_autodiff(void *, ...);
int main(int argc, char **argv) {
  // Keep the link from folding fac to a constant.
  fac = 2.0 * argc;
  // d/dfac = x * x
  double x = argc * 1.7320508075688772;
  __enzyme_autodiff((void *)square_times_fac, x);
  printf("%f\n", fac_shadow);
  return 0;
}
#endif
