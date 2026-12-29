// REQUIRES: lld
// A global that the full LTO link internalizes and that global SRA would split
// (all accesses are to its fields, as to the descriptor of a Fortran POINTER)
// must still find the variable <name>_shadow: the derivative flows through the
// pointer that prepare stores in it.
// RUN: if [ %llvmver -ge 20 ]; then %clang -std=c11 -O2 -flto=full %loadClangEnzyme -c %s -o %t.main.o; fi
// RUN: if [ %llvmver -ge 20 ]; then %clang -std=c11 -O2 -flto=full %loadClangEnzyme -DLIB -c %s -o %t.lib.o; fi
// RUN: if [ %llvmver -ge 20 ]; then %clang -O2 -flto=full %linkLLDEnzyme -Wl,-mllvm=-enzyme-global-activity -Wl,-mllvm=-enzyme-globals-default-inactive %t.main.o %t.lib.o -o %t && %t | FileCheck %s; fi
// CHECK: 9.000000

struct desc {
  double *base;
  long elem_len;
};
#if defined(LIB)
struct desc p = {0, 8};
__attribute__((noinline)) static void prepare(double *fac) { p.base = fac; }
double scaled_square(double x, double *fac) {
  prepare(fac);
  return x * x * *p.base;
}
#else
#include <stdio.h>
struct desc p_shadow = {0, 8};
double scaled_square(double x, double *fac);
double __enzyme_autodiff(void *, ...);
extern int enzyme_const, enzyme_dup;
int main(int argc, char **argv) {
  double fac = 2.0 * argc, dfac = 0.0;
  // d/dfac = x * x
  __enzyme_autodiff((void *)scaled_square, enzyme_const, 3.0 * argc, enzyme_dup,
                    &fac, &dfac);
  printf("%f\n", dfac);
  return p_shadow.elem_len != 8;
}
#endif
