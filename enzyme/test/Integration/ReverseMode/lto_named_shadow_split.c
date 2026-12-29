// REQUIRES: lld
// The fields of an array descriptor, such as a Fortran pointer variable, are
// only accessed one by one. The link must not replace the descriptor by a
// variable per field before Enzyme pairs it with the shadow <name>_shadow that
// the program defines.
// RUN: if [ %llvmver -ge 20 ]; then %clang -std=c11 -O2 -flto=full %loadClangEnzyme -c %s -o %t.main.o; fi
// RUN: if [ %llvmver -ge 20 ]; then %clang -std=c11 -O2 -flto=full %loadClangEnzyme -DLIB -c %s -o %t.lib.o; fi
// RUN: if [ %llvmver -ge 20 ]; then %clang -O2 -flto=full %linkLLDEnzyme %t.main.o %t.lib.o -o %t && %t | FileCheck %s; fi
// RUN: if [ %llvmver -ge 20 ]; then %clang -std=c11 -O2 -flto=thin %loadClangEnzyme -c %s -o %t.thin.main.o; fi
// RUN: if [ %llvmver -ge 20 ]; then %clang -std=c11 -O2 -flto=thin %loadClangEnzyme -DLIB -c %s -o %t.thin.lib.o; fi
// RUN: if [ %llvmver -ge 20 ]; then %clang -O2 -flto=thin %linkLLDEnzyme %t.thin.main.o %t.thin.lib.o -o %t.thin && %t.thin | FileCheck %s; fi
// CHECK: 6.000000 12.000000

struct array {
  double *data;
  long size;
};

#if defined(LIB)
struct array heat = {0, 0};
double scaled_sum(double x) {
  double sum = 0;
  for (long i = 0; i < heat.size; i++)
    sum += heat.data[i] * heat.data[i] * x;
  return sum;
}
#else
#include <stdio.h>
extern struct array heat;
struct array heat_shadow = {0, 0};
double scaled_sum(double x);
double __enzyme_autodiff(void *, ...);
int main(int argc, char **argv) {
  double data[2] = {1.0 * argc, 2.0 * argc};
  double gradient[2] = {0.0, 0.0};
  heat.data = data;
  heat.size = argc + 1;
  heat_shadow.data = gradient;
  heat_shadow.size = argc + 1;
  // d/ddata[i] = 2 * data[i] * x
  __enzyme_autodiff((void *)scaled_sum, 3.0 * argc);
  printf("%f %f\n", gradient[0], gradient[1]);
  return 0;
}
#endif
