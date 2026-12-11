// REQUIRES: lld
// A rule registered in one object file for a function that another one
// defines, and that the thin link imports into the module that differentiates
// it: the rule must still be used, not the imported body differentiated.

// The rule is not the derivative of x*x, so d/dx f = 13 tells it apart.
// RUN: if [ %llvmver -ge 20 ]; then %clang -std=c11 -O2 -flto=thin %loadClangEnzyme -c %s -o %t.main.o; fi
// RUN: if [ %llvmver -ge 20 ]; then %clang -std=c11 -O2 -flto=thin %loadClangEnzyme -DDEFINE_G -c %s -o %t.g.o; fi
// RUN: if [ %llvmver -ge 20 ]; then %clang -std=c11 -O2 -flto=thin %loadClangEnzyme -DREGISTER -c %s -o %t.reg.o; fi
// RUN: if [ %llvmver -ge 20 ]; then %clang -O2 -flto=thin %linkLLDEnzyme -Wl,--save-temps %t.main.o %t.g.o %t.reg.o -o %t && %t | FileCheck %s; fi
// RUN: if [ %llvmver -ge 20 ]; then llvm-dis %t.main.o.3.import.bc -o - | FileCheck %s --check-prefix=IMPORT; fi
// CHECK: 13.000000
// IMPORT-DAG: define available_externally {{.*}}void @g(
// IMPORT-DAG: define available_externally {{.*}}void @__enzyme_thinlto_registry()

#if defined(DEFINE_G)
void g(const double *src, double *dest) { *dest = *src * *src; }
void *aug_g(const double *src, const double *d_src, double *dest,
            double *d_dest) {
  *dest = *src * *src;
  return 0;
}
void rev_g(const double *src, double *d_src, const double *dest,
           const double *d_dest, void *tape) {
  *d_src += 13.0 * *d_dest;
}
#elif defined(REGISTER)
void g(const double *, double *);
void *aug_g(const double *, const double *, double *, double *);
void rev_g(const double *, double *, const double *, const double *, void *);
void *__enzyme_register_gradient_g[] = {(void *)g, (void *)aug_g,
                                        (void *)rev_g};
#else
#include <stdio.h>
void g(const double *, double *);
double f(double x) {
  double y;
  g(&x, &y);
  return y;
}
double __enzyme_autodiff(void *, double);
int main(void) {
  printf("%f\n", __enzyme_autodiff((void *)f, 3.0));
  return 0;
}
#endif
