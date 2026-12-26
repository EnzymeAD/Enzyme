// REQUIRES: lld
// Under ThinLTO, an object file may hold only the registrations for functions
// that other object files define. Its pre-link packs them into carriers and a
// registry function calling them, which the module with the __enzyme_autodiff
// call imports.

// RUN: if [ %llvmver -ge 20 ]; then %clang -std=c11 -O2 -flto=thin %loadClangEnzyme -DREGISTER -c %s -S -emit-llvm -o - | FileCheck %s --check-prefix=PRELINK; fi
// PRELINK: @llvm.used = {{.*}}@__enzyme_thinlto_registry
// PRELINK: define weak_odr void @__enzyme_thinlto_registry()
// PRELINK: define linkonce_odr void @__enzyme_thinlto_registry.__enzyme_register_gradient.g()
// PRELINK-NEXT: call void @g(ptr null, ptr null)
// PRELINK-NEXT: call ptr @aug_g(ptr null, ptr null, ptr null, ptr null)
// PRELINK-NEXT: call void @rev_g(ptr null, ptr null, ptr null, ptr null, ptr null)
// PRELINK-NEXT: call void (...) @__enzyme_thinlto_global.__enzyme_register_gradient_g([3 x ptr] [ptr @g, ptr @aug_g, ptr @rev_g])
// PRELINK: define linkonce_odr void @__enzyme_thinlto_registry.__enzyme_inactivefn.h()
// PRELINK-NEXT: call void @h(ptr null)
// PRELINK-NEXT: call void (...) @__enzyme_thinlto_global.__enzyme_inactivefn_h(ptr {{.*}}@h)
// PRELINK: define linkonce_odr void @__enzyme_thinlto_registry.__enzyme_nofree.h()
// PRELINK-NEXT: call void @h(ptr null)
// PRELINK-NEXT: call void (...) @__enzyme_thinlto_global.__enzyme_nofree_h(ptr {{.*}}@h)

// The rule for g is not the derivative of g, and h triples its argument, so
// d/dx f = 13 only if both the rule and the inactivity of h are seen.
// RUN: if [ %llvmver -ge 20 ]; then %clang -std=c11 -O2 -flto=thin %loadClangEnzyme -c %s -o %t.main.o; fi
// RUN: if [ %llvmver -ge 20 ]; then %clang -std=c11 -O2 -flto=thin %loadClangEnzyme -DDEFINE_F -c %s -o %t.f.o; fi
// RUN: if [ %llvmver -ge 20 ]; then %clang -std=c11 -O2 -flto=thin %loadClangEnzyme -DREGISTER -c %s -o %t.reg.o; fi
// RUN: if [ %llvmver -ge 20 ]; then %clang -O2 -flto=thin %linkLLDEnzyme %t.main.o %t.f.o %t.reg.o -o %t && %t | FileCheck %s; fi
// CHECK: 13.000000

#if defined(DEFINE_F)
__attribute__((noinline)) void g(const double *src, double *dest) {
  *dest = *src * *src;
}
__attribute__((noinline)) void h(double *y) { *y = *y * 3.0; }
double f(double x) {
  double y;
  g(&x, &y);
  h(&y);
  return y;
}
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
void h(double *);
void *aug_g(const double *, const double *, double *, double *);
void rev_g(const double *, double *, const double *, const double *, void *);
void *__enzyme_register_gradient_g[] = {(void *)g, (void *)aug_g,
                                        (void *)rev_g};
void *__enzyme_inactivefn_h = (void *)h;
void *__enzyme_nofree_h = (void *)h;
#else
#include <stdio.h>
double f(double);
double __enzyme_autodiff(void *, double);
int main(void) {
  printf("%f\n", __enzyme_autodiff((void *)f, 3.0));
  return 0;
}
#endif
