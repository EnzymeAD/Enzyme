// REQUIRES: lld
// Under ThinLTO, lld differentiates each module after the thin link imported
// functions into it. The importer follows calls, so a function that a module
// only passes to __enzyme_autodiff would stay a declaration there. The pre-link
// run asks for it to be imported, together with the functions it calls.

// The pre-link module requests `f`, `big`, the registry of other modules and
// the carriers of the functions and globals it knows of through an anchor
// function whose profile metadata lists their GUIDs, which the module summary
// turns into call edges.
// RUN: if [ %llvmver -ge 20 ]; then %clang -std=c11 -O2 -flto=thin %loadClangEnzyme -c %s -S -emit-llvm -o - | FileCheck %s --check-prefix=PRELINK; fi
// PRELINK: @llvm.compiler.used = {{.*}}@enzyme.thinlto.imports
// PRELINK: define internal void @enzyme.thinlto.imports() {{.*}}!prof ![[PROF:[0-9]+]]
// PRELINK: ![[PROF]] = !{!"function_entry_count", i64 1, i64 {{-?[0-9]+}}, i64 {{-?[0-9]+}}, i64 {{-?[0-9]+}}

// `f` and `g` each live in their own object file; d/dx (x*x)*x = 3*x^2 = 12.
// `local` is defined beside the call and calls `big`, which is imported from
// another object file and is too large to be inlined into it.
// RUN: if [ %llvmver -ge 20 ]; then %clang -std=c11 -O2 -flto=thin %loadClangEnzyme -c %s -o %t.main.o; fi
// RUN: if [ %llvmver -ge 20 ]; then %clang -std=c11 -O2 -flto=thin %loadClangEnzyme -DDEFINE_F -c %s -o %t.f.o; fi
// RUN: if [ %llvmver -ge 20 ]; then %clang -std=c11 -O2 -flto=thin %loadClangEnzyme -DDEFINE_G -c %s -o %t.g.o; fi
// RUN: if [ %llvmver -ge 20 ]; then %clang -O2 -flto=thin %linkLLDEnzyme %t.main.o %t.f.o %t.g.o -o %t && %t | FileCheck %s; fi
// CHECK: 12.000000
// CHECK: 0.0979

#if defined(DEFINE_F)
double g(double);
double f(double x) { return g(x) * x; }
#elif defined(DEFINE_G)
double g(double x) { return x * x; }
#define STEP(i) a = a * 0.3 + x / (a * a + (i)) - 0.1 * a * x;
#define STEP8(i)                                                               \
  STEP(i) STEP(i + 1) STEP(i + 2) STEP(i + 3) STEP(i + 4) STEP(i + 5)          \
  STEP(i + 6) STEP(i + 7)
double big(double x) {
  double a = x;
  STEP8(1.0) STEP8(9.0) STEP8(17.0) STEP8(25.0) STEP8(33.0)
  return a;
}
#else
#include <stdio.h>
double f(double);
double big(double);
double local(double x) {
  return big(x) + big(x + 1.0) + big(x + 2.0) + big(x + 3.0) + big(x + 4.0) +
         big(x + 5.0) + big(x + 6.0) + big(x + 7.0);
}
double __enzyme_autodiff(void *, double);
int main(void) {
  printf("%f\n", __enzyme_autodiff((void *)f, 2.0));
  printf("%.4f\n", __enzyme_autodiff((void *)local, 2.0));
  return 0;
}
#endif
