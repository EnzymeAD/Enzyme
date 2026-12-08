// A pre-link pipeline that defers differentiation erases the registration
// globals and restores the linkage of the functions they name. The post-link
// run must still shield the target of a custom derivative from interprocedural
// optimization: inferring writeonly on `at` from the body of ipabsterm would
// make Enzyme differentiate that body instead of calling the registered rule.

// RUN: if [ %llvmver -ge 20 ]; then %clang -std=c11 -O2 -flto %loadClangEnzyme -c %s -emit-llvm -o %t.bc && %opt %loadLLDEnzymeOpt -passes="lto<O2>" %t.bc -S -o - | FileCheck %s; fi
// RUN: if [ %llvmver -ge 20 ]; then %clang -std=c11 -O2 -flto=thin %loadClangEnzyme -c %s -emit-llvm -o %t.thin.bc && %opt %loadLLDEnzymeOpt -passes="thinlto<O2>" %t.thin.bc -S -o - | FileCheck %s; fi

// CHECK-NOT: __enzyme_fwddiff
// CHECK: call void @derivative_ipabsterm(
// CHECK-NOT: __enzyme_fwddiff

#include <math.h>

extern double __enzyme_fwddiff(void *, ...);
extern int enzyme_dup;

void ipabsterm(double *at, double *t) { *at = fabs(*t); }

__attribute__((noinline)) void derivative_ipabsterm(double *at, double *d_at,
                                                    double *t, double *d_t) {
  *at = fmax(fabs(*t), fabs(*d_t));
  *d_at = 0;
}

void *__enzyme_register_derivative_ipabsterm[] = {(void *)ipabsterm,
                                                  (void *)derivative_ipabsterm};

// Sums the series of exp(x) until its terms, and with the rule above also their
// derivatives, are small.
double series_exp(double x) {
  double at = 1, term = 1, sum = 1;
  for (int k = 1; at > 1e-3 && k < 20; k++) {
    term *= x / k;
    sum += term;
    ipabsterm(&at, &term);
  }
  return sum;
}

double dseries_exp(double x) {
  return __enzyme_fwddiff((void *)series_exp, enzyme_dup, x, 1.0);
}
