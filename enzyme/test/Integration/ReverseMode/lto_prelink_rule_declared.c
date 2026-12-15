// A rule may sit in a different translation unit than the function it is for.
// The pre-link pipeline of the rule's unit only sees a declaration of that
// function, and the registration must survive until the definition is linked
// in.

// RUN: if [ %llvmver -ge 20 ]; then %clang -std=c11 -O2 -flto %loadClangEnzyme -DRULE -c %s -emit-llvm -o %t.rule.bc && %clang -std=c11 -O2 -flto %loadClangEnzyme -c %s -emit-llvm -o %t.use.bc && llvm-link %t.rule.bc %t.use.bc -o %t.bc && %opt %loadLLDEnzymeOpt -passes="internalize,lto<O2>" -internalize-public-api-list=main %t.bc -S -o - | %lli - ; fi
// RUN: if [ %llvmver -ge 20 ]; then %clang -std=c11 -O2 -flto %loadClangEnzyme -DRULE -c %s -emit-llvm -o %t.rule.bc && %clang -std=c11 -O2 -flto %loadClangEnzyme -c %s -emit-llvm -o %t.use.bc && llvm-link %t.use.bc %t.rule.bc -o %t.bc && %opt %loadLLDEnzymeOpt -passes="internalize,lto<O2>" -internalize-public-api-list=main %t.bc -S -o - | %lli - ; fi

#include <stdio.h>
#include <stdlib.h>

#include "../test_utils.h"

void square_(const double *src, double *dest);

#ifdef RULE
void *augment_square_(const double *src, const double *d_src, double *dest,
                      double *d_dest) {
  *dest = *src * *src;
  return NULL;
}

void gradient_square_(const double *src, double *d_src, const double *dest,
                      const double *d_dest, void *tape) {
  // intentionally incorrect, to tell the rule apart from Enzyme's derivative
  *d_src = 13.0;
}

void *__enzyme_register_gradient_square[] = {
    (void *)square_,
    (void *)augment_square_,
    (void *)gradient_square_,
};
#else
double __enzyme_autodiff(void *, double);

// This unit does not know about the rule, so its pre-link pipeline would
// inline the function.
__attribute__((noinline)) void square_(const double *src, double *dest) {
  *dest = *src * *src;
}

double square(double x) {
  double y;
  square_(&x, &y);
  return y;
}

double dsquare(double x) { return __enzyme_autodiff((void *)square, x); }

int main(void) {
  double res = dsquare(3.0);
  APPROX_EQ(res, 13.0, 1e-10);
  return 0;
}
#endif
