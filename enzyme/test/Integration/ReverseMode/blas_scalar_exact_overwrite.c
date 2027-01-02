// RUN: if [ %llvmver -ge 12 ]; then %clang -O0 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O1 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O3 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme -mllvm -enzyme-inline=1 | %lli - ; fi

// Numeric integration test verifying exact-size BLAS scalar overwrite checks
// for adjacent struct fields and SCEV-disjoint array accesses.

#include <stdio.h>
#include "../test_utils.h"

extern void __enzyme_autodiff(void *, ...);

__attribute__((noinline)) void dscal_(const int *n, const double *alpha,
                                      double *x, const int *incx) {
  int N = *n, INCX = *incx;
  double a = *alpha;
  for (int i = 0; i < N; i++)
    x[i * INCX] *= a;
}

struct Params {
  double alpha;
  double beta;
};

__attribute__((noinline)) static void
f_struct_fields(int iters, int n, double *x, struct Params *__restrict p) {
  int inc = 1;
  for (int i = 0; i < iters; i++) {
    dscal_(&n, &p->alpha, x, &inc);
    p->beta = (double)i;
  }
}

__attribute__((noinline)) static void f_scev_shift(int iters, int n, double *x,
                                                   double *__restrict alphas) {
  int inc = 1;
  for (int i = 1; i < iters; i++) {
    dscal_(&n, &alphas[i - 1], x, &inc);
    alphas[i] = (double)(i + 2);
  }
}

int main(void) {
  // 1. Adjacent struct field overwrite (p->beta overwritten, p->alpha unread).
  {
    struct Params p = {2.5, 0.0};
    double x[2] = {1.0, 2.0};
    double dx[2] = {1.0, -1.0};
    __enzyme_autodiff((void *)f_struct_fields, enzyme_const, 3, enzyme_const, 2,
                      enzyme_dup, x, dx, enzyme_const, &p);
    double prod = 2.5 * 2.5 * 2.5;
    APPROX_EQ(dx[0], prod, 1e-10);
    APPROX_EQ(dx[1], -prod, 1e-10);
  }

  // 2. SCEV-disjoint array shift: reads alphas[0]=1.5, alphas[1]=3.0,
  // alphas[2]=4.0 -> product = 18.0.
  {
    double alphas[4] = {1.5, 0.0, 0.0, 0.0};
    double x[2] = {1.0, -1.0};
    double dx[2] = {2.0, 1.0};
    __enzyme_autodiff((void *)f_scev_shift, enzyme_const, 4, enzyme_const, 2,
                      enzyme_dup, x, dx, enzyme_const, alphas);
    double prod = 1.5 * 3.0 * 4.0;
    APPROX_EQ(dx[0], 2.0 * prod, 1e-10);
    APPROX_EQ(dx[1], prod, 1e-10);
  }
  return 0;
}
