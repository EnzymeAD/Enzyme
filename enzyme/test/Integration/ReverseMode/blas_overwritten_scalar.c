// RUN: if [ %llvmver -ge 12 ]; then %clang -O0 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi

#define ENZ_HEADERS 1
#include "../test_utils.h"

extern void __enzyme_autodiff(void *, ...);

__attribute__((noinline)) void dscal_(const int *n, const double *alpha,
                                      double *x, const int *incx) {
  for (int i = 0; i < *n; i++)
    x[i * *incx] *= *alpha;
}
__attribute__((noinline)) void daxpy_(const int *n, const double *alpha,
                                      const double *x, const int *incx,
                                      double *y, const int *incy) {
  for (int i = 0; i < *n; i++)
    y[i * *incy] += *alpha * x[i * *incx];
}

// The call is not always executed, and its length is overwritten after it.
static void scale_if(int cond, int *n, const double *alpha, double *x,
                     const int *incx) {
  if (cond)
    dscal_(n, alpha, x, incx);
  *n = 1;
}

// The length of the call is overwritten at every iteration.
static void add_prefixes(int count, int *n, const double *alpha,
                         const double *x, double *y, const int *inc) {
  for (int i = 1; i <= count; i++) {
    *n = i;
    daxpy_(n, alpha, x, inc, y, inc);
  }
}

int main(void) {
  enum { N = 4 };
  // The reverse pass has to use the length that the call was made with.
  for (int cond = 0; cond < 2; cond++) {
    double alpha = 3.0, x[N] = {1.0, 2.0, 3.0, 4.0};
    double dx[N] = {1.0, 1.0, 1.0, 1.0};
    int n = N, incx = 1;
    __enzyme_autodiff((void *)scale_if, enzyme_const, cond, enzyme_const, &n,
                      enzyme_const, &alpha, enzyme_dup, x, dx, enzyme_const,
                      &incx);
    TEST_EQ(n, 1);
    for (int i = 0; i < N; i++) {
      APPROX_EQ(x[i], (cond ? alpha : 1.0) * (i + 1), 0.0);
      APPROX_EQ(dx[i], cond ? alpha : 1.0, 0.0);
    }
  }
  {
    double alpha = 2.0, x[N] = {1.0, 2.0, 3.0, 4.0}, y[N] = {0.0};
    double dx[N] = {0.0}, dy[N] = {1.0, 1.0, 1.0, 1.0};
    int n = 0, inc = 1;
    __enzyme_autodiff((void *)add_prefixes, enzyme_const, N, enzyme_const, &n,
                      enzyme_const, &alpha, enzyme_dup, x, dx, enzyme_dup, y,
                      dy, enzyme_const, &inc);
    TEST_EQ(n, N);
    // Element i is added by the N - i calls of length greater than i.
    for (int i = 0; i < N; i++) {
      APPROX_EQ(y[i], alpha * (N - i) * x[i], 0.0);
      APPROX_EQ(dx[i], alpha * (N - i), 0.0);
      APPROX_EQ(dy[i], 1.0, 0.0);
    }
  }

  printf("ALL PASSED\n");
  return 0;
}
