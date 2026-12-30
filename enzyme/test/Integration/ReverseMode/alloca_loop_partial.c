// RUN: %clang -std=c11 -O1 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -
// RUN: %clang -std=c11 -O2 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -
// RUN: %clang -std=c11 -O3 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -
// RUN: %clang -std=c11 -O1 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme --enzyme-inline=1 -S | %lli -
// RUN: %clang -std=c11 -O2 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme --enzyme-inline=1 -S | %lli -
// RUN: %clang -std=c11 -O3 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme --enzyme-inline=1 -S | %lli -

// Regression test for https://github.com/EnzymeAD/Enzyme/issues/4155:
// An allocation inside a loop whose shadow requires primal initialization
// (e.g. larger than the used slice, VLA, or containing a pointer) must be
// zero-initialized when allocated in both combined and split reverse mode.

#include "../test_utils.h"

#define N 3

extern int enzyme_dup, enzyme_const;
void __enzyme_autodiff(void *, ...);
struct DoubleAndTape {
  void *tape;
  double val;
};
struct DoubleAndTape __enzyme_augmentfwd(void *, ...);
void __enzyme_reverse(void *, ...);

__attribute__((noinline)) static void square(double *p) { p[0] = p[0] * p[0]; }

double f_alloca(const double *restrict x, long n) {
  double s = 1.0;
  for (long i = 0; i < n; i++) {
    double *a = (double *)__builtin_alloca(2 * sizeof(double));
    a[0] = x[i] + s;
    square(a);
    s = a[0];
  }
  return s;
}

double f_malloc(const double *restrict x, long n) {
  double s = 1.0;
  for (long i = 0; i < n; i++) {
    double *a = (double *)malloc(2 * sizeof(double));
    a[0] = x[i] + s;
    square(a);
    s = a[0];
    free(a);
  }
  return s;
}

double f_vla(const double *restrict x, long n, long slots) {
  double s = 1.0;
  for (long i = 0; i < n; i++) {
    double a[slots];
    a[0] = x[i] + s;
    square(a);
    s = a[0];
  }
  return s;
}

struct Pair {
  double val;
  const double *ptr;
};

__attribute__((noinline)) static void update_pair(struct Pair *p) {
  p->val = p->val * (*p->ptr);
}

double f_struct_alloca(const double *restrict x, long n) {
  double s = 1.0;
  for (long i = 0; i < n; i++) {
    struct Pair *a = (struct Pair *)__builtin_alloca(sizeof(struct Pair));
    a->val = s + x[i];
    a->ptr = &x[i];
    update_pair(a);
    s = a->val;
  }
  return s;
}

double f_struct_malloc(const double *restrict x, long n) {
  double s = 1.0;
  for (long i = 0; i < n; i++) {
    struct Pair *a = (struct Pair *)malloc(sizeof(struct Pair));
    a->val = s + x[i];
    a->ptr = &x[i];
    update_pair(a);
    s = a->val;
    free(a);
  }
  return s;
}

__attribute__((noinline)) static void dirty_stack(void) {
  volatile double junk[64];
  for (int i = 0; i < 64; i++)
    junk[i] = 123.456;
}

static void check(const double *dx, const double *expected) {
  for (int k = 0; k < N; k++) {
    APPROX_EQ(dx[k], expected[k], 1e-6);
  }
}

int main() {
  double x[N] = {0.3, 0.35, 0.4};
  // Exact derivatives for square chain:
  // a0=1.3, s1=1.69; a1=2.04, s2=4.1616; a2=4.5616
  // d/dx[2] = 2*a2 = 9.1232
  // d/dx[1] = 2*a1 * d/dx[2] = 37.222656
  // d/dx[0] = 2*a0 * d/dx[1] = 96.7789056
  double expected_sq[N] = {96.7789056, 37.222656, 9.1232};
  // Exact derivatives for pair chain:
  // s1 = (1 + x0)*x0 = 0.39, s2 = (s1 + x1)*x1 = 0.259, s3 = (s2 + x2)*x2
  // d/dx[0] = (1 + 2*x0) * x1 * x2 = 1.6 * 0.35 * 0.4 = 0.224
  // d/dx[1] = (s1 + 2*x1) * x2 = 1.09 * 0.4 = 0.436
  // d/dx[2] = s2 + 2*x2 = 1.059
  double expected_pair[N] = {0.224, 0.436, 1.059};

  dirty_stack();
  {
    double dx[N] = {0};
    __enzyme_autodiff((void *)f_alloca, enzyme_dup, x, dx, enzyme_const,
                      (long)N);
    check(dx, expected_sq);
  }
  dirty_stack();
  {
    double dx[N] = {0};
    struct DoubleAndTape dt = __enzyme_augmentfwd(
        (void *)f_alloca, enzyme_dup, x, dx, enzyme_const, (long)N);
    __enzyme_reverse((void *)f_alloca, enzyme_dup, x, dx, enzyme_const, (long)N,
                     1.0, dt.tape);
    check(dx, expected_sq);
  }

  dirty_stack();
  {
    double dx[N] = {0};
    __enzyme_autodiff((void *)f_malloc, enzyme_dup, x, dx, enzyme_const,
                      (long)N);
    check(dx, expected_sq);
  }
  dirty_stack();
  {
    double dx[N] = {0};
    struct DoubleAndTape dt = __enzyme_augmentfwd(
        (void *)f_malloc, enzyme_dup, x, dx, enzyme_const, (long)N);
    __enzyme_reverse((void *)f_malloc, enzyme_dup, x, dx, enzyme_const, (long)N,
                     1.0, dt.tape);
    check(dx, expected_sq);
  }

  dirty_stack();
  {
    double dx[N] = {0};
    __enzyme_autodiff((void *)f_vla, enzyme_dup, x, dx, enzyme_const, (long)N,
                      enzyme_const, (long)2);
    check(dx, expected_sq);
  }
  dirty_stack();
  {
    double dx[N] = {0};
    struct DoubleAndTape dt = __enzyme_augmentfwd(
        (void *)f_vla, enzyme_dup, x, dx, enzyme_const, (long)N, enzyme_const,
        (long)2);
    __enzyme_reverse((void *)f_vla, enzyme_dup, x, dx, enzyme_const, (long)N,
                     enzyme_const, (long)2, 1.0, dt.tape);
    check(dx, expected_sq);
  }

  dirty_stack();
  {
    double dx[N] = {0};
    __enzyme_autodiff((void *)f_struct_alloca, enzyme_dup, x, dx, enzyme_const,
                      (long)N);
    check(dx, expected_pair);
  }
  dirty_stack();
  {
    double dx[N] = {0};
    struct DoubleAndTape dt = __enzyme_augmentfwd(
        (void *)f_struct_alloca, enzyme_dup, x, dx, enzyme_const, (long)N);
    __enzyme_reverse((void *)f_struct_alloca, enzyme_dup, x, dx, enzyme_const,
                     (long)N, 1.0, dt.tape);
    check(dx, expected_pair);
  }

  dirty_stack();
  {
    double dx[N] = {0};
    __enzyme_autodiff((void *)f_struct_malloc, enzyme_dup, x, dx, enzyme_const,
                      (long)N);
    check(dx, expected_pair);
  }
  dirty_stack();
  {
    double dx[N] = {0};
    struct DoubleAndTape dt = __enzyme_augmentfwd(
        (void *)f_struct_malloc, enzyme_dup, x, dx, enzyme_const, (long)N);
    __enzyme_reverse((void *)f_struct_malloc, enzyme_dup, x, dx, enzyme_const,
                     (long)N, 1.0, dt.tape);
    check(dx, expected_pair);
  }

  return 0;
}
