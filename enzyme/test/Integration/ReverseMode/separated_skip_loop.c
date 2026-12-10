// RUN: if [ %llvmver -ge 12 ]; then %clang -std=c11 -O0 %loadClangEnzyme %s -S -emit-llvm -o - | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -std=c11 -O1 %loadClangEnzyme %s -S -emit-llvm -o - | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -std=c11 -O2 %loadClangEnzyme %s -S -emit-llvm -o - | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -std=c11 -O3 %loadClangEnzyme %s -S -emit-llvm -o - | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -std=c11 -O2 %loadClangEnzyme -mllvm -enzyme-max-cache %s -S -emit-llvm -o - | %lli - ; fi
// RUN: if [ %llvmver -ge 15 ]; then %clang -std=c11 -O2 %loadClangEnzyme %s -S -emit-llvm -o - | FileCheck %s --check-prefixes=CHECK,DEFAULT; fi
// RUN: if [ %llvmver -ge 15 ]; then %clang -std=c11 -O2 %loadClangEnzyme -mllvm -enzyme-max-cache %s -S -emit-llvm -o - | FileCheck %s --check-prefixes=CHECK,MAXCACHE; fi

#include "../test_utils.h"

extern void __enzyme_autodiff(void *, ...);

__attribute__((noinline))
static void fill(double *g, double x) {
  g[0] = x;
  g[1] = x * x;
  g[2] = x * x * x + 1.0;
}

__attribute__((noinline))
static void gout(double *out, const double *g) {
  *out += g[0] * g[1] + 0.5 * g[2];
}

__attribute__((noinline))
void f_while_any(const double *x, unsigned long n, double *out) {
  int any = 0;
  unsigned long p = 0;
  double g[3];
  while (p < n) {
    double xp = x[p++];
    if (xp < 0.0)
      continue;
    fill(g, xp);
    gout(out, g);
    any = 1;
  }
  if (!any)
    *out = 0.0;
}

__attribute__((noinline))
void f_counter(const double *x, unsigned long n, double *out) {
  unsigned long count = 0;
  unsigned long p = 0;
  double g[3];
  while (p < n) {
    double xp = x[p++];
    if (xp < 0.0)
      continue;
    fill(g, xp);
    gout(out, g);
    count++;
  }
  if (count > 0)
    *out /= (double)count;
}

__attribute__((noinline))
void f_two_flags(const double *x, unsigned long n, double *out) {
  int f1 = 0, f2 = 0;
  unsigned long p = 0;
  double g[3];
  while (p < n) {
    double xp = x[p++];
    if (xp < 0.0)
      continue;
    if (xp < 1.0) {
      f1 = 1;
      continue;
    }
    fill(g, xp);
    gout(out, g);
    f2 = 1;
  }
  if (!f1 && !f2)
    *out = 0.0;
  else if (f1 && !f2)
    *out *= 2.0;
}

__attribute__((noinline))
void f_ptr_iv(const double *x, unsigned long n, double *out) {
  int any = 0;
  const double *p = x;
  const double *end = x + n;
  double g[3];
  while (p < end) {
    double xp = *p++;
    if (xp < 0.0)
      continue;
    fill(g, xp);
    gout(out, g);
    any = 1;
  }
  if (!any)
    *out = 0.0;
}

__attribute__((noinline))
void f_continue_break(const double *x, unsigned long n, double *out) {
  int any = 0;
  unsigned long p = 0;
  double g[3];
  while (p < n) {
    double xp = x[p++];
    if (xp < 0.0)
      continue;
    if (xp > 5.0)
      break;
    fill(g, xp);
    gout(out, g);
    any = 1;
  }
  if (!any)
    *out = 0.0;
}

__attribute__((noinline))
static void d_while_any(const double *x, double *dx, unsigned long n,
                        double *out, double *dout) {
  __enzyme_autodiff((void *)f_while_any, enzyme_dup, x, dx, enzyme_const, n,
                    enzyme_dup, out, dout);
}

__attribute__((noinline))
static void d_counter(const double *x, double *dx, unsigned long n, double *out,
                      double *dout) {
  __enzyme_autodiff((void *)f_counter, enzyme_dup, x, dx, enzyme_const, n,
                    enzyme_dup, out, dout);
}

__attribute__((noinline))
static void d_two_flags(const double *x, double *dx, unsigned long n,
                        double *out, double *dout) {
  __enzyme_autodiff((void *)f_two_flags, enzyme_dup, x, dx, enzyme_const, n,
                    enzyme_dup, out, dout);
}

__attribute__((noinline))
static void d_ptr_iv(const double *x, double *dx, unsigned long n, double *out,
                     double *dout) {
  __enzyme_autodiff((void *)f_ptr_iv, enzyme_dup, x, dx, enzyme_const, n,
                    enzyme_dup, out, dout);
}

__attribute__((noinline))
static void d_continue_break(const double *x, double *dx, unsigned long n,
                             double *out, double *dout) {
  __enzyme_autodiff((void *)f_continue_break, enzyme_dup, x, dx, enzyme_const,
                    n, enzyme_dup, out, dout);
}

typedef void (*fn_t)(const double *, unsigned long, double *);
typedef void (*dfn_t)(const double *, double *, unsigned long, double *,
                      double *);

static void check_fd(fn_t fn, dfn_t dfn, const double *x, unsigned long n) {
  double *dx = (double *)malloc((n ? n : 1) * sizeof(double));
  memset(dx, 0, (n ? n : 1) * sizeof(double));
  double out = 0.25, dout = 1.0;
  dfn(x, dx, n, &out, &dout);

  double eps = 1e-6;
  double *xp = (double *)malloc((n ? n : 1) * sizeof(double));
  for (unsigned long i = 0; i < n; ++i) {
    memcpy(xp, x, n * sizeof(double));
    xp[i] = x[i] + eps;
    double op = 0.25;
    fn(xp, n, &op);

    xp[i] = x[i] - eps;
    double om = 0.25;
    fn(xp, n, &om);

    double fd = (op - om) / (2.0 * eps);
    APPROX_EQ(dx[i], fd, 1e-4 * (1.0 + __builtin_fabs(fd)));
  }
  free(xp);
  free(dx);
}

int main(void) {
  double c_mixed[8] = {-0.5, 0.4, 1.7, -2.0, 6.2, 0.8, 2.5, -1.1};
  double c_allneg[4] = {-1.2, -0.5, -3.1, -0.2};
  double c_allpos[4] = {0.4, 1.3, 2.1, 0.7};
  double c_empty[1] = {0.0};

  const double *cases[4] = {c_mixed, c_allneg, c_allpos, c_empty};
  unsigned long lens[4] = {8, 4, 4, 0};

  fn_t fns[5] = {f_while_any, f_counter, f_two_flags, f_ptr_iv,
                 f_continue_break};
  dfn_t dfns[5] = {d_while_any, d_counter, d_two_flags, d_ptr_iv,
                   d_continue_break};

  for (int fi = 0; fi < 5; ++fi)
    for (int ci = 0; ci < 4; ++ci)
      check_fd(fns[fi], dfns[fi], cases[ci], lens[ci]);
  return 0;
}

// CHECK-LABEL: define internal {{.*}}@diffef_while_any(
// CHECK-NOT: @realloc(
// CHECK: call {{.*}}@malloc(
// CHECK-NOT: @realloc(

// CHECK-LABEL: define internal {{.*}}@diffef_counter(
// CHECK-NOT: @realloc(
// CHECK: call {{.*}}@malloc(
// CHECK-NOT: @realloc(

// CHECK-LABEL: define internal {{.*}}@diffef_two_flags(
// CHECK-NOT: @realloc(
// CHECK: call {{.*}}@malloc(
// CHECK-NOT: @realloc(

// CHECK-LABEL: define internal {{.*}}@diffef_ptr_iv(
// CHECK-NOT: @realloc(
// CHECK: call {{.*}}@malloc(
// CHECK-NOT: @realloc(

// CHECK-LABEL: define internal {{.*}}@diffef_continue_break(
// DEFAULT: call {{.*}}@realloc(
// MAXCACHE-NOT: @realloc(
// MAXCACHE: call {{.*}}@malloc(
// MAXCACHE-NOT: @realloc(
