// RUN: rm -rf %t && mkdir %t
// RUN: %clang -x c++ -O2 %loadClangEnzyme %s -lstdc++ -lm -o %t/plain
// RUN: %t/plain | FileCheck --check-prefixes=FLOW,FREED %s
// RUN: %poseidon_clangxx -O2 -poseidon-profile-generate -poseidon-cache=%t/cg %s -o %t/gen
// RUN: env POSEIDON_PROFILE_DIR=%t/prof %t/gen | FileCheck --check-prefix=FLOW %s
// RUN: ls %t/prof | FileCheck --check-prefix=PROFILES %s
// RUN: %poseidon_clangxx -O2 -poseidon-profile-use=%t/prof -poseidon-tau=1e-6 -poseidon-cost-model=%host_cost_model -poseidon-enable-algebraic=0 -poseidon-cache=%t/c -poseidon-print %s -o %t/use 2>&1 | FileCheck --check-prefix=USE %s
// RUN: %t/use | FileCheck --check-prefixes=FLOW,FREED %s
// RUN: not %clang -x c++ -O2 -S %loadClangEnzyme -DHANDLER -gline-tables-only -mllvm -poseidon-profile-generate -mllvm -poseidon-cache=%t/ch %s -o /dev/null 2>&1 | FileCheck --check-prefix=HANDLER --implicit-check-not=error: %s

// An exception that leaves a site reaches the handlers and the destructors of
// its caller, and in the rewritten site what cleans up after it. A site that
// would handle one itself cannot be profiled.

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <new>

int enzyme_dup;
template <typename R, typename... T> R __poseidon_optimize(void *, T...);
template <typename R, typename... T> R __enzyme_autodiff(void *, T...);

int blocks;
void *operator new(size_t n) {
  ++blocks;
  return malloc(n);
}
__attribute__((noinline)) void operator delete(void *p) noexcept {
  --blocks;
  free(p);
}
void operator delete(void *p, size_t) noexcept { operator delete(p); }

struct Say {
  const char *what;
  ~Say() { puts(what); }
};
struct Block {
  double *p = static_cast<double *>(operator new(4 * sizeof(double)));
  ~Block() { operator delete(p); }
};

__attribute__((noinline)) void check(double x) {
  if (x < 0)
    throw 1;
}

double wave(double x) {
  check(x);
  return std::exp(-0.5 * x * x) * std::cos(4.0 * x);
}
double norm(const double *x) {
  check(x[0]);
  return std::sqrt(x[0] * x[0] + x[1] * x[1]);
}
__attribute__((poseidon_optimize)) double sum(const double *x) {
  Block t;
  for (int i = 0; i < 4; ++i)
    t.p[i] = x[0] * std::sin(x[1] + i);
  check(x[0]);
  return t.p[0] + t.p[1] * t.p[2] + t.p[3];
}

// Enzyme's request stands under a destructor until Enzyme has lowered it.
__attribute__((noinline)) double cube(const double *x) {
  return std::exp(x[0]) * x[1] * x[1];
}
void gradient(const double *x, double *dx) {
  Say done{"differentiated"};
  __enzyme_autodiff<void>((void *)cube, enzyme_dup, x, dx);
}

#ifdef HANDLER
// HANDLER: exceptions.cpp:[[@LINE+1]]:{{[0-9]+}}: error: Poseidon: caught(double) catches exceptions or runs destructors when one is thrown, which its profiling run cannot, so it cannot be a Poseidon site; declare the functions it calls noexcept or handle the exception in its caller
__attribute__((poseidon_optimize)) double caught(double x) {
  try {
    check(x);
    return std::exp(x);
  } catch (int) {
    return -1.0;
  }
}
#endif

// Each kind of call: a marker over scalars, one over an explicit list, a
// per-call copy and an annotated function.
__attribute__((noinline)) void calls(double *x, double *dx) {
  double r[4] = {};
  for (int k = 0; k < 4; ++k) {
    Say done{"destroyed"};
    try {
      r[k] = k == 0 ? __poseidon_optimize<double>((void *)wave, x[0])
             : k == 1
                 ? __poseidon_optimize<double>((void *)norm, enzyme_dup, x, dx)
             : k == 2 ? __poseidon_optimize<double>((void *)norm, x)
                      : sum(x);
      printf("%.4g\n", r[k]);
    } catch (int) {
      puts("caught");
    }
  }
}

int main() {
  double *x = new double[2]{0.75, 0.5}, *dx = new double[2]{};
  // FLOW: -0.7473
  // FLOW-NEXT: destroyed
  // FLOW-NEXT: 0.9014
  // FLOW-NEXT: destroyed
  // FLOW-NEXT: 0.9014
  // FLOW-NEXT: destroyed
  // FLOW-NEXT: 0.4323
  // FLOW-NEXT: destroyed
  calls(x, dx);
  x[0] = -1.0;
  // FLOW-NEXT: caught
  // FLOW-NEXT: destroyed
  // FLOW-NEXT: caught
  // FLOW-NEXT: destroyed
  // FLOW-NEXT: caught
  // FLOW-NEXT: destroyed
  // FLOW-NEXT: caught
  // FLOW-NEXT: destroyed
  calls(x, dx);
  // FLOW-NEXT: differentiated
  // FLOW-NEXT: 0.09197 0.3679
  double y[2] = {-1.0, 0.5}, dy[2] = {}, ys[2] = {}, dys[2] = {1.0, 1.0};
  __poseidon_optimize<void>((void *)gradient, enzyme_dup, y, ys, enzyme_dup, dy,
                            dys);
  printf("%.4g %.4g\n", dy[0], dy[1]);
  // FREED-NEXT: blocks 1
  printf("blocks %d\n", blocks);
}

// PROFILES: _Z3sumPKd.fpprofile
// PROFILES-NEXT: _Z4normPKd.fpprofile
// PROFILES-NEXT: _Z4normPKd.poseidon._Z5callsPdS_.0.fpprofile
// PROFILES-NEXT: _Z4waved.fpprofile
// PROFILES-NEXT: _Z8gradientPKdPd.fpprofile

// USE-DAG: [poseidon] pin: _Z4waved:P0=
// USE-DAG: [poseidon] pin: _Z4normPKd:P0=
// USE-DAG: [poseidon] pin: _Z4normPKd.poseidon._Z5callsPdS_.0:P0=
// USE-DAG: [poseidon] pin: _Z3sumPKd:P0=
