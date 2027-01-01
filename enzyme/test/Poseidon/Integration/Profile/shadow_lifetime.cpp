// RUN: rm -rf %t && mkdir %t
// RUN: %poseidon_clangxx -O2 -poseidon-profile-generate -poseidon-cache=%t/c %s -o %t/gen
// RUN: env POSEIDON_PROFILE_DIR=%t/apart %t/gen apart
// RUN: FileCheck --check-prefix=APART %s < %t/apart/_Z4bothPKdPdPfi.fpprofile
// RUN: env POSEIDON_PROFILE_DIR=%t/arena not %t/gen arena 2>&1 | FileCheck --check-prefix=ARENA %s
// RUN: not ls %t/arena
// RUN: sh -c 'for m in once kept outer leaked freed called scoped; do POSEIDON_PROFILE_DIR=%t/$m %t/gen $m && grep SumSens %t/$m/_Z7cornersPKdPdi.fpprofile > %t/$m.sum || exit 1; done'
// RUN: diff %t/once.sum %t/kept.sum
// RUN: diff %t/once.sum %t/outer.sum
// RUN: not diff %t/once.sum %t/leaked.sum
// RUN: diff %t/leaked.sum %t/freed.sum
// RUN: diff %t/leaked.sum %t/called.sum
// RUN: diff %t/leaked.sum %t/scoped.sum
// RUN: env POSEIDON_PROFILE_DIR=%t/thrown not --crash %t/gen thrown 2>&1 | FileCheck --check-prefix=THROWN %s

// A shadow holds the seeds of the one element type its allocation is written
// in: a call that writes a double and a float array of one allocation is
// refused.
//
// A shadow lives as long as its object. A buffer or local array that several
// calls write is seeded for the first; one made anew for each call, on the heap
// or on the stack, is seeded each time, whether or not it takes the address of
// the one before.
//
// A stack object is known to the profiler until its function is left, by an
// exception too: an array the profiler was not told of, at the address of one
// that is gone, is not taken for it. The exception that leaves a site reaches
// its handler, and a function a site calls may pass a local array on.

#include <cstdio>
#include <cstdlib>
#include <cstring>

constexpr int n = 32;

__attribute__((poseidon_optimize)) void both(const double *x, double *y,
                                             float *z, int m) {
  for (int i = 0; i < m; ++i) {
    y[i] = x[i] * x[i];
    z[i] = (float)x[i] * 3.0f;
  }
}

__attribute__((noinline)) double norm2(const double *v, int m) {
  double s = 0;
  for (int i = 0; i < m; ++i)
    s += v[i] * v[i];
  return s;
}

__attribute__((noinline)) double corner(double x) {
  double v[2] = {x, x + 1};
  return norm2(v, 2);
}

__attribute__((poseidon_optimize)) void corners(const double *x, double *y,
                                                int m) {
  if (m > n)
    throw m;
  for (int i = 0; i < m; ++i)
    y[i] = corner(x[i]) + 0.3;
}

double *gone; // where the array of a function that was left stood

__attribute__((noinline)) void leaves(const double *x, int m) {
  double y[2 * n];
  gone = y;
  corners(x, y, m);
}

__attribute__((noinline)) void unseen(const double *x) {
  double frame[8 * n];
  asm volatile("" : : "r"(frame) : "memory");
  if (gone < frame || gone + n > frame + 8 * n)
    fprintf(stderr, "the frames do not overlap\n");
  corners(x, gone, n);
}

__attribute__((noinline)) void called(const double *x) {
  double y[n];
  corners(x, y, n);
}

int main(int, char **argv) {
  double *x = (double *)malloc(n * sizeof(double));
  for (int i = 0; i < n; ++i)
    x[i] = 1.0 + 0.125 * i;
  double *y = (double *)malloc(n * (sizeof(double) + sizeof(float)));
  float *z = (float *)malloc(n * sizeof(float));
  if (!strcmp(argv[1], "apart"))
    both(x, y, z, n);
  if (!strcmp(argv[1], "arena"))
    both(x, y, (float *)(y + n), n);
  if (!strcmp(argv[1], "once"))
    corners(x, y, n);
  double outer[n];
  for (int t = 0; t < 4; ++t) {
    if (!strcmp(argv[1], "kept"))
      corners(x, y, n);
    if (!strcmp(argv[1], "outer"))
      corners(x, outer, n);
    if (!strcmp(argv[1], "leaked"))
      corners(x, (double *)malloc(n * sizeof(double)), n);
    if (!strcmp(argv[1], "freed")) {
      double *made = (double *)malloc(n * sizeof(double));
      corners(x, made, n);
      free(made);
    }
    if (!strcmp(argv[1], "called"))
      called(x);
    if (!strcmp(argv[1], "scoped")) {
      double scoped[n];
      corners(x, scoped, n);
    }
  }
  if (!strcmp(argv[1], "thrown")) {
    try {
      leaves(x, n + 1);
    } catch (int m) {
      fprintf(stderr, "caught %d\n", m);
    }
    unseen(x);
  }
}

// APART: SumSens = {{.*}}e+02
// ARENA: [poseidon] both(double const*, double*, float*, int) writes the allocation at 0x{{[0-9a-f]+}} as 4-byte elements, and it is written as 8-byte elements too, which one shadow cannot be seeded for. Allocate the two arrays separately.
// THROWN: caught 33
// THROWN-NEXT: [poseidon] argument 2 of corners(double const*, double*, int) points to {{.*}}, which the profiler did not see allocated.
