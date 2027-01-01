// DEFINE: %{cc} = %clang -O2 %loadClangEnzyme
// DEFINE: %{gen} = %{cc} -mllvm -poseidon-profile-generate -mllvm -poseidon-cache=%t/c
// RUN: rm -rf %t && mkdir %t
// RUN: %{gen} -DFIRST -c %s -o %t/first.o
// RUN: %{gen} -DSECOND -c %s -o %t/second.o
// RUN: %{cc} -c %s -o %t/main.o
// RUN: %clang %t/main.o %t/first.o %t/second.o -o %t/objects
// RUN: env POSEIDON_KAPPA=0 POSEIDON_PROFILE_DIR=%t/prof %t/objects 2>&1 | FileCheck --check-prefixes=OUT,DECLINED --implicit-check-not='poseidon]' %s
// RUN: ls %t/prof | FileCheck --check-prefix=FILES %s
// RUN: cat %t/prof/first.fpprofile %t/prof/second.fpprofile %t/prof/metric.txt | FileCheck --check-prefix=PROF %s
// RUN: llvm-nm %t/objects | FileCheck --check-prefix=SYM --implicit-check-not='U _Z' %s

// A static library, a shared one, one unit in the program and one in a shared
// library, a relocatable link and code compiled at -O0 write the same.
// RUN: llvm-ar rcs %t/libboth.a %t/first.o %t/second.o
// RUN: %clang %t/main.o %t/libboth.a -o %t/archive
// RUN: env POSEIDON_KAPPA=0 POSEIDON_PROFILE_DIR=%t/archive.prof %t/archive
// RUN: diff -r %t/prof %t/archive.prof
// RUN: %{gen} -fPIC -DFIRST -c %s -o %t/first.pic.o
// RUN: %{gen} -fPIC -DSECOND -c %s -o %t/second.pic.o
// RUN: %clang -shared %t/first.pic.o %t/second.pic.o -o %t/libboth.so
// RUN: %clang %t/main.o %t/libboth.so -Wl,-rpath,%t -o %t/shared
// RUN: env POSEIDON_KAPPA=0 POSEIDON_PROFILE_DIR=%t/shared.prof %t/shared
// RUN: diff -r %t/prof %t/shared.prof
// RUN: %clang -shared %t/first.pic.o -o %t/libfirst.so
// RUN: %clang %t/main.o %t/second.o %t/libfirst.so -Wl,-rpath,%t -o %t/mixed
// RUN: env POSEIDON_KAPPA=0 POSEIDON_PROFILE_DIR=%t/mixed.prof %t/mixed
// RUN: diff -r %t/prof %t/mixed.prof
// RUN: %clang -r %t/first.o %t/second.o -o %t/both.o
// RUN: %clang %t/main.o %t/both.o -o %t/relocated
// RUN: env POSEIDON_KAPPA=0 POSEIDON_PROFILE_DIR=%t/relocated.prof %t/relocated
// RUN: diff -r %t/prof %t/relocated.prof
// RUN: %{gen} -O0 -DFIRST -c %s -o %t/first.O0.o
// RUN: %{gen} -O0 -DSECOND -c %s -o %t/second.O0.o
// RUN: %clang %t/main.o %t/first.O0.o %t/second.O0.o -o %t/O0
// RUN: env POSEIDON_KAPPA=0 POSEIDON_PROFILE_DIR=%t/O0.prof %t/O0
// RUN: diff -r %t/prof %t/O0.prof

// A site is told apart from every other of the program, whichever unit holds
// it: each gets the seed of its output, and each is perturbed alone.
// RUN: env POSEIDON_KAPPA_LADDER=1e-6 POSEIDON_PROFILE_DIR=%t/kappa.prof %poseidon_kappa -- %t/objects
// RUN: cat %t/kappa.prof/first.fpprofile %t/kappa.prof/second.fpprofile | FileCheck --check-prefix=KAPPA %s

// Without profile generation poseidon_metric does nothing, and nothing defines
// what it calls.
// RUN: %{cc} -DFIRST -c %s -o %t/first.plain.o
// RUN: %{cc} -DSECOND -c %s -o %t/second.plain.o
// RUN: %clang %t/main.o %t/first.plain.o %t/second.plain.o -o %t/plain
// RUN: cd %t && %t/plain | FileCheck --check-prefix=OUT %s
// RUN: not ls %t/poseidon.profile
// RUN: llvm-nm %t/plain | FileCheck --check-prefix=PLAIN --implicit-check-not=oseidon %s

// A C program compiled with Enzyme's clang plugin links the profiler with the C
// driver and no option of its own, whichever of its units are instrumented:
// each brings a copy, of which the link keeps one.

#include <poseidon/poseidon.h>

void first(const double *x, double *y, int n);
void second(const double *x, double *y, int n);

#if defined(FIRST)
__attribute__((poseidon_optimize)) void first(const double *x, double *y,
                                              int n) {
  for (int i = 0; i < n; ++i)
    y[i] = x[i] * x[i] + 0.5;
}
#elif defined(SECOND)
__attribute__((poseidon_optimize)) void second(const double *x, double *y,
                                               int n) {
  for (int i = 0; i < n; ++i)
    y[i] += x[i] * 0.25;
}
#else
#include <stdio.h>
#include <stdlib.h>

int main(void) {
  enum { n = 64 };
  double *x = malloc(n * sizeof(double)), *y = malloc(n * sizeof(double));
  for (int i = 0; i < n; ++i)
    x[i] = 0.5 * (i - 16);
  first(x, y, n);
  second(x, y, n);
  poseidon_metric("the last", y[n - 1]);
  printf("%g\n", y[n - 1]);
  free(x);
  free(y);
  return 0;
}
#endif

// OUT: {{^}}558.625{{$}}
// DECLINED: [poseidon] metric "the last" was declared and its condition numbers at 2 sites are not measured
// FILES: first.fpprofile
// FILES-NEXT: metric.txt
// FILES-NEXT: second.fpprofile
// PROF: SiteId = [[FIRST:[0-9]+]]
// PROF-NEXT: CanonicalHash = {{[0-9a-f]+$}}
// PROF: SumAbsGrad = 6.7140851538{{[0-9]+}}e+01
// PROF: Exec = 64
// PROF-NOT: SiteId = [[FIRST]]
// PROF: SiteId =
// PROF: SumAbsGrad = 6.7140851538{{[0-9]+}}e+01
// PROF: Exec = 64
// PROF: {{^}}the last 558.625{{$}}
// KAPPA: Kappa = 0.98948{{[0-9]+$}}
// KAPPA: Kappa = {{1$|1\.00000|0\.99999}}
// SYM: t {{.*}}startProfiler
// SYM-NOT: startProfiler
// SYM: W __poseidon_log_value
// SYM: W malloc{{$}}
// PLAIN: w __poseidon_metric
