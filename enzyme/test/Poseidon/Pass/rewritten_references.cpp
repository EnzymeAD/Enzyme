// DEFINE: %{case} =
// DEFINE: %{flags} =
// DEFINE: %{gen} = %poseidon_clangxx -poseidon-profile-generate -poseidon-cache=%t/c %{case} %{flags} %s
// DEFINE: %{use} = %poseidon_clangxx -poseidon-early-prune -poseidon-tau=1e-6 -poseidon-cost-model=%host_cost_model -poseidon-enable-algebraic=0 -poseidon-print -poseidon-cache=%t/c %{case} %{flags} %s
// RUN: rm -rf %t && mkdir %t

// What a rewritten function refers to in the module as written is the object
// every other function, and every other file, refers to.

// REDEFINE: %{case} = -DIDENTITY
// RUN: %clang -x c++ -O2 -c -DOTHER_TU %s -o %t/other.o
// RUN: %clang -x c++ -O2 %{case} %s -x none %t/other.o -lstdc++ -o %t/stock
// RUN: %t/stock | FileCheck --check-prefix=IDENTITY %s

// REDEFINE: %{flags} = -O2
// RUN: %{gen} %t/other.o -o %t/gen && env POSEIDON_PROFILE_DIR=%t/i2 %t/gen | FileCheck --check-prefix=IDENTITY %s
// RUN: %{use} -poseidon-profile-use=%t/i2 %t/other.o -o %t/use 2>&1 | FileCheck --check-prefix=TAKEN %s
// RUN: %t/use | FileCheck --check-prefix=IDENTITY %s

// REDEFINE: %{flags} = -O0
// RUN: %{gen} %t/other.o -o %t/gen && env POSEIDON_PROFILE_DIR=%t/i0 %t/gen | FileCheck --check-prefix=IDENTITY %s
// RUN: %{use} -poseidon-profile-use=%t/i0 %t/other.o -o %t/use 2>&1 | FileCheck --check-prefix=TAKEN %s
// RUN: %t/use | FileCheck --check-prefix=IDENTITY %s

// A sanitizer instruments the functions a rewrite reached with the others.

// REDEFINE: %{flags} = -O2
// RUN: %{use} -poseidon-profile-use=%t/i2 -fsanitize=address -S -emit-llvm -o %t/asan.ll 2>&1 | FileCheck --check-prefix=TAKEN %s
// RUN: FileCheck --check-prefix=ASAN %s < %t/asan.ll
// ASAN: define {{.*}} @main(
// ASAN: call {{.*}}double @_Z4hookd(
// ASAN: call void @__asan_report_load8(
// ASAN: ret i32 0

// TAKEN: Applying solution for precision change
// TAKEN: function(s) a rewrite reached; every other function as written
// IDENTITY: -10.05 1 1 0

// A variable the optimizer took apart in one of the two modules is no object
// of the other.

// REDEFINE: %{case} = -DSPLIT
// REDEFINE: %{flags} = -O2
// RUN: %{gen} -o %t/gen && env POSEIDON_PROFILE_DIR=%t/s2 %t/gen | FileCheck --check-prefix=SPLIT %s
// REDEFINE: %{flags} = -O2 -mllvm -enzyme-enable=0
// RUN: %{use} -poseidon-profile-use=%t/s2 -o %t/use 2>&1 | FileCheck --check-prefix=REWRITTEN %s
// RUN: %t/use | FileCheck --check-prefix=SPLIT %s
// REDEFINE: %{flags} = -O2 -flto
// RUN: %{use} -poseidon-profile-use=%t/s2 -S -emit-llvm -o %t/use.ll 2>&1 | FileCheck --check-prefix=REWRITTEN %s
// RUN: %clang -O2 -Wno-override-module %t/use.ll -lstdc++ -o %t/use
// RUN: %t/use | FileCheck --check-prefix=SPLIT %s

// REWRITTEN: Applying solution for precision change
// REWRITTEN: a rewritten function refers to {{.*}}, which the module as written does not hold alike; emitting the rewritten module
// SPLIT: 326.7

#include <cstdio>
#include <cstdlib>

#ifdef OTHER_TU
double hook(double x) { return -x; }
#else
__attribute__((poseidon_optimize)) double energy(double x, double y) {
  return ((x * y + 0.3) * x + y * y) * x + x * x * y;
}
#endif

#ifdef IDENTITY
__attribute__((weak, noinline)) double hook(double x) { return x; }

__attribute__((noinline)) double onDefault(double x) { return x + 1.0; }
double (*handler)(double) = onDefault;

static const char tag[2] = "t";
const char *registered;
__attribute__((constructor)) static void init() { registered = tag; }

int main(int argc, char **argv) {
  double e = hook(energy(argc + 0.5, argc + 0.25));
  printf("%.4g %d %d %d\n", e, handler == onDefault, registered == tag, !*argv);
}
#endif

#ifdef SPLIT
static struct {
  double a, b;
} state;
__attribute__((constructor)) static void init() {
  double v = getenv("V") ? atof(getenv("V")) : 3.0;
  state.a = v;
  state.b = 2.0 * v;
}

__attribute__((noinline)) double run() { return energy(state.a, state.b); }

int main() { printf("%.4g\n", run()); }
#endif
