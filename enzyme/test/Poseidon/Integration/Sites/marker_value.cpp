// DEFINE: %{plain} = %clang -x c++ -O2 %loadClangEnzyme %s
// DEFINE: %{use} = -mllvm -poseidon-profile-use=%S/../../Inputs/unrelated_site_profile
// DEFINE: %{gen} = -mllvm -poseidon-profile-generate -mllvm -poseidon-cache=%t/c
// RUN: rm -rf %t && mkdir %t
// RUN: %{plain} -lstdc++ -lm -o %t/plain 2>&1 | FileCheck --check-prefix=WARN --implicit-check-not=warning: %s
// RUN: %t/plain | FileCheck --check-prefix=SAME %s
// RUN: not %{plain} -S -o /dev/null -gline-tables-only %{gen} 2>&1 | FileCheck --check-prefix=ERR %s
// RUN: not %{plain} -S -o /dev/null -gline-tables-only %{use} 2>&1 | FileCheck --check-prefix=ERR %s
// RUN: %poseidon_clangxx -O2 -DGRADIENT -poseidon-profile-generate -poseidon-cache=%t/c %s -o %t/grad 2>&1 | count 0
// RUN: env POSEIDON_PROFILE_DIR=%t/prof %t/grad | FileCheck --check-prefix=GRADIENT %s
// RUN: not %{plain} -S -o /dev/null -gline-tables-only -DGRADIENT 2>&1 | FileCheck --check-prefix=TYPE %s
// RUN: not %{plain} -S -o /dev/null -gline-tables-only -DGRADIENT %{use} 2>&1 | FileCheck --check-prefix=TYPE %s
// RUN: not %{plain} -S -o /dev/null -gline-tables-only -DOTHER 2>&1 | FileCheck --check-prefix=OTHER %s
// RUN: not %{plain} -S -o /dev/null -gline-tables-only -DOTHER %{gen} 2>&1 | FileCheck --check-prefix=OTHER %s
// RUN: %{plain} -S -o /dev/null -DNOTHING %{gen} 2>&1 | FileCheck --check-prefix=NOTHING --implicit-check-not=warning: %s

// What a marker call gives back. The function's own value: without a profile
// action also a struct or a pointer, which the profiling run cannot return. A
// value of another type is the gradient, which only that run has.

#include <cmath>
#include <cstdio>

int enzyme_dup, enzyme_out;
template <typename R, typename... T> R __poseidon_optimize(void *, T...);

struct Three { double x, y, z; };
struct Two { double x, y; };
struct Four { double x, y, z, w; };

double wave(double x, double y, double z) {
  return std::exp(x) * std::cos(y) + z * z;
}

#if defined(NOTHING)
int pick(int x, int y) { return x < y ? x : y; }
int main(int argc, char **) {
  // NOTHING: warning: Poseidon: no profilable operation in _Z4pickii
  return __poseidon_optimize<int>((void *)pick, argc, 3);
}
#elif defined(GRADIENT)
int main() {
  // TYPE: marker_value.cpp:[[@LINE+1]]:{{[0-9]+}}: error: Poseidon: this call uses the value of wave(double, double, double) as another type than it returns; give the call wave(double, double, double)'s return type
  Three a = __poseidon_optimize<Three>((void *)wave, 0.5, 0.25, 2.0);
  // TYPE: marker_value.cpp:[[@LINE+1]]:{{[0-9]+}}: error: Poseidon: this call uses the value of wave(double, double, double) as another type
  Three b = __poseidon_optimize<Three>((void *)wave, enzyme_out, 0.5,
                                       enzyme_out, 0.25, enzyme_out, 2.0);
  // GRADIENT: 1.59747 -0.4079 4
  // GRADIENT-NEXT: 1.59747 -0.4079 4
  printf("%g %g %g\n%g %g %g\n", a.x, a.y, a.z, b.x, b.y, b.z);
}
#else
Three three(double x) { return {std::exp(x), std::sin(x) * x, x * x + 1.0}; }
Two two(double x) { return {std::exp(x), std::sin(x) * x}; }
const double *next(const double *x) { return x[0] * x[0] > 1.0 ? x + 1 : x; }

#ifdef OTHER
int main() {
  // OTHER: marker_value.cpp:[[@LINE+1]]:{{[0-9]+}}: error: Poseidon: this call uses the value of three(double) as another type than it returns; give the call three(double)'s return type
  Four more = __poseidon_optimize<Four>((void *)three, 0.5);
  printf("%g\n", more.w);
}
#else
int main() {
  double x[2] = {1.5, 0.5}, dx[2] = {};
  // WARN: warning: Poseidon: three(double) returns its value through memory (sret), so this call is not a Poseidon site and runs as written
  // ERR: marker_value.cpp:[[@LINE+1]]:{{[0-9]+}}: error: Poseidon: three(double) returns its value through memory (sret), so this call cannot be a Poseidon site
  Three a = __poseidon_optimize<Three>((void *)three, x[0]);
  // WARN: warning: Poseidon: three(double) returns its value through memory (sret), so this call is not a Poseidon site and runs as written
  // ERR: marker_value.cpp:[[@LINE+1]]:{{[0-9]+}}: error: Poseidon: three(double) returns its value through memory (sret), so this call cannot be a Poseidon site
  Three b = __poseidon_optimize<Three>((void *)three, enzyme_out, x[0]);
  // WARN: warning: Poseidon: two(double) returns a value that is not an integer, half, bfloat, float or double, so this call is not a Poseidon site and runs as written
  // ERR: marker_value.cpp:[[@LINE+1]]:{{[0-9]+}}: error: Poseidon: two(double) returns a value that is not an integer, half, bfloat, float or double, so this call cannot be a Poseidon site
  Two c = __poseidon_optimize<Two>((void *)two, x[0]);
  // WARN: warning: Poseidon: two(double) returns a pointer or a struct, so this call is not a Poseidon site and runs as written
  // ERR: marker_value.cpp:[[@LINE+1]]:{{[0-9]+}}: error: Poseidon: two(double) returns a pointer or a struct, so this call cannot be a Poseidon site
  Two d = __poseidon_optimize<Two>((void *)two, enzyme_out, x[0]);
  // WARN: warning: Poseidon: next(double const*) returns a pointer or a struct, so this call is not a Poseidon site and runs as written
  // ERR: marker_value.cpp:[[@LINE+1]]:{{[0-9]+}}: error: Poseidon: next(double const*) returns a pointer or a struct, so this call cannot be a Poseidon site
  auto *e = __poseidon_optimize<const double *>((void *)next, enzyme_dup, x, dx);
  Three t = three(x[0]);
  // SAME: 1 1 1 1 1
  printf("%d %d %d %d %d\n", a.x == t.x && a.y == t.y && a.z == t.z,
         b.x == t.x && b.y == t.y && b.z == t.z, c.x == t.x && c.y == t.y,
         d.x == t.x && d.y == t.y, e == x + 1);
}
#endif
#endif
