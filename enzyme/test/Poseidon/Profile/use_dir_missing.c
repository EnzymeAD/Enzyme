// RUN: rm -rf %t && mkdir -p %t/tmp
// RUN: env TMPDIR=%t/tmp %python %S/../Inputs/shell.py status %clang -x c -O1 -c -I%poseidon_profile_inc %loadClangPoseidon -mllvm -poseidon-profile-use=%t/none -mllvm -poseidon-cost-model=%host_cost_model %s -o %t/site.o | FileCheck %s --implicit-check-not="error in backend" --implicit-check-not="Stack dump" --implicit-check-not=PLEASE
// RUN: not ls %t/site.o
// RUN: ls %t/tmp | count 0

// A missing profile directory: an error at the site, exit status 1, no object, no crash report.

#include "poseidon/poseidon.h"

POSEIDON_OPTIMIZE double f(double x, double y) { return (x + y) * x; }

// CHECK: use_dir_missing.c:[[@LINE-2]]:26: error: Poseidon: the profile directory {{.*}}/none (-poseidon-profile-use) does not exist; run the program built with -poseidon-profile-generate first, or pass the directory it wrote
// CHECK-NEXT: POSEIDON_OPTIMIZE double f(double x, double y) { return (x + y) * x; }
// CHECK-NEXT: {{^ *\| *\^$}}
// CHECK-NEXT: {{^}}1 error generated.{{$}}
// CHECK-NEXT: exit status 1
