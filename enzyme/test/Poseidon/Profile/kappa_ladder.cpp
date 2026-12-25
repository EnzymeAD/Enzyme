// DEFINE: %{kappa} = env TMPDIR=%t/scratch POSEIDON_KAPPA_LADDER=1e-3,1e-2,1e-1 POSEIDON_PROFILE_DIR=%t/p %poseidon_kappa -- %t/gen
// DEFINE: %{check} = 2>&1 | FileCheck %s --check-prefix
// RUN: rm -rf %t && mkdir -p %t/scratch
// RUN: %poseidon_clangxx -O2 -poseidon-profile-generate -poseidon-cache=%t/c %s -o %t/gen
// RUN: %{kappa} 1 1 1.002 1.02 1.2 %{check}=SLOPE2
// RUN: cat %t/p/_Z6squarePKdPd.fpprofile | FileCheck %s --check-prefix=WRITTEN
// RUN: not %{kappa} nan 1 1.002 1.02 1.2 %{check}=NOBASE
// RUN: not %{kappa} 1 nan 1.002 1.02 1.2 %{check}=NOBASE
// RUN: printf '#!/bin/sh\n[ "$POSEIDON_KAPPA" = child ] && rm -f %t/p/*\nexec %t/gen "$@"\n' > %t/lose.sh
// RUN: not env TMPDIR=%t/scratch POSEIDON_PROFILE_DIR=%t/p %poseidon_kappa -- sh %t/lose.sh 1 1 1 1 1 %{check}=LOST
// RUN: ls -A %t/scratch | count 0

// What poseidon-kappa concludes from the metrics of its runs. The program
// takes them as arguments, "fail" for a run that fails: of the profiling run,
// of the second unperturbed one, and of the run of each step. However the tool
// ends, its scratch directory goes.

#include "poseidon/poseidon.h"
#include <cstdlib>
#include <cstring>

__attribute__((poseidon_optimize)) void square(const double *x, double *y) {
  y[0] = x[0] * x[0];
}

__attribute__((poseidon_optimize)) void cube(const double *x, double *y) {
  y[0] = x[0] * x[0] * x[0];
}

int main(int, char **argv) {
  double x[1] = {3.0}, y[1], z[1];
  square(x, y);
  cube(x, z);
  volatile double used = y[0] + z[0];
  const char *metric = getenv("POSEIDON_KAPPA") ? argv[2] : argv[1];
  if (const char *eps = getenv("POSEIDON_KAPPA_EPS"))
    metric = argv[atof(eps) < 5e-3 ? 3 : atof(eps) < 5e-2 ? 4 : 5];
  if (!strcmp(metric, "fail"))
    return 1;
  poseidon_metric("given", atof(metric));
}

// SLOPE2: -> Kappa = 2.000000e+00 (ok){{$}}
// WRITTEN: Kappa = {{2|1\.9999|2\.0000}}
// WRITTEN-NEXT: KappaMark = ok
// NOBASE: poseidon-kappa: error: the metric of an unperturbed run is nan, so no condition number can be measured
// LOST: [poseidon] could not read the profile {{.*}}/p/_Z6squarePKdPd.fpprofile to add its condition number
