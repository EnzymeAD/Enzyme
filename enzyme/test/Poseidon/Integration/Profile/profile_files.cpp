// RUN: rm -rf %t && mkdir -p %t/idle %t/refused/_Z1fPKdPdi.fpprofile
// RUN: %poseidon_clangxx -O2 -poseidon-profile-generate -poseidon-cache=%t/c %s -o %t/gen
// RUN: env POSEIDON_PROFILE_DIR=%t/one %t/gen run
// RUN: env MEANWHILE="%t/gen run" POSEIDON_PROFILE_DIR=%t/two %t/gen run
// RUN: ls -A %t/two | count 1
// RUN: diff -r %t/one %t/two
// RUN: echo "CanonicalHash = 0" > %t/idle/_Z1fPKdPdi.fpprofile
// RUN: env MEANWHILE="%t/gen run" POSEIDON_PROFILE_DIR=%t/idle %t/gen
// RUN: diff -r %t/one %t/idle
// RUN: not env POSEIDON_PROFILE_DIR=%t/refused %t/gen run 2>&1 | FileCheck --check-prefix=REFUSED %s
// RUN: ls -A %t/refused | count 1

// A profile is written through a file no other process has, even one with this
// process's id (42), as of another host or container, that writes the same
// profile meanwhile. A process that did not execute the site replaces the
// profile of other code, and not the one a process that did writes meanwhile.
// A profile that cannot be put in place stops the run and leaves nothing else
// behind.

#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <unistd.h>

pid_t getpid() noexcept { return 42; }

// What another process does just before this one moves a file.
int rename(const char *from, const char *to) noexcept {
  if (const char *command = getenv("MEANWHILE")) {
    setenv("COMMAND", command, 1);
    unsetenv("MEANWHILE");
    if (system("$COMMAND"))
      abort();
  }
  return renameat(AT_FDCWD, from, AT_FDCWD, to);
}

__attribute__((poseidon_optimize)) void f(const double *x, double *y, int n) {
  for (int i = 0; i < n; ++i)
    y[i] = x[i] * x[i] + 0.5;
}

int main(int argc, char **) {
  double *x = (double *)calloc(8, sizeof(double)), *y = x + 4;
  if (argc > 1)
    f(x, y, 4);
}

// REFUSED: [poseidon] could not write profile file:
// REFUSED-NEXT: {{.*}}/refused/_Z1fPKdPdi.fpprofile{{$}}
// REFUSED-NEXT: (Is a directory;
