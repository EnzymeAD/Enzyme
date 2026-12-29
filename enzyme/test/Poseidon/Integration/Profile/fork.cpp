// RUN: rm -rf %t && mkdir %t
// RUN: %poseidon_clangxx -O2 -poseidon-profile-generate -poseidon-cache=%t/c %s -o %t/gen
// RUN: env POSEIDON_PROFILE_DIR=%t/idle %t/gen | FileCheck --check-prefix=OUT %s
// RUN: FileCheck --check-prefix=PARENT %s < %t/idle/_Z1fPKdPdi.fpprofile
// RUN: env POSEIDON_PROFILE_DIR=%t/busy %t/gen work | FileCheck --check-prefix=OUT %s
// RUN: FileCheck --check-prefix=CHILD %s < %t/busy/_Z1fPKdPdi.fpprofile

// A process forked while other threads allocate can itself allocate and exit,
// and writes a profile of what it ran itself, if anything, without what its
// parent had recorded at the fork.

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

__attribute__((poseidon_optimize)) void f(const double *x, double *y, int n) {
  for (int i = 0; i < n; ++i)
    y[i] = x[i] * x[i] + 0.5;
}

static std::atomic<bool> stop{false};

static void allocate() {
  while (!stop) {
    void *volatile p = malloc(64);
    free(p);
  }
}

// Whether a child that allocates and exits does so.
static bool forks() {
  const pid_t child = fork();
  if (!child) {
    alarm(20);
    void *volatile p = malloc(64);
    exit(!p);
  }
  int status = 0;
  waitpid(child, &status, 0);
  return WIFEXITED(status) && !WEXITSTATUS(status);
}

int main(int argc, char **) {
  std::vector<double> x(4, 3.0), y(4);
  f(x.data(), y.data(), 4);

  std::vector<std::thread> threads;
  for (int i = 0; i < 8; ++i)
    threads.emplace_back(allocate);
  int hung = 0;
  for (int i = 0; i < 100 && !hung; ++i)
    hung += !forks();
  stop = true;
  for (std::thread &t : threads)
    t.join();
  printf("%d children hung\n", hung);
  fflush(stdout);

  // A child that exits after its parent, which then holds no end of the pipe.
  int ends[2];
  if (pipe(ends))
    return 1;
  if (!fork()) {
    if (argc > 1)
      f(y.data(), x.data(), 4);
    close(ends[1]);
    char c;
    return read(ends[0], &c, 1);
  }
  f(x.data(), y.data(), 4);
}

// OUT: 0 children hung
// PARENT: MaxRes = 9.5
// PARENT: Exec = 8
// CHILD: MinRes = 9.075{{0+}}e+01
// CHILD: Exec = 4
