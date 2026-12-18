// RUN: %clang -std=c11 -O1 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -
// RUN: %clang -std=c11 -O2 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -
// RUN: %clang -std=c11 -O3 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -
// RUN: %clang -std=c11 -O1 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme --enzyme-inline=1 -S | %lli -
// RUN: %clang -std=c11 -O2 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme --enzyme-inline=1 -S | %lli -
// RUN: %clang -std=c11 -O3 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme --enzyme-inline=1 -S | %lli -

// The values the reverse pass needs from `kind` and `weight` are loaded in the
// innermost loop, under a condition, but only depend on the outer loops. Their
// caches have a slot per iteration of the loops they vary in, which the
// reverse pass has to index with the counters of those loops only.

#include "../test_utils.h"

#define K 5
#define M 4
#define N 6

void __enzyme_autodiff(void *, ...);
int enzyme_const, enzyme_dup;

__attribute__((noinline)) double term(double *restrict x, int *restrict kind,
                                      double *restrict weight, int steps) {
  double sum = 0;
  for (int s = 0; s < steps; s++)
    for (int k = 0; k < K; k++)
      for (int j = 0; j < M; j++)
        // The trip count of this loop depends on the loop around it.
        for (int i = j; i < N; i++) {
          if (i == 2 * j)
            continue;
          double c;
          if (kind[k] == 3)
            c = 2;
          else if (kind[k] == 4)
            c = 5;
          else
            c = weight[K * M + s];
          sum += x[i + N * j] * x[i + N * j] * c * weight[k + K * j];
        }
  return sum;
}

double model(double *restrict x, int *restrict kind, double *restrict weight,
             int steps) {
  double sum = 0;
  for (int rep = 0; rep < 2; rep++) {
    sum += term(x, kind, weight, steps);
    // Overwriting the inputs forces `term` to cache what it read from them.
    for (int k = 0; k < K; k++)
      kind[k] = 7 - kind[k];
    for (int n = 0; n < K * M + steps; n++)
      weight[n] += 0.5;
  }
  return sum;
}

static double coefficient(const int *kind, const double *weight, int i, int j,
                          int steps) {
  double total = 0;
  if (i < j || i == 2 * j)
    return 0;
  for (int s = 0; s < steps; s++)
    for (int k = 0; k < K; k++) {
      double c = kind[k] == 3 ? 2 : kind[k] == 4 ? 5 : weight[K * M + s];
      total += c * weight[k + K * j];
    }
  return total;
}

int main() {
  enum { STEPS = 3 };
  double x[N * M], dx[N * M] = {0}, expected[N * M] = {0};
  int kind[K];
  double weight[K * M + STEPS];
  for (int n = 0; n < N * M; n++)
    x[n] = 1 + 0.25 * n;
  for (int k = 0; k < K; k++)
    kind[k] = 2 + k % 3;
  for (int n = 0; n < K * M + STEPS; n++)
    weight[n] = 0.5 + 0.125 * n;

  for (int rep = 0; rep < 2; rep++) {
    for (int j = 0; j < M; j++)
      for (int i = 0; i < N; i++)
        expected[i + N * j] +=
            2 * x[i + N * j] * coefficient(kind, weight, i, j, STEPS);
    for (int k = 0; k < K; k++)
      kind[k] = 7 - kind[k];
    for (int n = 0; n < K * M + STEPS; n++)
      weight[n] += 0.5;
  }
  for (int rep = 0; rep < 2; rep++) {
    for (int k = 0; k < K; k++)
      kind[k] = 7 - kind[k];
    for (int n = 0; n < K * M + STEPS; n++)
      weight[n] -= 0.5;
  }

  __enzyme_autodiff((void *)model, enzyme_dup, x, dx, enzyme_const, kind,
                    enzyme_const, weight, STEPS);

  for (int n = 0; n < N * M; n++)
    APPROX_EQ(dx[n], expected[n], 1e-10);
  return 0;
}
