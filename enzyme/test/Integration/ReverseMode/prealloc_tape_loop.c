// RUN: if [ %llvmver -ge 15 ]; then %clang -std=c11 -O1 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli - ; fi
// RUN: if [ %llvmver -ge 15 ]; then %clang -std=c11 -O2 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli - ; fi
// RUN: if [ %llvmver -ge 15 ]; then %clang -std=c11 -O3 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli - ; fi

// A function that is not inlined is called in every iteration of a loop, and
// its derivative needs a part of the tape buffer for each call. The size of
// that part and the trip count of the loop follow from the arguments, so the
// buffer has one slot per iteration.

#include "../test_utils.h"

extern int enzyme_tapebuffer, enzyme_preallocated_tape;
void __enzyme_autodiff(void *, ...);
void *__enzyme_augmentfwd(void *, ...);
void __enzyme_reverse(void *, ...);
unsigned long __enzyme_tapesize(void *, ...);
unsigned long __enzyme_augmenttapesize(void *, ...);
unsigned long __enzyme_reversetapesize(void *, ...);

#define N 6

#define M 5

double sin(double);

__attribute__((noinline)) static double inner(const double *restrict x,
                                              double s, long m) {
  for (long j = 0; j < m; j++)
    s = sin(s) * x[j] + 0.5 * s;
  return s;
}

void f(const double *restrict x, double *restrict out, long n, long m) {
  double s = 1.0;
  for (long i = 0; i < n; i++)
    s = inner(x + i, s, m) + x[i];
  *out = s;
}

static void init(double *x, double *dx, double *out, double *dout) {
  for (long i = 0; i < N + M; i++) {
    x[i] = 0.3 + 0.05 * i;
    dx[i] = 0.0;
  }
  *out = 0.0;
  *dout = 1.0;
}

// Memory that is aligned to 16 bytes
static double _Complex storage[2][256];


int main() {
  double x[N + M], out, dout;
  double expected[N + M], split[N + M];

  // Reference: the derivative allocates its memory itself.
  init(x, expected, &out, &dout);
  __enzyme_autodiff((void *)f, enzyme_dup, x, expected, enzyme_dup, &out,
                    &dout, enzyme_const, (long)N, enzyme_const, (long)M);
  double primal = out;

  init(x, split, &out, &dout);
  unsigned long fwdbytes =
      __enzyme_augmenttapesize((void *)f, enzyme_dup, x, split, enzyme_dup,
                               &out, &dout, enzyme_const, (long)N, enzyme_const, (long)M);
  if (fwdbytes < N * M * sizeof(double) || fwdbytes > sizeof(storage[0])) {
    fprintf(stderr, "unexpected forward tape size %lu\n", fwdbytes);
    abort();
  }
  void *tape = __enzyme_augmentfwd((void *)f, enzyme_dup, x, split, enzyme_dup,
                                   &out, &dout, enzyme_const, (long)N, enzyme_const, (long)M,
                                   enzyme_tapebuffer, (void *)storage[0]);
  APPROX_EQ(out, primal, 1e-12);
  dout = 1.0;
  unsigned long revbytes = __enzyme_reversetapesize(
      (void *)f, enzyme_preallocated_tape, enzyme_dup, x, split, enzyme_dup,
      &out, &dout, enzyme_const, (long)N, enzyme_const, (long)M, tape);
  if (revbytes > sizeof(storage[1])) {
    fprintf(stderr, "unexpected reverse tape size %lu\n", revbytes);
    abort();
  }
  __enzyme_reverse((void *)f, enzyme_preallocated_tape, enzyme_dup, x, split,
                   enzyme_dup, &out, &dout, enzyme_const, (long)N, enzyme_const, (long)M, tape,
                   enzyme_tapebuffer, (void *)storage[1]);
  for (long i = 0; i < N + M; i++)
    APPROX_EQ(split[i], expected[i], 1e-12);


  // Combined mode
  double combined[N + M];
  init(x, combined, &out, &dout);
  unsigned long bytes =
      __enzyme_tapesize((void *)f, enzyme_dup, x, combined, enzyme_dup, &out,
                        &dout, enzyme_const, (long)N, enzyme_const, (long)M);
  if (bytes < N * M * sizeof(double) || bytes > sizeof(storage[0])) {
    fprintf(stderr, "unexpected tape size %lu\n", bytes);
    abort();
  }
  __enzyme_autodiff((void *)f, enzyme_dup, x, combined, enzyme_dup, &out,
                    &dout, enzyme_const, (long)N, enzyme_const, (long)M,
                    enzyme_tapebuffer, (void *)storage[0]);
  for (long i = 0; i < N + M; i++)
    APPROX_EQ(combined[i], expected[i], 1e-12);
  return 0;
}
