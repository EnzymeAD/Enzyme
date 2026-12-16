// RUN: if [ %llvmver -ge 15 ]; then %clang -std=c11 -O1 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli - ; fi
// RUN: if [ %llvmver -ge 15 ]; then %clang -std=c11 -O2 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli - ; fi
// RUN: if [ %llvmver -ge 15 ]; then %clang -std=c11 -O3 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli - ; fi
// RUN: if [ %llvmver -ge 15 ]; then %clang -std=c11 -O1 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -enzyme-inline=1 -S | %lli - ; fi
// RUN: if [ %llvmver -ge 15 ]; then %clang -std=c11 -O2 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -enzyme-inline=1 -S | %lli - ; fi
// RUN: if [ %llvmver -ge 15 ]; then %clang -std=c11 -O3 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -enzyme-inline=1 -S | %lli - ; fi

// A derivative with a preallocated tape takes the memory for its loop caches
// and for the tape of split mode from a buffer of the caller. The size of the
// buffer is a function of the arguments, here of the trip count `n`.

#include "../test_utils.h"

double sin(double);
double cos(double);

extern int enzyme_tapebuffer, enzyme_preallocated_tape;
void __enzyme_autodiff(void *, ...);
void *__enzyme_augmentfwd(void *, ...);
void __enzyme_reverse(void *, ...);
unsigned long __enzyme_tapesize(void *, ...);
unsigned long __enzyme_augmenttapesize(void *, ...);
unsigned long __enzyme_reversetapesize(void *, ...);

#define N 7

// Not inlined: its caches are a slice of the buffer of `f`.
__attribute__((noinline)) static double inner(const double *restrict x,
                                              long n) {
  double s = 1.0;
  for (long i = 0; i < n; i++)
    s = sin(s) * x[i] + 0.5 * s;
  return s;
}

void f(const double *restrict x, double *restrict out, long n) {
  double a = inner(x, n);
  double v = 0.0;
  for (long i = 0; i < n - 1; i++)
    v = cos(v + a) * x[i];
  *out = a * v;
}

static void init(double *x, double *dx, double *out, double *dout) {
  for (long i = 0; i < N; i++) {
    x[i] = 0.3 + 0.1 * i;
    dx[i] = 0.0;
  }
  *out = 0.0;
  *dout = 1.0;
}

// Memory that is aligned to 16 bytes
static double _Complex storage[3][256];

int main() {
  double x[N], out, dout;
  double expected[N], combined[N], split[N];

  // Reference: the derivative allocates its caches itself.
  init(x, expected, &out, &dout);
  __enzyme_autodiff((void *)f, enzyme_dup, x, expected, enzyme_dup, &out,
                    &dout, enzyme_const, (long)N);
  double primal = out;

  // Combined mode
  init(x, combined, &out, &dout);
  unsigned long bytes =
      __enzyme_tapesize((void *)f, enzyme_dup, x, combined, enzyme_dup, &out,
                        &dout, enzyme_const, (long)N);
  // One double for each iteration of a loop, at the least
  if (bytes < N * sizeof(double) || bytes > sizeof(storage[0])) {
    fprintf(stderr, "unexpected tape size %lu\n", bytes);
    abort();
  }
  // The size follows the trip count.
  unsigned long fewer =
      __enzyme_tapesize((void *)f, enzyme_dup, x, combined, enzyme_dup, &out,
                        &dout, enzyme_const, (long)(N - 4));
  if (fewer >= bytes) {
    fprintf(stderr, "tape size %lu is not below %lu\n", fewer, bytes);
    abort();
  }
  __enzyme_autodiff((void *)f, enzyme_dup, x, combined, enzyme_dup, &out,
                    &dout, enzyme_const, (long)N, enzyme_tapebuffer,
                    (void *)storage[0]);
  APPROX_EQ(out, primal, 1e-12);
  for (long i = 0; i < N; i++)
    APPROX_EQ(combined[i], expected[i], 1e-12);

  // Split mode: the forward pass and the reverse pass each take a buffer.
  init(x, split, &out, &dout);
  unsigned long fwdbytes =
      __enzyme_augmenttapesize((void *)f, enzyme_dup, x, split, enzyme_dup,
                               &out, &dout, enzyme_const, (long)N);
  if (fwdbytes < N * sizeof(double) || fwdbytes > sizeof(storage[1])) {
    fprintf(stderr, "unexpected forward tape size %lu\n", fwdbytes);
    abort();
  }
  void *tape = __enzyme_augmentfwd((void *)f, enzyme_dup, x, split, enzyme_dup,
                                   &out, &dout, enzyme_const, (long)N,
                                   enzyme_tapebuffer, (void *)storage[1]);
  APPROX_EQ(out, primal, 1e-12);
  dout = 1.0;
  unsigned long revbytes = __enzyme_reversetapesize(
      (void *)f, enzyme_preallocated_tape, enzyme_dup, x, split, enzyme_dup,
      &out, &dout, enzyme_const, (long)N, tape);
  if (revbytes > sizeof(storage[2])) {
    fprintf(stderr, "unexpected reverse tape size %lu\n", revbytes);
    abort();
  }
  __enzyme_reverse((void *)f, enzyme_preallocated_tape, enzyme_dup, x, split,
                   enzyme_dup, &out, &dout, enzyme_const, (long)N, tape,
                   enzyme_tapebuffer, (void *)storage[2]);
  for (long i = 0; i < N; i++)
    APPROX_EQ(split[i], expected[i], 1e-12);

  return 0;
}
