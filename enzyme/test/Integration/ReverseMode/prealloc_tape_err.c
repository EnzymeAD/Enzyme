// RUN: if [ %llvmver -ge 15 ]; then %clang -std=c11 -O1 %s -S -emit-llvm -o - | not %opt - %OPloadEnzyme %enzyme -S 2>&1 | FileCheck %s; fi
// RUN: if [ %llvmver -ge 15 ]; then %clang -std=c11 -O2 %s -S -emit-llvm -o - | not %opt - %OPloadEnzyme %enzyme -S 2>&1 | FileCheck %s; fi
// RUN: if [ %llvmver -ge 15 ]; then %clang -std=c11 -O3 %s -S -emit-llvm -o - | not %opt - %OPloadEnzyme %enzyme -S 2>&1 | FileCheck %s; fi

// The number of iterations of the loop is not known before it runs, so the
// memory for its cache cannot be allocated by the caller.

extern int enzyme_dup, enzyme_tapebuffer;

void __enzyme_autodiff(void *, ...);

void f(const double *restrict x, double *restrict out) {
  double s = x[0];
  while (s < 2.0)
    s = s * (1.0 + x[0] * x[0]) + x[0];
  *out = s;
}

void df(double *x, double *dx, double *out, double *dout, void *buffer) {
  __enzyme_autodiff((void *)f, enzyme_dup, x, dx, enzyme_dup, out, dout,
                    enzyme_tapebuffer, buffer);
}

// CHECK: cannot preallocate the cache{{.*}}of diffef: the trip count of the loop{{.*}}is not known before the loop runs
