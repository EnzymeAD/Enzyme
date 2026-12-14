// clang-format off
// RUN: if [ %llvmver -ge 20 ]; then %clang -std=c11 -O3 -flto %loadClangEnzyme -c %s -S -emit-llvm -o - | FileCheck %s --check-prefix=PRELINK; fi
// RUN: if [ %llvmver -ge 20 ]; then %clang -std=c11 -O3 -flto %loadClangEnzyme -c %s -emit-llvm -o %t.bc && %opt %loadLLDEnzymeOpt -passes="internalize,lto<O3>" -internalize-public-api-list=main %t.bc -S -o - | FileCheck %s; fi
// RUN: if [ %llvmver -ge 20 ]; then %clang -std=c11 -O3 -flto %loadClangEnzyme -c %s -emit-llvm -o %t.bc && %opt %loadLLDEnzymeOpt -passes="internalize,lto<O3>" -internalize-public-api-list=main %t.bc -S -o - | %lli -; fi
// clang-format on

// The full LTO pre-link defers differentiation to the link, so it must not
// vectorize or unroll the loop Enzyme will differentiate there. The post-link
// vectorizes after Enzyme instead.

// PRELINK-LABEL: define {{.*}} @square(
// PRELINK-NOT: x double>
// PRELINK: ret void
// PRELINK: "enzyme-deferred-vectorization"
// PRELINK: !"llvm.loop.unroll.disable"

// CHECK-NOT: enzyme-deferred-vectorization
// CHECK-NOT: enzyme.deferred.unroll
// CHECK: x double>

extern void abort(void);
void __enzyme_autodiff(void *, ...);
int enzyme_dup, enzyme_const;

#define N 1000

__attribute__((noinline)) void square(const double *restrict x,
                                      double *restrict y, int n) {
  for (int i = 0; i < n; i++)
    y[i] = x[i] * x[i];
}

int main(void) {
  static double x[N], dx[N], y[N], dy[N];
  for (int i = 0; i < N; i++) {
    x[i] = 0.5 * i;
    dx[i] = 0;
    dy[i] = 1;
  }
  __enzyme_autodiff((void *)square, enzyme_dup, x, dx, enzyme_dup, y, dy,
                    enzyme_const, N);
  for (int i = 0; i < N; i++)
    if (dx[i] != 2 * x[i])
      abort();
  return 0;
}
