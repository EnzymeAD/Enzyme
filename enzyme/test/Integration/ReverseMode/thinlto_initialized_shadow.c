// REQUIRES: lld
// The shadow of a global with a nonzero initializer need not be zero: integer
// data keeps its value. Under ThinLTO, the object file that defines such a
// global defines <name>_shadow with that initializer at pre-link, even when it
// does not differentiate through the global itself. The other object files
// give the shadow a zero-initialized common symbol, which that definition
// prevails over.

// cfg is defined (with its enzyme_type, as flang emits for a COMMON block) by
// the library object, which does not differentiate. main differentiates
// x * cfg.d and reads the shared shadow by name.
// RUN: if [ %llvmver -ge 20 ]; then sed -n 's#^// IR: ##p' %s > %t.lib.ll; fi
// RUN: if [ %llvmver -ge 20 ]; then %clang -O2 -flto=thin %loadClangEnzyme -c -x ir %t.lib.ll -o %t.lib.o; fi
// RUN: if [ %llvmver -ge 20 ]; then %clang -std=c11 -O2 -flto=thin %loadClangEnzyme -c %s -o %t.main.o; fi
// RUN: if [ %llvmver -ge 20 ]; then %clang -O2 -flto=thin %linkLLDEnzyme %t.main.o %t.lib.o -o %t && %t | FileCheck %s; fi
// RUN: if [ %llvmver -ge 20 ]; then llvm-nm %t | FileCheck %s --check-prefix=NM; fi
// CHECK: shadow n 3
// CHECK-NEXT: grad 2.000000
// CHECK-NEXT: shadow d 5.000000
// NM: {{[0-9a-f]+}} D cfg_shadow

// The library object: cfg = {n = 3, d = 2.0}, every byte typed.
// IR: target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
// IR: target triple = "x86_64-unknown-linux-gnu"
// IR: %struct.cfg_t = type { i64, double }
// IR: @cfg = global %struct.cfg_t { i64 3, double 2.000000e+00 }, align 8, !enzyme_type !0
// IR: !0 = !{!"Unknown", i32 -1, !1}
// IR: !1 = !{!"Pointer", i32 0, !2, i32 1, !2, i32 2, !2, i32 3, !2, i32 4, !2, i32 5, !2, i32 6, !2, i32 7, !2, i32 8, !3}
// IR: !2 = !{!"Integer"}
// IR: !3 = !{!"Float@double"}

#include <stdio.h>

struct cfg_t {
  long n;
  double d;
};
extern struct cfg_t cfg;
extern struct cfg_t cfg_shadow;

double __enzyme_autodiff(void *, ...);

// noinline keeps the shadow of cfg from being localized to an alloca in the
// combined reverse pass.
__attribute__((noinline)) void step(double *x) { *x = *x * cfg.d; }
double f(double x) {
  step(&x);
  return x;
}

int main() {
  printf("shadow n %ld\n", cfg_shadow.n);
  printf("grad %f\n", __enzyme_autodiff((void *)f, 5.0));
  printf("shadow d %f\n", cfg_shadow.d);
  return 0;
}
