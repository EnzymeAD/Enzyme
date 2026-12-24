// RUN: rm -rf %t && mkdir -p %t/plugin %t/path
// RUN: cp %enzyme_binary_dir/Enzyme/ClangEnzyme-*%shlibext %t/plugin/plugin%shlibext
// RUN: %clang -O1 -fplugin=%t/plugin/plugin%shlibext %s -o %t/run
// RUN: %clang -c -DLIBRARY='"program"' %s -o %t/own.o
// RUN: %clang -O1 -fplugin=%t/plugin/plugin%shlibext %s %t/own.o -o %t/own
// RUN: not --crash %t/run 2>&1 | FileCheck --check-prefix=MISSING -DDIR=%t %s
// RUN: %clang -shared -fPIC -DLIBRARY='"beside the plugin"' %s -o %t/plugin/libposeidon_gemm_cuda.so
// RUN: %t/run | FileCheck --check-prefix=PLUGIN %s
// RUN: %clang -shared -fPIC -DLIBRARY='"on the path"' %s -o %t/path/libposeidon_gemm_cuda.so
// RUN: env LD_LIBRARY_PATH=%t/path %t/run | FileCheck --check-prefix=PATH %s
// RUN: not --crash env LD_LIBRARY_PATH=%t/path %t/run tcec 2>&1 | FileCheck --check-prefix=NOENTRY %s
// RUN: %t/own | FileCheck --check-prefix=OWN %s

// The host module of a CUDA program that calls a GEMM runtime, linked without
// it as a C program: the library is opened at the first call, by its name
// before the one beside the plugin, and an entry the program defines wins. A
// library or an entry that is missing stops the program.

// MISSING: [poseidon] cannot open libposeidon_gemm_cuda.so, which has the matrix products this program calls (libposeidon_gemm_cuda.so: cannot open shared object file: No such file or directory; [[DIR]]/plugin/libposeidon_gemm_cuda.so: cannot open shared object file: No such file or directory); add its directory to LD_LIBRARY_PATH
// PLUGIN: beside the plugin: 2 x 3 x 5, ld 7 11 13, order 0 1 0, 0.5 0.25, 10 moduli
// PLUGIN-NEXT: beside the plugin: 2 x 3 x 5, ld 7 11 13, order 0 1 0, 0.5 0.25, 9 moduli
// PATH: on the path: 2 x 3 x 5
// NOENTRY: [poseidon] libposeidon_gemm_cuda.so has no __poseidon_tcec_dgemm ({{.*}}undefined symbol: __poseidon_tcec_dgemm)
// OWN: program: 2 x 3 x 5

#include <stdio.h>

#define PARAMETERS                                                             \
  double *C, const double *A, const double *B, int M, int Ncols, int K,        \
      int lda, int ldb, int ldc, int aColMajor, int bColMajor, int cColMajor,  \
      double alpha, double beta, void *stream

#ifdef LIBRARY
void __poseidon_ozakiii_dgemm(PARAMETERS, int moduli) {
  if (A == C + 1 && B == C + 2 && stream == C + 3)
    printf("%s: %d x %d x %d, ld %d %d %d, order %d %d %d, %g %g, %d moduli\n",
           LIBRARY, M, Ncols, K, lda, ldb, ldc, aColMajor, bColMajor, cColMajor,
           alpha, beta, moduli);
}
#else
void __poseidon_ozakiii_dgemm(PARAMETERS, int moduli);
void __poseidon_tcec_dgemm(PARAMETERS, int mode);

// A module that registers device code is a CUDA program's host module.
void *__cudaRegisterFatBinary(void *image) { return image; }

int main(int argc, char **argv) {
  double x[4];
  if (argc > 1)
    __poseidon_tcec_dgemm(x, x + 1, x + 2, 2, 3, 5, 7, 11, 13, 0, 1, 0, 0.5,
                          0.25, x + 3, 3);
  __poseidon_ozakiii_dgemm(x, x + 1, x + 2, 2, 3, 5, 7, 11, 13, 0, 1, 0, 0.5,
                           0.25, x + 3, 10);
  __poseidon_ozakiii_dgemm(x, x + 1, x + 2, 2, 3, 5, 7, 11, 13, 0, 1, 0, 0.5,
                           0.25, x + 3, 9);
  return 0;
}
#endif
