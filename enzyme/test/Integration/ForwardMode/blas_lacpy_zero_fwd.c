// clang-format off
// RUN: if [ %llvmver -ge 12 ]; then %clang -O0 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O1 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O3 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme -mllvm -enzyme-inline=1 | %lli - ; fi
// clang-format on

// lacpy overwrites the selected part of B, so copying a constant A has to
// clear that part of the shadow of B without reading it: the shadow of a
// matrix that is about to be overwritten need not be initialized.

#define ENZ_HEADERS 1
#include "../test_utils.h"
#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern int enzyme_dup, enzyme_const;
void __enzyme_fwddiff(void *, ...);

static inline int is_eq(char c, char u) {
  return c == u || c == (char)(u + 32);
}

__attribute__((noinline)) void dlacpy_(const char *uplo, const int *m,
                                       const int *n, const double *A,
                                       const int *lda, double *B,
                                       const int *ldb, size_t l1) {
  (void)l1;
  int up = is_eq(*uplo, 'U'), lo = is_eq(*uplo, 'L');
  for (int j = 0; j < *n; j++)
    for (int i = 0; i < *m; i++)
      if ((!up && !lo) || (up && i <= j) || (lo && i >= j))
        B[i + j * *ldb] = A[i + j * *lda];
}

static void w_dlacpy(int uplo, int m, int n, double *A, double *B, int ld) {
  char u = (char)uplo;
  dlacpy_(&u, &m, &n, A, &ld, B, &ld, 1);
}

enum { LD = 7, MAXN = 6, LEN = LD * MAXN };

// Whether entry (i, j) of an m x n matrix belongs to the part selected by
// uplo: 'U', 'L', or anything else for all of it.
static int in_part(char uplo, int m, int n, int i, int j) {
  if (i >= m || j >= n)
    return 0;
  if (uplo == 'U')
    return i <= j;
  if (uplo == 'L')
    return i >= j;
  return 1;
}

int main(void) {
  double A[LEN], B[LEN], dB[LEN];
  for (int i = 0; i < LEN; i++)
    A[i] = 0.5 + 0.01 * i;

  // The upper or the lower part, or all of B for any other uplo. The matrix
  // need not be square.
  const char uplos[] = {'U', 'u', 'L', 'l', 'A', 'G'};
  const int dims[][2] = {{4, 5}, {5, 3}, {4, 4}};
  for (int ui = 0; ui < 6; ui++)
    for (int di = 0; di < 3; di++) {
      char uplo = uplos[ui];
      char part = is_eq(uplo, 'U') ? 'U' : is_eq(uplo, 'L') ? 'L' : 'A';
      int m = dims[di][0], n = dims[di][1];
      memset(B, 0, sizeof(B));
      // The shadow is NaN and Inf where it is overwritten, and a marker
      // everywhere else, which must not be touched.
      for (int j = 0; j < MAXN; j++)
        for (int i = 0; i < LD; i++)
          dB[i + j * LD] = in_part(part, m, n, i, j)
                               ? ((i + j) % 2 ? NAN : INFINITY)
                               : 100.0 + i + j * LD;
      __enzyme_fwddiff((void *)w_dlacpy, enzyme_const, (int)uplo, enzyme_const,
                       m, enzyme_const, n, enzyme_const, A, enzyme_dup, B, dB,
                       enzyme_const, (int)LD);
      for (int j = 0; j < MAXN; j++)
        for (int i = 0; i < LD; i++) {
          double want = in_part(part, m, n, i, j) ? 0.0 : 100.0 + i + j * LD;
          double got = dB[i + j * LD];
          if (!(got == want)) {
            fprintf(stderr,
                    "FAIL dlacpy uplo=%c m=%d n=%d (%d,%d): got %g want %g\n",
                    uplo, m, n, i, j, got, want);
            abort();
          }
          double pwant = in_part(part, m, n, i, j) ? A[i + j * LD] : 0.0;
          if (B[i + j * LD] != pwant) {
            fprintf(stderr, "FAIL dlacpy primal uplo=%c (%d,%d)\n", uplo, i, j);
            abort();
          }
        }
    }
  return 0;
}
