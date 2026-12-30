// RUN: if [ %llvmver -ge 12 ]; then %clang -O0 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi

#define ENZ_HEADERS 1
#include "../test_utils.h"
#include <math.h>
#include <sys/mman.h>
#include <unistd.h>

extern int enzyme_runtime_activity;
extern void __enzyme_autodiff(void *, ...);

static inline int midx(int cm, int r, int c, int ld) {
  return cm ? (r + c * ld) : (r * ld + c);
}

// Interchanges row k of the n columns of A with row ipiv[k], for k from k1 to
// k2, as LAPACK does.
static void ref_laswp(int cm, int n, double *A, int lda, int k1, int k2,
                      const int *ipiv, int incx) {
  if (incx == 0)
    return;
  int ix = incx > 0 ? k1 : k1 + (k1 - k2) * incx;
  for (int t = 0; t <= k2 - k1; t++) {
    int i = incx > 0 ? k1 + t : k2 - t;
    int ip = ipiv[ix - 1];
    for (int j = 0; j < n; j++) {
      double tmp = A[midx(cm, i - 1, j, lda)];
      A[midx(cm, i - 1, j, lda)] = A[midx(cm, ip - 1, j, lda)];
      A[midx(cm, ip - 1, j, lda)] = tmp;
    }
    ix += incx;
  }
}

__attribute__((noinline)) void dlaswp_(const int *n, double *A, const int *lda,
                                       const int *k1, const int *k2,
                                       const int *ipiv, const int *incx) {
  ref_laswp(1, *n, A, *lda, *k1, *k2, ipiv, *incx);
}
__attribute__((noinline)) void cblas_dlaswp(int lay, int n, double *A, int lda,
                                            int k1, int k2, const int *ipiv,
                                            int incx) {
  ref_laswp(lay == 102, n, A, lda, k1, k2, ipiv, incx);
}

enum { M = 5, N = 3, LDA = 7, SZ = LDA * LDA, COUNT = 3, NP = 8 };

static void w_dlaswp(int n, double *A, int lda, int k1, int k2, const int *ipiv,
                     int incx) {
  dlaswp_(&n, A, &lda, &k1, &k2, ipiv, &incx);
}
static void w_cblas(int lay, int n, double *A, int lda, int k1, int k2,
                    const int *ipiv, int incx) {
  cblas_dlaswp(lay, n, A, lda, k1, k2, ipiv, incx);
}
// The arguments of the call, among which np pivots, are overwritten after it,
// so that the reverse pass has to use copies of them.
__attribute__((noinline)) static void w_overwrite(int *n, double *A, int *lda,
                                                  int *k1, int *k2, int *ipiv,
                                                  int *incx, int np) {
  dlaswp_(n, A, lda, k1, k2, ipiv, incx);
  for (int i = 0; i < np; i++)
    ipiv[i] = 1;
  *n = *lda = *k1 = *k2 = *incx = 1;
}
// The same with the call in a function of its own, so that the copies are
// passed from the forward pass of that function to its reverse pass.
__attribute__((noinline)) static void w_inner(int *n, double *A, int *lda,
                                              int *k1, int *k2, int *ipiv,
                                              int *incx) {
  dlaswp_(n, A, lda, k1, k2, ipiv, incx);
}
static void w_split(int *n, double *A, int *lda, int *k1, int *k2, int *ipiv,
                    int *incx, int np) {
  w_inner(n, A, lda, k1, k2, ipiv, incx);
  for (int i = 0; i < np; i++)
    ipiv[i] = 1;
  *n = *lda = *k1 = *k2 = *incx = 1;
}
// The call is in a loop, every iteration of which overwrites its arguments
// with the next k1, k2, incx and NP pivots of args.
static void w_loop(int *n, double *A, int *lda, int *k1, int *k2, int *ipiv,
                   int *incx, const int *args) {
  for (int it = 0; it < COUNT; it++) {
    const int *a = args + it * (3 + NP);
    *k1 = a[0];
    *k2 = a[1];
    *incx = a[2];
    for (int i = 0; i < NP; i++)
      ipiv[i] = a[3 + i];
    dlaswp_(n, A, lda, k1, k2, ipiv, incx);
  }
}

// The number of pivots that laswp uses.
static int num_pivots(int k1, int k2, int incx) {
  int s = incx < 0 ? -incx : incx;
  return (s == 0 || k2 < k1) ? 0 : k1 + (k2 - k1) * s;
}

// Returns count integers that are followed by memory that cannot be accessed,
// so that reading more pivots than laswp uses is an error.
static int *alloc_pivots(int count) {
  size_t page = (size_t)sysconf(_SC_PAGESIZE);
  char *p = (char *)mmap(NULL, 2 * page, PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANON, -1, 0);
  if (p == MAP_FAILED || mprotect(p + page, page, PROT_NONE))
    abort();
  return (int *)(p + page) - count;
}

// The row that row k (from k1 to k2) is interchanged with is stored where
// laswp reads it.
static void set_pivots(int *ipiv, int k1, int k2, int incx, int shift) {
  int s = incx < 0 ? -incx : incx;
  for (int k = k1; s != 0 && k <= k2; k++)
    ipiv[k1 + (k - k1) * s - 1] = 1 + (3 * k + 1 + shift) % M;
}

// Applies to from, the row of the input that each row holds, what laswp is
// documented to do: it interchanges row k with row
// ipiv[k1 + (k - k1) * abs(incx)], for k from k1 to k2 if incx is positive and
// from k2 to k1 if it is negative.
static void interchange_rows(int *from, int k1, int k2, const int *ipiv,
                             int incx) {
  int s = incx < 0 ? -incx : incx;
  for (int t = 0; s != 0 && t <= k2 - k1; t++) {
    int k = incx > 0 ? k1 + t : k2 - t;
    int p = ipiv[k1 + (k - k1) * s - 1];
    int tmp = from[k - 1];
    from[k - 1] = from[p - 1];
    from[p - 1] = tmp;
  }
}

// Row r of the n columns of the output is row from[r] of the input, the
// adjoint of which is therefore that of row r of the output.
static void check(int cm, const int *from, const double *A0, const double *dA0,
                  const double *A, const double *dA) {
  double Ae[SZ], dAe[SZ];
  memcpy(Ae, A0, sizeof(Ae));
  memcpy(dAe, dA0, sizeof(dAe));
  for (int r = 0; r < M; r++)
    for (int c = 0; c < N; c++) {
      Ae[midx(cm, r, c, LDA)] = A0[midx(cm, from[r], c, LDA)];
      dAe[midx(cm, from[r], c, LDA)] = dA0[midx(cm, r, c, LDA)];
    }
  for (int i = 0; i < SZ; i++) {
    APPROX_EQ(A[i], Ae[i], 0.0);
    APPROX_EQ(dA[i], dAe[i], 0.0);
  }
}

int main(void) {
  const int incs[5] = {1, -1, 2, -2, 0}, k1s[2] = {1, 2}, k2s[2] = {4, 1};
  double A[SZ], dA[SZ], A0[SZ], dA0[SZ];
  for (int i = 0; i < SZ; i++) {
    A0[i] = 0.3 * i - 1.7;
    dA0[i] = 1.1 - 0.07 * i * i;
  }
  // mode 0: Fortran, 1: CBLAS column major, 2: CBLAS row major,
  // 3: Fortran with overwritten arguments, 4: Fortran with runtime activity,
  // 5: Fortran with arguments overwritten by the caller
  for (int mode = 0; mode < 6; mode++)
    for (int ii = 0; ii < 5; ii++)
      for (int ik1 = 0; ik1 < 2; ik1++)
        for (int ik2 = 0; ik2 < 2; ik2++) {
          int cm = (mode != 2);
          int incx = incs[ii], k1 = k1s[ik1], k2 = k2s[ik2];
          int n = N, lda = LDA, from[M];
          int np = num_pivots(k1, k2, incx);
          int *ipiv = alloc_pivots(np);
          set_pivots(ipiv, k1, k2, incx, 0);
          for (int r = 0; r < M; r++)
            from[r] = r;
          interchange_rows(from, k1, k2, ipiv, incx);
          memcpy(A, A0, sizeof(A));
          memcpy(dA, dA0, sizeof(dA));
          if (mode == 0)
            __enzyme_autodiff((void *)w_dlaswp, enzyme_const, n, enzyme_dup, A,
                              dA, enzyme_const, lda, enzyme_const, k1,
                              enzyme_const, k2, enzyme_const, ipiv,
                              enzyme_const, incx);
          else if (mode == 3)
            __enzyme_autodiff((void *)w_overwrite, enzyme_const, &n, enzyme_dup,
                              A, dA, enzyme_const, &lda, enzyme_const, &k1,
                              enzyme_const, &k2, enzyme_const, ipiv,
                              enzyme_const, &incx, enzyme_const, np);
          else if (mode == 5)
            __enzyme_autodiff((void *)w_split, enzyme_const, &n, enzyme_dup, A,
                              dA, enzyme_const, &lda, enzyme_const, &k1,
                              enzyme_const, &k2, enzyme_const, ipiv,
                              enzyme_const, &incx, enzyme_const, np);
          else if (mode == 4)
            __enzyme_autodiff((void *)w_dlaswp, enzyme_runtime_activity,
                              enzyme_const, n, enzyme_dup, A, dA, enzyme_const,
                              lda, enzyme_const, k1, enzyme_const, k2,
                              enzyme_const, ipiv, enzyme_const, incx);
          else
            __enzyme_autodiff((void *)w_cblas, enzyme_const, cm ? 102 : 101,
                              enzyme_const, N, enzyme_dup, A, dA, enzyme_const,
                              LDA, enzyme_const, k1s[ik1], enzyme_const,
                              k2s[ik2], enzyme_const, ipiv, enzyme_const,
                              incs[ii]);
          check(cm, from, A0, dA0, A, dA);
        }

  // The reverse pass of each iteration has to use the arguments of its call.
  {
    const int calls[COUNT][3] = {{1, 4, 1}, {2, 3, -2}, {2, 4, -1}};
    int args[COUNT * (3 + NP)], from[M], ipiv[NP];
    int n = N, lda = LDA, k1 = 0, k2 = 0, incx = 0;
    for (int r = 0; r < M; r++)
      from[r] = r;
    for (int it = 0; it < COUNT; it++) {
      int *a = args + it * (3 + NP);
      for (int i = 0; i < 3; i++)
        a[i] = calls[it][i];
      for (int i = 0; i < NP; i++)
        a[3 + i] = 1;
      set_pivots(a + 3, a[0], a[1], a[2], it);
      interchange_rows(from, a[0], a[1], a + 3, a[2]);
    }
    memcpy(A, A0, sizeof(A));
    memcpy(dA, dA0, sizeof(dA));
    __enzyme_autodiff((void *)w_loop, enzyme_const, &n, enzyme_dup, A, dA,
                      enzyme_const, &lda, enzyme_const, &k1, enzyme_const, &k2,
                      enzyme_const, ipiv, enzyme_const, &incx, enzyme_const,
                      args);
    check(1, from, A0, dA0, A, dA);
  }

  printf("ALL PASSED\n");
  return 0;
}
