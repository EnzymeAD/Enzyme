// RUN: if [ %llvmver -ge 12 ]; then %clang -O0 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O1 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O2 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi
// RUN: if [ %llvmver -ge 12 ]; then %clang -O3 %s -S -emit-llvm -o - %loadClangEnzyme | %lli - ; fi

#include "../blas_inline.h"
#include "../test_utils.h"

#include <stdio.h>

extern int enzyme_dup;
extern int enzyme_dupnoneed;
extern int enzyme_out;
extern int enzyme_const;
extern int enzyme_runtime_activity;

void __enzyme_autodiff(void *, ...);

int ROWS = 20;
int COLS = 10;

__attribute__((noinline)) void simulate(double *dst, double *src, int uplo_i) {
  char uplo = (char)uplo_i;
  dlacpy_(&uplo, &ROWS, &COLS, src, &ROWS, dst, &ROWS);
}

#define IDX(A, r, c) (A)[(r) + ROWS * (c)]

void set(double *dx, double *dy) {
  for (int i = 0; i < ROWS; i++) {
    for (int j = 0; j < COLS; j++) {
      IDX(dx, i, j) = (COLS * i + j) + 1;
      IDX(dy, i, j) = (COLS * i * 10 - j * 101);
    }
  }
}

void dump(double *dx, const char *name) {
  printf("Array %s:\n", name);
  for (int i = 0; i < ROWS; i++) {
    for (int j = 0; j < COLS; j++) {
      printf("%+05.0f\t", IDX(dx, i, j));
    }
    printf("\n");
  }
  printf("\n");
}

double fabs(double a);

#define dump(A) dump(A, #A)

int min(int a, int b) {
  if (a < b)
    return a;
  else
    return b;
}

__attribute__((noinline)) void cblas_dlacpy(int layout, int uplo, int m, int n,
                                            const double *A, int lda, double *B,
                                            int ldb) {
  int cm = (layout == 102);
  int isU = (uplo == 'U' || uplo == 'u' || uplo == 121);
  int isL = (uplo == 'L' || uplo == 'l' || uplo == 122);
  for (int i = 0; i < m; i++)
    for (int j = 0; j < n; j++) {
      if ((isU && i > j) || (isL && i < j))
        continue;
      int ai = cm ? (i + j * lda) : (i * lda + j);
      int bi = cm ? (i + j * ldb) : (i * ldb + j);
      B[bi] = A[ai];
    }
}

__attribute__((noinline)) void simulate_rect(double *dst, double *src, int m,
                                             int n, int lda, int ldb,
                                             int uplo_i) {
  char uplo = (char)uplo_i;
  dlacpy_(&uplo, &m, &n, src, &lda, dst, &ldb);
}

__attribute__((noinline)) void simulate_cblas(int layout, int uplo, int m,
                                              int n, const double *src, int lda,
                                              double *dst, int ldb) {
  cblas_dlacpy(layout, uplo, m, n, src, lda, dst, ldb);
}

static void test_rect_and_cblas(void) {
  int shapes[2][2] = {{5, 9}, {9, 5}};
  char uplos[5] = {'U', 'u', 'L', 'l', 'G'};
  for (int s = 0; s < 2; s++) {
    int m = shapes[s][0], n = shapes[s][1];
    int lda = m + 2, ldb = m + 3;
    double A[14 * 14], dA[14 * 14], dA0[14 * 14];
    double B[14 * 14], dB[14 * 14], dB0[14 * 14];
    for (int u = 0; u < 5; u++) {
      char uplo = uplos[u];
      for (int idx = 0; idx < 14 * 14; idx++) {
        A[idx] = 1.0 + idx * 0.25;
        dA[idx] = dA0[idx] = 3.0 + idx * 0.5;
        B[idx] = -2.0 + idx * 0.1;
        dB[idx] = dB0[idx] = 7.0 - idx * 0.3;
      }
      __enzyme_autodiff((void *)simulate_rect, enzyme_dup, B, dB, enzyme_dup, A,
                        dA, enzyme_const, m, enzyme_const, n, enzyme_const, lda,
                        enzyme_const, ldb, enzyme_const, (int)uplo);
      for (int i = 0; i < m; i++)
        for (int j = 0; j < n; j++) {
          int copied = 1;
          if (uplo == 'U' || uplo == 'u')
            copied = (i <= j);
          else if (uplo == 'L' || uplo == 'l')
            copied = (i >= j);
          int ai = i + j * lda, bi = i + j * ldb;
          APPROX_EQ(dA[ai], copied ? (dA0[ai] + dB0[bi]) : dA0[ai], 1e-10);
          APPROX_EQ(dB[bi], copied ? 0.0 : dB0[bi], 1e-10);
        }
    }
    // CBLAS ColMajor (102) and RowMajor (101) with enum and char uplo.
    int cblas_uplos[4] = {121, 122, 'l', 'G'};
    for (int il = 0; il < 2; il++) {
      int lay = il ? 102 : 101;
      int cm = (lay == 102);
      int clda = (cm ? m : n) + 2, cldb = (cm ? m : n) + 3;
      for (int u = 0; u < 4; u++) {
        int uplo = cblas_uplos[u];
        for (int idx = 0; idx < 14 * 14; idx++) {
          A[idx] = 1.0 + idx * 0.25;
          dA[idx] = dA0[idx] = 2.0 + idx * 0.4;
          B[idx] = -1.0 + idx * 0.2;
          dB[idx] = dB0[idx] = 5.0 - idx * 0.15;
        }
        __enzyme_autodiff((void *)simulate_cblas, enzyme_const, lay,
                          enzyme_const, uplo, enzyme_const, m, enzyme_const, n,
                          enzyme_dup, A, dA, enzyme_const, clda, enzyme_dup, B,
                          dB, enzyme_const, cldb);
        int isU = (uplo == 121);
        int isL = (uplo == 122 || uplo == 'l');
        for (int i = 0; i < m; i++)
          for (int j = 0; j < n; j++) {
            int copied = (!isU || i <= j) && (!isL || i >= j);
            int ai = cm ? (i + j * clda) : (i * clda + j);
            int bi = cm ? (i + j * cldb) : (i * cldb + j);
            APPROX_EQ(dA[ai], copied ? (dA0[ai] + dB0[bi]) : dA0[ai], 1e-10);
            APPROX_EQ(dB[bi], copied ? 0.0 : dB0[bi], 1e-10);
          }
      }
    }
  }
}

int main(int argc, char **argv) {

  double dx0[ROWS * COLS];
  double dy0[ROWS * COLS];

  set((double *)dx0, (double *)dy0);

  double dx[ROWS * COLS];
  double dy[ROWS * COLS];

  double tx[ROWS * COLS];
  double ty[ROWS * COLS];

  for (int i = 0; i < 5; i++) {
    char uplo = "ULulG"[i];

    set((double *)dx, (double *)dy);

    simulate((double *)dx, (double *)dy, uplo);

    for (int i = 0; i < ROWS; i++) {
      for (int j = 0; j < COLS; j++) {
        APPROX_EQ(IDX(dy, i, j), IDX(dy0, i, j), 1e-10);
        bool old = false;
        if (uplo == 'U' || uplo == 'u')
          old = i > min(j, ROWS);
        else if (uplo == 'L' || uplo == 'l')
          old = i < j;

        double dxv = IDX(dx, i, j);
        double dxv0 = IDX(dx0, i, j);
        double dyv0 = IDX(dy0, i, j);

        double res = old ? dxv0 : dyv0;

        if (fabs(res - dxv) > 1e-10) {
          printf("i=%d j=%d old=%d dxv=%f dxv0=%f dyv0=%f\n", i, j, old, dxv,
                 dxv0, dyv0);
        }
        APPROX_EQ(dxv, res, 1e-10);
      }
    }

    set(dx, dy);

    __enzyme_autodiff((void *)simulate, enzyme_dup, (double *)&ty,
                      (double *)&dy, enzyme_dup, (double *)&tx, (double *)&dx,
                      enzyme_const, (int)uplo);

    for (int i = 0; i < ROWS; i++) {
      for (int j = 0; j < COLS; j++) {
        bool old = false;
        if (uplo == 'U' || uplo == 'u')
          old = i > min(j, ROWS);
        else if (uplo == 'L' || uplo == 'l')
          old = i < j;

        double dxv = IDX(dx, i, j);
        double dxv0 = IDX(dx0, i, j);
        double dyv0 = IDX(dy0, i, j);

        double res = old ? dxv0 : (dxv0 + dyv0);

        if (fabs(res - dxv) > 1e-10) {
          dump(dx0);
          dump(dy0);
          // should be dx += dy
          // dy .= 0

          dump(dx);
          dump(dy);
          printf("uplo=%c i=%d j=%d old=%d dxv=%f dxv0=%f dyv0=%f\n", uplo, i,
                 j, old, dxv, dxv0, dyv0);
        }
        APPROX_EQ(dxv, res, 1e-10);

        if (old) {
          APPROX_EQ(IDX(dy, i, j), IDX(dy0, i, j), 1e-10);
        } else {
          APPROX_EQ(IDX(dy, i, j), 0.0, 1e-10);
        }
      }
    }

    // Runtime activity: src inactive (shadow == primal), dst active.
    // src must stay unchanged and the copied region of dy must be zeroed.
    set(tx, ty);
    set(dx, dy);
    __enzyme_autodiff((void *)simulate, enzyme_runtime_activity, enzyme_dup,
                      (double *)ty, (double *)dy, enzyme_dup, (double *)tx,
                      (double *)tx, enzyme_const, (int)uplo);
    for (int i = 0; i < ROWS; i++) {
      for (int j = 0; j < COLS; j++) {
        bool old = false;
        if (uplo == 'U' || uplo == 'u')
          old = i > min(j, ROWS);
        else if (uplo == 'L' || uplo == 'l')
          old = i < j;
        APPROX_EQ(IDX(tx, i, j), IDX(dx0, i, j), 1e-10);
        APPROX_EQ(IDX(dy, i, j), old ? IDX(dy0, i, j) : 0.0, 1e-10);
      }
    }

    // Runtime activity: dst inactive (shadow == primal), src active.
    // dx must stay unchanged.
    set(tx, ty);
    set(dx, dy);
    __enzyme_autodiff((void *)simulate, enzyme_runtime_activity, enzyme_dup,
                      (double *)ty, (double *)ty, enzyme_dup, (double *)tx,
                      (double *)dx, enzyme_const, (int)uplo);
    for (int i = 0; i < ROWS; i++) {
      for (int j = 0; j < COLS; j++) {
        APPROX_EQ(IDX(dx, i, j), IDX(dx0, i, j), 1e-10);
      }
    }
  }

  // Test wide rectangular (M < N) with padded leading dimensions for Fortran
  // dlacpy_ (previously infinite-looped on 'L') and CBLAS row/col-major.
  test_rect_and_cblas();

  return 0;
}
