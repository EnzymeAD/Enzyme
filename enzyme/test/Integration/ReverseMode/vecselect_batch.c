//   note not doing O0 below: without optimization Clang selects between the vectors on their
//   bits (and/or) rather than with a select, which Enzyme cannot differentiate yet
// TODO: %clang -std=c11 -O0 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -
// RUN: %clang -std=c11 -O1 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -
// RUN: %clang -std=c11 -O2 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -
// RUN: %clang -std=c11 -O3 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme -S | %lli -
// TODO: %clang -std=c11 -O0 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme --enzyme-inline=1 -S | %lli -
// RUN: %clang -std=c11 -O1 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme --enzyme-inline=1 -S | %lli -
// RUN: %clang -std=c11 -O2 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme --enzyme-inline=1 -S | %lli -
// RUN: %clang -std=c11 -O3 %s -S -emit-llvm -o - | %opt - %OPloadEnzyme %enzyme --enzyme-inline=1 -S | %lli -

#include "../test_utils.h"

typedef double v4d __attribute__((ext_vector_type(4)));

extern int enzyme_dup;
extern int enzyme_const;
extern int enzyme_width;
extern void __enzyme_autodiff(void *, ...);

// Straight-line vector select with 1 active operand and chained vector selects.
__attribute__((noinline)) static void
vec_select_const(v4d *out, const v4d *x, const v4d *rl, double cf) {
  v4d xv = *x;
  v4d rlv = *rl;
  v4d cfv = {cf, cf, cf, cf};
  v4d one = {1.0, 1.0, 1.0, 1.0};
  v4d zero = {0.0, 0.0, 0.0, 0.0};
  v4d stiff = (xv > rlv) ? one : cfv;
  v4d force = stiff * (xv - rlv);
  *out = (xv > zero) ? force : zero;
}

// Straight-line vector select with 2 active operands.
__attribute__((noinline)) static void vec_select_both(v4d *out, const v4d *x,
                                                      const v4d *y) {
  v4d xv = *x;
  v4d yv = *y;
  *out = (xv > yv) ? (xv * 2.0) : (yv * 3.0);
}

// Loopy-phi vector select reduction with zero initial accumulator.
__attribute__((noinline)) static void
vec_select_loop_zero(v4d *out, const v4d *arr, int n) {
  v4d acc = {0.0, 0.0, 0.0, 0.0};
  for (int i = 0; i < n; ++i) {
    v4d v = arr[i];
    acc = (v > acc) ? v : acc;
  }
  *out = acc * 2.0;
}

// Loopy-phi vector select reduction with active initial accumulator.
__attribute__((noinline)) static void
vec_select_loop_init(v4d *out, const v4d *arr, const v4d *init, int n) {
  v4d acc = *init;
  for (int i = 0; i < n; ++i) {
    v4d v = arr[i];
    acc = (v > acc) ? v : acc;
  }
  *out = acc * 2.0;
}

int main(void) {
  // 1. Batched reverse (width = 8) on chained 1-active-operand vector selects.
  {
    v4d x = {2.5, 0.5, -1.0, 3.0};
    v4d rl = {1.0, 1.0, 1.0, 3.0};
    double cf = 0.25;
    v4d out = {0, 0, 0, 0};
    v4d dout[8], dx[8], drl[8];
    for (int b = 0; b < 8; ++b) {
      for (int l = 0; l < 4; ++l) {
        dout[b][l] = (double)(b + 1) * (double)(l + 1);
        dx[b][l] = 0.0;
        drl[b][l] = 0.0;
      }
    }
    __enzyme_autodiff((void *)vec_select_const, enzyme_width, 8, enzyme_dup,
                      &out, &dout[0], &dout[1], &dout[2], &dout[3], &dout[4],
                      &dout[5], &dout[6], &dout[7], enzyme_dup, &x, &dx[0],
                      &dx[1], &dx[2], &dx[3], &dx[4], &dx[5], &dx[6], &dx[7],
                      enzyme_dup, &rl, &drl[0], &drl[1], &drl[2], &drl[3],
                      &drl[4], &drl[5], &drl[6], &drl[7], enzyme_const, cf);

    double expected_stiff[4] = {1.0, cf, 0.0, cf};
    for (int b = 0; b < 8; ++b) {
      for (int l = 0; l < 4; ++l) {
        double seed = (double)(b + 1) * (double)(l + 1);
        APPROX_EQ(dx[b][l], seed * expected_stiff[l], 1e-10);
        APPROX_EQ(drl[b][l], -seed * expected_stiff[l], 1e-10);
      }
    }
  }

  // 2. Batched reverse (width = 8) on 2-active-operand vector select.
  {
    v4d x = {5.0, 1.0, 4.0, -2.0};
    v4d y = {2.0, 3.0, 4.0, -5.0};
    v4d out = {0, 0, 0, 0};
    v4d dout[8], dx[8], dy[8];
    for (int b = 0; b < 8; ++b) {
      for (int l = 0; l < 4; ++l) {
        dout[b][l] = 0.5 * (double)(b + 1) + 0.1 * (double)l;
        dx[b][l] = 0.0;
        dy[b][l] = 0.0;
      }
    }
    __enzyme_autodiff((void *)vec_select_both, enzyme_width, 8, enzyme_dup,
                      &out, &dout[0], &dout[1], &dout[2], &dout[3], &dout[4],
                      &dout[5], &dout[6], &dout[7], enzyme_dup, &x, &dx[0],
                      &dx[1], &dx[2], &dx[3], &dx[4], &dx[5], &dx[6], &dx[7],
                      enzyme_dup, &y, &dy[0], &dy[1], &dy[2], &dy[3], &dy[4],
                      &dy[5], &dy[6], &dy[7]);

    int x_wins[4] = {1, 0, 0, 1};
    for (int b = 0; b < 8; ++b) {
      for (int l = 0; l < 4; ++l) {
        double seed = 0.5 * (double)(b + 1) + 0.1 * (double)l;
        APPROX_EQ(dx[b][l], x_wins[l] ? 2.0 * seed : 0.0, 1e-10);
        APPROX_EQ(dy[b][l], x_wins[l] ? 0.0 : 3.0 * seed, 1e-10);
      }
    }
  }

  // 3. Batched reverse (width = 4) on loopy-phi vector select (zero init).
  {
    v4d arr[3] = {
        {1.0, -2.0, 5.0, 2.0},
        {4.0, -1.0, 3.0, 2.0},
        {2.0, -3.0, 6.0, 1.0},
    };
    int win[4] = {1, -1, 2, 0};
    v4d out = {0, 0, 0, 0};
    v4d dout[4], darr[4][3];
    for (int b = 0; b < 4; ++b) {
      for (int l = 0; l < 4; ++l) {
        dout[b][l] = (double)(b + 2) * 0.25 + (double)l;
        for (int i = 0; i < 3; ++i)
          darr[b][i][l] = 0.0;
      }
    }
    volatile int vn = 3;
    int n = vn;
    __enzyme_autodiff((void *)vec_select_loop_zero, enzyme_width, 4, enzyme_dup,
                      &out, &dout[0], &dout[1], &dout[2], &dout[3], enzyme_dup,
                      arr, darr[0], darr[1], darr[2], darr[3], enzyme_const, n);
    for (int b = 0; b < 4; ++b) {
      for (int l = 0; l < 4; ++l) {
        double seed = (double)(b + 2) * 0.25 + (double)l;
        for (int i = 0; i < 3; ++i)
          APPROX_EQ(darr[b][i][l], (i == win[l]) ? 2.0 * seed : 0.0, 1e-10);
      }
    }
  }

  // 4. Batched reverse (width = 4) on loopy-phi vector select (active init).
  {
    v4d arr[3] = {
        {1.0, 2.0, 5.0, -1.0},
        {4.0, 1.0, 3.0, -2.0},
        {2.0, 3.0, 6.0, -3.0},
    };
    v4d init = {10.0, 1.5, 4.0, 0.5};
    int win[4] = {-1, 2, 2, -1};
    v4d out = {0, 0, 0, 0};
    v4d dout[4], darr[4][3], dinit[4];
    for (int b = 0; b < 4; ++b) {
      for (int l = 0; l < 4; ++l) {
        dout[b][l] = (double)(b + 1) * 1.5 - 0.1 * (double)l;
        dinit[b][l] = 0.0;
        for (int i = 0; i < 3; ++i)
          darr[b][i][l] = 0.0;
      }
    }
    volatile int vn = 3;
    int n = vn;
    __enzyme_autodiff((void *)vec_select_loop_init, enzyme_width, 4, enzyme_dup,
                      &out, &dout[0], &dout[1], &dout[2], &dout[3], enzyme_dup,
                      arr, darr[0], darr[1], darr[2], darr[3], enzyme_dup,
                      &init, &dinit[0], &dinit[1], &dinit[2], &dinit[3],
                      enzyme_const, n);
    for (int b = 0; b < 4; ++b) {
      for (int l = 0; l < 4; ++l) {
        double seed = (double)(b + 1) * 1.5 - 0.1 * (double)l;
        APPROX_EQ(dinit[b][l], (win[l] == -1) ? 2.0 * seed : 0.0, 1e-10);
        for (int i = 0; i < 3; ++i)
          APPROX_EQ(darr[b][i][l], (i == win[l]) ? 2.0 * seed : 0.0, 1e-10);
      }
    }
  }

  return 0;
}
