//===- ops_gpu.cu - per-operation costs on NVIDIA and AMD GPUs ------------===//
//
//                             Enzyme Project
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The per-op rows of a GPU cost model, measured on the GPU it runs on: built
// as CUDA (poseidon-calibrate-ops-cuda) and as HIP
// (poseidon-calibrate-ops-hip).
//
// Each op gets a kernel doing N dependent ops per thread in a register,
// launched on enough threads to saturate the device and timed at N and 2N:
//   cycles = (T(2N) - T(N)) / N * clock_rate_ghz * 2 / threads
// (the trailing *2 is an FMA factor the CSV's unit includes).
//
// Each loop body is the instruction its row names. On NVIDIA that is PTX, or
// libdevice for the math library. On AMD an op the ISA has as one instruction
// is that instruction in amdgcn inline assembly, so the compiler can neither
// fold, contract nor reassociate the chain; an op the backend lowers to a
// sequence (division, round, the math library, which is ROCm's ocml) is the
// IEEE lowering a HIP device compile emits. A rounding op on either vendor sits
// behind an empty asm the value passes through, so no identity of the op
// (round(round(x)) = round(x)) can shorten the chain.
//
// A math-library function fed its own result soon leaves its domain, and the
// chain would time the early exit of a NaN or an infinity. It is called on
// inputs from its interval in math_functions.def, each made to depend on the
// result before it, and its row is the time less that of the steps that do so.
//
// On NVIDIA the tensor-core tile rows follow; in-kernel raises are NVPTX-only,
// so no compile for an AMD GPU reads them.
//
// Rows go to stdout in Poseidon's loader format. With --device the tool prints
// "<name>\t<arch>" of device 0 and exits.
//
//===----------------------------------------------------------------------===//

#include "Techniques/Precision/IntegerConversions.h"
#include "gpu_timing.h"
#include "runtime/DeviceApi.h"
#include "runtime/profile/ProfileFormat.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#ifndef __HIP__
#include <mma.h>
#endif

// The math library entry points, declared explicitly so that no math.h
// fast-math lowering applies and no header maps a name to a builtin. Each is
// the precise form.
#ifdef __HIP__
#define MATHF(fn) __ocml_##fn##_f32
#define MATHD(fn) __ocml_##fn##_f64
#else
#define MATHF(fn) __nv_##fn##f
#define MATHD(fn) __nv_##fn
#endif

// The rounding ops AMD has no single instruction for.
#ifdef __HIP__
#define ROUNDING_CALLS(X) X(round);
#else
#define ROUNDING_CALLS(X)                                                      \
  X(ceil);                                                                     \
  X(floor);                                                                    \
  X(trunc);                                                                    \
  X(round);                                                                    \
  X(rint);
#endif
#define DECLARE_UNARY(fn)                                                      \
  __device__ float MATHF(fn)(float);                                           \
  __device__ double MATHD(fn)(double)
#define DECLARE_BINARY(fn)                                                     \
  __device__ float MATHF(fn)(float, float);                                    \
  __device__ double MATHD(fn)(double, double)
extern "C" {
#define UNARY(fn, lo, hi) DECLARE_UNARY(fn);
#define BINARY(fn, lo, hi, lo2, hi2) DECLARE_BINARY(fn);
#include "math_functions.def"
ROUNDING_CALLS(DECLARE_UNARY)
DECLARE_UNARY(sqrt);
#ifndef __HIP__
DECLARE_BINARY(copysign);
__device__ float __nv_fmaf(float, float, float);
__device__ double __nv_fma(double, double, double);
#endif
}

#define CHAIN32(stmt)                                                          \
  stmt stmt stmt stmt stmt stmt stmt stmt stmt stmt stmt stmt stmt stmt stmt   \
      stmt stmt stmt stmt stmt stmt stmt stmt stmt stmt stmt stmt stmt stmt    \
          stmt stmt stmt
#define UNROLL 32

// The value passes through an empty asm: no instruction, and nothing known
// about it afterwards, so the compiler cannot shorten a chain of an op that
// repeats itself (ceil(ceil(x)) = ceil(x)).
#ifdef __HIP__
#define OPAQUE(v) asm volatile("" : "+v"(v))
#else
static __device__ __forceinline__ void opaque(float &v) {
  asm volatile("" : "+f"(v));
}
static __device__ __forceinline__ void opaque(double &v) {
  asm volatile("" : "+d"(v));
}
#define OPAQUE(v) opaque(v)
#endif

#define K_LIBM_UN(name, T, libfn)                                              \
  template <int N> __global__ void name##_##T(T *out) {                        \
    T a = (T)((threadIdx.x + blockIdx.x * blockDim.x) * 0.0001) + (T)1.5;      \
    _Pragma("unroll 1") for (int i = 0; i < N / UNROLL; ++i) {                 \
      CHAIN32(OPAQUE(a); a = libfn(a);)                                        \
    }                                                                          \
    out[threadIdx.x + blockIdx.x * blockDim.x] = a;                            \
  }

/// The input of this thread in [lo, hi]: over the threads of a launch, the
/// inputs of an `operand` fill the interval evenly.
template <typename T>
static __device__ __forceinline__ T input(double lo, double hi, int operand) {
  double v = (threadIdx.x + blockIdx.x * blockDim.x + 0.5) *
             (operand ? 0.41421356237309503 : 0.61803398874989485);
  return (T)(lo + (hi - lo) * (v - (long long)v));
}

/// `x`, as a function of `result`, whose bits are masked by `zero`. An empty
/// asm would not do: it leaves nothing in the PTX, and ptxas then drops a call
/// whose result nothing reads.
static __device__ __forceinline__ float inputAfter(float result, float x,
                                                   uint32_t zero) {
  return __uint_as_float((__float_as_uint(result) & zero) | __float_as_uint(x));
}
static __device__ __forceinline__ double inputAfter(double result, double x,
                                                    uint32_t zero) {
  long long mask = (long long)((uint64_t)zero << 32 | zero);
  return __longlong_as_double((__double_as_longlong(result) & mask) |
                              __double_as_longlong(x));
}

// The launches have one row of blocks, so blockIdx.y is a zero no compiler can
// see.
#define K_MATH_UNARY(fn, T, libfn, lo, hi)                                     \
  template <int N> __global__ void fn##_##T(T *out) {                          \
    const uint32_t zero = blockIdx.y;                                          \
    const T x = input<T>(lo, hi, 0);                                           \
    T a = x;                                                                   \
    _Pragma("unroll 1") for (int i = 0; i < N / UNROLL; ++i) {                 \
      CHAIN32(a = inputAfter(libfn(a), x, zero);)                              \
    }                                                                          \
    out[threadIdx.x + blockIdx.x * blockDim.x] = a;                            \
  }

#define K_MATH_BINARY(fn, T, libfn, lo, hi, lo2, hi2)                          \
  template <int N> __global__ void fn##_##T(T *out) {                          \
    const uint32_t zero = blockIdx.y;                                          \
    const T x = input<T>(lo, hi, 0), y = input<T>(lo2, hi2, 1);                \
    T a = x, b = y, r;                                                         \
    _Pragma("unroll 1") for (int i = 0; i < N / UNROLL; ++i) {                 \
      CHAIN32(r = libfn(a, b); a = inputAfter(r, x, zero);                     \
              b = inputAfter(r, y, zero);)                                     \
    }                                                                          \
    out[threadIdx.x + blockIdx.x * blockDim.x] = a + b;                        \
  }

// N steps inputAfter alone. Two steps on one input are one step, which ptxas
// makes of them, so two inputs take turns.
#define K_INPUT_AFTER(T)                                                       \
  template <int N> __global__ void input_after_##T(T *out) {                   \
    const uint32_t zero = blockIdx.y;                                          \
    const T x = input<T>(1, 2, 0), y = input<T>(1, 2, 1);                      \
    T a = x;                                                                   \
    _Pragma("unroll 1") for (int i = 0; i < N / UNROLL / 2; ++i) {             \
      CHAIN32(OPAQUE(a); a = inputAfter(a, y, zero); OPAQUE(a);                \
              a = inputAfter(a, x, zero);)                                     \
    }                                                                          \
    out[threadIdx.x + blockIdx.x * blockDim.x] = a;                            \
  }

// Expensive-op row shape: Poseidon's materialized kernels execute sqrt and
// div as independent instances in unrolled loop bodies, and a latency-bound
// chain flattens the f32:f64 ratio. They are measured as 8 independent lanes
// per thread, with the same total op count, launch and cost arithmetic.
#define K_LIBM_UN_ILP(name, T, libfn)                                          \
  template <int N> __global__ void name##_##T(T *out) {                        \
    T v[8];                                                                    \
    _Pragma("unroll") for (int j = 0; j < 8; ++j) v[j] =                       \
        (T)((threadIdx.x + blockIdx.x * blockDim.x + j) * 0.0001) + (T)1.5;    \
    _Pragma("unroll 1") for (int i = 0; i < N / 8; ++i) {                      \
      _Pragma("unroll") for (int j = 0; j < 8; ++j) {                          \
        OPAQUE(v[j]);                                                          \
        v[j] = libfn(v[j]);                                                    \
      }                                                                        \
    }                                                                          \
    T s = (T)0;                                                                \
    _Pragma("unroll") for (int j = 0; j < 8; ++j) s += v[j];                   \
    out[threadIdx.x + blockIdx.x * blockDim.x] = s;                            \
  }

#define UNARY(fn, lo, hi)                                                      \
  K_MATH_UNARY(fn, float, MATHF(fn), lo, hi)                                   \
  K_MATH_UNARY(fn, double, MATHD(fn), lo, hi)
#define BINARY(fn, lo, hi, lo2, hi2)                                           \
  K_MATH_BINARY(fn, float, MATHF(fn), lo, hi, lo2, hi2)                        \
  K_MATH_BINARY(fn, double, MATHD(fn), lo, hi, lo2, hi2)
#include "math_functions.def"
K_INPUT_AFTER(float)
K_INPUT_AFTER(double)
#define DEFINE_ROUNDING(fn)                                                    \
  K_LIBM_UN(fn, float, MATHF(fn)) K_LIBM_UN(fn, double, MATHD(fn))
ROUNDING_CALLS(DEFINE_ROUNDING)
K_LIBM_UN_ILP(ilp_sqrt, float, MATHF(sqrt))
K_LIBM_UN_ILP(ilp_sqrt, double, MATHD(sqrt))

#ifdef __HIP__
// The same, as one asm statement: the backend pads every asm statement it
// cannot see into with a wait state, which a dependent chain of ordinary VALU
// instructions does not need, so the chain is handed over whole.
#define ASM32(insn) CHAIN32(insn "\n\t")
// One instruction per op on the chain value %0. Its constants are registers
// (%1, %2): the VOP3 encoding the f64 ops use takes no literal on gfx9.
#define K_ASM(name, T, insn, c1, c2)                                           \
  template <int N> __global__ void name##_##T(T *out) {                        \
    T a = (T)((threadIdx.x + blockIdx.x * blockDim.x) * 0.0001) + (T)1.5;      \
    T x = (T)(c1), y = (T)(c2);                                                \
    _Pragma("unroll 1") for (int i = 0; i < N / UNROLL; ++i) {                 \
      asm volatile(ASM32(insn) : "+v"(a) : "v"(x), "v"(y));                    \
    }                                                                          \
    out[threadIdx.x + blockIdx.x * blockDim.x] = a;                            \
  }

// The sign-bit ops act on the 32-bit word that holds the sign: the value
// itself in f32, the high word of an f64, which is all the backend touches.
#define K_ASM_SIGN(name, T, insn, m1, m2)                                      \
  template <int N> __global__ void name##_##T(T *out) {                        \
    T a = (T)((threadIdx.x + blockIdx.x * blockDim.x) * 0.0001) + (T)1.5;      \
    uint64_t bits = 0;                                                         \
    memcpy(&bits, &a, sizeof(T));                                              \
    uint32_t w = (uint32_t)(bits >> (8 * sizeof(T) - 32));                     \
    uint32_t x = (m1), y = (m2);                                               \
    _Pragma("unroll 1") for (int i = 0; i < N / UNROLL; ++i) {                 \
      asm volatile(ASM32(insn) : "+v"(w) : "v"(x), "v"(y));                    \
    }                                                                          \
    bits = (bits & ~(0xffffffffull << (8 * sizeof(T) - 32))) |                 \
           ((uint64_t)w << (8 * sizeof(T) - 32));                              \
    memcpy(&a, &bits, sizeof(T));                                              \
    out[threadIdx.x + blockIdx.x * blockDim.x] = a;                            \
  }

#define K_FDIV_ILP(name, T, divisor)                                           \
  template <int N> __global__ void name##_##T(T *out) {                        \
    T v[8];                                                                    \
    T d = (T)(divisor);                                                        \
    _Pragma("unroll") for (int j = 0; j < 8; ++j) v[j] =                       \
        (T)((threadIdx.x + blockIdx.x * blockDim.x + j) * 0.0001) + (T)1.5;    \
    _Pragma("unroll 1") for (int i = 0; i < N / 8; ++i) {                      \
      OPAQUE(d);                                                               \
      _Pragma("unroll") for (int j = 0; j < 8; ++j) v[j] = v[j] / d;           \
    }                                                                          \
    T s = (T)0;                                                                \
    _Pragma("unroll") for (int j = 0; j < 8; ++j) s += v[j];                   \
    out[threadIdx.x + blockIdx.x * blockDim.x] = s;                            \
  }

// A regime split's condition and its select: fcmp une + select, lowered to
// v_cmp + v_cndmask (one per 32-bit half).
#define K_FCMP(name, T, alt)                                                   \
  template <int N> __global__ void name##_##T(T *out) {                        \
    T a = (T)((threadIdx.x + blockIdx.x * blockDim.x) * 0.0001) + (T)1.5;      \
    T c = (T)(alt);                                                            \
    _Pragma("unroll 1") for (int i = 0; i < N / UNROLL; ++i) {                 \
      OPAQUE(c);                                                               \
      CHAIN32(a = (a != c) ? a : c;)                                           \
    }                                                                          \
    out[threadIdx.x + blockIdx.x * blockDim.x] = a;                            \
  }

#define K_CVT(name, srcT, dstT, cvt_fwd, cvt_bwd)                              \
  template <int N> __global__ void name(srcT *out) {                           \
    srcT a =                                                                   \
        (srcT)((threadIdx.x + blockIdx.x * blockDim.x) * 0.0001) + (srcT)1.5;  \
    dstT b = (dstT)0;                                                          \
    _Pragma("unroll 1") for (int i = 0; i < N / UNROLL; ++i) {                 \
      asm volatile(ASM32(cvt_fwd " %1, %0\n\t" cvt_bwd " %0, %1")              \
                   : "+v"(a), "+v"(b));                                        \
    }                                                                          \
    out[threadIdx.x + blockIdx.x * blockDim.x] = a;                            \
  }

K_ASM(fadd, float, "v_add_f32 %0, %0, %1", 1.0f, 0.0f)
K_ASM(fsub, float, "v_sub_f32 %0, %0, %1", 0.5f, 0.0f)
K_ASM(fmul, float, "v_mul_f32 %0, %0, %1", 1.0000001f, 0.0f)
K_FDIV_ILP(ilp_fdiv, float, 1.0000001f)
K_ASM_SIGN(fneg, float, "v_xor_b32 %0, %1, %0", 0x80000000u, 0u)
K_ASM_SIGN(fabs, float, "v_and_b32 %0, %1, %0", 0x7fffffffu, 0u)
K_FCMP(fcmp, float, 1.0f)
K_ASM(fma, float, "v_fma_f32 %0, %0, %1, %2", 1.0001f, 0.0f)
K_ASM(ceil, float, "v_ceil_f32 %0, %0", 0.0f, 0.0f)
K_ASM(floor, float, "v_floor_f32 %0, %0", 0.0f, 0.0f)
K_ASM(trunc, float, "v_trunc_f32 %0, %0", 0.0f, 0.0f)
K_ASM(rint, float, "v_rndne_f32 %0, %0", 0.0f, 0.0f)
K_ASM(maxnum, float, "v_max_f32 %0, %0, %1", 1.0f, 0.0f)
K_ASM(minnum, float, "v_min_f32 %0, %0, %1", 1.0f, 0.0f)
// copysign(a, -1.0): v_bfi_b32 takes the magnitude bits from a, the sign from
// the second operand.
K_ASM_SIGN(copysign, float, "v_bfi_b32 %0, %1, %0, %2", 0x7fffffffu,
           0xbf800000u)

K_ASM(fadd, double, "v_add_f64 %0, %0, %1", 1.0, 0.0)
K_ASM(fsub, double, "v_add_f64 %0, %0, -%1", 0.5, 0.0)
K_ASM(fmul, double, "v_mul_f64 %0, %0, %1", 1.0000000000000002, 0.0)
K_FDIV_ILP(ilp_fdiv, double, 1.0000000000000002)
K_ASM_SIGN(fneg, double, "v_xor_b32 %0, %1, %0", 0x80000000u, 0u)
K_ASM_SIGN(fabs, double, "v_and_b32 %0, %1, %0", 0x7fffffffu, 0u)
K_FCMP(fcmp, double, 1.0)
K_ASM(fma, double, "v_fma_f64 %0, %0, %1, %2", 1.0001, 0.0)
K_ASM(ceil, double, "v_ceil_f64 %0, %0", 0.0, 0.0)
K_ASM(floor, double, "v_floor_f64 %0, %0", 0.0, 0.0)
K_ASM(trunc, double, "v_trunc_f64 %0, %0", 0.0, 0.0)
K_ASM(rint, double, "v_rndne_f64 %0, %0", 0.0, 0.0)
K_ASM(maxnum, double, "v_max_f64 %0, %0, %1", 1.0, 0.0)
K_ASM(minnum, double, "v_min_f64 %0, %0, %1", 1.0, 0.0)
K_ASM_SIGN(copysign, double, "v_bfi_b32 %0, %1, %0, %2", 0x7fffffffu,
           0xbff00000u)

K_CVT(cvt_f32_f64, float, double, "v_cvt_f64_f32", "v_cvt_f32_f64")
K_CVT(cvt_f64_f32, double, float, "v_cvt_f32_f64", "v_cvt_f64_f32")
#else
#define K_PTX_BIN(name, T, asm_constraint, insn, arg_imm)                      \
  template <int N> __global__ void name##_##T(T *out) {                        \
    T a = (T)((threadIdx.x + blockIdx.x * blockDim.x) * 0.0001) + (T)1.5;      \
    _Pragma("unroll 1") for (int i = 0; i < N / UNROLL; ++i) {                 \
      CHAIN32(asm volatile(insn " %0, %0, " arg_imm ";"                        \
                           : "+" asm_constraint(a));)                          \
    }                                                                          \
    out[threadIdx.x + blockIdx.x * blockDim.x] = a;                            \
  }

#define K_PTX_BIN_ILP(name, T, asm_constraint, insn, arg_imm)                  \
  template <int N> __global__ void name##_##T(T *out) {                        \
    T v[8];                                                                    \
    _Pragma("unroll") for (int j = 0; j < 8; ++j) v[j] =                       \
        (T)((threadIdx.x + blockIdx.x * blockDim.x + j) * 0.0001) + (T)1.5;    \
    _Pragma("unroll 1") for (int i = 0; i < N / 8; ++i) {                      \
      _Pragma("unroll") for (int j = 0; j < 8; ++j) asm volatile(              \
          insn " %0, %0, " arg_imm ";" : "+" asm_constraint(v[j]));            \
    }                                                                          \
    T s = (T)0;                                                                \
    _Pragma("unroll") for (int j = 0; j < 8; ++j) s += v[j];                   \
    out[threadIdx.x + blockIdx.x * blockDim.x] = s;                            \
  }

#define K_FCMP(name, T, asm_constraint, suffix, alt_imm)                       \
  template <int N> __global__ void name##_##T(T *out) {                        \
    T a = (T)((threadIdx.x + blockIdx.x * blockDim.x) * 0.0001) + (T)1.5;      \
    _Pragma("unroll 1") for (int i = 0; i < N / UNROLL; ++i) {                 \
      CHAIN32(asm volatile("{ .reg .pred %%p1;"                                \
                           " setp.ne." suffix " %%p1, %0, " alt_imm ";"        \
                           " selp." suffix " %0, %0, " alt_imm ", %%p1; }"     \
                           : "+" asm_constraint(a));)                          \
    }                                                                          \
    out[threadIdx.x + blockIdx.x * blockDim.x] = a;                            \
  }

#define K_FMA(name, T, fmafn, mul_imm, add_imm)                                \
  template <int N> __global__ void name##_##T(T *out) {                        \
    T a = (T)((threadIdx.x + blockIdx.x * blockDim.x) * 0.0001) + (T)1.5;      \
    _Pragma("unroll 1") for (int i = 0; i < N / UNROLL; ++i) {                 \
      CHAIN32(a = fmafn(a, mul_imm, add_imm);)                                 \
    }                                                                          \
    out[threadIdx.x + blockIdx.x * blockDim.x] = a;                            \
  }

// copysign(a, -1.0).
#define K_COPYSIGN(T, libfn)                                                   \
  template <int N> __global__ void copysign_##T(T *out) {                      \
    T a = (T)((threadIdx.x + blockIdx.x * blockDim.x) * 0.0001) + (T)1.5;      \
    T b = (T)-1.0;                                                             \
    _Pragma("unroll 1") for (int i = 0; i < N / UNROLL; ++i) {                 \
      CHAIN32(OPAQUE(a); OPAQUE(b); a = libfn(a, b);)                          \
    }                                                                          \
    out[threadIdx.x + blockIdx.x * blockDim.x] = a;                            \
  }

#define K_CVT(name, srcT, dstT, src_constraint, dst_constraint, cvt_fwd,       \
              cvt_bwd)                                                         \
  template <int N> __global__ void name(srcT *out) {                           \
    srcT a =                                                                   \
        (srcT)((threadIdx.x + blockIdx.x * blockDim.x) * 0.0001) + (srcT)1.5;  \
    dstT b = (dstT)0;                                                          \
    _Pragma("unroll 1") for (int i = 0; i < N / UNROLL; ++i) {                 \
      CHAIN32(asm volatile(cvt_fwd " %0, %1;"                                  \
                           : "=" dst_constraint(b)                             \
                           : src_constraint(a));                               \
              asm volatile(cvt_bwd " %0, %1;"                                  \
                           : "=" src_constraint(a)                             \
                           : dst_constraint(b));)                              \
    }                                                                          \
    out[threadIdx.x + blockIdx.x * blockDim.x] = a;                            \
  }

K_PTX_BIN(fadd, float, "f", "add.f32", "0f3F800000") // +1.0
K_PTX_BIN(fsub, float, "f", "sub.f32", "0f3F000000") // -0.5
K_PTX_BIN(fmul, float, "f", "mul.f32", "0f3F800001") // *1.0000001
K_PTX_BIN_ILP(ilp_fdiv, float, "f", "div.rn.f32", "0f3F800001")
K_FCMP(fcmp, float, "f", "f32", "0f3F800000")
K_FMA(fma, float, __nv_fmaf, 1.0001f, 0.0f)
K_PTX_BIN(maxnum, float, "f", "max.f32", "0f3F800000")
K_PTX_BIN(minnum, float, "f", "min.f32", "0f3F800000")
K_COPYSIGN(float, __nv_copysignf)

K_PTX_BIN(fadd, double, "d", "add.f64", "0d3FF0000000000000")
K_PTX_BIN(fsub, double, "d", "sub.f64", "0d3FE0000000000000")
K_PTX_BIN(fmul, double, "d", "mul.f64", "0d3FF0000000000001")
K_PTX_BIN_ILP(ilp_fdiv, double, "d", "div.rn.f64", "0d3FF0000000000001")
K_FCMP(fcmp, double, "d", "f64", "0d3FF0000000000000")
K_FMA(fma, double, __nv_fma, 1.0001, 0.0)
K_PTX_BIN(maxnum, double, "d", "max.f64", "0d3FF0000000000000")
K_PTX_BIN(minnum, double, "d", "min.f64", "0d3FF0000000000000")
K_COPYSIGN(double, __nv_copysign)

K_CVT(cvt_f32_f64, float, double, "f", "d", "cvt.f64.f32", "cvt.rn.f32.f64")
K_CVT(cvt_f64_f32, double, float, "d", "f", "cvt.rn.f32.f64", "cvt.f64.f32")
#endif

// The arithmetic the conversions of IntegerConversions.h are measured with.
struct DeviceArith {
  using Word = uint32_t;
  using Float = float;
  using Bool = bool;
  __host__ __device__ static Word word(uint32_t v) { return v; }
  __host__ __device__ static Float asFloat(Word v) {
    return __builtin_bit_cast(float, v);
  }
  __host__ __device__ static Word asWord(Float v) {
    return __builtin_bit_cast(uint32_t, v);
  }
  __host__ __device__ static Word wordOf(Bool v) { return v; }
  template <typename T> __host__ __device__ static T select(Bool c, T a, T b) {
    return c ? a : b;
  }
  __host__ __device__ static Float fromSigned(Word v) {
    return (float)(int32_t)v;
  }
  __host__ __device__ static Word nearestSigned(Float v) {
    return (Word)(int32_t)__builtin_rintf(v);
  }
  __host__ __device__ static Word max(Word a, Word b) { return a > b ? a : b; }
  __host__ __device__ static Float fma(Float a, Float b, Float c) {
    return __builtin_fmaf(a, b, c);
  }
  template <typename Double>
  __host__ __device__ static Double addSigned(Double a, Word b) {
    const uint64_t sum =
        ((uint64_t)a.High << 32 | a.Low) + (uint64_t)(int64_t)(int32_t)b;
    return {(Word)(sum >> 32), (Word)sum};
  }
};
using Conversions = poseidon::IntegerConversions<DeviceArith>;

static __device__ __forceinline__ Conversions::Double wordsOf(double v) {
  const uint64_t bits = __builtin_bit_cast(uint64_t, v);
  return {(uint32_t)(bits >> 32), (uint32_t)bits};
}
static __device__ __forceinline__ double fromWords(Conversions::Double v) {
  return __builtin_bit_cast(double, (uint64_t)v.High << 32 | v.Low);
}

// Each step converts there and back.
template <int N> __global__ void integer_cast(float *out) {
  const Conversions convert{DeviceArith{}};
  float a = (threadIdx.x + blockIdx.x * blockDim.x) * 0.0001f + 1.5f;
  _Pragma("unroll 1") for (int i = 0; i < N / UNROLL; ++i){CHAIN32({
    double b = fromWords(convert.widen(a));
    OPAQUE(b);
    a = convert.narrow(wordsOf(b));
    OPAQUE(a);
  })} out[threadIdx.x + blockIdx.x * blockDim.x] = a;
}
template <int N> __global__ void integer_pair(double *out) {
  const Conversions convert{DeviceArith{}};
  double a = (threadIdx.x + blockIdx.x * blockDim.x) * 0.0001 + 1.5;
  _Pragma("unroll 1") for (int i = 0; i < N / UNROLL; ++i){CHAIN32({
    Conversions::Pair b = convert.split(wordsOf(a));
    OPAQUE(b.High);
    OPAQUE(b.Low);
    a = fromWords(convert.join(b));
    OPAQUE(a);
  })} out[threadIdx.x + blockIdx.x * blockDim.x] = a;
}

struct Config {
  int blocks;
  int threads;
  int reps;
};
static Config gCfg = {0, 1024, 50};

// Prints the row `op`,`prec`. An operation that added no time to its chain was
// not measured, and no price is written in its place.
static void printRow(const char *op, const char *prec, double cycles) {
  if (!(cycles > 0))
    poseidon::fatal("%s,%s: the operation added no time to its chain, so the "
                    "row has no price",
                    op, prec);
  printf("%s,%s,%.9g\n", op, prec, cycles);
}

/// The reciprocal throughput of one op of the chain that `launch512` and
/// `launch1024` run 512 and 1024 ops long: the saturated time of an op over the
/// chains running at once, one per thread.
template <typename F512, typename F1024>
static double cyclesPerOp(F512 launch512, F1024 launch1024) {
  double t1 = gpu_timing::timeNs(launch512, gCfg.reps);
  double t2 = gpu_timing::timeNs(launch1024, gCfg.reps);
  return gpu_timing::cyclesPerUnit(t1, t2, 512) /
         ((double)gCfg.blocks * gCfg.threads);
}
#define CYCLES_PER_OP(kernel, sink)                                            \
  cyclesPerOp([&]() { kernel<512><<<gCfg.blocks, gCfg.threads>>>(sink); },     \
              [&]() { kernel<1024><<<gCfg.blocks, gCfg.threads>>>(sink); })

// An NVIDIA GPU has no instruction that negates or takes an absolute value:
// either is a modifier on an operand of the instruction that reads the value,
// an FADD when nothing else does (FADD R, -R, -RZ), and ptxas reduces a chain
// of them to at most one. The two rows are priced as fadd.
#ifdef __HIP__
#define SIGN_ROWS(X)                                                           \
  X(fneg, fneg);                                                               \
  X(fabs, fabs);
#else
#define SIGN_ROWS(X)                                                           \
  X(fadd, fneg);                                                               \
  X(fadd, fabs);
#endif

// (kernel stem, row) of each per-op row but the math library's, in the order
// they print; fmuladd is priced as fma.
#define PER_OP_ROWS(X)                                                         \
  X(fadd, fadd);                                                               \
  X(fsub, fsub);                                                               \
  X(fmul, fmul);                                                               \
  X(ilp_fdiv, fdiv);                                                           \
  SIGN_ROWS(X)                                                                 \
  X(fcmp, fcmp);                                                               \
  X(fma, fma);                                                                 \
  X(fma, fmuladd);                                                             \
  X(ilp_sqrt, sqrt);                                                           \
  X(ceil, ceil);                                                               \
  X(floor, floor);                                                             \
  X(trunc, trunc);                                                             \
  X(round, round);                                                             \
  X(rint, rint);                                                               \
  X(maxnum, maxnum);                                                           \
  X(minnum, minnum);                                                           \
  X(copysign, copysign);

#ifndef __HIP__
// The tensor-core tile rows. Per scheme, a real tiled WMMA GEMM and a
// scalar-FP64 tiled GEMM of the same shape are timed; the row is written only
// when the scheme is faster, and its value is the ratio of the two times. A
// compile reads only whether the row exists.
//
// tgemm: each block computes a BM x BN output tile with a BWM x BWN warp grid,
// each warp WPT_M x WPT_N WMMA tiles from a BK_STAGE-deep slab of A and B
// staged in shared memory. C is written so nothing is dead.
template <typename AB, typename ACC, typename FRAG_AB, int MT, int NT, int KT,
          int BWM, int BWN, int WPT_M, int WPT_N, int BK_STAGE, bool IS_TF32>
__global__ void tgemm(const AB *__restrict__ A, const AB *__restrict__ B,
                      ACC *__restrict__ C, int M, int N, int K) {
  using namespace nvcuda::wmma;
  constexpr int BM = BWM * WPT_M * MT;
  constexpr int BN = BWN * WPT_N * NT;
  __shared__ AB As[BM * BK_STAGE];
  __shared__ AB Bs[BK_STAGE * BN];

  const int warpId = threadIdx.x / 32;
  const int warpRow = warpId / BWN;
  const int warpCol = warpId % BWN;
  const int blockRow = blockIdx.y * BM;
  const int blockCol = blockIdx.x * BN;

  fragment<accumulator, MT, NT, KT, ACC> acc[WPT_M][WPT_N];
#pragma unroll
  for (int i = 0; i < WPT_M; ++i)
#pragma unroll
    for (int j = 0; j < WPT_N; ++j)
      fill_fragment(acc[i][j], (ACC)0.0f);

  for (int ks = 0; ks < K; ks += BK_STAGE) {
    for (int idx = threadIdx.x; idx < BM * BK_STAGE; idx += blockDim.x) {
      int r = idx / BK_STAGE, c = idx % BK_STAGE;
      As[idx] = A[(size_t)(blockRow + r) * K + ks + c];
    }
    for (int idx = threadIdx.x; idx < BK_STAGE * BN; idx += blockDim.x) {
      int r = idx / BN, c = idx % BN;
      Bs[idx] = B[(size_t)(ks + r) * N + blockCol + c];
    }
    __syncthreads();

#pragma unroll
    for (int kk = 0; kk < BK_STAGE; kk += KT) {
      fragment<matrix_a, MT, NT, KT, FRAG_AB, row_major> fa[WPT_M];
#pragma unroll
      for (int i = 0; i < WPT_M; ++i) {
        int aRow = (warpRow * WPT_M + i) * MT;
        load_matrix_sync(fa[i], &As[aRow * BK_STAGE + kk], BK_STAGE);
        if constexpr (IS_TF32) {
#pragma unroll
          for (int e = 0; e < fa[i].num_elements; ++e)
            fa[i].x[e] = __float_to_tf32(fa[i].x[e]);
        }
      }
#pragma unroll
      for (int j = 0; j < WPT_N; ++j) {
        fragment<matrix_b, MT, NT, KT, FRAG_AB, row_major> fb;
        int bCol = (warpCol * WPT_N + j) * NT;
        load_matrix_sync(fb, &Bs[kk * BN + bCol], BN);
        if constexpr (IS_TF32) {
#pragma unroll
          for (int e = 0; e < fb.num_elements; ++e)
            fb.x[e] = __float_to_tf32(fb.x[e]);
        }
#pragma unroll
        for (int i = 0; i < WPT_M; ++i)
          mma_sync(acc[i][j], fa[i], fb, acc[i][j]);
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int i = 0; i < WPT_M; ++i)
#pragma unroll
    for (int j = 0; j < WPT_N; ++j) {
      int cRow = blockRow + (warpRow * WPT_M + i) * MT;
      int cCol = blockCol + (warpCol * WPT_N + j) * NT;
      store_matrix_sync(&C[(size_t)cRow * N + cCol], acc[i][j], N,
                        mem_row_major);
    }
}

// Scalar-FP64 tiled GEMM: the "scalar path" reference of the same shape. Block
// computes BM x BN, each thread a TM x TN register tile with a shared-staged
// BK slab, so rel = t_tensor / t_scalar exposes a tensor path that is slower
// than scalar FP64.
template <int BM, int BN, int BK, int TM, int TN>
__global__ void sgemm(const double *__restrict__ A,
                      const double *__restrict__ B, double *__restrict__ C,
                      int M, int N, int K) {
  __shared__ double As[BM * BK];
  __shared__ double Bs[BK * BN];
  const int tRow = threadIdx.x / (BN / TN);
  const int tCol = threadIdx.x % (BN / TN);
  const int blockRow = blockIdx.y * BM;
  const int blockCol = blockIdx.x * BN;
  double acc[TM][TN];
#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j)
      acc[i][j] = 0.0;

  for (int ks = 0; ks < K; ks += BK) {
    for (int idx = threadIdx.x; idx < BM * BK; idx += blockDim.x) {
      int r = idx / BK, c = idx % BK;
      As[idx] = A[(size_t)(blockRow + r) * K + ks + c];
    }
    for (int idx = threadIdx.x; idx < BK * BN; idx += blockDim.x) {
      int r = idx / BN, c = idx % BN;
      Bs[idx] = B[(size_t)(ks + r) * N + blockCol + c];
    }
    __syncthreads();
#pragma unroll
    for (int kk = 0; kk < BK; ++kk) {
      double ar[TM], br[TN];
#pragma unroll
      for (int i = 0; i < TM; ++i)
        ar[i] = As[(tRow * TM + i) * BK + kk];
#pragma unroll
      for (int j = 0; j < TN; ++j)
        br[j] = Bs[kk * BN + (tCol * TN + j)];
#pragma unroll
      for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j)
          acc[i][j] = fma(ar[i], br[j], acc[i][j]);
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j) {
      int r = blockRow + tRow * TM + i, c = blockCol + tCol * TN + j;
      C[(size_t)r * N + c] = acc[i][j];
    }
}

static const int kGemmReps = 10;

// Whether `e`, the status of the probe launch `what` of a scheme's GEMM, says
// that this GPU has no kernel of the scheme; any other failure stops the run.
static bool schemeUnsupported(cudaError_t e, const char *what) {
  if (e == cudaErrorNoKernelImageForDevice || e == cudaErrorNotSupported)
    return true;
  if (e != cudaSuccess)
    poseidon::fatalCall(what, cudaGetErrorString(e));
  return false;
}

// Wall time (ns per GEMM) of one scheme's tiled WMMA GEMM at M = N = K = GN;
// *ok is false when the scheme does not run on this GPU.
template <typename AB, typename ACC, typename FRAG_AB, int MT, int NT, int KT,
          int BWM, int BWN, int WPT_M, int WPT_N, int BK_STAGE, bool IS_TF32>
double tensor_gemm_ns(int GN, bool *ok) {
  constexpr int BM = BWM * WPT_M * MT;
  constexpr int BN = BWN * WPT_N * NT;
  int M = (GN / BM) * BM, N = (GN / BN) * BN, K = (GN / KT) * KT;
  if (M == 0 || N == 0 || K == 0) {
    if (ok)
      *ok = false;
    return -1.0;
  }

  size_t aN = (size_t)M * K, bN = (size_t)K * N, cN = (size_t)M * N;
  AB *dA = nullptr, *dB = nullptr;
  ACC *dC = nullptr;
  POSEIDON_GPU_CHECK(cudaMalloc(&dA, aN * sizeof(AB)));
  POSEIDON_GPU_CHECK(cudaMalloc(&dB, bN * sizeof(AB)));
  POSEIDON_GPU_CHECK(cudaMalloc(&dC, cN * sizeof(ACC)));
  POSEIDON_GPU_CHECK(cudaMemset(dA, 0, aN * sizeof(AB)));
  POSEIDON_GPU_CHECK(cudaMemset(dB, 0, bN * sizeof(AB)));
  POSEIDON_GPU_CHECK(cudaMemset(dC, 0, cN * sizeof(ACC)));
  auto release = [&] {
    POSEIDON_GPU_CHECK(cudaFree(dA));
    POSEIDON_GPU_CHECK(cudaFree(dB));
    POSEIDON_GPU_CHECK(cudaFree(dC));
  };

  dim3 grid(N / BN, M / BM);
  int threads = BWM * BWN * 32;
  auto launch = [&]() {
    tgemm<AB, ACC, FRAG_AB, MT, NT, KT, BWM, BWN, WPT_M, WPT_N, BK_STAGE,
          IS_TF32><<<grid, threads>>>(dA, dB, dC, M, N, K);
  };

  launch();
  if (schemeUnsupported(cudaGetLastError(), "the WMMA GEMM launch") ||
      schemeUnsupported(cudaDeviceSynchronize(), "cudaDeviceSynchronize")) {
    release();
    if (ok)
      *ok = false;
    return -1.0;
  }

  double ns = gpu_timing::timeNs(launch, kGemmReps);
  release();
  if (ok)
    *ok = true;
  return ns;
}

// Wall-time (ns/GEMM) of the scalar-FP64 reference GEMM at M=N=K=GN.
double scalar_gemm_ns(int GN) {
  const int BM = 64, BN = 64, BK = 16, TM = 4, TN = 4;
  int M = (GN / BM) * BM, N = (GN / BN) * BN, K = (GN / BK) * BK;
  if (M == 0 || N == 0 || K == 0)
    return -1.0;
  size_t aN = (size_t)M * K, bN = (size_t)K * N, cN = (size_t)M * N;
  double *dA = nullptr, *dB = nullptr, *dC = nullptr;
  POSEIDON_GPU_CHECK(cudaMalloc(&dA, aN * 8));
  POSEIDON_GPU_CHECK(cudaMalloc(&dB, bN * 8));
  POSEIDON_GPU_CHECK(cudaMalloc(&dC, cN * 8));
  POSEIDON_GPU_CHECK(cudaMemset(dA, 0, aN * 8));
  POSEIDON_GPU_CHECK(cudaMemset(dB, 0, bN * 8));
  POSEIDON_GPU_CHECK(cudaMemset(dC, 0, cN * 8));
  dim3 grid(N / BN, M / BM);
  int threads = (BM / TM) * (BN / TN);
  auto launch = [&]() {
    sgemm<BM, BN, BK, TM, TN><<<grid, threads>>>(dA, dB, dC, M, N, K);
  };
  launch();
  POSEIDON_GPU_CHECK(cudaGetLastError());
  POSEIDON_GPU_CHECK(cudaDeviceSynchronize());
  double ns = gpu_timing::timeNs(launch, kGemmReps);
  POSEIDON_GPU_CHECK(cudaFree(dA));
  POSEIDON_GPU_CHECK(cudaFree(dB));
  POSEIDON_GPU_CHECK(cudaFree(dC));
  return ns;
}

static void tileRows() {
  const int GN = 2048;
  double t_scalar = scalar_gemm_ns(GN);
  if (t_scalar <= 0) {
    fprintf(
        stderr,
        "poseidon-calibrate-ops: the scalar-FP64 reference GEMM did not run; "
        "no tile row is written\n");
    return;
  }
  auto emit = [&](const char *name, const char *prec, double t_scheme,
                  bool ran) {
    if (!ran) {
      fprintf(
          stderr,
          "poseidon-calibrate-ops: %s,%s: WMMA GEMM unsupported on this arch; "
          "omitting row\n",
          name, prec);
      return;
    }
    double rel = t_scheme / t_scalar;
    if (rel >= 1.0) {
      fprintf(stderr,
              "poseidon-calibrate-ops: %s,%s: real GEMM rel=%.3f is not faster "
              "than scalar "
              "FP64; omitting row\n",
              name, prec, rel);
      return;
    }
    printf("%s,%s,%.9g\n", name, prec, rel);
  };
  bool ok;
  double t;
  t = tensor_gemm_ns<__half, float, __half, 16, 16, 16, 2, 4, 4, 2, 32, false>(
      GN, &ok);
  emit("wmma_mma_m16n16k16", "f16_f32", t, ok);
  t = tensor_gemm_ns<signed char, int, signed char, 16, 16, 16, 2, 4, 4, 2, 32,
                     false>(GN, &ok);
  emit("wmma_mma_m16n16k16", "s8_s32", t, ok);
  t = tensor_gemm_ns<__half, __half, __half, 16, 16, 16, 2, 4, 4, 2, 32, false>(
      GN, &ok);
  emit("wmma_mma_m16n16k16", "f16_f16", t, ok);
// mma.h has the BF16, TF32 and FP64 fragments from sm_80 on, so the device
// code of an older architecture is compiled without these three kernels; a
// device of one fails their launch, which omits the rows.
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  t = tensor_gemm_ns<__nv_bfloat16, float, __nv_bfloat16, 16, 16, 16, 2, 4, 4,
                     2, 32, false>(GN, &ok);
  emit("wmma_mma_m16n16k16", "bf16_f32", t, ok);
  t = tensor_gemm_ns<float, float, nvcuda::wmma::precision::tf32, 16, 16, 8, 2,
                     4, 4, 2, 32, true>(GN, &ok);
  emit("wmma_mma_m16n16k8", "tf32_f32", t, ok);
  t = tensor_gemm_ns<double, double, double, 8, 8, 4, 4, 4, 2, 2, 16, false>(
      GN, &ok);
  emit("wmma_mma_m8n8k4", "f64_f64", t, ok);
#endif
}
#endif

// The name and the processor of a device, as its cost model is filed under.
static void deviceArch(const gpuDeviceProp_t &prop, char *arch, size_t size) {
#ifdef __HIP__
  // gcnArchName carries the target features ("gfx942:sramecc+:xnack-"); the
  // processor alone names the cost model.
  snprintf(arch, size, "%s", prop.gcnArchName);
  if (char *colon = strchr(arch, ':'))
    *colon = 0;
#else
  snprintf(arch, size, "sm_%d%d", prop.major, prop.minor);
#endif
}

/// Whether `e` says that this vendor's runtime sees no device at all, as
/// against a device it could not initialize.
static bool isNoDevice(gpuError_t e) {
#ifdef __HIP__
  return e == hipErrorNoDevice || e == hipErrorInvalidDevice ||
         e == hipErrorInsufficientDriver;
#else
  return e == cudaErrorNoDevice || e == cudaErrorInvalidDevice ||
         e == cudaErrorInsufficientDriver;
#endif
}

/// The exit status of a run that finds no device of this vendor, after which
/// poseidon-calibrate tries the other vendor's microbenchmark; a device the
/// runtime could not initialize exits with 1.
constexpr int kExitNoDevice = 2;

int main(int argc, char **argv) {
  gpuDeviceProp_t prop;
  if (gpuError_t e = gpuGetDeviceProperties(&prop, 0); e != gpuSuccess) {
    fprintf(stderr, "%s\n", gpuGetErrorString(e));
    return isNoDevice(e) ? kExitNoDevice : 1;
  }
  char arch[sizeof(prop.name)];
  deviceArch(prop, arch, sizeof(arch));
  if (argc > 1 && !strcmp(argv[1], "--device")) {
    printf("%s\t%s\n", prop.name, arch);
    return 0;
  }

  // A clock rate that is not positive stops the run before any row is timed.
  gpu_timing::clockGhz();
  // 1024 threads are 32 warps of an SM, but only 16 waves of a CU, whose four
  // SIMDs hold 32: an AMD GPU takes two blocks per CU to be throughput-bound.
#ifdef __HIP__
  gCfg.blocks = prop.multiProcessorCount * 2;
#else
  gCfg.blocks = prop.multiProcessorCount;
#endif

  printf("# Generated by ops_gpu.cu on %s\n", prop.name);
  printf("# native_arch=%s\n", arch);
  printf("# scalar_types=double,float\n");

  size_t total = (size_t)gCfg.blocks * gCfg.threads;
  float *fout;
  POSEIDON_GPU_CHECK(gpuMalloc(&fout, total * sizeof(float)));
  double *dout;
  POSEIDON_GPU_CHECK(gpuMalloc(&dout, total * sizeof(double)));

#ifdef __HIP__
  // Bring the GPU to its sustained clock before the first row.
  for (int i = 0; i < 2000; ++i)
    fma_float<1024><<<gCfg.blocks, gCfg.threads>>>(fout);
  POSEIDON_GPU_CHECK(hipDeviceSynchronize());
  POSEIDON_GPU_CHECK(hipGetLastError());
#endif

#define FLOAT_ROW(stem, row)                                                   \
  printRow(#row, "float", CYCLES_PER_OP(stem##_float, fout))
#define DOUBLE_ROW(stem, row)                                                  \
  printRow(#row, "double", CYCLES_PER_OP(stem##_double, dout))
  PER_OP_ROWS(FLOAT_ROW)
  PER_OP_ROWS(DOUBLE_ROW)

  // The steps between the calls of a math function, one an operand; powi is
  // priced as pow.
  const double stepFloat = CYCLES_PER_OP(input_after_float, fout);
  const double stepDouble = CYCLES_PER_OP(input_after_double, dout);
#define MATH_ROWS(fn, row, operands)                                           \
  printRow(#row, "float",                                                      \
           CYCLES_PER_OP(fn##_float, fout) - operands * stepFloat);            \
  printRow(#row, "double",                                                     \
           CYCLES_PER_OP(fn##_double, dout) - operands * stepDouble);
#define UNARY(fn, lo, hi) MATH_ROWS(fn, fn, 1)
#define BINARY(fn, lo, hi, lo2, hi2) MATH_ROWS(fn, fn, 2)
#include "math_functions.def"
  MATH_ROWS(pow, powi, 2)

  // Each step converts there and back.
  printRow("fpext_float_to_double", "float",
           CYCLES_PER_OP(cvt_f32_f64, fout) * 0.5);
  printRow("fptrunc_double_to_float", "double",
           CYCLES_PER_OP(cvt_f64_f32, dout) * 0.5);
  const double integerCast = CYCLES_PER_OP(integer_cast, fout) * 0.5;
  printRow("fpext_float_to_double_integer", "float", integerCast);
  printRow("fptrunc_double_to_float_integer", "double", integerCast);
  const double integerPair = CYCLES_PER_OP(integer_pair, dout) * 0.5;
  printRow("pair_split_integer", "double", integerPair);
  printRow("pair_join_integer", "float", integerPair);

  POSEIDON_GPU_CHECK(gpuFree(fout));
  POSEIDON_GPU_CHECK(gpuFree(dout));
#ifndef __HIP__
  tileRows();
#endif
  return 0;
}
