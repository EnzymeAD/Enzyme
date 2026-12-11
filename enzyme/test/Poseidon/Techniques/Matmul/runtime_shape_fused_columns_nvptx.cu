// REQUIRES: cuda-toolkit
// From LLVM 22 an sm_120 compile needs the PTX version of a CUDA installation.
// RUN: rm -rf %t && mkdir -p %t/prof
// RUN: sed 's/^MaxBlockDims = 1 64 1$/MaxBlockDims = 3 64 1/' %S/../../Inputs/host_gemm_hip/_ZL11HipKernel2DIZ6reduceiiiiPdS0_S0_iEUliE_EviT_~7202e5615af3fda3.fpprofile > %t/prof/_ZL10CuKernel2DIZ6reduceiiiiPdS0_S0_EUliE_EviT_~336e783cdb9a885d.fpprofile
// DEFINE: %{cc} = %clang -x cuda --cuda-device-only --cuda-gpu-arch=sm_120 -nocudainc -nocudalib -O2 -S -emit-llvm -I%poseidon_profile_inc %loadClangPoseidon -mllvm -poseidon-cost-model=%cost_models/cm_sm_120_synthetic_library.csv -mllvm -poseidon-print -mllvm -poseidon-enable-algebraic=0 -mllvm -poseidon-enable-precision=0 -mllvm -poseidon-enable-matmul -mllvm -poseidon-profile-use=%t/prof %s -o /dev/null
// RUN: %{cc} -mllvm -poseidon-cache=%t/on -mllvm -poseidon-matmul-fuse-assumed 2>&1 | FileCheck %s
// RUN: %{cc} -mllvm -poseidon-cache=%t/off 2>&1 | FileCheck --check-prefix=OFF --implicit-check-not='recognized GEMM' --implicit-check-not='wrote descriptor' %s

// The reduce of runtime_shape_library_call.cu over every component q of the
// output, as MFEM's ElasticityAddMultPA_<3, -1, -1> computes it: a thread loop
// along x over the components, whose compile-time extent qSize also sizes the
// two tensors the kernel captures. q and the element e number the columns of
// one product, y(i, q + qSize * e) = sum over p, m of G(p, m, i) * Q(p, m, q,
// e), densely only if each tensor's stored extent is qSize, which the dispatch
// checks at the launch. Without -poseidon-matmul-fuse-assumed (OFF) the two
// column indices are not fused and the product is not recognized.

#include "poseidon/poseidon.h"

#define TID(a) __nvvm_read_ptx_sreg_tid_##a()
#define NTID(a) __nvvm_read_ptx_sreg_ntid_##a()
#define CTAID(a) __nvvm_read_ptx_sreg_ctaid_##a()
#define HD __attribute__((host, device))

template <int D> struct DeviceTensor {
  int capacity;
  double *data;
  int sizes[D];
  template <typename... I> HD double &operator()(I... i) const {
    const int idx[D] = {i...};
    int r = idx[D - 1];
    for (int k = D - 2; k >= 0; --k)
      r = idx[k] + sizes[k] * r;
    return data[r];
  }
};

template <typename... I> DeviceTensor<sizeof...(I)> Reshape(double *p, I... n) {
  DeviceTensor<sizeof...(I)> t{1, p, {n...}};
  for (int k = 0; k < (int)sizeof...(I); ++k)
    t.capacity *= t.sizes[k];
  return t;
}

template <typename BODY>
__attribute__((global)) static void CuKernel2D(const int N, BODY body) {
  const int k = CTAID(x) * NTID(z) + TID(z);
  if (k >= N)
    return;
  body(k);
}

void reduce(int np, int ldq, int ne, int nd, double *Q, double *Gp,
            double *y) {
  constexpr int d = 3, qSize = 3;
  const auto QRead = Reshape(Q, ldq, d, qSize, ne);
  const auto G = Reshape(Gp, np, d, nd);
  auto yDev = Reshape(y, nd, qSize, ne);
  auto body = [=] HD POSEIDON_OPTIMIZE_TAU(1e-12)(int e) {
    for (int i = TID(y); i < nd; i += NTID(y))
      for (int q = TID(x); q < qSize; q += NTID(x)) {
        double sum = 0.;
        for (int m = 0; m < d; m++)
          for (int p = 0; p < np; p++)
            sum += QRead(p, m, q, e) * G(p, m, i);
        yDev(i, q, e) += sum;
      }
  };
  void *k = (void *)CuKernel2D<decltype(body)>;
  (void)k;
}

// CHECK: [poseidon] [[BODY:preprocess__ZL10CuKernel2D[^ ]+_poseidon_body]]: recognized GEMM from 3 reduction loop(s)
// CHECK-NEXT: [poseidon]   C = A^T*B + beta*C  beta=1.000000e+00
// CHECK-NEXT: [poseidon]   M=arg1[+0]  Ncols=3*arg0  K=3*arg1[+4]
// CHECK-NEXT: [poseidon]   lda=arg1[+56]*arg1[+60]  ldb=arg1[+24]*arg1[+28]  ldc=arg1[+88]
// CHECK-NEXT: [poseidon]   aColMajor=0 bColMajor=1 cColMajor=1  C=param1[+80] A=param1[+48] B=param1[+16]
// CHECK-NEXT: [poseidon]   dense only if param1[+4] == param1[+24] (checked at the launch)
// CHECK-NEXT: [poseidon]   dense only if param1[+4] == param1[+56] (checked at the launch)
// CHECK-NEXT: [poseidon]   dense only if param1[+32] == 3 (checked at the launch)
// CHECK-NEXT: [poseidon]   dense only if param1[+92] == 3 (checked at the launch)
// CHECK-NEXT: [poseidon]   profile shape M=64 Ncols=576 K=192 (per-CTA tile 64x3, launches=1 CTAs/launch=192 MACs=7077888)
// CHECK: [poseidon] wrote descriptor for _ZL10CuKernel2DIZ6reduceiiiiPdS0_S0_EUliE_EviT_: C=arg1[+80] A=arg1[+48] B=arg1[+16] arg1[+0]x3*arg0x3*arg1[+4] nm={{[0-9]+}} (standalone), if arg1[+4] == arg1[+24], if arg1[+4] == arg1[+56], if arg1[+32] == 3, if arg1[+92] == 3

// OFF: [poseidon] {{preprocess__ZL10CuKernel2D[^ ]+_poseidon_body}}: reduction chain of 3 loop(s) is not a library-call runtime-shape product: an operand's two free indices are not a dense fused numbering (stride/extent mismatch)
