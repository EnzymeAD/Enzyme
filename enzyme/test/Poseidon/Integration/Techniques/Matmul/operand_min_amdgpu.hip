// REQUIRES: amdgpu-registered-target, rocm
// DEFINE: %{hip} = %clang -x hip --offload-arch=gfx90a --rocm-path=%rocm_path --cuda-device-only --no-gpu-bundle-output -cuid=0 -O2 -c -DTAU=1e-3 -I%poseidon_profile_inc %loadClangEnzyme -Xclang -mllvm -Xclang -poseidon-profile-use=%t/prof -Xclang -mllvm -Xclang -poseidon-compilation-id=gfx90a -Xclang -mllvm -Xclang -poseidon-print -Xclang -mllvm -Xclang -poseidon-enable-algebraic=0 -Xclang -mllvm -Xclang -poseidon-matmul-library-calls %S/runtime_shape_library_call.cu
// RUN: rm -rf %t && mkdir -p %t/prof
// RUN: cp %S/../../../Inputs/host_gemm_hip/_ZL11HipKernel2DIZ6reduceiiiiPdS0_S0_iEUliE_EviT_~7202e5615af3fda3.fpprofile %t/prof/_ZL11HipKernel2DIZ6reduceiiiiPdS0_S0_iEUliE_EviT_~caa5c2a240f1bcf9.fpprofile
// RUN: %{hip} -Xclang -mllvm -Xclang -poseidon-cache=%t/subnormal -Xclang -mllvm -Xclang -poseidon-cost-model=%cost_models/cm_gfx90a_synthetic_floor_subnormal.csv -o %t/subnormal.co 2>&1 | FileCheck --implicit-check-not=tcec --implicit-check-not=tf32 --check-prefixes=CHECK,KEEP --implicit-check-not=_operand_min, %s
// RUN: %{hip} -Xclang -mllvm -Xclang -poseidon-cache=%t/normal -Xclang -mllvm -Xclang -poseidon-cost-model=%cost_models/cm_gfx90a_synthetic_floor_normal.csv -o %t/normal.co 2>&1 | FileCheck --implicit-check-not=tcec --implicit-check-not=tf32 --check-prefixes=CHECK,FLUSH --implicit-check-not=_operand_min, %s
// RUN: grep -v _operand_min, %cost_models/cm_gfx90a_synthetic_floor_subnormal.csv > %t/cm_gfx90a_absent.csv
// RUN: %{hip} -Xclang -mllvm -Xclang -poseidon-cache=%t/absent -Xclang -mllvm -Xclang -poseidon-cost-model=%t/cm_gfx90a_absent.csv -o %t/absent.co 2>&1 | FileCheck --implicit-check-not=tcec --implicit-check-not=tf32 --check-prefixes=ABSENT,CHECK,KEEP %s
// RUN: rm -f %t/subnormal/dp_* %t/subnormal/launches_* %t/absent/dp_* %t/absent/launches_*
// RUN: diff -r %t/subnormal %t/absent
// RUN: grep -h '"operand min"' %t/normal/matmul_accuracy_*.json | sort | FileCheck --check-prefix=KEY %s
// RUN: grep -v library_direct_operand_min,bf16_f32, %cost_models/cm_gfx90a_synthetic_floor_normal.csv > %t/cm_gfx90a_partial.csv
// RUN: %{hip} -Xclang -mllvm -Xclang -poseidon-cache=%t/partial -Xclang -mllvm -Xclang -poseidon-cost-model=%t/cm_gfx90a_partial.csv -o %t/partial.co 2>&1 | FileCheck --implicit-check-not=tcec --implicit-check-not=tf32 --check-prefix=PARTIAL %s

// The *_operand_min rows of a cost model, on the gfx90a library calls of the
// reduce of runtime_shape_library_call.cu at accuracy target 1e-3.

// ABSENT:      [poseidon] matmul[0] direct-dispatch cublas f16/f32: the cost model {{.*}}/cm_gfx90a_absent.csv has no 'library_direct_operand_min,f16_f32' row, so its f16 operands are taken to be kept down to 5.960464e-08, the format's smallest subnormal; poseidon-calibrate --gpu <id> --only operand-min measures what this device keeps
// ABSENT-NEXT: [poseidon] matmul[0] direct-dispatch cublas bf16/f32: the cost model {{.*}}/cm_gfx90a_absent.csv has no 'library_direct_operand_min,bf16_f32' row, so its bf16 operands are taken to be kept down to 9.183550e-41, the format's smallest subnormal; poseidon-calibrate --gpu <id> --only operand-min measures what this device keeps
// ABSENT-NOT:  _operand_min,

// KEEP:       [poseidon] domain error matmul in=f16 acc=f32 p95_relErr=[[HF16:2.927460e-04]] (sumcost=5.403221e+04)
// KEEP-NEXT:  [poseidon] domain error matmul in=bf16 acc=f32 p95_relErr=[[HBF16:2.360166e-03]] (sumcost=4.316881e+05)
// FLUSH:      [poseidon] domain error matmul in=f16 min=6.103516e-05 acc=f32 p95_relErr=3.374246e-04 (sumcost=6.217886e+04)
// FLUSH-NEXT: [poseidon] domain error matmul in=bf16 min=1.175494e-38 acc=f32 p95_relErr=[[HBF16:2.360166e-03]] (sumcost=4.316881e+05)

// CHECK-LABEL:      [poseidon] matmul[0] pricing: baseline/MAC=6.433333e+01 executions=7077888
// CHECK-NEXT:      [poseidon]   #0 ozaki-ii nm=8 wmma m16n16k16 s8/s32  compCost/MAC=2.010417e+00  rel=3.125000e-02  domainError=[[NM8:8.344801e-09]]
// CHECK-NEXT:      [poseidon]   #1 ozaki-ii nm=9 wmma m16n16k16 s8/s32  compCost/MAC=2.261719e+00  rel=3.515625e-02  domainError=5.880977e-10
// CHECK-NEXT:      [poseidon]   #2 ozaki-ii nm=10 wmma m16n16k16 s8/s32  compCost/MAC=2.513021e+00  rel=3.906250e-02  domainError=4.149549e-11
// CHECK-NEXT:      [poseidon]   #3 ozaki-ii nm=11 wmma m16n16k16 s8/s32  compCost/MAC=2.764323e+00  rel=4.296875e-02  domainError=2.958041e-12
// CHECK-NEXT:      [poseidon]   #4 ozaki-ii nm=12 wmma m16n16k16 s8/s32  compCost/MAC=3.015625e+00  rel=4.687500e-02  domainError=2.058277e-13
// CHECK-NEXT:      [poseidon]   #5 ozaki-ii nm=13 wmma m16n16k16 s8/s32  compCost/MAC=3.266927e+00  rel=5.078125e-02  domainError=1.450488e-14
// CHECK-NEXT:      [poseidon]   #6 ozaki-ii nm=14 wmma m16n16k16 s8/s32  compCost/MAC=3.518229e+00  rel=5.468750e-02  domainError=1.058689e-15
// KEEP-NEXT:  [poseidon]   #7 direct-dispatch cublas f16/f32  compCost/MAC=5.026042e-01  rel=7.812500e-03  domainError=[[HF16]]
// KEEP-NEXT:  [poseidon]   #8 direct-dispatch cublas bf16/f32  compCost/MAC=7.539062e-01  rel=1.171875e-02  domainError=[[HBF16]]
// KEEP-NEXT:  [poseidon]   #9 native-dgemm cublas f64/f64  compCost/MAC=3.216667e+01  rel=5.000000e-01  domainError=4.177700e-16
// FLUSH-NEXT: [poseidon]   #7 direct-dispatch cublas bf16/f32  compCost/MAC=7.539062e-01  rel=1.171875e-02  domainError=[[HBF16]]
// FLUSH-NEXT: [poseidon]   #8 native-dgemm cublas f64/f64  compCost/MAC=3.216667e+01  rel=5.000000e-01  domainError=4.177700e-16
// FLUSH:      [poseidon]   not offered: direct-dispatch cublas f16/f32: this device's product keeps f16 operands down to 6.10352e-05 and reads the smallest profiled operand magnitude, 1.92634e-05, as zero
// KEEP:       tau=1.000000e-03 {{.*}} rel=[[HF16]]{{$}}
// FLUSH:      tau=1.000000e-03 {{.*}} rel=[[NM8]]{{$}}
// KEEP:       Applying solution for matmul[0] -> direct-dispatch cublas f16/f32 (#7)
// FLUSH:      Applying solution for matmul[0] -> ozaki-ii nm=8 wmma m16n16k16 s8/s32 (#0)
// KEEP:       [poseidon] pin: _ZL11HipKernel2DIZ6reduceiiiiPdS0_S0_iEUliE_EviT_:M0=direct-dispatch cublas f16/f32
// FLUSH:      [poseidon] pin: _ZL11HipKernel2DIZ6reduceiiiiPdS0_S0_iEUliE_EviT_:M0=ozaki-ii nm=8 wmma m16n16k16 s8/s32

// KEY:      "operand min": "1.1754943508222875e-38",
// KEY-NEXT: "operand min": "6.103515625e-05",
// KEY-NOT:  operand min

// PARTIAL:      warning: Poseidon: matrix product 0, 192x1x192: direct-dispatch cublas bf16/f32 is not proposed: this device's cost model carries no measured 'library_direct_operand_min,bf16_f32' row; poseidon-calibrate --gpu <id> --only operand-min measures it
// PARTIAL:      [poseidon]   #6 ozaki-ii nm=14 wmma m16n16k16 s8/s32  compCost/MAC=3.518229e+00  rel=5.468750e-02  domainError=1.058689e-15
// PARTIAL-NEXT: [poseidon]   #7 native-dgemm cublas f64/f64  compCost/MAC=3.216667e+01  rel=5.000000e-01  domainError=4.177700e-16
// PARTIAL:      [poseidon]   not offered: direct-dispatch cublas f16/f32: this device's product keeps f16 operands down to 6.10352e-05 and reads the smallest profiled operand magnitude, 1.92634e-05, as zero
// PARTIAL:      tau=1.000000e-03 {{.*}} rel=8.344801e-09{{$}}
// PARTIAL:      Applying solution for matmul[0] -> ozaki-ii nm=8 wmma m16n16k16 s8/s32 (#0)
// PARTIAL:      [poseidon] pin: _ZL11HipKernel2DIZ6reduceiiiiPdS0_S0_iEUliE_EviT_:M0=ozaki-ii nm=8 wmma m16n16k16 s8/s32
