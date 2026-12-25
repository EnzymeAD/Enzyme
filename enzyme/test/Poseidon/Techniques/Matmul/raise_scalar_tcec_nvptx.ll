; DEFINE: %{opt} = %opt %newLoadEnzyme -passes="poseidon,poseidon-finalize,function(mem2reg,instsimplify,simplifycfg)" -poseidon-profile-use=%S/../../Inputs/matmul_site_profile -poseidon-early-prune \
; DEFINE:   -poseidon-enable-algebraic=false -poseidon-enable-precision=false -poseidon-enable-matmul -poseidon-matmul-library-calls=false -poseidon-cost-model=%cost_models/cm_sm_120_synthetic.csv \
; DEFINE:   -poseidon-print -S
; RUN: rm -rf %t && mkdir %t
; RUN: %{opt} %S/../../Inputs/stale_cache/matmul_device.ll -poseidon-cache=%t/c -poseidon-cost-budget=-1e-9 > %t/out 2>&1
; RUN: FileCheck %s < %t/out
; RUN: FileCheck --check-prefix=GUARD %s < %t/out

; A scalar FMA reduction loop is raised in-kernel: the direct and TCEC classes
; are priced from the fixture's inkernel_rel rows and the most accurate
; cost-reducing one, TCEC n=3, is materialized.

; CHECK: [poseidon] Found 1 matrix product(s) in preprocess_matmul_body
; CHECK-NEXT: Matmul[0]: 16x16x16 type=f64 origin=ConstantShape
; CHECK: matmul[0] pricing: baseline/MAC=5.120000e+02 executions=8192
; CHECK-NEXT: {{#}}0 wmma m16n16k16 f16/f32 compCost/MAC=3.200000e+01 rel=6.250000e-02
; CHECK-NEXT: {{#}}1 tcec n=2 wmma m16n16k16 f16/f32 compCost/MAC=4.000000e+01 rel=7.812500e-02
; CHECK-NEXT: {{#}}2 tcec n=3 wmma m16n16k16 f16/f32 compCost/MAC=4.800000e+01 rel=9.375000e-02
; CHECK: [poseidon] matmul[0] candidates (initial cost=5.120000e+02, executions=8192, globalM=16, globalN=16, globalK=16, K=16, gridCTAs=1):
; CHECK-NEXT: wmma m16n16k16 f16/f32: {{.*}}cost=-3.932160e+06
; CHECK-NEXT: tcec n=2 wmma m16n16k16 f16/f32: {{.*}}cost=-3.866624e+06
; CHECK-NEXT: tcec n=3 wmma m16n16k16 f16/f32: {{.*}}cost=-3.801088e+06
; CHECK: Applying solution for matmul[0] -> tcec n=3 wmma m16n16k16 f16/f32 (#2)
; CHECK: ; Function Attrs: alwaysinline convergent mustprogress nofree norecurse nounwind{{$}}
; CHECK-LABEL: define {{.*}} @preprocess_matmul_body(
; The fill stores each operand as three f16 slices.
; CHECK-DAG: [[A0P:%[0-9]+]] = getelementptr {{.*}}@__poseidon_tcec_preprocess_matmul_body_a0_f16_16x16 to ptr)
; CHECK-DAG: store half %{{[0-9]+}}, ptr [[A0P]], align 2
; CHECK-DAG: [[A1P:%[0-9]+]] = getelementptr {{.*}}@__poseidon_tcec_preprocess_matmul_body_a1_f16_16x16 to ptr)
; CHECK-DAG: store half %{{[0-9]+}}, ptr [[A1P]], align 2
; CHECK-DAG: [[A2P:%[0-9]+]] = getelementptr {{.*}}@__poseidon_tcec_preprocess_matmul_body_a2_f16_16x16 to ptr)
; CHECK-DAG: store half %{{[0-9]+}}, ptr [[A2P]], align 2
; CHECK-DAG: [[B0P:%[0-9]+]] = getelementptr {{.*}}@__poseidon_tcec_preprocess_matmul_body_b0_f16_16x16 to ptr)
; CHECK-DAG: store half %{{[0-9]+}}, ptr [[B0P]], align 2
; CHECK-DAG: [[B1P:%[0-9]+]] = getelementptr {{.*}}@__poseidon_tcec_preprocess_matmul_body_b1_f16_16x16 to ptr)
; CHECK-DAG: store half %{{[0-9]+}}, ptr [[B1P]], align 2
; CHECK-DAG: [[B2P:%[0-9]+]] = getelementptr {{.*}}@__poseidon_tcec_preprocess_matmul_body_b2_f16_16x16 to ptr)
; CHECK-DAG: store half %{{[0-9]+}}, ptr [[B2P]], align 2
; The products of the slices i and j with i + j < 3 go to the accumulator i + j.
; CHECK-DAG: [[LA0:%[0-9]+]] = {{.*}}call {{.*}} @llvm.nvvm.wmma.m16n16k16.load.a.row.stride.f16.p0(ptr addrspacecast (ptr addrspace(3) @__poseidon_tcec_preprocess_matmul_body_a0_f16_16x16 to ptr), i32 16)
; CHECK-DAG: [[A0E:%[0-9]+]] = extractvalue {{.*}} [[LA0]], 0
; CHECK-DAG: [[LA1:%[0-9]+]] = {{.*}}call {{.*}} @llvm.nvvm.wmma.m16n16k16.load.a.row.stride.f16.p0(ptr addrspacecast (ptr addrspace(3) @__poseidon_tcec_preprocess_matmul_body_a1_f16_16x16 to ptr), i32 16)
; CHECK-DAG: [[A1E:%[0-9]+]] = extractvalue {{.*}} [[LA1]], 0
; CHECK-DAG: [[LA2:%[0-9]+]] = {{.*}}call {{.*}} @llvm.nvvm.wmma.m16n16k16.load.a.row.stride.f16.p0(ptr addrspacecast (ptr addrspace(3) @__poseidon_tcec_preprocess_matmul_body_a2_f16_16x16 to ptr), i32 16)
; CHECK-DAG: [[A2E:%[0-9]+]] = extractvalue {{.*}} [[LA2]], 0
; CHECK-DAG: [[LB0:%[0-9]+]] = {{.*}}call {{.*}} @llvm.nvvm.wmma.m16n16k16.load.b.row.stride.f16.p0(ptr addrspacecast (ptr addrspace(3) @__poseidon_tcec_preprocess_matmul_body_b0_f16_16x16 to ptr), i32 16)
; CHECK-DAG: [[B0E:%[0-9]+]] = extractvalue {{.*}} [[LB0]], 0
; CHECK-DAG: [[LB1:%[0-9]+]] = {{.*}}call {{.*}} @llvm.nvvm.wmma.m16n16k16.load.b.row.stride.f16.p0(ptr addrspacecast (ptr addrspace(3) @__poseidon_tcec_preprocess_matmul_body_b1_f16_16x16 to ptr), i32 16)
; CHECK-DAG: [[B1E:%[0-9]+]] = extractvalue {{.*}} [[LB1]], 0
; CHECK-DAG: [[LB2:%[0-9]+]] = {{.*}}call {{.*}} @llvm.nvvm.wmma.m16n16k16.load.b.row.stride.f16.p0(ptr addrspacecast (ptr addrspace(3) @__poseidon_tcec_preprocess_matmul_body_b2_f16_16x16 to ptr), i32 16)
; CHECK-DAG: [[B2E:%[0-9]+]] = extractvalue {{.*}} [[LB2]], 0
; CHECK-DAG: [[M00:%[0-9]+]] = {{.*}}call {{.*}} @llvm.nvvm.wmma.m16n16k16.mma.row.row.f32.f32(<2 x half> [[A0E]], {{.*}}, <2 x half> [[B0E]], {{.*}}, float 0.000000e+00, float {{.*}})
; CHECK-DAG: [[M00E:%[0-9]+]] = extractvalue {{.*}} [[M00]], 0
; CHECK-DAG: [[M01:%[0-9]+]] = {{.*}}call {{.*}} @llvm.nvvm.wmma.m16n16k16.mma.row.row.f32.f32(<2 x half> [[A0E]], {{.*}}, <2 x half> [[B1E]], {{.*}}, float 0.000000e+00, float {{.*}})
; CHECK-DAG: [[M01E:%[0-9]+]] = extractvalue {{.*}} [[M01]], 0
; CHECK-DAG: [[M02:%[0-9]+]] = {{.*}}call {{.*}} @llvm.nvvm.wmma.m16n16k16.mma.row.row.f32.f32(<2 x half> [[A0E]], {{.*}}, <2 x half> [[B2E]], {{.*}}, float 0.000000e+00, float {{.*}})
; CHECK-DAG: [[M02E:%[0-9]+]] = extractvalue {{.*}} [[M02]], 0
; CHECK-DAG: [[M10:%[0-9]+]] = {{.*}}call {{.*}} @llvm.nvvm.wmma.m16n16k16.mma.row.row.f32.f32(<2 x half> [[A1E]], {{.*}}, <2 x half> [[B0E]], {{.*}}, float [[M01E]], float {{.*}})
; CHECK-DAG: [[M10E:%[0-9]+]] = extractvalue {{.*}} [[M10]], 0
; CHECK-DAG: [[M11:%[0-9]+]] = {{.*}}call {{.*}} @llvm.nvvm.wmma.m16n16k16.mma.row.row.f32.f32(<2 x half> [[A1E]], {{.*}}, <2 x half> [[B1E]], {{.*}}, float [[M02E]], float {{.*}})
; CHECK-DAG: [[M11E:%[0-9]+]] = extractvalue {{.*}} [[M11]], 0
; CHECK-DAG: [[M20:%[0-9]+]] = {{.*}}call {{.*}} @llvm.nvvm.wmma.m16n16k16.mma.row.row.f32.f32(<2 x half> [[A2E]], {{.*}}, <2 x half> [[B0E]], {{.*}}, float [[M11E]], float {{.*}})
; CHECK-DAG: [[M20E:%[0-9]+]] = extractvalue {{.*}} [[M20]], 0
; CHECK-DAG: [[M00S:%[0-9]+]] = fadd float [[M00E]], 0.000000e+00
; CHECK-DAG: [[D0:%[^ ]+]] = phi float [ [[M00S]], %{{[^ ]+}} ]
; CHECK-DAG: call void @llvm.nvvm.wmma.m16n16k16.store.d.row.stride.f32.p0(ptr addrspacecast (ptr addrspace(3) @__poseidon_tcec_preprocess_matmul_body_d0_f32_16x16 to ptr), float [[D0]], {{.*}}, i32 16)
; CHECK-DAG: [[D1:%[^ ]+]] = phi float [ [[M10E]], %{{[^ ]+}} ]
; CHECK-DAG: call void @llvm.nvvm.wmma.m16n16k16.store.d.row.stride.f32.p0(ptr addrspacecast (ptr addrspace(3) @__poseidon_tcec_preprocess_matmul_body_d1_f32_16x16 to ptr), float [[D1]], {{.*}}, i32 16)
; CHECK-DAG: [[D2:%[^ ]+]] = phi float [ [[M20E]], %{{[^ ]+}} ]
; CHECK-DAG: call void @llvm.nvvm.wmma.m16n16k16.store.d.row.stride.f32.p0(ptr addrspacecast (ptr addrspace(3) @__poseidon_tcec_preprocess_matmul_body_d2_f32_16x16 to ptr), float [[D2]], {{.*}}, i32 16)
; The readback scales the second and third accumulators by 2^-11 and 2^-22.
; CHECK-DAG: [[E0P:%[0-9]+]] = getelementptr {{.*}}@__poseidon_tcec_preprocess_matmul_body_d0_f32_16x16 to ptr), i64
; CHECK-DAG: [[E0:%[0-9]+]] = load float, ptr [[E0P]], align 4
; CHECK-DAG: [[E1P:%[0-9]+]] = getelementptr {{.*}}@__poseidon_tcec_preprocess_matmul_body_d1_f32_16x16 to ptr), i64
; CHECK-DAG: [[E1:%[0-9]+]] = load float, ptr [[E1P]], align 4
; CHECK-DAG: [[E2P:%[0-9]+]] = getelementptr {{.*}}@__poseidon_tcec_preprocess_matmul_body_d2_f32_16x16 to ptr), i64
; CHECK-DAG: [[E2:%[0-9]+]] = load float, ptr [[E2P]], align 4
; CHECK-DAG: [[E1S:%[0-9]+]] = fmul float [[E1]], {{f0x3A000000|0x3F40000000000000}}
; CHECK-DAG: [[E2S:%[0-9]+]] = fmul float [[E2]], {{f0x34800000|0x3E90000000000000}}
; CHECK-DAG: [[S1:%[0-9]+]] = fadd float [[E0]], [[E1S]]
; CHECK-DAG: [[S2:%[0-9]+]] = fadd float [[S1]], [[E2S]]
; CHECK-DAG: fpext float [[S2]] to double

; Blocks of another shape than the profiled 16 x 16 x 1 run the loop as written.
; GUARD-LABEL: define {{.*}} @preprocess_matmul_body(
; GUARD-DAG: [[NX:%[0-9]+]] = tail call i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
; GUARD-DAG: [[X:%[0-9]+]] = icmp eq i32 [[NX]], 16
; GUARD-DAG: [[NY:%[0-9]+]] = tail call i32 @llvm.nvvm.read.ptx.sreg.ntid.y()
; GUARD-DAG: [[Y:%[0-9]+]] = icmp eq i32 [[NY]], 16
; GUARD-DAG: [[NZ:%[0-9]+]] = tail call i32 @llvm.nvvm.read.ptx.sreg.ntid.z()
; GUARD-DAG: [[Z:%[0-9]+]] = icmp eq i32 [[NZ]], 1
; GUARD: [[XY:%[0-9]+]] = and i1 [[X]], [[Y]]
; GUARD: [[SAME:%[0-9]+]] = and i1 [[Z]], [[XY]]
; GUARD: br i1 [[SAME]], label %{{.+}}, label %[[LOOP:.+]]{{$}}
; GUARD: {{^}}[[LOOP]]:
; GUARD: [[RES:%.+]] = phi double [ [[SUM:%.+]], %{{.+}} ], [ %{{[0-9]+}}, %{{.+}} ]
; GUARD: store double [[RES]], ptr %{{[0-9]+}}, align 8
; GUARD-NEXT: ret void
; GUARD: [[SUM]] = tail call double @llvm.fmuladd.f64(
