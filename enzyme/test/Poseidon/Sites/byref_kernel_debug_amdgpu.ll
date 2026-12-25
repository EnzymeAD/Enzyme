; REQUIRES: amdgpu-registered-target
; RUN: %opt %s %newLoadEnzyme -passes="poseidon,poseidon-finalize,verify" -poseidon-kernels=k -poseidon-profile-use=%S/../Inputs/unrelated_site_profile -poseidon-cache=%t -S 2>/dev/null | FileCheck %s

; The debug record of a parameter an AMDGPU kernel takes by reference moves
; with the kernel's code into the body that takes its place.

; CHECK-LABEL: define internal void @k_poseidon_body(
; CHECK-SAME: ptr {{.*}}[[P:%[^ ]+]])
; CHECK-NEXT: #dbg_value(ptr [[P]],

target datalayout = "e-m:e-p:64:64-p1:64:64-p2:32:32-p3:32:32-p4:64:64-p5:32:32-p6:32:32-p7:160:256:256:32-p8:128:128:128:48-p9:192:256:256:32-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-v2048:2048-n32:64-S32-A5-G1-ni:7:8:9"
target triple = "amdgcn-amd-amdhsa"

%struct.P = type { ptr, double }

define amdgpu_kernel void @k(ptr addrspace(4) byref(%struct.P) align 8 %p) !dbg !5 {
  #dbg_value(ptr addrspace(4) %p, !8, !DIExpression(DW_OP_deref), !10)
  %x = load ptr, ptr addrspace(4) %p, align 8, !dbg !10
  %v = load double, ptr %x, align 8, !dbg !10
  %m = fmul double %v, %v, !dbg !10
  store double %m, ptr %x, align 8, !dbg !10
  ret void, !dbg !10
}

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!2}
!0 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus, file: !1, emissionKind: FullDebug)
!1 = !DIFile(filename: "a.hip", directory: "/")
!2 = !{i32 2, !"Debug Info Version", i32 3}
!5 = distinct !DISubprogram(name: "k", scope: !1, file: !1, line: 1, type: !6, unit: !0, spFlags: DISPFlagDefinition)
!6 = !DISubroutineType(types: !7)
!7 = !{null}
!8 = !DILocalVariable(name: "p", arg: 1, scope: !5, file: !1, line: 1, type: !9)
!9 = !DIBasicType(name: "double", size: 64, encoding: DW_ATE_float)
!10 = !DILocation(line: 2, scope: !5)
