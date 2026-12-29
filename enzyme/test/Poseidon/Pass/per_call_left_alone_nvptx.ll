; DEFINE: %{opt} = %opt %s %loadPipeline -passes="default<O2>" -S
; RUN: rm -rf %t && mkdir %t
; RUN: %{opt} -o %t/plain.ll
; RUN: %{opt} -poseidon-profile-use=%S/../Inputs/unrelated_site_profile -poseidon-print -o %t/left.ll 2>&1 | FileCheck --check-prefix=LEFT %s
; RUN: diff %t/plain.ll %t/left.ll
; RUN: FileCheck %s < %t/left.ll

; A module whose call sites are all left alone is emitted as a build without a
; profile compiles it: the determinant caller and callee share is computed once.

; LEFT: [poseidon] every site of {{.*}} was left alone; emitting the module as written
; CHECK-LABEL: define {{.*}} @k(
; CHECK-COUNT-1: fsub
; CHECK-NOT: fsub
; CHECK: ret void

target datalayout = "e-p6:32:32-i64:64-i128:128-i256:256-v16:16-v32:32-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

define void @vol(ptr %a, ptr %v) #0 {
  %a0 = load double, ptr %a
  %p1 = getelementptr inbounds double, ptr %a, i64 1
  %a1 = load double, ptr %p1
  %p2 = getelementptr inbounds double, ptr %a, i64 2
  %a2 = load double, ptr %p2
  %p3 = getelementptr inbounds double, ptr %a, i64 3
  %a3 = load double, ptr %p3
  %m0 = fmul double %a0, %a1
  %m1 = fmul double %a2, %a3
  %J = fsub double %m0, %m1
  %s = fadd double %J, -1.0
  %r = fmul double %J, %s
  store double %r, ptr %v
  ret void
}

define ptx_kernel void @k(ptr %x) #0 {
  %a = alloca [4 x double]
  %v = alloca double
  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %a, ptr align 8 %x, i64 32, i1 false)
  %a0 = load double, ptr %a
  %p1 = getelementptr inbounds double, ptr %a, i64 1
  %a1 = load double, ptr %p1
  %p2 = getelementptr inbounds double, ptr %a, i64 2
  %a2 = load double, ptr %p2
  %p3 = getelementptr inbounds double, ptr %a, i64 3
  %a3 = load double, ptr %p3
  %m0 = fmul double %a0, %a1
  %m1 = fmul double %a2, %a3
  %J = fsub double %m0, %m1
  call void (ptr, ...) @__poseidon_optimize(ptr @vol, metadata !"poseidon_tau", double 1.0e-10, ptr %a, ptr %v)
  %vol = load double, ptr %v
  %r = fdiv double %vol, %J
  %x4 = getelementptr inbounds double, ptr %x, i64 4
  store double %r, ptr %x4
  ret void
}

declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)
declare void @__poseidon_optimize(ptr, ...)

attributes #0 = { "target-cpu"="sm_120" }
