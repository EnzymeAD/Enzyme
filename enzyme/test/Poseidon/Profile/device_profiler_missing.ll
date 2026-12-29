; A build without a GPU's device profiler stops at the first probe of a module
; for that GPU, naming what it lacks; a module without a probe compiles. A
; build without the host runtime stops where a host module needs it: under
; profile generation, not in a compile without a profile or with one.
; UNSUPPORTED: cuda-toolkit && amdgpu-device-profiler
; RUN: rm -rf %t && split-file %s %t
; RUN: %if !cuda-toolkit %{ not %opt %t/nvptx.ll %newLoadEnzyme -passes="poseidon-finalize" -poseidon-profile-generate -poseidon-cache=%t/c -disable-output 2>&1 | FileCheck --check-prefix=NVPTX --implicit-check-not=PLEASE %s %}
; RUN: %if !cuda-toolkit %{ %opt %t/nvptx_noprobe.ll %newLoadEnzyme -passes="poseidon-finalize" -poseidon-profile-generate -poseidon-cache=%t/c -disable-output %}
; RUN: %if !amdgpu-device-profiler %{ not %opt %t/amdgpu.ll %newLoadEnzyme -passes="poseidon-finalize" -poseidon-profile-generate -poseidon-cache=%t/c -disable-output 2>&1 | FileCheck --check-prefix=AMDGPU --implicit-check-not=PLEASE %s %}
; RUN: %if !host-runtime %{ not %opt %t/host.ll %newLoadEnzyme -passes="poseidon,enzyme,poseidon-finalize" -poseidon-profile-generate -poseidon-cache=%t/c -disable-output 2>&1 | FileCheck --check-prefix=HOST --implicit-check-not=PLEASE %s %}
; RUN: %if !host-runtime %{ %opt %t/host.ll %newLoadEnzyme -passes="poseidon,poseidon-finalize" -S | FileCheck --check-prefix=PLAIN %s %}
; RUN: %if !host-runtime %{ %opt %t/host.ll %newLoadEnzyme -passes="poseidon,poseidon-finalize" -poseidon-profile-use=%S/../Inputs/canonical_hash -poseidon-tau=1e-6 -poseidon-enable-algebraic=false -poseidon-cost-model=%cost_models/cm_cpu_native.csv -poseidon-cache=%t/c -S | FileCheck --check-prefix=USE %s %}

; NVPTX: error: {{.*}}k{{.*}}Poseidon: this build of Poseidon has no NVPTX device profiler
; AMDGPU: error: {{.*}}k{{.*}}Poseidon: this build of Poseidon has no AMDGPU device profiler
; HOST: error: Poseidon: this build of Poseidon has no host runtime, so it cannot profile host code or replace a launch by a library call; configure it with an LLVM that has clang
; PLAIN: call void @__poseidon_metric(
; PLAIN: declare extern_weak void @__poseidon_metric(
; USE: fadd float

;--- nvptx.ll
target triple = "nvptx64-nvidia-cuda"

@poseidon.site.k = private unnamed_addr addrspace(4) constant [2 x i8] c"k\00"

define ptx_kernel void @k(ptr addrspace(1) %x) {
entry:
  %v = load double, ptr addrspace(1) %x, align 8
  call void @__poseidon_device_log_value(ptr addrspacecast (ptr addrspace(4) @poseidon.site.k to ptr), i64 0, double %v, i64 0, ptr null)
  ret void
}

declare void @__poseidon_device_log_value(ptr, i64, double, i64, ptr)

;--- nvptx_noprobe.ll
target triple = "nvptx64-nvidia-cuda"

define ptx_kernel void @k(ptr addrspace(1) %x) {
entry:
  store double 1.0, ptr addrspace(1) %x, align 8
  ret void
}

;--- amdgpu.ll
target datalayout = "e-p:64:64-p1:64:64-p2:32:32-p3:32:32-p4:64:64-p5:32:32-p6:32:32-p7:160:256:256:32-p8:128:128:128:48-p9:192:256:256:32-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-v2048:2048-n32:64-S32-A5-G1-ni:7:8:9"
target triple = "amdgcn-amd-amdhsa"

@poseidon.site.k = private unnamed_addr addrspace(4) constant [2 x i8] c"k\00"

define amdgpu_kernel void @k(ptr addrspace(1) %x) #0 {
entry:
  %v = load double, ptr addrspace(1) %x, align 8
  call void @__poseidon_device_log_value(ptr addrspacecast (ptr addrspace(4) @poseidon.site.k to ptr), i64 0, double %v, i64 0, ptr null)
  ret void
}

declare void @__poseidon_device_log_value(ptr, i64, double, i64, ptr)

attributes #0 = { "target-cpu"="gfx942" }

;--- host.ll
@.str = private unnamed_addr constant [18 x i8] c"poseidon_optimize\00", section "llvm.metadata"
@.file = private unnamed_addr constant [4 x i8] c"f.c\00", section "llvm.metadata"
@llvm.global.annotations = appending global [1 x { ptr, ptr, ptr, i32, ptr }] [{ ptr, ptr, ptr, i32, ptr } { ptr @f, ptr @.str, ptr @.file, i32 1, ptr null }], section "llvm.metadata"

define void @f(ptr %x, double %y, double %z, ptr %out, ptr %calls) #0 {
  %v = load double, ptr %x
  %add = fadd double %v, %y
  %mul = fmul double %add, %z
  store double %mul, ptr %out
  ret void
}

define void @report(ptr %name, double %v) {
  %has = icmp ne ptr @__poseidon_metric, null
  br i1 %has, label %metric, label %done
metric:
  call void @__poseidon_metric(ptr %name, double %v)
  br label %done
done:
  ret void
}

declare extern_weak void @__poseidon_metric(ptr, double)

attributes #0 = { "target-cpu"="x86-64" }
