; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -enzyme-preopt=false -enzyme -mem2reg -instsimplify -simplifycfg -S | FileCheck %s; fi
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s

; A work-group barrier between a store to work-group memory and a load from
; another work-item's slot must reappear in the reverse pass, with its
; operands, between the accumulation into the shadow of the load and the read
; of the shadow of the store. On SPIR-V the barrier is a call to
; __spirv_ControlBarrier(execution scope, memory scope, memory semantics), or
; one of the OpenCL built-ins barrier and work_group_barrier.

target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G1"
target triple = "spirv64-unknown-unknown"

@tile = internal unnamed_addr addrspace(3) global [64 x double] undef, align 8

declare void @_Z22__spirv_ControlBarrierjjj(i32, i32, i32) #0
declare spir_func void @_Z7barrierj(i32) #0
declare spir_func void @_Z18work_group_barrierj(i32) #0
declare spir_func void @_Z18work_group_barrierj12memory_scope(i32, i32) #0
declare void @__enzyme_autodiff(...)

; y[i] = x[i ^ 1] through work-group memory, i being the local work-item id.
define void @spirv(ptr addrspace(1) %x, ptr addrspace(1) %y, i64 %i) {
entry:
  %px = getelementptr inbounds double, ptr addrspace(1) %x, i64 %i
  %v = load double, ptr addrspace(1) %px, align 8
  %st = getelementptr inbounds [64 x double], ptr addrspace(3) @tile, i64 0, i64 %i
  store double %v, ptr addrspace(3) %st, align 8
  call void @_Z22__spirv_ControlBarrierjjj(i32 2, i32 2, i32 784) #0
  %j = xor i64 %i, 1
  %ld = getelementptr inbounds [64 x double], ptr addrspace(3) @tile, i64 0, i64 %j
  %w = load double, ptr addrspace(3) %ld, align 8
  %py = getelementptr inbounds double, ptr addrspace(1) %y, i64 %i
  store double %w, ptr addrspace(1) %py, align 8
  ret void
}

define void @grad_spirv(ptr addrspace(1) %x, ptr addrspace(1) %dx, ptr addrspace(1) %y, ptr addrspace(1) %dy, i64 %i) {
entry:
  tail call void (...) @__enzyme_autodiff(ptr @spirv, ptr addrspace(1) %x, ptr addrspace(1) %dx, ptr addrspace(1) %y, ptr addrspace(1) %dy, i64 %i)
  ret void
}

; Split mode, as KernelAbstractions uses: the reverse function needs the
; barrier too.
declare ptr @__enzyme_augmentfwd(...)
declare void @__enzyme_reverse(...)

define void @split_spirv(ptr addrspace(1) %x, ptr addrspace(1) %dx, ptr addrspace(1) %y, ptr addrspace(1) %dy, i64 %i) {
entry:
  %tape = call ptr (...) @__enzyme_augmentfwd(ptr @spirv, ptr addrspace(1) %x, ptr addrspace(1) %dx, ptr addrspace(1) %y, ptr addrspace(1) %dy, i64 %i)
  call void (...) @__enzyme_reverse(ptr @spirv, ptr addrspace(1) %x, ptr addrspace(1) %dx, ptr addrspace(1) %y, ptr addrspace(1) %dy, i64 %i, ptr %tape)
  ret void
}

; The same kernel with the OpenCL built-ins.
define void @opencl(ptr addrspace(1) %x, ptr addrspace(1) %y, i64 %i) {
entry:
  %px = getelementptr inbounds double, ptr addrspace(1) %x, i64 %i
  %v = load double, ptr addrspace(1) %px, align 8
  %st = getelementptr inbounds [64 x double], ptr addrspace(3) @tile, i64 0, i64 %i
  store double %v, ptr addrspace(3) %st, align 8
  call spir_func void @_Z7barrierj(i32 1) #0
  call spir_func void @_Z18work_group_barrierj(i32 1) #0
  call spir_func void @_Z18work_group_barrierj12memory_scope(i32 1, i32 1) #0
  %j = xor i64 %i, 1
  %ld = getelementptr inbounds [64 x double], ptr addrspace(3) @tile, i64 0, i64 %j
  %w = load double, ptr addrspace(3) %ld, align 8
  %py = getelementptr inbounds double, ptr addrspace(1) %y, i64 %i
  store double %w, ptr addrspace(1) %py, align 8
  ret void
}

define void @grad_opencl(ptr addrspace(1) %x, ptr addrspace(1) %dx, ptr addrspace(1) %y, ptr addrspace(1) %dy, i64 %i) {
entry:
  tail call void (...) @__enzyme_autodiff(ptr @opencl, ptr addrspace(1) %x, ptr addrspace(1) %dx, ptr addrspace(1) %y, ptr addrspace(1) %dy, i64 %i)
  ret void
}

attributes #0 = { convergent nounwind }

; The accumulation into the shadow of the other work-item's slot must be
; visible before the shadow of the own slot is read.

; CHECK-LABEL: define internal void @diffespirv(
; CHECK: store double %v, ptr addrspace(3) %st
; CHECK-NEXT: call void @_Z22__spirv_ControlBarrierjjj(i32 2, i32 2, i32 784)
; CHECK: {{(atomicrmw fadd|store double %.+,) ptr addrspace\(3\) %"ld'ipg"}}
; CHECK-NEXT: call void @_Z22__spirv_ControlBarrierjjj(i32 2, i32 2, i32 784)
; CHECK-NEXT: load double, ptr addrspace(3) %"st'ipg"
; CHECK: ret void

; CHECK-LABEL: define internal void @diffespirv.{{[0-9]+}}(
; CHECK-NOT: call void @_Z22__spirv_ControlBarrierjjj(i32 2, i32 2, i32 784)
; CHECK: {{(atomicrmw fadd|store double %.+,) ptr addrspace\(3\) %"ld'ipg"}}
; CHECK-NEXT: call void @_Z22__spirv_ControlBarrierjjj(i32 2, i32 2, i32 784)
; CHECK-NEXT: load double, ptr addrspace(3) %"st'ipg"
; CHECK: ret void

; CHECK-LABEL: define internal void @diffeopencl(
; CHECK: {{(atomicrmw fadd|store double %.+,) ptr addrspace\(3\) %"ld'ipg"}}
; CHECK-NEXT: call spir_func void @_Z18work_group_barrierj12memory_scope(i32 1, i32 1)
; CHECK-NEXT: call spir_func void @_Z18work_group_barrierj(i32 1)
; CHECK-NEXT: call spir_func void @_Z7barrierj(i32 1)
; CHECK-NEXT: load double, ptr addrspace(3) %"st'ipg"
; CHECK: ret void
