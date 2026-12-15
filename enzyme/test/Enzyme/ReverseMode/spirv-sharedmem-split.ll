; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -enzyme-preopt=false -enzyme -mem2reg -instsimplify -simplifycfg -S | FileCheck %s; fi
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s

; Work-group memory starts undefined in every kernel launch, so the shadow of a
; work-group buffer is zeroed on entry to the derivative: work-item (0, 0, 0)
; stores zero, then the work-group waits at a barrier. In split mode the
; reverse function may run in a kernel launch of its own (KernelAbstractions
; launches the augmented forward pass and the reverse pass as two kernels), so
; the reverse function zeroes the shadow as well.

target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G1"
target triple = "spirv64-unknown-unknown"

@tile = internal unnamed_addr addrspace(3) global [64 x double] undef, align 8

declare void @_Z22__spirv_ControlBarrierjjj(i32, i32, i32) #0
declare void @__enzyme_autodiff(...)
declare ptr @__enzyme_augmentfwd(...)
declare void @__enzyme_reverse(...)

; y[i] = x[i ^ 1]^2 through work-group memory, i being the local work-item id.
define void @square(ptr addrspace(1) %x, ptr addrspace(1) %y, i64 %i) {
entry:
  %px = getelementptr inbounds double, ptr addrspace(1) %x, i64 %i
  %v = load double, ptr addrspace(1) %px, align 8
  %st = getelementptr inbounds [64 x double], ptr addrspace(3) @tile, i64 0, i64 %i
  store double %v, ptr addrspace(3) %st, align 8
  call void @_Z22__spirv_ControlBarrierjjj(i32 2, i32 2, i32 784) #0
  %j = xor i64 %i, 1
  %ld = getelementptr inbounds [64 x double], ptr addrspace(3) @tile, i64 0, i64 %j
  %w = load double, ptr addrspace(3) %ld, align 8
  %m = fmul double %w, %w
  %py = getelementptr inbounds double, ptr addrspace(1) %y, i64 %i
  store double %m, ptr addrspace(1) %py, align 8
  ret void
}

define void @combined(ptr addrspace(1) %x, ptr addrspace(1) %dx, ptr addrspace(1) %y, ptr addrspace(1) %dy, i64 %i) {
entry:
  tail call void (...) @__enzyme_autodiff(ptr @square, ptr addrspace(1) %x, ptr addrspace(1) %dx, ptr addrspace(1) %y, ptr addrspace(1) %dy, i64 %i)
  ret void
}

define void @split(ptr addrspace(1) %x, ptr addrspace(1) %dx, ptr addrspace(1) %y, ptr addrspace(1) %dy, i64 %i) {
entry:
  %tape = call ptr (...) @__enzyme_augmentfwd(ptr @square, ptr addrspace(1) %x, ptr addrspace(1) %dx, ptr addrspace(1) %y, ptr addrspace(1) %dy, i64 %i)
  call void (...) @__enzyme_reverse(ptr @square, ptr addrspace(1) %x, ptr addrspace(1) %dx, ptr addrspace(1) %y, ptr addrspace(1) %dy, i64 %i, ptr %tape)
  ret void
}

attributes #0 = { convergent nounwind }

; CHECK: @tile_shadow = internal unnamed_addr addrspace(3) global [64 x double] undef, align 8

; CHECK-LABEL: define internal void @diffesquare(
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[TX:.+]] = call i64 @_Z32__spirv_BuiltInLocalInvocationIdi(i32 0)
; CHECK-NEXT:   %[[TY:.+]] = call i64 @_Z32__spirv_BuiltInLocalInvocationIdi(i32 1)
; CHECK-NEXT:   %[[TZ:.+]] = call i64 @_Z32__spirv_BuiltInLocalInvocationIdi(i32 2)
; CHECK-NEXT:   %[[TXY:.+]] = or i64 %[[TX]], %[[TY]]
; CHECK-NEXT:   %[[TXYZ:.+]] = or i64 %[[TXY]], %[[TZ]]
; CHECK-NEXT:   %[[LEADER:.+]] = icmp eq i64 %[[TXYZ]], 0
; CHECK-NEXT:   br i1 %[[LEADER]], label %shblock, label %[[REST:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: shblock:
; CHECK-NEXT:   store [64 x double] zeroinitializer, ptr addrspace(3) @tile_shadow, align 8
; CHECK-NEXT:   br label %[[REST]]
; CHECK-EMPTY:
; CHECK-NEXT: [[REST]]:
; CHECK-NEXT:   call void @_Z22__spirv_ControlBarrierjjj(i32 2, i32 2, i32 272) #[[CONVERGENT:[0-9]+]]
; CHECK: store double %v, ptr addrspace(3) %st
; CHECK: ret void

; The augmented forward pass does not touch the shadow. The reverse function
; zeroes it before any other access to it (the tape is loaded first).

; CHECK-LABEL: define internal {{.*}} @augmented_square(
; CHECK-NOT: @tile_shadow, align
; CHECK-NOT: @_Z32__spirv_BuiltInLocalInvocationIdi
; CHECK: ret

; CHECK-LABEL: define internal void @diffesquare.{{[0-9]+}}(
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[STX:.+]] = call i64 @_Z32__spirv_BuiltInLocalInvocationIdi(i32 0)
; CHECK-NEXT:   %[[STY:.+]] = call i64 @_Z32__spirv_BuiltInLocalInvocationIdi(i32 1)
; CHECK-NEXT:   %[[STZ:.+]] = call i64 @_Z32__spirv_BuiltInLocalInvocationIdi(i32 2)
; CHECK-NEXT:   %[[STXY:.+]] = or i64 %[[STX]], %[[STY]]
; CHECK-NEXT:   %[[STXYZ:.+]] = or i64 %[[STXY]], %[[STZ]]
; CHECK-NEXT:   %[[SLEADER:.+]] = icmp eq i64 %[[STXYZ]], 0
; CHECK-NEXT:   br i1 %[[SLEADER]], label %shblock, label %[[SREST:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: shblock:
; CHECK-NEXT:   store [64 x double] zeroinitializer, ptr addrspace(3) @tile_shadow, align 8
; CHECK-NEXT:   br label %[[SREST]]
; CHECK-EMPTY:
; CHECK-NEXT: [[SREST]]:
; CHECK-NOT: @tile_shadow
; CHECK:   call void @_Z22__spirv_ControlBarrierjjj(i32 2, i32 2, i32 272) #[[CONVERGENT]]
; CHECK: {{(atomicrmw fadd|store double %.+,) ptr addrspace\(3\) %"ld'ipg"}}
; CHECK-NEXT: call void @_Z22__spirv_ControlBarrierjjj(i32 2, i32 2, i32 784)
; CHECK-NEXT: load double, ptr addrspace(3) %"st'ipg"
; CHECK: ret void

; CHECK: attributes #[[CONVERGENT]] = { convergent }
