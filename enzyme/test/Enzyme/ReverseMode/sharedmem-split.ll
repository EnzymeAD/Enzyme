; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -enzyme-preopt=false -enzyme -mem2reg -instsimplify -simplifycfg -S | FileCheck %s; fi
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s

; In split mode the reverse function may run in a kernel launch of its own,
; where shared memory starts undefined, so it zeroes the shadow of the shared
; buffer on entry, as the combined derivative does. The augmented forward pass
; does not touch the shadow.

target datalayout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

@tile = internal unnamed_addr addrspace(3) global [64 x double] undef, align 8

define void @square(ptr %x, ptr %y) {
entry:
  %t = tail call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %i = zext i32 %t to i64
  %px = getelementptr inbounds double, ptr %x, i64 %i
  %v = load double, ptr %px, align 8
  %st = getelementptr inbounds [64 x double], ptr addrspace(3) @tile, i64 0, i64 %i
  store double %v, ptr addrspace(3) %st, align 8
  tail call void @llvm.nvvm.barrier0()
  %j = xor i64 %i, 1
  %ld = getelementptr inbounds [64 x double], ptr addrspace(3) @tile, i64 0, i64 %j
  %w = load double, ptr addrspace(3) %ld, align 8
  %m = fmul double %w, %w
  %py = getelementptr inbounds double, ptr %y, i64 %i
  store double %m, ptr %py, align 8
  ret void
}

define void @split(ptr %x, ptr %dx, ptr %y, ptr %dy) {
entry:
  %tape = call ptr (...) @__enzyme_augmentfwd(ptr @square, ptr %x, ptr %dx, ptr %y, ptr %dy)
  call void (...) @__enzyme_reverse(ptr @square, ptr %x, ptr %dx, ptr %y, ptr %dy, ptr %tape)
  ret void
}

declare ptr @__enzyme_augmentfwd(...)
declare void @__enzyme_reverse(...)

declare void @llvm.nvvm.barrier0() #0
declare i32 @llvm.nvvm.read.ptx.sreg.tid.x() #1

attributes #0 = { convergent nounwind }
attributes #1 = { nounwind readnone }

; CHECK: @tile_shadow = internal unnamed_addr addrspace(3) global [64 x double] undef, align 8

; CHECK-LABEL: define internal {{.*}} @augmented_square(
; CHECK-NOT: @tile_shadow, align
; CHECK-NOT: @llvm.nvvm.read.ptx.sreg.tid.y
; CHECK: ret

; CHECK-LABEL: define internal void @diffesquare(
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[TX:.+]] = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
; CHECK-NEXT:   %[[TY:.+]] = call i32 @llvm.nvvm.read.ptx.sreg.tid.y()
; CHECK-NEXT:   %[[TZ:.+]] = call i32 @llvm.nvvm.read.ptx.sreg.tid.z()
; CHECK-NEXT:   %[[TXY:.+]] = or i32 %[[TX]], %[[TY]]
; CHECK-NEXT:   %[[TXYZ:.+]] = or i32 %[[TXY]], %[[TZ]]
; CHECK-NEXT:   %[[LEADER:.+]] = icmp eq i32 %[[TXYZ]], 0
; CHECK-NEXT:   br i1 %[[LEADER]], label %shblock, label %[[REST:.+]]
; CHECK-EMPTY:
; CHECK-NEXT: shblock:
; CHECK-NEXT:   store [64 x double] zeroinitializer, ptr addrspace(3) @tile_shadow, align 8
; CHECK-NEXT:   br label %[[REST]]
; CHECK-EMPTY:
; CHECK-NEXT: [[REST]]:
; CHECK-NOT: @tile_shadow
; CHECK:   call void @llvm.nvvm.barrier{{0\(\)|\.cta\.sync\.aligned\.all\(i32 0\)}}
; CHECK: atomicrmw fadd ptr addrspace(3) %"ld'ipg"
; CHECK-NEXT: call void @llvm.nvvm.barrier{{0\(\)|\.cta\.sync\.aligned\.all\(i32 0\)}}
; CHECK-NEXT: load double, ptr addrspace(3) %"st'ipg"
; CHECK: ret void
