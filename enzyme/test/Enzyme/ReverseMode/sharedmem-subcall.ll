; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -enzyme-preopt=false -enzyme -mem2reg -instsimplify -simplifycfg -S | FileCheck %s; fi
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s

; Only a top-level derivative zeroes the shadow of the shared buffer on entry.
; The derivative of a call within it does not: its caller has already
; accumulated into that shadow when it runs. This holds for a call replaced by
; a combined derivative (@use in @combined) and for a call differentiated in
; split mode (@fill in @split). The same function requested at top level
; (@use in @duse) is a derivative of its own, which zeroes.

target datalayout = "e-i64:64-i128:128-v16:16-v32:32-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

@tile = internal unnamed_addr addrspace(3) global [64 x double] undef, align 8

; tile[i] = x[i]
define internal void @fill(ptr noalias %x) #2 {
entry:
  %t = tail call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %i = zext i32 %t to i64
  %px = getelementptr inbounds double, ptr %x, i64 %i
  %v = load double, ptr %px, align 8
  %st = getelementptr inbounds [64 x double], ptr addrspace(3) @tile, i64 0, i64 %i
  store double %v, ptr addrspace(3) %st, align 8
  ret void
}

; y[i] = tile[i ^ 1]^2
define internal void @use(ptr noalias %y) #2 {
entry:
  %t = tail call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %i = zext i32 %t to i64
  %j = xor i64 %i, 1
  %ld = getelementptr inbounds [64 x double], ptr addrspace(3) @tile, i64 0, i64 %j
  %w = load double, ptr addrspace(3) %ld, align 8
  %m = fmul double %w, %w
  %py = getelementptr inbounds double, ptr %y, i64 %i
  store double %m, ptr %py, align 8
  ret void
}

; tile[i] = x[i]; barrier; use(y); z[i] = tile[i ^ 1] + 1
define void @combined(ptr noalias %x, ptr noalias %y, ptr noalias %z) {
entry:
  %t = tail call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %i = zext i32 %t to i64
  %px = getelementptr inbounds double, ptr %x, i64 %i
  %v = load double, ptr %px, align 8
  %st = getelementptr inbounds [64 x double], ptr addrspace(3) @tile, i64 0, i64 %i
  store double %v, ptr addrspace(3) %st, align 8
  tail call void @llvm.nvvm.barrier0()
  call void @use(ptr %y)
  %j = xor i64 %i, 1
  %ld = getelementptr inbounds [64 x double], ptr addrspace(3) @tile, i64 0, i64 %j
  %w = load double, ptr addrspace(3) %ld, align 8
  %w1 = fadd double %w, 1.000000e+00
  %pz = getelementptr inbounds double, ptr %z, i64 %i
  store double %w1, ptr %pz, align 8
  ret void
}

; fill(x); barrier; y[i] = tile[i ^ 1]^2
define void @split(ptr noalias %x, ptr noalias %y) {
entry:
  call void @fill(ptr %x)
  tail call void @llvm.nvvm.barrier0()
  %t = tail call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %i = zext i32 %t to i64
  %j = xor i64 %i, 1
  %ld = getelementptr inbounds [64 x double], ptr addrspace(3) @tile, i64 0, i64 %j
  %w = load double, ptr addrspace(3) %ld, align 8
  %m = fmul double %w, %w
  %py = getelementptr inbounds double, ptr %y, i64 %i
  store double %m, ptr %py, align 8
  ret void
}

define void @dcombined(ptr %x, ptr %dx, ptr %y, ptr %dy, ptr %z, ptr %dz) {
entry:
  call void (...) @__enzyme_autodiff(ptr @combined, ptr %x, ptr %dx, ptr %y, ptr %dy, ptr %z, ptr %dz)
  ret void
}

define void @dsplit(ptr %x, ptr %dx, ptr %y, ptr %dy) {
entry:
  %tape = call ptr (...) @__enzyme_augmentfwd(ptr @split, ptr %x, ptr %dx, ptr %y, ptr %dy)
  call void (...) @__enzyme_reverse(ptr @split, ptr %x, ptr %dx, ptr %y, ptr %dy, ptr %tape)
  ret void
}

define void @duse(ptr %y, ptr %dy) {
entry:
  call void (...) @__enzyme_autodiff(ptr @use, ptr %y, ptr %dy)
  ret void
}

declare void @__enzyme_autodiff(...)
declare ptr @__enzyme_augmentfwd(...)
declare void @__enzyme_reverse(...)

declare void @llvm.nvvm.barrier0() #0
declare i32 @llvm.nvvm.read.ptx.sreg.tid.x() #1

attributes #0 = { convergent nounwind }
attributes #1 = { nounwind readnone }
attributes #2 = { noinline nounwind }

; CHECK: @tile_shadow = internal unnamed_addr addrspace(3) global [64 x double] undef, align 8

; The adjoint of the load after the call accumulates into the shadow before
; the derivative of @use runs.
; CHECK-LABEL: define internal void @diffecombined(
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
; CHECK-NEXT:   call void @llvm.nvvm.barrier{{0\(\)|\.cta\.sync\.aligned\.all\(i32 0\)}}
; CHECK-NOT: zeroinitializer
; CHECK: atomicrmw fadd ptr addrspace(3) %"ld'ipg"
; CHECK-NEXT: call void @diffeuse(ptr %y, ptr %"y'")
; CHECK: ret void

; CHECK-LABEL: define internal void @diffeuse(
; CHECK-NOT: zeroinitializer
; CHECK-NOT: @llvm.nvvm.barrier
; CHECK: atomicrmw fadd ptr addrspace(3) %"ld'ipg"
; CHECK-NEXT: ret void

; CHECK-LABEL: define internal void @diffesplit(
; CHECK: shblock:
; CHECK-NEXT:   store [64 x double] zeroinitializer, ptr addrspace(3) @tile_shadow, align 8
; CHECK: call void @llvm.nvvm.barrier{{0\(\)|\.cta\.sync\.aligned\.all\(i32 0\)}}
; CHECK-NOT: zeroinitializer
; CHECK: atomicrmw fadd ptr addrspace(3) %"ld'ipg"
; CHECK-NEXT: call void @llvm.nvvm.barrier{{0\(\)|\.cta\.sync\.aligned\.all\(i32 0\)}}
; CHECK-NEXT: call void @diffefill(ptr %x, ptr %"x'")
; CHECK-NEXT: ret void

; CHECK-LABEL: define internal void @diffefill(
; CHECK-NOT: zeroinitializer
; CHECK-NOT: @llvm.nvvm.barrier
; CHECK: load double, ptr addrspace(3) %"st'ipg"
; CHECK: ret void

; CHECK-LABEL: define internal void @diffeuse{{[0-9]+}}(
; CHECK: shblock:
; CHECK-NEXT:   store [64 x double] zeroinitializer, ptr addrspace(3) @tile_shadow, align 8
; CHECK: call void @llvm.nvvm.barrier{{0\(\)|\.cta\.sync\.aligned\.all\(i32 0\)}}
; CHECK: atomicrmw fadd ptr addrspace(3) %"ld'ipg"
; CHECK-NEXT: ret void
