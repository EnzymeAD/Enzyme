; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify)" -S | FileCheck %s; fi

; With runtime activity, the reverse pass compares a pointer with its shadow
; only for a store or load of floating point data. Only those need the primal of
; their pointer operand in the reverse pass, and thereby on the tape: a store or
; load of a pointer does not.

declare ptr @__enzyme_augmentfwd(...)

define void @store_ptr(ptr %holder, ptr %p) {
entry:
  %dst = load ptr, ptr %holder, align 8
  store ptr %p, ptr %dst, align 8
  ret void
}

define void @load_ptr(ptr %holder, ptr %out) {
entry:
  %src = load ptr, ptr %holder, align 8
  %lp = load ptr, ptr %src, align 8
  store ptr %lp, ptr %out, align 8
  ret void
}

define void @store_float(ptr %holder, ptr %p) {
entry:
  %dst = load ptr, ptr %holder, align 8
  %v = load double, ptr %p, align 8
  store double %v, ptr %dst, align 8
  ret void
}

define void @test(ptr %holder, ptr %dholder, ptr %p, ptr %dp, ptr %out, ptr %dout) {
entry:
  call ptr (...) @__enzyme_augmentfwd(ptr @store_ptr, metadata !"enzyme_runtime_activity", metadata !"enzyme_dupnoneed", ptr %holder, ptr %dholder, metadata !"enzyme_dup", ptr %p, ptr %dp)
  call ptr (...) @__enzyme_augmentfwd(ptr @load_ptr, metadata !"enzyme_runtime_activity", metadata !"enzyme_dup", ptr %holder, ptr %dholder, metadata !"enzyme_dupnoneed", ptr %out, ptr %dout)
  call ptr (...) @__enzyme_augmentfwd(ptr @store_float, metadata !"enzyme_runtime_activity", metadata !"enzyme_dupnoneed", ptr %holder, ptr %dholder, metadata !"enzyme_dup", ptr %p, ptr %dp)
  ret void
}

; CHECK: define internal ptr @augmented_store_ptr(
; CHECK-NEXT: entry:
; CHECK-NEXT:   %"dst'ipl" = load ptr, ptr %"holder'"
; CHECK-NEXT:   store ptr %"p'", ptr %"dst'ipl"
; CHECK-NEXT:   ret ptr null

; CHECK: define internal ptr @augmented_load_ptr(
; CHECK-NOT: %src = load
; CHECK: ret ptr

; CHECK: define internal ptr @augmented_store_float(
; CHECK: %dst = load ptr, ptr %holder
; CHECK: store ptr %dst, ptr
; CHECK: ret ptr
