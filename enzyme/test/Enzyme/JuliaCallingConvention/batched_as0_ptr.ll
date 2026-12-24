; RUN: if [ %llvmver -ge 15 ]; then %opt %OPnewLoadEnzyme -S -passes=enzyme-fixup-batched-julia < %s | FileCheck %s; fi

; Julia 1.12+ @cfunction wrappers unpack GC-tracked closure fields into a stack
; alloca [N x ptr addrspace(10)] and pass it as a plain addrspace(0) ptr to a
; private fastcc gfthunk (which has no MethodInstance and therefore no
; enzymejl_rooted_typ attribute). In batched mode Enzyme packs the shadow
; allocas into [W x ptr] with insertvalue, which crashes Julia's
; LateLowerGCFrame if left unsplit. Split [W x ptr] arguments on local
; functions whose uses are all direct calls, while leaving address-taken,
; external, unused, and value-escaped functions untouched.

@escaped_fp = internal constant ptr @addr_taken_callee

declare void @sink(ptr)
declare void @use_ptr(ptr addrspace(10))

define private void @addr_taken_callee(ptr nocapture readonly %p, [2 x ptr] %dp) {
entry:
  %roots = alloca [3 x ptr addrspace(10)], align 8
  %droots0 = alloca [3 x ptr addrspace(10)], align 8
  %droots1 = alloca [3 x ptr addrspace(10)], align 8
  %agg0 = insertvalue [2 x ptr] undef, ptr %droots0, 0
  %agg1 = insertvalue [2 x ptr] %agg0, ptr %droots1, 1
  call fastcc void @local_gfthunk(ptr readonly %roots, [2 x ptr] %agg1)
  call void @external_callee([2 x ptr] %dp)
  call void @passed_as_arg([2 x ptr] %dp)
  call void @sink(ptr @passed_as_arg)
  ret void
}

define private fastcc void @local_gfthunk(ptr nocapture readonly %roots, [2 x ptr] %droots) {
entry:
  %d0 = extractvalue [2 x ptr] %droots, 0
  %d1 = extractvalue [2 x ptr] %droots, 1
  %v0 = load ptr addrspace(10), ptr %d0, align 8
  %v1 = load ptr addrspace(10), ptr %d1, align 8
  call void @use_ptr(ptr addrspace(10) %v0)
  call void @use_ptr(ptr addrspace(10) %v1)
  ret void
}

define void @external_callee([2 x ptr] %dp) {
entry:
  ret void
}

define private void @unused_local([2 x ptr] %dp) {
entry:
  ret void
}

define private void @passed_as_arg([2 x ptr] %dp) {
entry:
  ret void
}

; CHECK-LABEL: define private void @addr_taken_callee(ptr nocapture readonly %p, [2 x ptr] %dp)
; CHECK:   %droots0 = alloca [3 x ptr addrspace(10)], align 8
; CHECK:   %droots1 = alloca [3 x ptr addrspace(10)], align 8
; CHECK:   call fastcc void @local_gfthunk(ptr readonly %roots, ptr %droots0, ptr %droots1)
; CHECK:   call void @external_callee([2 x ptr] %dp)
; CHECK:   call void @passed_as_arg([2 x ptr] %dp)
; CHECK:   call void @sink(ptr @passed_as_arg)

; CHECK-LABEL: define void @external_callee([2 x ptr] %dp)

; CHECK-LABEL: define private void @unused_local([2 x ptr] %dp)

; CHECK-LABEL: define private void @passed_as_arg([2 x ptr] %dp)

; CHECK-LABEL: define private fastcc void @local_gfthunk(ptr nocapture readonly %roots, ptr %droots.0, ptr %droots.1)
; CHECK:   %[[I0:.+]] = insertvalue [2 x ptr] undef, ptr %droots.0, 0
; CHECK:   %[[I1:.+]] = insertvalue [2 x ptr] %[[I0]], ptr %droots.1, 1
; CHECK:   %d0 = extractvalue [2 x ptr] %[[I1]], 0
; CHECK:   %d1 = extractvalue [2 x ptr] %[[I1]], 1
