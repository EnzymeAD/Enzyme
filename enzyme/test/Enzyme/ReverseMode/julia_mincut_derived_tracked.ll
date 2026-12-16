; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s; fi

; With runtime activity, the reverse of the store into the field compares the
; primal and shadow field pointers. The object holding the field (%c) is loaded
; before a call that may write memory, so it must be cached for the reverse
; pass. The cache must hold %c itself, not the interior pointer %fp: %fp stays
; in addrspace(10), and a GC-tracked tape slot that holds it makes the Julia GC
; mark a pointer that is not an object.

declare void @opaque(ptr addrspace(10)) nofree nounwind "enzyme_inactive"

define internal void @inner(ptr addrspace(10) %m, double %x) {
entry:
  %mp = addrspacecast ptr addrspace(10) %m to ptr addrspace(11)
  %c = load ptr addrspace(10), ptr addrspace(11) %mp, align 8
  %fp = getelementptr inbounds i8, ptr addrspace(10) %c, i64 16
  %fp11 = addrspacecast ptr addrspace(10) %fp to ptr addrspace(11)
  store double %x, ptr addrspace(11) %fp11, align 8
  call void @opaque(ptr addrspace(10) %m)
  ret void
}

define void @outer(ptr addrspace(10) %m, double %x) {
entry:
  call void @inner(ptr addrspace(10) %m, double %x)
  call void @opaque(ptr addrspace(10) %m)
  ret void
}

declare double @__enzyme_autodiff(...)

define double @test(ptr addrspace(10) %m, ptr addrspace(10) %dm, double %x) {
entry:
  %r = call double (...) @__enzyme_autodiff(ptr @outer, metadata !"enzyme_runtime_activity", metadata !"enzyme_dup", ptr addrspace(10) %m, ptr addrspace(10) %dm, metadata !"enzyme_out", double %x)
  ret double %r
}

; The tape of the augmented inner holds the object %c, not %fp.
; CHECK: define internal { ptr addrspace(10), ptr addrspace(10) } @augmented_inner(
; CHECK-NOT: store ptr addrspace(10) %fp
; CHECK: %c = load ptr addrspace(10), ptr addrspace(11) %mp
; CHECK-NEXT: %[[slot:.+]] = getelementptr inbounds { ptr addrspace(10), ptr addrspace(10) }, ptr %0, i32 0, i32 1
; CHECK-NEXT: store ptr addrspace(10) %c, ptr %[[slot]]
; CHECK-NOT: store ptr addrspace(10) %fp
; CHECK: ret { ptr addrspace(10), ptr addrspace(10) }

; The reverse pass recomputes the field pointer from the cached object.
; CHECK: define internal { double } @diffeinner(
; CHECK: %c = extractvalue { ptr addrspace(10), ptr addrspace(10) } %tapeArg, 1
; CHECK: %fp = getelementptr inbounds i8, ptr addrspace(10) %c, i64 16
; CHECK: %fp11 = addrspacecast ptr addrspace(10) %fp to ptr addrspace(11)
; CHECK: icmp ne ptr addrspace(11) %fp11,
