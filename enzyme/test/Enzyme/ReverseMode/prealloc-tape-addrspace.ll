; RUN: if [ %llvmver -ge 17 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme" -S | FileCheck %s; fi
; RUN: if [ %llvmver -ge 17 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme" -S | FileCheck %s --check-prefix=NOCAST; fi

; On a target whose global variables are in another address space than 0 (`G1`
; in the data layout, as on SPIR-V, where address space 0 is memory private to
; a work-item), the tape buffer, the caches carved out of it and the tape that
; points to them are in that address space.

target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G1"

define double @prod(ptr addrspace(1) noalias readonly %x, i64 %n) {
entry:
  %cmp = icmp eq i64 %n, 0
  br i1 %cmp, label %exit, label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %inc, %loop ]
  %s = phi double [ 1.0, %entry ], [ %mul, %loop ]
  %gep = getelementptr inbounds double, ptr addrspace(1) %x, i64 %i
  %v = load double, ptr addrspace(1) %gep, align 8
  %mul = fmul double %s, %v
  %inc = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %inc, %n
  br i1 %done, label %exit, label %loop

exit:
  %r = phi double [ 1.0, %entry ], [ %mul, %loop ]
  ret double %r
}

define void @prodout(ptr addrspace(1) noalias readonly %x, ptr addrspace(1) noalias %out, i64 %n) {
entry:
  %r = call double @prod(ptr addrspace(1) %x, i64 %n)
  store double %r, ptr addrspace(1) %out, align 8
  ret void
}

define void @dprod(ptr addrspace(1) %x, ptr addrspace(1) %dx, i64 %n, ptr addrspace(1) %buf) {
entry:
  %r = call double (...) @__enzyme_autodiff(ptr @prod, metadata !"enzyme_dup", ptr addrspace(1) %x, ptr addrspace(1) %dx, metadata !"enzyme_const", i64 %n, metadata !"enzyme_tapebuffer", ptr addrspace(1) %buf)
  ret void
}

define void @dprodsplit(ptr addrspace(1) %x, ptr addrspace(1) %dx, ptr addrspace(1) %out, ptr addrspace(1) %dout, i64 %n, ptr addrspace(1) %buf) {
entry:
  %tape = call ptr addrspace(1) (...) @__enzyme_augmentfwd(ptr @prodout, metadata !"enzyme_dup", ptr addrspace(1) %x, ptr addrspace(1) %dx, metadata !"enzyme_dup", ptr addrspace(1) %out, ptr addrspace(1) %dout, metadata !"enzyme_const", i64 %n, metadata !"enzyme_tapebuffer", ptr addrspace(1) %buf)
  call void (...) @__enzyme_reverse(ptr @prodout, metadata !"enzyme_preallocated_tape", metadata !"enzyme_dup", ptr addrspace(1) %x, ptr addrspace(1) %dx, metadata !"enzyme_dup", ptr addrspace(1) %out, ptr addrspace(1) %dout, metadata !"enzyme_const", i64 %n, ptr addrspace(1) %tape)
  ret void
}

declare double @__enzyme_autodiff(...)
declare ptr addrspace(1) @__enzyme_augmentfwd(...)
declare void @__enzyme_reverse(...)

; No pointer into the buffer is cast to another address space.
; NOCAST-NOT: addrspacecast

; CHECK: define void @dprod(ptr addrspace(1) %x, ptr addrspace(1) %dx, i64 %n, ptr addrspace(1) %buf)
; CHECK-NEXT: entry:
; CHECK-NEXT:   call void @diffeprod(ptr addrspace(1) %x, ptr addrspace(1) %dx, i64 %n, double 1.000000e+00, ptr addrspace(1) %buf)

; CHECK: define void @dprodsplit(ptr addrspace(1) %x, ptr addrspace(1) %dx, ptr addrspace(1) %out, ptr addrspace(1) %dout, i64 %n, ptr addrspace(1) %buf)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[TAPE:.+]] = call ptr addrspace(1) @augmented_prodout(ptr addrspace(1) %x, ptr addrspace(1) %dx, ptr addrspace(1) %out, ptr addrspace(1) %dout, i64 %n, ptr addrspace(1) %buf)
; CHECK-NEXT:   call void @diffeprodout(ptr addrspace(1) %x, ptr addrspace(1) %dx, ptr addrspace(1) %out, ptr addrspace(1) %dout, i64 %n, ptr addrspace(1) %[[TAPE]], ptr addrspace(1) null)

; CHECK: define internal void @diffeprod(ptr addrspace(1) noalias readonly captures(none) %x, ptr addrspace(1) captures(none) %"x'", i64 %n, double %differeturn, ptr addrspace(1) nonnull align 16 %tapebuffer)
; CHECK: %s_malloccache = getelementptr inbounds i8, ptr addrspace(1) %tapebuffer, i64 0
; CHECK: %s_cache = alloca ptr addrspace(1), align 8
; CHECK: store ptr addrspace(1) %s_malloccache, ptr %s_cache

; The tape of a callee holds the addresses of its caches in the buffer.
; CHECK: define internal { { ptr addrspace(1), ptr addrspace(1) }, double } @augmented_prod(ptr addrspace(1) noalias readonly captures(none) %x, ptr addrspace(1) captures(none) %"x'", i64 %n, ptr addrspace(1) nonnull align 16 %tapebuffer)
; CHECK: %s_malloccache = getelementptr inbounds i8, ptr addrspace(1) %tapebuffer, i64 0
; CHECK-NEXT: %v_malloccache = getelementptr inbounds i8, ptr addrspace(1) %tapebuffer, i64 %tapesize

; The anonymous tape of split mode is in the buffer as well.
; CHECK: define internal ptr addrspace(1) @augmented_prodout(ptr addrspace(1) noalias readonly captures(none) %x, ptr addrspace(1) captures(none) %"x'", ptr addrspace(1) noalias writeonly captures(none) %out, ptr addrspace(1) captures(none) %"out'", i64 %n, ptr addrspace(1) nonnull align 16 %tapebuffer)
; CHECK: %tapemem = getelementptr inbounds i8, ptr addrspace(1) %tapebuffer, i64 0
; CHECK-NEXT: %subtapebuffer = getelementptr inbounds i8, ptr addrspace(1) %tapebuffer, i64 16
; CHECK: %r_augmented = call { { ptr addrspace(1), ptr addrspace(1) }, double } @augmented_prod(ptr addrspace(1) %x, ptr addrspace(1) %"x'", i64 %n, ptr addrspace(1) %subtapebuffer)
; CHECK: store { ptr addrspace(1), ptr addrspace(1) } %subcache, ptr addrspace(1) %tapemem

; CHECK: define internal void @diffeprodout({{.*}}, i64 %n, ptr addrspace(1) noalias captures(none) dereferenceable(16) %tapeArg, ptr addrspace(1) %tapebuffer)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %tapeArg1 = load { ptr addrspace(1), ptr addrspace(1) }, ptr addrspace(1) %tapeArg

; The reverse pass of the callee reads the caches through the tape.
; CHECK: define internal void @diffeprod.2({{.*}}, double %differeturn, { ptr addrspace(1), ptr addrspace(1) } %tapeArg, ptr addrspace(1) %tapebuffer)
; CHECK-NOT: load ptr,
; CHECK: ret void
