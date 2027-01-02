; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-julia-addr-load -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s; fi

; Julia GC write barriers only update GC metadata and never modify user memory.
; A write barrier following a load or a call must not make the load uncacheable
; or mark callsite pointer arguments as overwritten.

declare void @julia.write_barrier(ptr addrspace(10), ...)

define internal double @callee(ptr addrspace(11) nocapture readonly %x, ptr addrspace(11) nocapture readonly %days, i64 %n) noinline {
entry:
  br label %loop

loop:
  %iv = phi i64 [ 0, %entry ], [ %iv.next, %loop ]
  %acc = phi double [ 0.000000e+00, %entry ], [ %acc.next, %loop ]
  %xp = getelementptr inbounds double, ptr addrspace(11) %x, i64 %iv
  %xv = load double, ptr addrspace(11) %xp, align 8
  %dp = getelementptr inbounds double, ptr addrspace(11) %days, i64 %iv
  %dv = load double, ptr addrspace(11) %dp, align 8
  %prod = fmul double %xv, %dv
  %acc.next = fadd double %acc, %prod
  %iv.next = add nuw nsw i64 %iv, 1
  %done = icmp eq i64 %iv.next, %n
  br i1 %done, label %exit, label %loop

exit:
  ret double %acc.next
}

define double @caller(ptr addrspace(10) %obj, ptr addrspace(10) %child, ptr addrspace(11) nocapture readonly %x, ptr addrspace(11) nocapture readonly %days, i64 %n) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %sum = phi double [ 0.000000e+00, %entry ], [ %sum.next, %loop ]
  %p = getelementptr inbounds double, ptr addrspace(11) %days, i64 %i
  %w = load double, ptr addrspace(11) %p, align 8
  call void (ptr addrspace(10), ...) @julia.write_barrier(ptr addrspace(10) %obj, ptr addrspace(10) %child)
  %sub = call double @callee(ptr addrspace(11) %x, ptr addrspace(11) %days, i64 %n)
  %term = fmul double %w, %sub
  %sum.next = fadd double %sum, %term
  %i.next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %i.next, %n
  br i1 %done, label %exit, label %loop

exit:
  ret double %sum.next
}

declare double @__enzyme_autodiff(...)

define double @dcaller(ptr addrspace(10) %obj, ptr addrspace(10) %child, ptr addrspace(11) %x, ptr addrspace(11) %dx, ptr addrspace(11) %days, i64 %n) {
entry:
  %r = call double (...) @__enzyme_autodiff(ptr @caller, metadata !"enzyme_const", ptr addrspace(10) %obj, metadata !"enzyme_const", ptr addrspace(10) %child, metadata !"enzyme_dup", ptr addrspace(11) %x, ptr addrspace(11) %dx, metadata !"enzyme_const", ptr addrspace(11) %days, i64 %n)
  ret double %r
}

; CHECK: define internal void @diffecaller(
; CHECK-NOT: @malloc
; CHECK: define internal void @augmented_callee(
; CHECK-NOT: @malloc
; CHECK: define internal void @diffecallee(ptr addrspace(11) {{.*}}%x, ptr addrspace(11) {{.*}}%"x'", ptr addrspace(11) {{.*}}%days, i64 %n, double %differeturn)
; CHECK-NOT: @malloc
; CHECK: ret void
