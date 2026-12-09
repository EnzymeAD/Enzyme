; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-julia-addr-load -passes="enzyme" -S | FileCheck %s; fi

; Julia-style code: @f allocates a workspace (an array over a fresh Memory),
; keeps it in a stack slot and hands the slot to @loglik along with the input
; array %A. @loglik calls @dot on %A and then writes into the workspace. Alias
; analysis cannot tell the workspace's data from %A's, both being loaded from
; memory. The workspace is private to the stack slot, though: nothing but
; pointers derived from it point into it, so the store cannot overwrite %A,
; and @dot need not cache what it loaded from %A.

@memty = external addrspace(10) global i8
@arrty = external addrspace(10) global i8

declare noalias nonnull ptr addrspace(10) @jl_alloc_genericmemory(ptr addrspace(10), i64) #0
declare noalias nonnull ptr addrspace(10) @julia.gc_alloc_obj(ptr, i64, ptr addrspace(10))

define double @dot(ptr addrspace(10) %A) {
  %A11 = addrspacecast ptr addrspace(10) %A to ptr addrspace(11)
  %data = load ptr, ptr addrspace(11) %A11, align 8
  %x = load double, ptr %data, align 8
  %p1 = getelementptr inbounds double, ptr %data, i64 1
  %y = load double, ptr %p1, align 8
  %r = fmul double %x, %y
  ret double %r
}

define double @loglik(ptr nocapture readonly %work, ptr addrspace(10) %A, i64 %n) {
  %r = call double @dot(ptr addrspace(10) %A)
  %arr = load ptr addrspace(10), ptr %work, align 8
  %arr11 = addrspacecast ptr addrspace(10) %arr to ptr addrspace(11)
  %data = load ptr, ptr addrspace(11) %arr11, align 8
  %nd = sitofp i64 %n to double
  store double %nd, ptr %data, align 8
  %v = load double, ptr %data, align 8
  %s = fmul double %v, %r
  ret double %s
}

define double @f(ptr addrspace(10) %A, i64 %n) {
  %work = alloca ptr addrspace(10), align 8
  %mem = call ptr addrspace(10) @jl_alloc_genericmemory(ptr addrspace(10) @memty, i64 4)
  %mem11 = addrspacecast ptr addrspace(10) %mem to ptr addrspace(11)
  %datap = getelementptr inbounds i8, ptr addrspace(11) %mem11, i64 8
  %data = load ptr, ptr addrspace(11) %datap, align 8
  %arr = call ptr addrspace(10) @julia.gc_alloc_obj(ptr null, i64 16, ptr addrspace(10) @arrty)
  %arr11 = addrspacecast ptr addrspace(10) %arr to ptr addrspace(11)
  store ptr %data, ptr addrspace(11) %arr11, align 8
  %memp = getelementptr inbounds i8, ptr addrspace(11) %arr11, i64 8
  store ptr addrspace(10) %mem, ptr addrspace(11) %memp, align 8
  store ptr addrspace(10) %arr, ptr %work, align 8
  %r = call double @loglik(ptr %work, ptr addrspace(10) %A, i64 %n)
  ret double %r
}

declare double @__enzyme_autodiff(...)

define void @test(ptr addrspace(10) %A, ptr addrspace(10) %dA, i64 %n) {
  call double (...) @__enzyme_autodiff(ptr @f, metadata !"enzyme_dup", ptr addrspace(10) %A, ptr addrspace(10) %dA, i64 %n)
  ret void
}

attributes #0 = { "enzyme_ReadOnlyOrThrow" "enzyme_inactive" }

; @dot need not cache what it loads from %A: its augmented pass returns only
; the primal, and its reverse pass loads %A again.

; CHECK: define internal double @augmented_dot(ptr addrspace(10) nocapture readonly %A, ptr addrspace(10) %"A'")
; CHECK-NOT: store ptr
; CHECK-NOT: store double %x
; CHECK-NOT: store double %y
; CHECK:   ret double

; CHECK: define internal void @diffedot(ptr addrspace(10) nocapture readonly %A, ptr addrspace(10) %"A'", double %differeturn)
; CHECK:   %data = load ptr, ptr addrspace(11) %A11, align 8
; CHECK:   %x = load double, ptr %data, align 8
; CHECK:   %y = load double, ptr %p1, align 8
