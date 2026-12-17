; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -enzyme-preopt=false -enzyme-julia-addr-load -S | FileCheck %s; fi

; Verifies that:
; 1. Storing into fresh Julia Memory data rooted with julia.gc_loaded does not
;    force caching of loads from another array read in the same loop (e.g.
;    sin.(y) -> z), even when z's elements are subsequently loaded and returned.
; 2. A switch on a loaded length from a fresh Julia 1.10-style array does not
;    make notCapturedBefore treat the array's loads as captured.
; 3. A memset to fresh Julia Memory data (including a PHI with the empty Memory
;    singleton) does not force caching of loads from function arguments.

@memty = external addrspace(10) global i8
@arrty = external addrspace(10) global i8
@empty = external addrspace(10) global i8, !enzymejl_empty_memory !0

declare void @__enzyme_autodiff(...)
declare noalias nonnull ptr addrspace(10) @julia.gc_alloc_obj(ptr, i64, ptr addrspace(10)) nofree
declare noalias nonnull ptr addrspace(10) @jl_alloc_genericmemory_unchecked(ptr, i64, ptr addrspace(10)) nofree "enzyme_inactive"
declare ptr addrspace(13) @julia.gc_loaded(ptr addrspace(10), ptr) nofree memory(none)
declare double @llvm.sin.f64(double)
declare void @llvm.memset.p13.i64(ptr addrspace(13) nocapture writeonly, i8, i64, i1 immarg)

; Case 1: sin.(y) stored into fresh allocation rooted with julia.gc_loaded, then
; summed and returned. Loading y[i] must NOT be cached by the store into z[i].
define double @sin_broadcast_gc_loaded(ptr %task, ptr addrspace(10) %y, i64 %n) {
entry:
  %y11 = addrspacecast ptr addrspace(10) %y to ptr addrspace(11)
  %ydp = getelementptr inbounds i8, ptr addrspace(11) %y11, i64 8
  %ydata = load ptr, ptr addrspace(11) %ydp, align 8
  %yroot = call ptr addrspace(13) @julia.gc_loaded(ptr addrspace(10) %y, ptr %ydata)
  %z = call noalias nonnull "enzyme_type"="{[-1]:Pointer, [-1,0]:Integer, [-1,8]:Pointer, [-1,8,-1]:Float@double}" ptr addrspace(10) @julia.gc_alloc_obj(ptr %task, i64 16, ptr addrspace(10) @memty)
  %z11 = addrspacecast ptr addrspace(10) %z to ptr addrspace(11)
  %zdp = getelementptr inbounds i8, ptr addrspace(11) %z11, i64 8
  %zdata = load ptr, ptr addrspace(11) %zdp, align 8
  %zroot = call ptr addrspace(13) @julia.gc_loaded(ptr addrspace(10) %z, ptr %zdata)
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %inc, %loop ]
  %yp = getelementptr inbounds double, ptr addrspace(13) %yroot, i64 %i
  %yi = load double, ptr addrspace(13) %yp, align 8
  %s = call double @llvm.sin.f64(double %yi)
  %zp = getelementptr inbounds double, ptr addrspace(13) %zroot, i64 %i
  store double %s, ptr addrspace(13) %zp, align 8
  %inc = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %inc, %n
  br i1 %done, label %sum_entry, label %loop

sum_entry:
  br label %sum_loop

sum_loop:
  %j = phi i64 [ 0, %sum_entry ], [ %jinc, %sum_loop ]
  %acc = phi double [ 0.0, %sum_entry ], [ %acc.next, %sum_loop ]
  %zp2 = getelementptr inbounds double, ptr addrspace(13) %zroot, i64 %j
  %zi = load double, ptr addrspace(13) %zp2, align 8
  %acc.next = fadd double %acc, %zi
  %jinc = add nuw nsw i64 %j, 1
  %sdone = icmp eq i64 %jinc, %n
  br i1 %sdone, label %exit, label %sum_loop

exit:
  ret double %acc.next
}

; Case 2: sin.(y) into fresh allocation followed by switch on loaded len.
define double @sin_broadcast_switch(ptr %task, ptr addrspace(10) %y, i64 %n) {
entry:
  %y11 = addrspacecast ptr addrspace(10) %y to ptr addrspace(11)
  %ydata = load ptr addrspace(13), ptr addrspace(11) %y11, align 8
  %z = call noalias nonnull "enzyme_type"="{[-1]:Pointer, [-1,0]:Pointer, [-1,0,-1]:Float@double, [-1,8]:Integer}" ptr addrspace(10) @julia.gc_alloc_obj(ptr %task, i64 40, ptr addrspace(10) @arrty), !enzyme_active !0
  %z11 = addrspacecast ptr addrspace(10) %z to ptr addrspace(11), !enzyme_active !0
  %zdata = load ptr addrspace(13), ptr addrspace(11) %z11, align 8
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %inc, %loop ]
  %yp = getelementptr inbounds double, ptr addrspace(13) %ydata, i64 %i
  %yi = load double, ptr addrspace(13) %yp, align 8
  %s = call double @llvm.sin.f64(double %yi)
  %zp = getelementptr inbounds double, ptr addrspace(13) %zdata, i64 %i
  store double %s, ptr addrspace(13) %zp, align 8
  %inc = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %inc, %n
  br i1 %done, label %after, label %loop

after:
  %lenp = getelementptr inbounds i8, ptr addrspace(11) %z11, i64 8
  %len = load i64, ptr addrspace(11) %lenp, align 8
  switch i64 %len, label %many [
    i64 0, label %zero
    i64 1, label %one
  ]

zero:
  ret double 0.0

one:
  %v1 = load double, ptr addrspace(13) %zdata, align 8
  ret double %v1

many:
  %v2 = load double, ptr addrspace(13) %zdata, align 8
  ret double %v2
}

; Case 3: memset to fresh Memory + empty singleton PHI does not clobber arg load.
define double @arg_load_vs_fresh_memset(ptr %ptls, ptr %x, i1 %emptycond) {
entry:
  %xv = load double, ptr %x, align 8
  %s = call double @llvm.sin.f64(double %xv)
  br i1 %emptycond, label %merge, label %alloc

alloc:
  %mem = call ptr addrspace(10) @jl_alloc_genericmemory_unchecked(ptr %ptls, i64 64, ptr addrspace(10) @memty)
  br label %merge

merge:
  %mphi = phi ptr addrspace(10) [ @empty, %entry ], [ %mem, %alloc ]
  %m11 = addrspacecast ptr addrspace(10) %mphi to ptr addrspace(11)
  %dp = getelementptr inbounds i8, ptr addrspace(11) %m11, i64 8
  %data = load ptr, ptr addrspace(11) %dp, align 8
  %rooted = call ptr addrspace(13) @julia.gc_loaded(ptr addrspace(10) %mphi, ptr %data)
  call void @llvm.memset.p13.i64(ptr addrspace(13) align 8 %rooted, i8 0, i64 64, i1 false)
  ret double %s
}

define void @test_gc_loaded(ptr %task, ptr addrspace(10) %y, ptr addrspace(10) %dy, i64 %n) {
  call void (...) @__enzyme_autodiff(ptr @sin_broadcast_gc_loaded, metadata !"enzyme_const", ptr %task, metadata !"enzyme_dup", ptr addrspace(10) %y, ptr addrspace(10) %dy, i64 %n)
  ret void
}

define void @test_switch(ptr %task, ptr addrspace(10) %y, ptr addrspace(10) %dy, i64 %n) {
  call void (...) @__enzyme_autodiff(ptr @sin_broadcast_switch, metadata !"enzyme_const", ptr %task, metadata !"enzyme_dup", ptr addrspace(10) %y, ptr addrspace(10) %dy, i64 %n)
  ret void
}

define void @test_memset(ptr %ptls, ptr %x, ptr %dx, i1 %emptycond) {
  call void (...) @__enzyme_autodiff(ptr @arg_load_vs_fresh_memset, metadata !"enzyme_const", ptr %ptls, metadata !"enzyme_dup", ptr %x, ptr %dx, i1 %emptycond)
  ret void
}

!0 = !{}

; CHECK-LABEL: define internal void @diffesin_broadcast_gc_loaded(
; CHECK-NOT: malloc
; CHECK: llvm.cos.f64
; CHECK: }

; CHECK-LABEL: define internal void @diffesin_broadcast_switch(
; CHECK-NOT: malloc
; CHECK: llvm.cos.f64
; CHECK: }

; CHECK-LABEL: define internal void @diffearg_load_vs_fresh_memset(
; CHECK: %xv = load double, ptr %x, align 8
; CHECK: call fast double @llvm.cos.f64(double %xv)
; CHECK-NEXT: %[[MUL:.+]] = fmul fast double %differeturn
; CHECK: }
