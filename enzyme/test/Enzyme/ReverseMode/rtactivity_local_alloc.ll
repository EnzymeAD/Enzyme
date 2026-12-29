; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-julia-addr-load -passes="enzyme,function(mem2reg,instsimplify)" -S | FileCheck %s; fi

; With runtime activity, reverse mode does not compare a pointer into an
; allocation of the function with its shadow, as the two always differ. A
; floating point store to or load from such an allocation therefore does not
; keep the primal allocation, which nothing else uses here, for the reverse
; pass.

declare noalias nonnull ptr addrspace(10) @julia.gc_alloc_obj(ptr, i64, ptr addrspace(10))
declare double @__enzyme_autodiff(...)

define double @store_load(ptr %task, ptr addrspace(10) %ty, ptr %p, ptr %out) {
entry:
  %v = load double, ptr %p, align 8
  %sq = fmul double %v, %v
  %a = call noalias nonnull ptr addrspace(10) @julia.gc_alloc_obj(ptr %task, i64 8, ptr addrspace(10) %ty)
  %a11 = addrspacecast ptr addrspace(10) %a to ptr addrspace(11)
  store double %sq, ptr addrspace(11) %a11, align 8
  %r = load double, ptr addrspace(11) %a11, align 8
  store ptr addrspace(10) %a, ptr %out, align 8
  ret double %r
}

define void @test(ptr %task, ptr addrspace(10) %ty, ptr %p, ptr %dp, ptr %out, ptr %dout) {
entry:
  call double (...) @__enzyme_autodiff(ptr @store_load, metadata !"enzyme_runtime_activity", metadata !"enzyme_const", ptr %task, metadata !"enzyme_const", ptr addrspace(10) %ty, metadata !"enzyme_dup", ptr %p, ptr %dp, metadata !"enzyme_dupnoneed", ptr %out, ptr %dout)
  ret void
}

; CHECK: define internal void @diffestore_load(
; CHECK: %"a'mi" = call noalias nonnull ptr addrspace(10) @julia.gc_alloc_obj(
; CHECK-NOT: @julia.gc_alloc_obj(
; CHECK: invertentry:
