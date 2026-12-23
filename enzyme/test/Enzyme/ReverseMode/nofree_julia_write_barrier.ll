; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify)" -S | FileCheck %s; fi

; A Julia write barrier declared without nofree (e.g. one created after the
; frontend annotated the module) must not prevent a nofree clone of its caller.

declare noalias ptr @malloc(i64)
declare void @free(ptr)
declare double @__enzyme_autodiff(...)

declare void @julia.object_write_barrier(ptr addrspace(10), ...)
declare void @julia.write_barrier(ptr addrspace(10), ...)

define internal void @mk(ptr nocapture %roots, ptr addrspace(10) %parent, ptr addrspace(10) %child) noinline {
entry:
  %p11 = addrspacecast ptr addrspace(10) %parent to ptr addrspace(11)
  store ptr addrspace(10) %child, ptr addrspace(11) %p11, align 8
  call void (ptr addrspace(10), ...) @julia.object_write_barrier(ptr addrspace(10) %parent, ptr addrspace(10) %child)
  call void (ptr addrspace(10), ...) @julia.write_barrier(ptr addrspace(10) %parent, ptr addrspace(10) %child)
  store ptr addrspace(10) %parent, ptr %roots, align 8
  ret void
}

define double @caller(double %x, ptr addrspace(10) %parent, ptr addrspace(10) %child) {
entry:
  %dx = call double (...) @__enzyme_autodiff(ptr @compute, double %x, metadata !"enzyme_const", ptr addrspace(10) %parent, metadata !"enzyme_const", ptr addrspace(10) %child)
  ret double %dx
}

define double @compute(double %x, ptr addrspace(10) %parent, ptr addrspace(10) %child) {
entry:
  %scratch = call noalias ptr @malloc(i64 8)
  store double %x, ptr %scratch, align 8
  %roots = alloca ptr addrspace(10), align 8
  call void @mk(ptr nonnull %roots, ptr addrspace(10) %parent, ptr addrspace(10) %child)
  %loaded = load double, ptr %scratch, align 8
  call void @free(ptr %scratch)
  %sq = fmul double %loaded, %loaded
  ret double %sq
}

; CHECK-LABEL: define internal { double } @diffecompute(
; CHECK: call void @nofree_mk(

; CHECK-LABEL: define internal void @nofree_mk(
; CHECK: call void (ptr addrspace(10), ...) @julia.object_write_barrier(ptr addrspace(10) %parent, ptr addrspace(10) %child)
; CHECK: call void (ptr addrspace(10), ...) @julia.write_barrier(ptr addrspace(10) %parent, ptr addrspace(10) %child)
