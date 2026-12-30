; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,simplifycfg),verify" -S | FileCheck %s --check-prefixes=CHECK,LINUX
; RUN: %opt < %s %OPnewLoadEnzyme -mtriple=x86_64-unknown-linux-gnu -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,simplifycfg),verify" -S | FileCheck %s --check-prefixes=CHECK,LINUX
; RUN: %opt < %s %OPnewLoadEnzyme -mtriple=x86_64-apple-darwin -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,simplifycfg),verify" -S | FileCheck %s --check-prefixes=CHECK,DARWIN
; RUN: %opt < %s %OPnewLoadEnzyme -mtriple=x86_64-pc-windows-msvc -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,simplifycfg),verify" -S | FileCheck %s --check-prefixes=CHECK,WIN

target triple = "x86_64-linux-gnu"

declare ptr @realloc(ptr, i64)
declare noalias ptr @malloc(i64)
declare void @free(ptr)

define double @grow_from_slot(ptr %slot, i64 %new_size, double %x) {
entry:
  %p = load ptr, ptr %slot, align 8
  %q = call ptr @realloc(ptr %p, i64 %new_size)
  store ptr %q, ptr %slot, align 8
  %y = fmul double %x, %x
  store double %y, ptr %q, align 8
  %v = load double, ptr %q, align 8
  ret double %v
}

declare double @__enzyme_autodiff(...)

define double @caller(ptr %slot, ptr %dslot, i64 %new_size, double %x) {
entry:
  %res = call double (...) @__enzyme_autodiff(ptr @grow_from_slot, metadata !"enzyme_dup", ptr %slot, ptr %dslot, i64 %new_size, double %x)
  ret double %res
}

; CHECK-LABEL: define internal { double } @diffegrow_from_slot(
; CHECK-NOT: @realloc(
; CHECK: icmp eq ptr %p, null
; CHECK-NEXT: br i1 %{{[^,]+}}, label %realloc.size.cont, label %realloc.size.nonnull
; CHECK: realloc.size.nonnull:
; LINUX: call i64 @malloc_usable_size(ptr %p)
; DARWIN: call i64 @malloc_size(ptr %p)
; WIN: call i64 @_msize(ptr %p)
; CHECK: realloc.size.cont:
; CHECK-NEXT: %realloc.oldsize = phi i64 [ 0, %entry ], [ %{{[^,]+}}, %realloc.size.nonnull ]
; CHECK-NEXT: %[[CMP:[^ ]+]] = icmp ule i64 %new_size, %realloc.oldsize
; CHECK-NEXT: br i1 %[[CMP]], label %invert, label %resizeq
; CHECK: resizeq:
; CHECK: call ptr @malloc(
; CHECK: call void @llvm.memcpy.p0.p0.i64(ptr %{{[^,]+}}, ptr %p, i64 %realloc.oldsize, i1 false)
