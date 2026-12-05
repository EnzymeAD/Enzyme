; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify),verify" -S | FileCheck %s
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify),verify" -S | %lli -

; __rust_realloc is passed the size of the allocation it resizes, so it is
; rewritten where it is called into an allocation, a copy and a deallocation.
; Neither the allocation being resized nor the allocator behind the shim has to
; be visible. This is what remains of a Vec growing in a debug build.

declare ptr @realloc(ptr, i64)
declare noalias ptr @malloc(i64)
declare void @free(ptr)

define internal noalias ptr @_RNvCs6aSJSQt6MQz_7___rustc12___rust_alloc(i64 %size, i64 %align) noinline {
entry:
  %r = call ptr @malloc(i64 %size)
  ret ptr %r
}

define internal void @_RNvCs6aSJSQt6MQz_7___rustc14___rust_dealloc(ptr %p, i64 %size, i64 %align) noinline {
entry:
  call void @free(ptr %p)
  ret void
}

define internal noalias ptr @_RNvCs6aSJSQt6MQz_7___rustc14___rust_realloc(ptr %p, i64 %old_size, i64 %align, i64 %new_size) noinline {
entry:
  %r = call ptr @realloc(ptr %p, i64 %new_size)
  ret ptr %r
}

; The allocation is made by the caller, so the function calling the shim only
; sees a pointer argument.
define ptr @grow_v0(ptr %buf, i64 %old_size, i64 %new_size) noinline {
entry:
  %big = call ptr @_RNvCs6aSJSQt6MQz_7___rustc14___rust_realloc(ptr %buf, i64 %old_size, i64 8, i64 %new_size)
  ret ptr %big
}

define double @square_v0(double %x) {
entry:
  %buf = call ptr @_RNvCs6aSJSQt6MQz_7___rustc12___rust_alloc(i64 8, i64 8)
  store double %x, ptr %buf, align 8
  %big = call ptr @grow_v0(ptr %buf, i64 8, i64 16)
  %v = load double, ptr %big, align 8
  %sq = fmul double %v, %v
  %slot = getelementptr inbounds double, ptr %big, i64 1
  store double %sq, ptr %slot, align 8
  %res = load double, ptr %slot, align 8
  call void @_RNvCs6aSJSQt6MQz_7___rustc14___rust_dealloc(ptr %big, i64 16, i64 8)
  ret double %res
}

declare double @__enzyme_autodiff(...)

define i32 @main() {
entry:
  ; d/dx x^2 at x = 3 is 6.
  %d0 = call double (...) @__enzyme_autodiff(ptr @square_v0, double 3.000000e+00)
  %ok0 = fcmp oeq double %d0, 6.000000e+00
  %rc = select i1 %ok0, i32 0, i32 1
  ret i32 %rc
}

; CHECK-LABEL: define internal { { ptr, ptr }, ptr, ptr } @augmented_grow_v0(ptr %buf, ptr %"buf'", i64 %old_size, i64 %new_size)
; CHECK-NOT: realloc
; CHECK: %"big'mi" = call noalias nonnull ptr @_RNvCs6aSJSQt6MQz_7___rustc12___rust_alloc(i64 %new_size, i64 8)
; CHECK: %big = call ptr @_RNvCs6aSJSQt6MQz_7___rustc12___rust_alloc(i64 %new_size, i64 8)
; CHECK: %[[lt:.+]] = icmp ult i64 %old_size, %new_size
; CHECK-NEXT: %[[copied:.+]] = select i1 %[[lt]], i64 %old_size, i64 %new_size
; CHECK-NEXT: call void @llvm.memcpy.p0.p0.i64(ptr %big, ptr %buf, i64 %[[copied]], i1 false)
; CHECK-NOT: realloc
; CHECK: ret

; CHECK-LABEL: define internal void @diffegrow_v0(
; CHECK-NOT: realloc
; CHECK: call void @_RNvCs6aSJSQt6MQz_7___rustc14___rust_dealloc(ptr nonnull %"big'mi", i64 %new_size, i64 8)
; CHECK-NEXT: call void @_RNvCs6aSJSQt6MQz_7___rustc14___rust_dealloc(ptr %big, i64 %new_size, i64 8)
; CHECK-NEXT: ret void
