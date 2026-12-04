; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify),verify" -S | FileCheck %s
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify),verify" -S | %lli -

; The Rust reallocation shims are passed the size of the allocation they
; resize, so a realloc of their pointer argument does not need the allocation
; to be visible. This is what remains of a Vec growing when the shim is not
; inlined, e.g. in a debug build.

declare ptr @realloc(ptr, i64)
declare noalias ptr @malloc(i64)
declare void @free(ptr)

define ptr @_RNvCs6aSJSQt6MQz_7___rustc13___rdl_realloc(ptr %p, i64 %old_size, i64 %align, i64 %new_size) noinline {
entry:
  %r = call ptr @realloc(ptr %p, i64 %new_size)
  ret ptr %r
}

define ptr @__rust_realloc(ptr %p, i64 %old_size, i64 %align, i64 %new_size) noinline {
entry:
  %r = call ptr @realloc(ptr %p, i64 %new_size)
  ret ptr %r
}

define double @grow_v0(double %x) {
entry:
  %buf = call ptr @malloc(i64 8)
  store double %x, ptr %buf, align 8
  %big = call ptr @_RNvCs6aSJSQt6MQz_7___rustc13___rdl_realloc(ptr %buf, i64 8, i64 8, i64 16)
  %v = load double, ptr %big, align 8
  %sq = fmul double %v, %v
  %slot = getelementptr inbounds double, ptr %big, i64 1
  store double %sq, ptr %slot, align 8
  %res = load double, ptr %slot, align 8
  call void @free(ptr %big)
  ret double %res
}

define double @grow_unmangled(double %x) {
entry:
  %buf = call ptr @malloc(i64 8)
  store double %x, ptr %buf, align 8
  %big = call ptr @__rust_realloc(ptr %buf, i64 8, i64 8, i64 16)
  %v = load double, ptr %big, align 8
  %sq = fmul double %v, %v
  %slot = getelementptr inbounds double, ptr %big, i64 1
  store double %sq, ptr %slot, align 8
  %res = load double, ptr %slot, align 8
  call void @free(ptr %big)
  ret double %res
}

declare double @__enzyme_autodiff(...)

define i32 @main() {
entry:
  ; d/dx x^2 at x = 3 is 6.
  %d0 = call double (...) @__enzyme_autodiff(ptr @grow_v0, double 3.000000e+00)
  %d1 = call double (...) @__enzyme_autodiff(ptr @grow_unmangled, double 3.000000e+00)
  %ok0 = fcmp oeq double %d0, 6.000000e+00
  %ok1 = fcmp oeq double %d1, 6.000000e+00
  %ok = and i1 %ok0, %ok1
  %rc = select i1 %ok, i32 0, i32 1
  ret i32 %rc
}

; CHECK-LABEL: define internal { { ptr, ptr }, ptr, ptr } @augmented__RNvCs6aSJSQt6MQz_7___rustc13___rdl_realloc(ptr %p, ptr %"p'", i64 %old_size, i64 %align, i64 %new_size)
; CHECK: icmp ule i64 %new_size, %old_size
; CHECK-NOT: @realloc
; CHECK: call void @llvm.memcpy.p0.p0.i64(ptr %{{[0-9]+}}, ptr %p, i64 %old_size, i1 false)
; CHECK-NOT: @realloc
; CHECK: ret

; CHECK-LABEL: define internal { { ptr, ptr }, ptr, ptr } @augmented___rust_realloc(ptr %p, ptr %"p'", i64 %old_size, i64 %align, i64 %new_size)
; CHECK: icmp ule i64 %new_size, %old_size
; CHECK-NOT: @realloc
; CHECK: call void @llvm.memcpy.p0.p0.i64(ptr %{{[0-9]+}}, ptr %p, i64 %old_size, i1 false)
; CHECK-NOT: @realloc
; CHECK: ret
