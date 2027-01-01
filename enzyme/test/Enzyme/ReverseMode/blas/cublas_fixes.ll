; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -S | FileCheck %s

; Verifies:
; 1. cuBLAS v2 cache copies preserve the _v2 / _v2_64 suffix instead of calling
;    the handle-less legacy cublasDcopy symbol.
; 2. cuBLAS v2 scalar-result allocas are hoisted to the function entry block
;    rather than emitted inside reverse-mode loops, and per-iteration device
;    cache pointers are cached in the loop tape via __enzyme_cudaMalloc_64.
; 3. Real cuBLAS spmv reverse-mode diagonal fixup runs on device via cublas?ger
;    instead of asserting or dereferencing device pointers on the host.

declare i32 @cublasDscal_v2_64(ptr, i64, ptr, ptr, i64)
declare i32 @cublasDscal_v2(ptr, i32, ptr, ptr, i32)
declare i32 @cublasDspmv_v2(ptr, i32, i32, ptr, ptr, ptr, i32, ptr, ptr, i32)
declare void @__enzyme_autodiff(...)

define void @f_scal_v2_64(ptr %h, i64 %n, ptr %al, ptr %x, i64 %incx) {
entry:
  %r = call i32 @cublasDscal_v2_64(ptr %h, i64 %n, ptr %al, ptr %x, i64 %incx)
  ret void
}
define void @rev_scal_v2_64(ptr %h, i64 %n, ptr %al, ptr %dal, ptr %x, ptr %dx, i64 %incx) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_scal_v2_64, metadata !"enzyme_const", ptr %h, i64 %n, metadata !"enzyme_dup", ptr %al, ptr %dal, metadata !"enzyme_dup", ptr %x, ptr %dx, i64 %incx)
  ret void
}

define void @f_scal_loop(ptr %h, i32 %n, ptr %al, ptr %x, i32 %iters) {
entry:
  br label %body
body:
  %i = phi i32 [ 0, %entry ], [ %inext, %body ]
  %r = call i32 @cublasDscal_v2(ptr %h, i32 %n, ptr %al, ptr %x, i32 1)
  %inext = add nuw nsw i32 %i, 1
  %c = icmp slt i32 %inext, %iters
  br i1 %c, label %body, label %exit
exit:
  ret void
}
define void @rev_scal_loop(ptr %h, i32 %n, ptr %al, ptr %dal, ptr %x, ptr %dx, i32 %iters) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_scal_loop, metadata !"enzyme_const", ptr %h, i32 %n, metadata !"enzyme_dup", ptr %al, ptr %dal, metadata !"enzyme_dup", ptr %x, ptr %dx, i32 %iters)
  ret void
}

define void @f_spmv_ap(ptr %h, i32 %u, i32 %n, ptr %al, ptr %ap, ptr %x, i32 %incx, ptr %be, ptr %y, i32 %incy) {
entry:
  %r = call i32 @cublasDspmv_v2(ptr %h, i32 %u, i32 %n, ptr %al, ptr %ap, ptr %x, i32 %incx, ptr %be, ptr %y, i32 %incy)
  ret void
}
define void @rev_spmv_ap(ptr %h, i32 %u, i32 %n, ptr %al, ptr %ap, ptr %dap, ptr %x, i32 %incx, ptr %be, ptr %y, ptr %dy, i32 %incy) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_spmv_ap, metadata !"enzyme_const", ptr %h, i32 %u, i32 %n, metadata !"enzyme_const", ptr %al, metadata !"enzyme_dup", ptr %ap, ptr %dap, metadata !"enzyme_const", ptr %x, i32 %incx, metadata !"enzyme_const", ptr %be, metadata !"enzyme_dup", ptr %y, ptr %dy, i32 %incy)
  ret void
}

; CHECK-LABEL: define internal void @diffef_scal_v2_64(
; CHECK-NOT: @cublasDcopy(
; CHECK: call i32 @cudaMalloc(ptr %[[SLOT1:.+]], i64 %{{.+}})
; CHECK-NEXT: %[[CACHE1:.+]] = load ptr, ptr %[[SLOT1]]
; CHECK: call i32 @cublasDcopy_v2_64(ptr %h, i64 %n, ptr %x, i64 %incx, ptr %[[CACHE1]], i64 1)
; CHECK: call i32 @cudaFree(ptr %[[CACHE1]])
; CHECK: ret void

; CHECK: define internal noalias ptr @__enzyme_cudaMalloc_64(i64 %{{.+}}) #[[CUDAMALLOC_ATTR:[0-9]+]]

; CHECK-LABEL: define internal void @diffef_scal_loop(
; CHECK: entry:
; CHECK: %cache.x_cache = alloca ptr
; CHECK: alloca double
; CHECK: body:
; CHECK: call i32 @cudaMalloc(ptr %[[SLOT2:.+]], i64 %{{.+}})
; CHECK-NEXT: %[[CACHE2:.+]] = load ptr, ptr %[[SLOT2]]
; CHECK: store ptr %[[CACHE2]], ptr
; CHECK: invertbody:
; CHECK-NOT: alloca
; CHECK: %[[SLOT:.+]] = getelementptr inbounds ptr, ptr %{{.+}}, i64 %{{.+}}
; CHECK-NEXT: %[[CACHED:.+]] = load ptr, ptr %[[SLOT]]
; CHECK-NEXT: call {{.*}}@cublasDdot_v2(ptr %h, i32 %n, ptr %[[CACHED]], i32 1, ptr %"x'", i32 1, ptr
; CHECK: call i32 @cudaFree(ptr %[[CACHED]])
; CHECK: br i1 %{{.+}}, label %invertentry, label %incinvertbody

; CHECK-LABEL: define internal void @diffef_spmv_ap(
; CHECK: call {{.*}}@cublasDspr2_v2(
; CHECK: loop.i:
; CHECK-NOT: load double, ptr %x
; CHECK-NOT: load double, ptr %"y'"
; CHECK-NOT: store double {{.*}}, ptr %k.ptr
; CHECK: call void @cublasDger_v2(ptr %h, i32 1, i32 1, ptr %byref.neg.alpha.i, ptr %{{.+}}, i32 1, ptr %{{.+}}, i32 1, ptr %k.ptr.i, i32 1)
; CHECK: ret void

; CHECK: attributes #[[CUDAMALLOC_ATTR]] = { alwaysinline nofree norecurse nounwind willreturn }
