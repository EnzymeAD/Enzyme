; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -enzyme-preopt=false -enzyme -S | FileCheck %s; fi
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,verify" -S | FileCheck %s
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,verify" -S | %lli - | FileCheck %s --check-prefix=EXEC

; Running the forward and reverse pass of a call together moves the call into
; the reverse pass, along with the instructions which depend on it. A write
; among those, such as the store of `*y = callee(x)`, stays after the call, so
; it does not prevent this even if it may write memory the call reads (`y` may
; be `x`). A write which is not moved, or a call in a loop, still does.

declare void @__enzyme_autodiff(...)
declare i32 @printf(ptr, ...)
declare void @llvm.memcpy.p0.p0.i64(ptr noalias nocapture writeonly, ptr noalias nocapture readonly, i64, i1 immarg)

@fmt = private unnamed_addr constant [11 x i8] c"%.2f %.2f\0A\00"

define internal double @sq_read(ptr %x) noinline nounwind nofree {
entry:
  %v = load double, ptr %x, align 8
  %r = fmul double %v, %v
  ret double %r
}

define internal double @rw_callee(ptr %x) noinline {
entry:
  %v = load double, ptr %x, align 8
  %r = fmul double %v, 2.000000e+00
  %w = fmul double %v, 3.000000e+00
  store double %w, ptr %x, align 8
  ret double %r
}

define internal void @sret_callee(ptr noalias sret(double) %out, ptr %x) noinline {
entry:
  %v = load double, ptr %x, align 8
  %r = fmul double %v, %v
  store double %r, ptr %out, align 8
  ret void
}

; The store is moved with the call.
define internal void @wrap_store(ptr %x, ptr %y) {
entry:
  %r = call double @sq_read(ptr %x)
  store double %r, ptr %y, align 8
  ret void
}

; Likewise when the call writes %x as well.
define internal void @wrap_rw(ptr %x) {
entry:
  %r = call double @rw_callee(ptr %x)
  store double %r, ptr %x, align 8
  ret void
}

; Likewise for the copy out of an sret temporary.
define internal void @wrap_sret(ptr %x, ptr %y) {
entry:
  %tmp = alloca double, align 8
  call void @sret_callee(ptr noalias sret(double) %tmp, ptr %x)
  call void @llvm.memcpy.p0.p0.i64(ptr %y, ptr %tmp, i64 8, i1 false)
  ret void
}

; In a loop the store comes before the call of the next iteration.
define internal void @wrap_loop(ptr %x) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %inc, %loop ]
  %r = call double @sq_read(ptr %x)
  %fi = uitofp i64 %i to double
  %s = fadd double %r, %fi
  store double %s, ptr %x, align 8
  %inc = add nuw nsw i64 %i, 1
  %cmp = icmp eq i64 %inc, 2
  br i1 %cmp, label %exit, label %loop

exit:
  ret void
}

; The store to %z is not moved.
define internal void @wrap_unmoved(ptr %x, ptr %y, ptr %z) {
entry:
  %r = call double @sq_read(ptr %x)
  store double 5.000000e+00, ptr %z, align 8
  store double %r, ptr %y, align 8
  ret void
}

define i32 @main() {
entry:
  %x = alloca double, align 8
  %dx = alloca double, align 8
  %y = alloca double, align 8
  %dy = alloca double, align 8

  ; y = x^2: y = 9, dx = 6
  store double 3.000000e+00, ptr %x, align 8
  store double 0.000000e+00, ptr %dx, align 8
  store double 0.000000e+00, ptr %y, align 8
  store double 1.000000e+00, ptr %dy, align 8
  call void (...) @__enzyme_autodiff(ptr @wrap_store, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %y, ptr %dy)
  %y1 = load double, ptr %y, align 8
  %dx1 = load double, ptr %dx, align 8
  call i32 (ptr, ...) @printf(ptr @fmt, double %y1, double %dx1)

  ; y == x: x = 9, dx = 6
  store double 3.000000e+00, ptr %x, align 8
  store double 1.000000e+00, ptr %dx, align 8
  call void (...) @__enzyme_autodiff(ptr @wrap_store, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %x, ptr %dx)
  %x2 = load double, ptr %x, align 8
  %dx2 = load double, ptr %dx, align 8
  call i32 (ptr, ...) @printf(ptr @fmt, double %x2, double %dx2)

  ; x = 2 x: x = 10, dx = 14
  store double 5.000000e+00, ptr %x, align 8
  store double 7.000000e+00, ptr %dx, align 8
  call void (...) @__enzyme_autodiff(ptr @wrap_rw, metadata !"enzyme_dup", ptr %x, ptr %dx)
  %x3 = load double, ptr %x, align 8
  %dx3 = load double, ptr %dx, align 8
  call i32 (ptr, ...) @printf(ptr @fmt, double %x3, double %dx3)

  ; y == x: x = 9, dx = 6
  store double 3.000000e+00, ptr %x, align 8
  store double 1.000000e+00, ptr %dx, align 8
  call void (...) @__enzyme_autodiff(ptr @wrap_sret, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %x, ptr %dx)
  %x4 = load double, ptr %x, align 8
  %dx4 = load double, ptr %dx, align 8
  call i32 (ptr, ...) @printf(ptr @fmt, double %x4, double %dx4)

  ; x = (x^2)^2 + 1: x = 82, dx = 4 x^3 = 108
  store double 3.000000e+00, ptr %x, align 8
  store double 1.000000e+00, ptr %dx, align 8
  call void (...) @__enzyme_autodiff(ptr @wrap_loop, metadata !"enzyme_dup", ptr %x, ptr %dx)
  %x5 = load double, ptr %x, align 8
  %dx5 = load double, ptr %dx, align 8
  call i32 (ptr, ...) @printf(ptr @fmt, double %x5, double %dx5)

  ; z == y == x: x = 9, dx = 6
  store double 3.000000e+00, ptr %x, align 8
  store double 1.000000e+00, ptr %dx, align 8
  call void (...) @__enzyme_autodiff(ptr @wrap_unmoved, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %x, ptr %dx)
  %x6 = load double, ptr %x, align 8
  %dx6 = load double, ptr %dx, align 8
  call i32 (ptr, ...) @printf(ptr @fmt, double %x6, double %dx6)

  ret i32 0
}

; CHECK-LABEL: define internal void @diffewrap_store(
; CHECK-NOT: @augmented_sq_read
; CHECK: call {{.*}}@diffesq_read
; CHECK-LABEL: define internal void @diffewrap_rw(
; CHECK-NOT: @augmented_rw_callee
; CHECK: call {{.*}}@differw_callee
; CHECK-LABEL: define internal void @diffewrap_sret(
; CHECK-NOT: @augmented_sret_callee
; CHECK: call {{.*}}@diffesret_callee
; CHECK-LABEL: define internal void @diffewrap_loop(
; CHECK: call {{.*}}@augmented_sq_read
; CHECK-LABEL: define internal void @diffewrap_unmoved(
; CHECK: call {{.*}}@augmented_sq_read

; EXEC: 9.00 6.00
; EXEC-NEXT: 9.00 6.00
; EXEC-NEXT: 10.00 14.00
; EXEC-NEXT: 9.00 6.00
; EXEC-NEXT: 82.00 108.00
; EXEC-NEXT: 9.00 6.00
