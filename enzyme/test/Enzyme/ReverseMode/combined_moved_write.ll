; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -enzyme-preopt=false -enzyme -S | FileCheck %s; fi
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,verify" -S | FileCheck %s
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,verify" -S | %lli - | FileCheck %s --check-prefix=EXEC

; Running the forward and reverse pass of a call together moves the call, and
; the instructions which depend on it, into the reverse pass, so after
; everything left in the forward pass. A write which is moved may therefore not
; be followed by a write to the same memory which is left behind: the moved
; write would overwrite it.

declare double @__enzyme_autodiff(...)
declare void @__enzyme_autodiff_void(...)
declare i32 @printf(ptr, ...)

@fmt = private unnamed_addr constant [11 x i8] c"%.2f %.2f\0A\00"

define internal double @sq(double %x) noinline readnone nounwind nofree {
entry:
  %r = fmul double %x, %x
  ret double %r
}

define internal void @sq_out(double %x, ptr %out) noinline nounwind writeonly {
entry:
  %r = fmul double %x, %x
  store double %r, ptr %out, align 8
  ret void
}

define internal void @set5(ptr %p) noinline nounwind nofree writeonly {
entry:
  store double 5.000000e+00, ptr %p, align 8
  ret void
}

; The store of %r is moved with the call and the write of @set5 is not.
define internal void @moved_store(double %x, ptr %y, ptr %z) {
entry:
  %r = call double @sq(double %x)
  store double %r, ptr %y, align 8
  call void @set5(ptr %z)
  ret void
}

; The call writes %out itself and the store to %out2 is not moved.
define internal void @moved_call(double %x, ptr %out, ptr %out2) {
entry:
  call void @sq_out(double %x, ptr %out)
  store double 5.000000e+00, ptr %out2, align 8
  ret void
}

; The store is moved with the call of its iteration, so the call is still done
; in one pass.
define internal void @moved_loop(ptr noalias %xs, ptr noalias %ys) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %inc, %loop ]
  %p = getelementptr inbounds double, ptr %xs, i64 %i
  %xi = load double, ptr %p, align 8
  %r = call double @sq(double %xi)
  %q = getelementptr inbounds double, ptr %ys, i64 %i
  store double %r, ptr %q, align 8
  %inc = add nuw nsw i64 %i, 1
  %cmp = icmp eq i64 %inc, 2
  br i1 %cmp, label %exit, label %loop

exit:
  ret void
}

define i32 @main() {
entry:
  %y = alloca double, align 8
  %dy = alloca double, align 8
  %xs = alloca [2 x double], align 8
  %dxs = alloca [2 x double], align 8
  %ys = alloca [2 x double], align 8
  %dys = alloca [2 x double], align 8
  %xs1 = getelementptr [2 x double], ptr %xs, i64 0, i64 1
  %dxs1 = getelementptr [2 x double], ptr %dxs, i64 0, i64 1
  %ys1 = getelementptr [2 x double], ptr %ys, i64 0, i64 1
  %dys1 = getelementptr [2 x double], ptr %dys, i64 0, i64 1

  ; y == z: y = 5, d/dx = 0
  store double 0.000000e+00, ptr %y, align 8
  store double 1.000000e+00, ptr %dy, align 8
  %d1 = call double (...) @__enzyme_autodiff(ptr @moved_store, double 3.000000e+00, metadata !"enzyme_dup", ptr %y, ptr %dy, metadata !"enzyme_dup", ptr %y, ptr %dy)
  %y1 = load double, ptr %y, align 8
  call i32 (ptr, ...) @printf(ptr @fmt, double %y1, double %d1)

  ; out == out2: out = 5, d/dx = 0
  store double 0.000000e+00, ptr %y, align 8
  store double 1.000000e+00, ptr %dy, align 8
  %d2 = call double (...) @__enzyme_autodiff(ptr @moved_call, double 3.000000e+00, metadata !"enzyme_dup", ptr %y, ptr %dy, metadata !"enzyme_dup", ptr %y, ptr %dy)
  %y2 = load double, ptr %y, align 8
  call i32 (ptr, ...) @printf(ptr @fmt, double %y2, double %d2)

  ; xs = [3, 4]: ys[1] = 16, d/dxs[1] = 8
  store double 3.000000e+00, ptr %xs, align 8
  store double 4.000000e+00, ptr %xs1, align 8
  store double 0.000000e+00, ptr %dxs, align 8
  store double 0.000000e+00, ptr %dxs1, align 8
  store double 1.000000e+00, ptr %dys, align 8
  store double 1.000000e+00, ptr %dys1, align 8
  call void (...) @__enzyme_autodiff_void(ptr @moved_loop, metadata !"enzyme_dup", ptr %xs, ptr %dxs, metadata !"enzyme_dup", ptr %ys, ptr %dys)
  %y3 = load double, ptr %ys1, align 8
  %d3 = load double, ptr %dxs1, align 8
  call i32 (ptr, ...) @printf(ptr @fmt, double %y3, double %d3)

  ret i32 0
}

; CHECK-LABEL: define internal { double } @diffemoved_store(
; CHECK: %r = call double @sq(double %x)
; CHECK-NEXT: store double %r, ptr %y
; CHECK-NEXT: br label %invertentry

; CHECK-LABEL: define internal { double } @diffemoved_call(
; CHECK: call void @augmented_sq_out(double %x, ptr %out, ptr %"out'")
; CHECK-NEXT: store double 5.000000e+00, ptr %out2
; CHECK-NEXT: br label %invertentry

; CHECK-LABEL: define internal void @diffemoved_loop(
; CHECK: call {{.*}}{ double, double } @diffesq

; EXEC: 5.00 0.00
; EXEC-NEXT: 5.00 0.00
; EXEC-NEXT: 16.00 8.00
