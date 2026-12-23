; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -enzyme-preopt=false -enzyme -S | FileCheck %s; fi
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,verify" -S | FileCheck %s
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,verify" -S | %lli - | FileCheck %s --check-prefix=EXEC

; Running the forward and reverse pass of a call together moves the call, and
; the instructions which depend on it, into the reverse pass, so after
; everything left in the forward pass. A write which is moved may therefore not
; be followed by a write to the same memory which is left behind: the moved
; write would overwrite it. Nor, in a loop, by a moved write to the same memory
; in a later iteration: the reverse pass runs the iterations backwards.

declare double @__enzyme_autodiff(...)
declare void @__enzyme_autodiff_void(...)
declare i32 @printf(ptr, ...)
declare void @llvm.memset.p0.i64(ptr, i8, i64, i1)

@fmt = private unnamed_addr constant [11 x i8] c"%.2f %.2f\0A\00"

define internal double @sq(double %x) noinline readnone nounwind nofree {
entry:
  %r = fmul double %x, %x
  ret double %r
}

define internal <2 x double> @sqv(<2 x double> %x) noinline readnone nounwind nofree {
entry:
  %r = fmul <2 x double> %x, %x
  ret <2 x double> %r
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

; Both stores are moved and stay in order, so the call is still done in one
; pass.
define internal void @moved_both(double %x, ptr %y, ptr %z) {
entry:
  %r = call double @sq(double %x)
  store double %r, ptr %y, align 8
  %r2 = fmul double %r, 2.000000e+00
  store double %r2, ptr %z, align 8
  ret void
}

; Every iteration stores to other memory, so the call is still done in one
; pass.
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

; Every iteration stores to %y.
define internal void @loop_same(ptr noalias %xs, ptr noalias %y) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %inc, %loop ]
  %p = getelementptr inbounds double, ptr %xs, i64 %i
  %xi = load double, ptr %p, align 8
  %r = call double @sq(double %xi)
  store double %r, ptr %y, align 8
  %inc = add nuw nsw i64 %i, 1
  %cmp = icmp eq i64 %inc, 2
  br i1 %cmp, label %exit, label %loop

exit:
  ret void
}

; The address moves back by 8 bytes per iteration and 16 bytes are stored.
define internal void @loop_overlap(ptr noalias %xs, ptr noalias %ys) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %inc, %loop ]
  %p = getelementptr inbounds double, ptr %xs, i64 %i
  %xi = load <2 x double>, ptr %p, align 8
  %r = call <2 x double> @sqv(<2 x double> %xi)
  %j = sub nsw i64 1, %i
  %q = getelementptr inbounds double, ptr %ys, i64 %j
  store <2 x double> %r, ptr %q, align 8
  %inc = add nuw nsw i64 %i, 1
  %cmp = icmp eq i64 %inc, 2
  br i1 %cmp, label %exit, label %loop

exit:
  ret void
}

; Every iteration of the outer loop stores to the same memory.
define internal void @loop_nest(ptr noalias %xs, ptr noalias %ys) {
entry:
  br label %outer

outer:
  %j = phi i64 [ 0, %entry ], [ %jinc, %latch ]
  %j2 = shl nuw nsw i64 %j, 1
  br label %loop

loop:
  %i = phi i64 [ 0, %outer ], [ %inc, %loop ]
  %k = add nuw nsw i64 %j2, %i
  %p = getelementptr inbounds double, ptr %xs, i64 %k
  %xi = load double, ptr %p, align 8
  %r = call double @sq(double %xi)
  %q = getelementptr inbounds double, ptr %ys, i64 %i
  store double %r, ptr %q, align 8
  %inc = add nuw nsw i64 %i, 1
  %cmp = icmp eq i64 %inc, 2
  br i1 %cmp, label %latch, label %loop

latch:
  %jinc = add nuw nsw i64 %j, 1
  %jcmp = icmp eq i64 %jinc, 2
  br i1 %jcmp, label %exit, label %outer

exit:
  ret void
}

; %q advances in the first loop, not in the one which stores to it.
define internal void @loop_other(ptr noalias %xs, ptr noalias %ys) {
entry:
  br label %first

first:
  %j = phi i64 [ 0, %entry ], [ %jinc, %first ]
  %q = getelementptr inbounds double, ptr %ys, i64 %j
  %jinc = add nuw nsw i64 %j, 1
  %jcmp = icmp eq i64 %jinc, 2
  br i1 %jcmp, label %loop, label %first

loop:
  %i = phi i64 [ 0, %first ], [ %inc, %loop ]
  %p = getelementptr inbounds double, ptr %xs, i64 %i
  %xi = load double, ptr %p, align 8
  %r = call double @sq(double %xi)
  store double %r, ptr %q, align 8
  %inc = add nuw nsw i64 %i, 1
  %cmp = icmp eq i64 %inc, 2
  br i1 %cmp, label %exit, label %loop

exit:
  ret void
}

; Both stores write other memory in every iteration, but %b may be the memory
; which the store to %a writes in the iteration before.
define internal void @loop_pair(ptr noalias %xs, ptr %a, ptr %b) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %inc, %loop ]
  %p = getelementptr inbounds double, ptr %xs, i64 %i
  %xi = load double, ptr %p, align 8
  %r = call double @sq(double %xi)
  %qa = getelementptr inbounds double, ptr %a, i64 %i
  store double %r, ptr %qa, align 8
  %r2 = fmul double %r, 2.000000e+00
  %qb = getelementptr inbounds double, ptr %b, i64 %i
  store double %r2, ptr %qb, align 8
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
  %xs = alloca [4 x double], align 8
  %dxs = alloca [4 x double], align 8
  %ys = alloca [3 x double], align 8
  %dys = alloca [3 x double], align 8
  %xs1 = getelementptr [4 x double], ptr %xs, i64 0, i64 1
  %xs2 = getelementptr [4 x double], ptr %xs, i64 0, i64 2
  %xs3 = getelementptr [4 x double], ptr %xs, i64 0, i64 3
  %dxs1 = getelementptr [4 x double], ptr %dxs, i64 0, i64 1
  %dxs2 = getelementptr [4 x double], ptr %dxs, i64 0, i64 2
  %dxs3 = getelementptr [4 x double], ptr %dxs, i64 0, i64 3
  %ys1 = getelementptr [3 x double], ptr %ys, i64 0, i64 1
  %dys1 = getelementptr [3 x double], ptr %dys, i64 0, i64 1
  store double 3.000000e+00, ptr %xs, align 8
  store double 4.000000e+00, ptr %xs1, align 8
  store double 5.000000e+00, ptr %xs2, align 8
  store double 6.000000e+00, ptr %xs3, align 8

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

  ; y == z: y = 2 * 3^2 = 18, d/dx = 12
  store double 0.000000e+00, ptr %y, align 8
  store double 1.000000e+00, ptr %dy, align 8
  %d0 = call double (...) @__enzyme_autodiff(ptr @moved_both, double 3.000000e+00, metadata !"enzyme_dup", ptr %y, ptr %dy, metadata !"enzyme_dup", ptr %y, ptr %dy)
  %y0 = load double, ptr %y, align 8
  call i32 (ptr, ...) @printf(ptr @fmt, double %y0, double %d0)

  ; xs = [3, 4, 5, 6] and the derivative of ys[1] is taken below.

  ; ys[1] = xs[1]^2 = 16, d/dxs[1] = 8
  call void @llvm.memset.p0.i64(ptr %dxs, i8 0, i64 32, i1 false)
  call void @llvm.memset.p0.i64(ptr %dys, i8 0, i64 24, i1 false)
  store double 1.000000e+00, ptr %dys1, align 8
  call void (...) @__enzyme_autodiff_void(ptr @moved_loop, metadata !"enzyme_dup", ptr %xs, ptr %dxs, metadata !"enzyme_dup", ptr %ys, ptr %dys)
  %y3 = load double, ptr %ys1, align 8
  %d3 = load double, ptr %dxs1, align 8
  call i32 (ptr, ...) @printf(ptr @fmt, double %y3, double %d3)

  ; y = xs[1]^2 = 16, d/dxs[1] = 8
  call void @llvm.memset.p0.i64(ptr %dxs, i8 0, i64 32, i1 false)
  store double 1.000000e+00, ptr %dy, align 8
  call void (...) @__enzyme_autodiff_void(ptr @loop_same, metadata !"enzyme_dup", ptr %xs, ptr %dxs, metadata !"enzyme_dup", ptr %y, ptr %dy)
  %y4 = load double, ptr %y, align 8
  %d4 = load double, ptr %dxs1, align 8
  call i32 (ptr, ...) @printf(ptr @fmt, double %y4, double %d4)

  ; ys[1] = xs[2]^2 = 25, d/dxs[2] = 10
  call void @llvm.memset.p0.i64(ptr %dxs, i8 0, i64 32, i1 false)
  call void @llvm.memset.p0.i64(ptr %dys, i8 0, i64 24, i1 false)
  store double 1.000000e+00, ptr %dys1, align 8
  call void (...) @__enzyme_autodiff_void(ptr @loop_overlap, metadata !"enzyme_dup", ptr %xs, ptr %dxs, metadata !"enzyme_dup", ptr %ys, ptr %dys)
  %y5 = load double, ptr %ys1, align 8
  %d5 = load double, ptr %dxs2, align 8
  call i32 (ptr, ...) @printf(ptr @fmt, double %y5, double %d5)

  ; ys[1] = xs[3]^2 = 36, d/dxs[3] = 12
  call void @llvm.memset.p0.i64(ptr %dxs, i8 0, i64 32, i1 false)
  call void @llvm.memset.p0.i64(ptr %dys, i8 0, i64 24, i1 false)
  store double 1.000000e+00, ptr %dys1, align 8
  call void (...) @__enzyme_autodiff_void(ptr @loop_nest, metadata !"enzyme_dup", ptr %xs, ptr %dxs, metadata !"enzyme_dup", ptr %ys, ptr %dys)
  %y6 = load double, ptr %ys1, align 8
  %d6 = load double, ptr %dxs3, align 8
  call i32 (ptr, ...) @printf(ptr @fmt, double %y6, double %d6)

  ; ys[1] = xs[1]^2 = 16, d/dxs[1] = 8
  call void @llvm.memset.p0.i64(ptr %dxs, i8 0, i64 32, i1 false)
  call void @llvm.memset.p0.i64(ptr %dys, i8 0, i64 24, i1 false)
  store double 1.000000e+00, ptr %dys1, align 8
  call void (...) @__enzyme_autodiff_void(ptr @loop_other, metadata !"enzyme_dup", ptr %xs, ptr %dxs, metadata !"enzyme_dup", ptr %ys, ptr %dys)
  %y7 = load double, ptr %ys1, align 8
  %d7 = load double, ptr %dxs1, align 8
  call i32 (ptr, ...) @printf(ptr @fmt, double %y7, double %d7)

  ; a == ys + 1, b == ys: ys[1] = 2 * xs[1]^2 = 32, d/dxs[1] = 16
  call void @llvm.memset.p0.i64(ptr %dxs, i8 0, i64 32, i1 false)
  call void @llvm.memset.p0.i64(ptr %dys, i8 0, i64 24, i1 false)
  store double 1.000000e+00, ptr %dys1, align 8
  call void (...) @__enzyme_autodiff_void(ptr @loop_pair, metadata !"enzyme_dup", ptr %xs, ptr %dxs, metadata !"enzyme_dup", ptr %ys1, ptr %dys1, metadata !"enzyme_dup", ptr %ys, ptr %dys)
  %y8 = load double, ptr %ys1, align 8
  %d8 = load double, ptr %dxs1, align 8
  call i32 (ptr, ...) @printf(ptr @fmt, double %y8, double %d8)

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

; CHECK-LABEL: define internal { double } @diffemoved_both(
; CHECK: call {{.*}}{ double, double } @diffesq

; CHECK-LABEL: define internal void @diffemoved_loop(
; CHECK: call {{.*}}{ double, double } @diffesq

; CHECK-LABEL: define internal void @diffeloop_same(
; CHECK: %r = call double @sq(double %xi)

; CHECK-LABEL: define internal void @diffeloop_overlap(
; CHECK: %r = call <2 x double> @sqv(<2 x double> %xi)

; CHECK-LABEL: define internal void @diffeloop_nest(
; CHECK: %r = call double @sq(double %xi)

; CHECK-LABEL: define internal void @diffeloop_other(
; CHECK: %r = call double @sq(double %xi)

; CHECK-LABEL: define internal void @diffeloop_pair(
; CHECK: %r = call double @sq(double %xi)

; EXEC: 5.00 0.00
; EXEC-NEXT: 5.00 0.00
; EXEC-NEXT: 18.00 12.00
; EXEC-NEXT: 16.00 8.00
; EXEC-NEXT: 16.00 8.00
; EXEC-NEXT: 25.00 10.00
; EXEC-NEXT: 36.00 12.00
; EXEC-NEXT: 16.00 8.00
; EXEC-NEXT: 32.00 16.00
