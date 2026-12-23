; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -enzyme-preopt=false -enzyme -S | FileCheck %s; fi
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,verify" -S | FileCheck %s
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,verify" -S | %lli - | FileCheck %s --check-prefix=EXEC

; legalCombinedForwardReverse moves usetree followers after the combined call
; via postCreate. A simple trailing write already in usetree (such as
; `*y = callee(x)` without noalias, including when `y == x`) stays ordered
; after `callee` when both live in the same non-reentrant block and no later
; unmoved write aliases the stored location. Loops, intervening writes, and
; trailing unmoved writes must still keep split mode.

declare void @__enzyme_autodiff(...)
declare i32 @printf(ptr, ...)
declare noalias ptr @malloc(i64)
declare void @free(ptr nocapture)
declare void @llvm.memcpy.p0.p0.i64(ptr noalias nocapture writeonly, ptr noalias nocapture readonly, i64, i1 immarg)

@fmt2 = private unnamed_addr constant [11 x i8] c"%.2f %.2f\0A\00"

define internal double @sq_read(ptr %x) noinline {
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

; Combines: trailing store is in usetree, same non-reentrant block.
define internal void @wrap_store(ptr %x, ptr %y) {
entry:
  %r = call double @sq_read(ptr %x)
  store double %r, ptr %y, align 8
  ret void
}

; Combines even when callee both reads and writes %x and caller overwrites %x.
define internal void @wrap_rw(ptr %x) {
entry:
  %r = call double @rw_callee(ptr %x)
  store double %r, ptr %x, align 8
  ret void
}

; Combines: sret copy into un-restricted %y (including %y == %x) is in usetree.
define internal void @wrap_sret(ptr %x, ptr %y) {
entry:
  %tmp = alloca double, align 8
  call void @sret_callee(ptr noalias sret(double) %tmp, ptr %x)
  call void @llvm.memcpy.p0.p0.i64(ptr %y, ptr %tmp, i64 8, i1 false)
  ret void
}

; Must stay split: loop-carried dependency from store to next iteration's call.
define internal double @sq_loop_callee(ptr %x) noinline {
entry:
  %v = load double, ptr %x, align 8
  %r = fmul double %v, %v
  ret double %r
}

define internal void @wrap_loop(ptr %x) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %inc, %loop ]
  %r = call double @sq_loop_callee(ptr %x)
  store double %r, ptr %x, align 8
  %inc = add nuw nsw i64 %i, 1
  %cmp = icmp eq i64 %inc, 2
  br i1 %cmp, label %exit, label %loop

exit:
  ret void
}

; Must stay split: intervening unmoved write may alias %x.
define internal double @sq_inter_callee(ptr %x) noinline {
entry:
  %v = load double, ptr %x, align 8
  %r = fmul double %v, %v
  ret double %r
}

define internal void @wrap_intervening(ptr %x, ptr %y, ptr %z) {
entry:
  %r = call double @sq_inter_callee(ptr %x)
  store double 5.000000e+00, ptr %z, align 8
  store double %r, ptr %y, align 8
  ret void
}

; Must stay split: trailing unmoved write may alias %y (WAW), even when
; alias.scope separates %x from %z.
define internal double @sq_waw_callee(ptr %x) noinline {
entry:
  %v = load double, ptr %x, align 8
  %r = fmul double %v, %v
  ret double %r
}

define internal void @wrap_waw(ptr %x, ptr %y, ptr %z) {
entry:
  %r = call double @sq_waw_callee(ptr %x), !alias.scope !2, !noalias !3
  store double %r, ptr %y, align 8
  store double 5.000000e+00, ptr %z, align 8, !alias.scope !3, !noalias !2
  ret void
}

; Must stay split: origop is readnone, but its moved load/store access memory
; freed by a following call (writesToMemoryReadBy ignores deallocations, so the
; freeing check must cover all moved usetree instructions).
define internal double @sq_readnone(double %x) noinline readnone nounwind {
entry:
  %r = fmul double %x, %x
  ret double %r
}

define internal void @wrap_readnone_free(double %x, ptr noalias %out) {
entry:
  %buf = call noalias ptr @malloc(i64 8)
  store double 1.000000e+00, ptr %buf, align 8
  %r = call double @sq_readnone(double %x)
  store double %r, ptr %out, align 8
  %ri = fptosi double %r to i64
  %idx = and i64 %ri, 0
  %p = getelementptr double, ptr %buf, i64 %idx
  %v = load double, ptr %p, align 8
  store double %v, ptr %buf, align 8
  call void @free(ptr %buf)
  ret void
}

define i32 @main() {
entry:
  %x = alloca double, align 8
  %dx = alloca double, align 8
  %y = alloca double, align 8
  %dy = alloca double, align 8

  ; 1. Disjoint: x=3 -> y=9, dx=6
  store double 3.000000e+00, ptr %x, align 8
  store double 0.000000e+00, ptr %dx, align 8
  store double 0.000000e+00, ptr %y, align 8
  store double 1.000000e+00, ptr %dy, align 8
  call void (...) @__enzyme_autodiff(ptr @wrap_store, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %y, ptr %dy)
  %y1 = load double, ptr %y, align 8
  %dx1 = load double, ptr %dx, align 8
  call i32 (ptr, ...) @printf(ptr @fmt2, double %y1, double %dx1)

  ; 2. Self-aliasing: x=3 -> x=9, dx=6
  store double 3.000000e+00, ptr %x, align 8
  store double 1.000000e+00, ptr %dx, align 8
  call void (...) @__enzyme_autodiff(ptr @wrap_store, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %x, ptr %dx)
  %x2 = load double, ptr %x, align 8
  %dx2 = load double, ptr %dx, align 8
  call i32 (ptr, ...) @printf(ptr @fmt2, double %x2, double %dx2)

  ; 3. Read-write callee + self-overwrite: x=5, dx=7 -> x=10, dx=14
  store double 5.000000e+00, ptr %x, align 8
  store double 7.000000e+00, ptr %dx, align 8
  call void (...) @__enzyme_autodiff(ptr @wrap_rw, metadata !"enzyme_dup", ptr %x, ptr %dx)
  %x3 = load double, ptr %x, align 8
  %dx3 = load double, ptr %dx, align 8
  call i32 (ptr, ...) @printf(ptr @fmt2, double %x3, double %dx3)

  ; 4. sret memcpy with aliasing x == y: x=3 -> x=9, dx=6
  store double 3.000000e+00, ptr %x, align 8
  store double 1.000000e+00, ptr %dx, align 8
  call void (...) @__enzyme_autodiff(ptr @wrap_sret, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %x, ptr %dx)
  %x4 = load double, ptr %x, align 8
  %dx4 = load double, ptr %dx, align 8
  call i32 (ptr, ...) @printf(ptr @fmt2, double %x4, double %dx4)

  ; 5. Loop: x=3 -> x^4=81, 4*x^3=108
  store double 3.000000e+00, ptr %x, align 8
  store double 1.000000e+00, ptr %dx, align 8
  call void (...) @__enzyme_autodiff(ptr @wrap_loop, metadata !"enzyme_dup", ptr %x, ptr %dx)
  %x5 = load double, ptr %x, align 8
  %dx5 = load double, ptr %dx, align 8
  call i32 (ptr, ...) @printf(ptr @fmt2, double %x5, double %dx5)

  ; 6. Intervening store aliasing x and y: x=3 -> x=9, dx=6 (store 5.0 overwritten)
  store double 3.000000e+00, ptr %x, align 8
  store double 1.000000e+00, ptr %dx, align 8
  call void (...) @__enzyme_autodiff(ptr @wrap_intervening, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %x, ptr %dx)
  %x6 = load double, ptr %x, align 8
  %dx6 = load double, ptr %dx, align 8
  call i32 (ptr, ...) @printf(ptr @fmt2, double %x6, double %dx6)

  ; 7. Trailing WAW with y == z (disjoint from x): x=3, y=0 -> y=5, dx=0
  store double 3.000000e+00, ptr %x, align 8
  store double 0.000000e+00, ptr %dx, align 8
  store double 0.000000e+00, ptr %y, align 8
  store double 1.000000e+00, ptr %dy, align 8
  call void (...) @__enzyme_autodiff(ptr @wrap_waw, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %y, ptr %dy, metadata !"enzyme_dup", ptr %y, ptr %dy)
  %y7 = load double, ptr %y, align 8
  %dx7 = load double, ptr %dx, align 8
  call i32 (ptr, ...) @printf(ptr @fmt2, double %y7, double %dx7)

  ; 8. Readnone origop with moved load/store before free: x=3 -> y=9, dx=6
  store double 0.000000e+00, ptr %y, align 8
  store double 1.000000e+00, ptr %dy, align 8
  %dx8 = call double (...) @__enzyme_autodiff(ptr @wrap_readnone_free, double 3.000000e+00, metadata !"enzyme_dup", ptr %y, ptr %dy)
  %y8 = load double, ptr %y, align 8
  call i32 (ptr, ...) @printf(ptr @fmt2, double %y8, double %dx8)

  ret i32 0
}

!0 = distinct !{!0, !"dom"}
!1 = distinct !{!1, !0, !"sx"}
!4 = distinct !{!4, !0, !"sz"}
!2 = !{!1}
!3 = !{!4}

; CHECK-LABEL: define internal void @diffewrap_store(
; CHECK-NOT: @augmented_sq_read
; CHECK: call {{.*}}@diffesq_read(
; CHECK-LABEL: define internal void @diffewrap_rw(
; CHECK-NOT: @augmented_rw_callee
; CHECK: call {{.*}}@differw_callee(
; CHECK-LABEL: define internal void @diffewrap_sret(
; CHECK-NOT: @augmented_sret_callee
; CHECK: call {{.*}}@diffesret_callee(
; CHECK-LABEL: define internal void @diffewrap_loop(
; CHECK: call {{.*}}@augmented_sq_loop_callee(
; CHECK-LABEL: define internal void @diffewrap_intervening(
; CHECK: call {{.*}}@augmented_sq_inter_callee(
; CHECK-LABEL: define internal void @diffewrap_waw(
; CHECK: call {{.*}}@augmented_sq_waw_callee(
; CHECK-LABEL: define internal { double } @diffewrap_readnone_free(
; CHECK: call {{.*}}@sq_readnone(
; CHECK: store double %{{.+}}, ptr %buf
; CHECK: call void @free(ptr %buf)
; CHECK-LABEL: invertentry:
; CHECK-NOT: %buf
; CHECK: ret { double }

; EXEC: 9.00 6.00
; EXEC-NEXT: 9.00 6.00
; EXEC-NEXT: 10.00 14.00
; EXEC-NEXT: 9.00 6.00
; EXEC-NEXT: 81.00 108.00
; EXEC-NEXT: 9.00 6.00
; EXEC-NEXT: 5.00 0.00
; EXEC-NEXT: 9.00 6.00
