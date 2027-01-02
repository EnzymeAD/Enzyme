; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -S | FileCheck %s

; Verifies that by-reference scalar BLAS arguments loaded by addValueToCache
; are cached per loop iteration in combined reverse mode rather than being
; recomputed from the overwritten stack slot during the reverse pass.

declare void @dscal_(ptr, ptr, ptr, ptr)
declare void @__enzyme_autodiff(...)

define void @f_loop_carried(i32 %iters, i32 %n, ptr %x) {
entry:
  %n_a = alloca i32, align 4
  %inc_a = alloca i32, align 4
  %al_a = alloca double, align 8
  store i32 %n, ptr %n_a, align 4
  store i32 1, ptr %inc_a, align 4
  store double 1.5, ptr %al_a, align 8
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %inext, %loop ]
  call void @dscal_(ptr %n_a, ptr %al_a, ptr %x, ptr %inc_a)
  %i_fp = sitofp i32 %i to double
  %nxt = fadd double %i_fp, 2.0
  store double %nxt, ptr %al_a, align 8
  %inext = add nuw nsw i32 %i, 1
  %cond = icmp slt i32 %inext, %iters
  br i1 %cond, label %loop, label %exit
exit:
  ret void
}

define void @rev_loop_carried(i32 %iters, i32 %n, ptr %x, ptr %dx) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_loop_carried, i32 %iters, i32 %n, metadata !"enzyme_dup", ptr %x, ptr %dx)
  ret void
}

; CHECK-LABEL: define internal void @diffef_loop_carried(
; CHECK: entry:
; CHECK: %avld.alpha_cache = alloca ptr
; CHECK: loop:
; CHECK: %avld.alpha = load double, ptr %al_a, align 8, !enzyme_mustcache
; CHECK: store double %avld.alpha, ptr %{{.+}}
; CHECK: invertloop:
; CHECK-NOT: %avld.alpha_unwrap = load double, ptr %al_a
; CHECK: %[[SLOT:.+]] = getelementptr inbounds double, ptr %{{.+}}, i64 %{{.+}}
; CHECK-NEXT: %[[AL:.+]] = load double, ptr %[[SLOT]]
; CHECK-NEXT: store double %[[AL]], ptr %byref.alpha
; CHECK: call void @dscal_(ptr %n_a, ptr %byref.alpha, ptr %"x'", ptr %inc_a)
