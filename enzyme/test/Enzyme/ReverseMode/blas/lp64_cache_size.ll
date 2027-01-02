; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -S | FileCheck %s

; Verifies that LP64 (32-bit integer) BLAS cache allocations, Seq temporaries,
; and matrix copies widen element counts and pointer arithmetic to
; pointer-sized integers (i64) rather than overflowing 32 bits.

declare double @ddot_(ptr, ptr, ptr, ptr, ptr)
declare void @dgemv_(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr)
declare void @dgemm_(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr)
declare void @__enzyme_autodiff(...)

define double @f_dot_lp64(ptr %n, ptr %x, ptr %y) {
entry:
  %one = alloca i32, align 4
  store i32 1, ptr %one, align 4
  %r = call double @ddot_(ptr %n, ptr %x, ptr %one, ptr %y, ptr %one)
  store double 0.0, ptr %x, align 8
  ret double %r
}

define void @rev_dot_lp64(ptr %n, ptr %x, ptr %dx, ptr %y, ptr %dy) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_dot_lp64, metadata !"enzyme_const", ptr %n, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %y, ptr %dy)
  ret void
}

define void @f_gemv_lp64(ptr %m, ptr %n, ptr %A, ptr %x, ptr %y) {
entry:
  %tr = alloca i8, align 1
  %one = alloca i32, align 4
  %al = alloca double, align 8
  %be = alloca double, align 8
  store i8 78, ptr %tr, align 1
  store i32 1, ptr %one, align 4
  store double 1.0, ptr %al, align 8
  store double 0.0, ptr %be, align 8
  call void @dgemv_(ptr %tr, ptr %m, ptr %n, ptr %al, ptr %A, ptr %m, ptr %x, ptr %one, ptr %be, ptr %y, ptr %one)
  store double 0.0, ptr %A, align 8
  ret void
}

define void @rev_gemv_lp64(ptr %m, ptr %n, ptr %A, ptr %x, ptr %dx, ptr %y, ptr %dy) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_gemv_lp64, metadata !"enzyme_const", ptr %m, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %A, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %y, ptr %dy)
  ret void
}

define void @f_gemm_alpha_lp64(ptr %m, ptr %n, ptr %k, ptr %al, ptr %A, ptr %B, ptr %C) {
entry:
  %tr = alloca i8, align 1
  %be = alloca double, align 8
  store i8 78, ptr %tr, align 1
  store double 0.0, ptr %be, align 8
  call void @dgemm_(ptr %tr, ptr %tr, ptr %m, ptr %n, ptr %k, ptr %al, ptr %A, ptr %m, ptr %B, ptr %k, ptr %be, ptr %C, ptr %m)
  ret void
}

define void @rev_gemm_alpha_lp64(ptr %m, ptr %n, ptr %k, ptr %al, ptr %dal, ptr %A, ptr %B, ptr %C, ptr %dC) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_gemm_alpha_lp64, metadata !"enzyme_const", ptr %m, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %k, metadata !"enzyme_dup", ptr %al, ptr %dal, metadata !"enzyme_const", ptr %A, metadata !"enzyme_const", ptr %B, metadata !"enzyme_dup", ptr %C, ptr %dC)
  ret void
}

; CHECK-LABEL: define internal void @diffef_dot_lp64(
; CHECK-NOT: @malloc(i32
; CHECK: %[[NEXT:.+]] = sext i32 %{{.+}} to i64
; CHECK-NEXT: %mallocsize = mul nuw nsw i64 %[[NEXT]], 8
; CHECK-NEXT: %malloccall = tail call noalias nonnull ptr @malloc(i64 %mallocsize)

; CHECK-LABEL: define internal void @diffef_gemv_lp64(
; CHECK: %[[MSIZE:.+]] = mul i64 %{{.+}}, %{{.+}}
; CHECK-NEXT: %mallocsize = mul nuw nsw i64 %[[MSIZE]], 8
; CHECK-NEXT: %malloccall = tail call noalias nonnull ptr @malloc(i64 %mallocsize)
; CHECK: for.body.i:
; CHECK: %[[IEXT:.+]] = sext i32 %i.i to i64
; CHECK-NEXT: %[[JEXT:.+]] = sext i32 %j.i to i64
; CHECK-NEXT: %[[MEXT:.+]] = sext i32 %{{.+}} to i64
; CHECK-NEXT: %[[JM:.+]] = mul nuw nsw i64 %[[JEXT]], %[[MEXT]]
; CHECK-NEXT: %[[DOFF:.+]] = add nuw nsw i64 %[[IEXT]], %[[JM]]
; CHECK-NEXT: %dst.i.i = getelementptr inbounds double, ptr %malloccall, i64 %[[DOFF]]
; CHECK-NEXT: %[[LDAEXT:.+]] = sext i32 %{{.+}} to i64
; CHECK-NEXT: %[[JLDA:.+]] = mul nuw nsw i64 %[[JEXT]], %[[LDAEXT]]
; CHECK-NEXT: %[[SOFF:.+]] = add nuw nsw i64 %[[IEXT]], %[[JLDA]]
; CHECK-NEXT: %dst.i1.i = getelementptr inbounds double, ptr %A, i64 %[[SOFF]]

; CHECK-LABEL: define internal void @diffef_gemm_alpha_lp64(
; CHECK: %[[SIZE:size_.+]] = mul nuw i64 %{{.+}}, %{{.+}}
; CHECK-NEXT: %mallocsize = mul nuw nsw i64 %[[SIZE]], 8
; CHECK-NEXT: %{{.+}} = tail call noalias nonnull ptr @malloc(i64 %mallocsize)
