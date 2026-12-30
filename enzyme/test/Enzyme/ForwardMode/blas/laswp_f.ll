; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -enzyme-detect-readthrow=0 -S | FileCheck %s

declare void @dlaswp_64_(ptr, ptr, ptr, ptr, ptr, ptr, ptr)
declare void @zlaswp_64_(ptr, ptr, ptr, ptr, ptr, ptr, ptr)
declare void @"ejlstr$dlaswp_64_$libblastrampoline"(ptr, i64, ptr, ptr, ptr, i64, ptr) "enzyme_math"="dlaswp_64_"
declare void @cblas_dlaswp(i32, i32, ptr, i32, i32, i32, ptr, i32)
declare void @__enzyme_fwddiff(...)

define void @f_real(ptr %n, ptr %A, ptr %lda, ptr %k1, ptr %k2, ptr %ipiv, ptr %incx) {
entry:
  call void @dlaswp_64_(ptr %n, ptr %A, ptr %lda, ptr %k1, ptr %k2, ptr %ipiv, ptr %incx)
  ret void
}

define void @active_A(ptr %n, ptr %A, ptr %dA, ptr %lda, ptr %k1, ptr %k2, ptr %ipiv, ptr %incx) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_real, metadata !"enzyme_const", ptr %n, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %k1, metadata !"enzyme_const", ptr %k2, metadata !"enzyme_const", ptr %ipiv, metadata !"enzyme_const", ptr %incx)
  ret void
}

define void @const_A(ptr %n, ptr %A, ptr %lda, ptr %k1, ptr %k2, ptr %ipiv, ptr %incx) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_real, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %A, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %k1, metadata !"enzyme_const", ptr %k2, metadata !"enzyme_const", ptr %ipiv, metadata !"enzyme_const", ptr %incx)
  ret void
}

define void @vec_active_A(ptr %n, ptr %A, ptr %dA0, ptr %dA1, ptr %lda, ptr %k1, ptr %k2, ptr %ipiv, ptr %incx) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_real, metadata !"enzyme_width", i64 2, metadata !"enzyme_const", ptr %n, metadata !"enzyme_dup", ptr %A, ptr %dA0, ptr %dA1, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %k1, metadata !"enzyme_const", ptr %k2, metadata !"enzyme_const", ptr %ipiv, metadata !"enzyme_const", ptr %incx)
  ret void
}

define void @rtact_A(ptr %n, ptr %A, ptr %dA, ptr %lda, ptr %k1, ptr %k2, ptr %ipiv, ptr %incx) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_real, metadata !"enzyme_runtime_activity", metadata !"enzyme_const", ptr %n, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %k1, metadata !"enzyme_const", ptr %k2, metadata !"enzyme_const", ptr %ipiv, metadata !"enzyme_const", ptr %incx)
  ret void
}

define void @f_complex(ptr %n, ptr %A, ptr %lda, ptr %k1, ptr %k2, ptr %ipiv, ptr %incx) {
entry:
  call void @zlaswp_64_(ptr %n, ptr %A, ptr %lda, ptr %k1, ptr %k2, ptr %ipiv, ptr %incx)
  ret void
}

define void @active_complex(ptr %n, ptr %A, ptr %dA, ptr %lda, ptr %k1, ptr %k2, ptr %ipiv, ptr %incx) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_complex, metadata !"enzyme_const", ptr %n, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %k1, metadata !"enzyme_const", ptr %k2, metadata !"enzyme_const", ptr %ipiv, metadata !"enzyme_const", ptr %incx)
  ret void
}

; Julia passes the matrix and the pivots as integers.
define void @f_julia(ptr %n, ptr %A, ptr %lda, ptr %k1, ptr %k2, ptr %ipiv, ptr %incx) {
entry:
  %Ai = ptrtoint ptr %A to i64
  %ipivi = ptrtoint ptr %ipiv to i64
  call void @"ejlstr$dlaswp_64_$libblastrampoline"(ptr %n, i64 %Ai, ptr %lda, ptr %k1, ptr %k2, i64 %ipivi, ptr %incx)
  ret void
}

define void @active_julia(ptr %n, ptr %A, ptr %dA, ptr %lda, ptr %k1, ptr %k2, ptr %ipiv, ptr %incx) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_julia, metadata !"enzyme_const", ptr %n, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %k1, metadata !"enzyme_const", ptr %k2, metadata !"enzyme_const", ptr %ipiv, metadata !"enzyme_const", ptr %incx)
  ret void
}

define void @f_cblas(i32 %layout, i32 %n, ptr %A, i32 %lda, i32 %k1, i32 %k2, ptr %ipiv, i32 %incx) {
entry:
  call void @cblas_dlaswp(i32 %layout, i32 %n, ptr %A, i32 %lda, i32 %k1, i32 %k2, ptr %ipiv, i32 %incx)
  ret void
}

define void @active_cblas(i32 %layout, i32 %n, ptr %A, ptr %dA, i32 %lda, i32 %k1, i32 %k2, ptr %ipiv, i32 %incx) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f_cblas, metadata !"enzyme_const", i32 %layout, metadata !"enzyme_const", i32 %n, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", i32 %lda, metadata !"enzyme_const", i32 %k1, metadata !"enzyme_const", i32 %k2, metadata !"enzyme_const", ptr %ipiv, metadata !"enzyme_const", i32 %incx)
  ret void
}

; The pivots are inactive and only read.
; CHECK: declare void @dlaswp_64_(ptr {{(nocapture readonly|readonly captures\(none\))}} "enzyme_inactive", ptr {{(nocapture|captures\(none\))}}, ptr {{(nocapture readonly|readonly captures\(none\))}} "enzyme_inactive", ptr {{(nocapture readonly|readonly captures\(none\))}} "enzyme_inactive", ptr {{(nocapture readonly|readonly captures\(none\))}} "enzyme_inactive", ptr {{(nocapture readonly|readonly captures\(none\))}} "enzyme_inactive", ptr {{(nocapture readonly|readonly captures\(none\))}} "enzyme_inactive")

; CHECK-LABEL: define void @active_A(
; CHECK: call void @[[REAL:fwddiffef_real[^ (]*]](
; CHECK-LABEL: define void @const_A(
; CHECK: call void @[[CONST:fwddiffef_real[^ (]*]](
; CHECK-LABEL: define void @vec_active_A(
; CHECK: call void @[[VEC:fwddiffe2f_real[^ (]*]](
; CHECK-LABEL: define void @rtact_A(
; CHECK: call void @[[RT:fwddiffef_real[^ (]*]](
; CHECK-LABEL: define void @active_complex(
; CHECK: call void @[[CPLX:fwddiffef_complex[^ (]*]](
; CHECK-LABEL: define void @active_julia(
; CHECK: call void @[[JL:fwddiffef_julia[^ (]*]](
; CHECK-LABEL: define void @active_cblas(
; CHECK: call void @[[CBLAS:fwddiffef_cblas[^ (]*]](

; CHECK: declare void @"ejlstr$dlaswp_64_$libblastrampoline"(ptr {{(nocapture readonly|readonly captures\(none\))}} "enzyme_inactive", ptr {{(nocapture|captures\(none\))}}, ptr {{(nocapture readonly|readonly captures\(none\))}} "enzyme_inactive", ptr {{(nocapture readonly|readonly captures\(none\))}} "enzyme_inactive", ptr {{(nocapture readonly|readonly captures\(none\))}} "enzyme_inactive", ptr {{(nocapture readonly|readonly captures\(none\))}} "enzyme_inactive", ptr {{(nocapture readonly|readonly captures\(none\))}} "enzyme_inactive")

; CHECK: define internal void @[[REAL]](ptr %n, ptr %A, ptr %"A'", ptr %lda, ptr %k1, ptr %k2, ptr %ipiv, ptr %incx)
; CHECK: call void @dlaswp_64_(ptr %n, ptr %"A'", ptr %lda, ptr %k1, ptr %k2, ptr %ipiv, ptr %incx)
; CHECK-NEXT: call void @dlaswp_64_(ptr %n, ptr %A, ptr %lda, ptr %k1, ptr %k2, ptr %ipiv, ptr %incx)
; CHECK-NEXT: ret void

; CHECK: define internal void @[[CONST]](ptr %n, ptr %A, ptr %lda, ptr %k1, ptr %k2, ptr %ipiv, ptr %incx)
; CHECK-NEXT: entry:
; CHECK-NEXT: call void @dlaswp_64_(ptr %n, ptr %A, ptr %lda, ptr %k1, ptr %k2, ptr %ipiv, ptr %incx)
; CHECK-NEXT: ret void

; CHECK: define internal void @[[VEC]](ptr %n, ptr %A, [2 x ptr] %"A'", ptr %lda, ptr %k1, ptr %k2, ptr %ipiv, ptr %incx)
; CHECK: %[[DA0:.+]] = extractvalue [2 x ptr] %"A'", 0
; CHECK-NEXT: call void @dlaswp_64_(ptr %n, ptr %[[DA0]], ptr %lda, ptr %k1, ptr %k2, ptr %ipiv, ptr %incx)
; CHECK-NEXT: %[[DA1:.+]] = extractvalue [2 x ptr] %"A'", 1
; CHECK-NEXT: call void @dlaswp_64_(ptr %n, ptr %[[DA1]], ptr %lda, ptr %k1, ptr %k2, ptr %ipiv, ptr %incx)
; CHECK-NEXT: call void @dlaswp_64_(ptr %n, ptr %A, ptr %lda, ptr %k1, ptr %k2, ptr %ipiv, ptr %incx)
; CHECK-NEXT: ret void

; With runtime activity, nothing is done if the shadow is the matrix itself.
; CHECK: define internal void @[[RT]](ptr %n, ptr %A, ptr %"A'", ptr %lda, ptr %k1, ptr %k2, ptr %ipiv, ptr %incx)
; CHECK: %rt.active.A = icmp ne ptr %"A'", %A
; CHECK-NEXT: br i1 %rt.active.A, label %[[ACTIVE:[^,]+]], label %[[DONE:.+]]
; CHECK: [[ACTIVE]]:
; CHECK-NEXT: call void @dlaswp_64_(ptr %n, ptr %"A'", ptr %lda, ptr %k1, ptr %k2, ptr %ipiv, ptr %incx)
; CHECK-NEXT: br label %[[DONE]]
; CHECK: [[DONE]]:
; CHECK-NEXT: call void @dlaswp_64_(ptr %n, ptr %A, ptr %lda, ptr %k1, ptr %k2, ptr %ipiv, ptr %incx)
; CHECK-NEXT: ret void

; CHECK: define internal void @[[CPLX]](ptr %n, ptr %A, ptr %"A'", ptr %lda, ptr %k1, ptr %k2, ptr %ipiv, ptr %incx)
; CHECK: call void @zlaswp_64_(ptr %n, ptr %"A'", ptr %lda, ptr %k1, ptr %k2, ptr %ipiv, ptr %incx)
; CHECK-NEXT: call void @zlaswp_64_(ptr %n, ptr %A, ptr %lda, ptr %k1, ptr %k2, ptr %ipiv, ptr %incx)
; CHECK-NEXT: ret void

; CHECK: define internal void @[[JL]](ptr %n, ptr %A, ptr %"A'", ptr %lda, ptr %k1, ptr %k2, ptr %ipiv, ptr %incx)
; CHECK: %"Ai'ipc" = ptrtoint ptr %"A'" to i64
; CHECK-NEXT: %Ai = ptrtoint ptr %A to i64
; CHECK-NEXT: %ipivi = ptrtoint ptr %ipiv to i64
; CHECK: call void @"ejlstr$dlaswp_64_$libblastrampoline"(ptr %n, i64 %"Ai'ipc", ptr %lda, ptr %k1, ptr %k2, i64 %ipivi, ptr %incx)
; CHECK-NEXT: call void @"ejlstr$dlaswp_64_$libblastrampoline"(ptr %n, i64 %Ai, ptr %lda, ptr %k1, ptr %k2, i64 %ipivi, ptr %incx)
; CHECK-NEXT: ret void

; CHECK: define internal void @[[CBLAS]](i32 %layout, i32 %n, ptr %A, ptr %"A'", i32 %lda, i32 %k1, i32 %k2, ptr %ipiv, i32 %incx)
; CHECK-NEXT: entry:
; CHECK-NEXT: call void @cblas_dlaswp(i32 %layout, i32 %n, ptr %"A'", i32 %lda, i32 %k1, i32 %k2, ptr %ipiv, i32 %incx)
; CHECK-NEXT: call void @cblas_dlaswp(i32 %layout, i32 %n, ptr %A, i32 %lda, i32 %k1, i32 %k2, ptr %ipiv, i32 %incx)
; CHECK-NEXT: ret void
