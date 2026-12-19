; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -enzyme-detect-readthrow=0 -S | FileCheck %s

; The call is not always executed, and its length is overwritten after it. The
; reverse pass of the call, in which the length that the forward pass loads is
; not directly available, must use that length and not load it again.

declare void @dscal_64_(ptr, ptr, ptr, ptr)
declare void @__enzyme_autodiff(...)

define void @f(ptr noalias %n, ptr noalias %alpha, ptr noalias %x, ptr noalias %incx, i1 %cond) {
entry:
  br i1 %cond, label %scale, label %end

scale:
  call void @dscal_64_(ptr %n, ptr %alpha, ptr %x, ptr %incx)
  br label %end

end:
  store i64 1, ptr %n, align 8
  ret void
}

define void @active(ptr %n, ptr %alpha, ptr %x, ptr %dx, ptr %incx, i1 %cond) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %alpha, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %incx, i1 %cond)
  ret void
}

; CHECK: define internal void @diffef(ptr noalias %n, ptr noalias %alpha, ptr noalias %x, ptr %"x'", ptr noalias %incx, i1 %cond)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %avld.n_cache = alloca i64, align 8
; CHECK-NEXT:   %byref.n = alloca i64, align 8
; CHECK-NEXT:   %ret = alloca double, align 8
; CHECK-NEXT:   %byref.int.one = alloca i64, align 8
; CHECK-NEXT:   br i1 %cond, label %scale, label %end

; CHECK: scale:
; CHECK-NEXT:   %avld.n = load i64, ptr %n, align 4
; CHECK-NEXT:   store i64 %avld.n, ptr %avld.n_cache, align 8
; CHECK-NEXT:   call void @dscal_64_(ptr %n, ptr %alpha, ptr %x, ptr %incx)
; CHECK-NEXT:   br label %end

; CHECK: end:
; CHECK-NEXT:   store i64 1, ptr %n, align 8
; CHECK-NEXT:   br label %invertend

; CHECK: invertentry:
; CHECK-NEXT:   ret void

; CHECK: invertscale:
; CHECK-NEXT:   %[[N:.+]] = load i64, ptr %avld.n_cache, align 8
; CHECK-NEXT:   store i64 %[[N]], ptr %byref.n, align 4
; CHECK-NEXT:   store i64 1, ptr %byref.int.one, align 4
; CHECK-NEXT:   call void @dscal_64_(ptr %byref.n, ptr %alpha, ptr %"x'", ptr %incx)
; CHECK-NEXT:   br label %invertentry

; CHECK: invertend:
; CHECK-NEXT:   br i1 %cond, label %invertscale, label %invertentry
