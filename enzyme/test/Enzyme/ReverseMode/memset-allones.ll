; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -S | FileCheck %s; fi

; Nothing gives the type of the bytes that the memset writes. All-ones bytes
; are not floating point data: the shadow is set like the primal.

declare void @llvm.memset.p0.i64(ptr nocapture writeonly, i8, i64, i1)

define void @f(ptr %dst) {
entry:
  call void @llvm.memset.p0.i64(ptr %dst, i8 -1, i64 24, i1 false)
  ret void
}

declare void @__enzyme_autodiff(...)

define void @d(ptr %dst, ptr %ddst) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f, ptr %dst, ptr %ddst)
  ret void
}

; CHECK: define internal void @diffef(
; CHECK-NEXT: entry:
; CHECK-NEXT:   call void @llvm.memset.p0.i64(ptr %dst, i8 -1, i64 24, i1 false)
; CHECK-NEXT:   call void @llvm.memset.p0.i64(ptr %"dst'", i8 -1, i64 24, i1 false)
; CHECK-NEXT:   br label %invertentry

; CHECK: invertentry:
; CHECK-NEXT:   ret void
