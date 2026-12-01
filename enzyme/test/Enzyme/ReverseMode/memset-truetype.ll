; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -enzyme-max-type-offset=4 -S | FileCheck %s; fi

; The types of the memset bytes come from enzyme_truetype, also the ones past
; -enzyme-max-type-offset: the shadow of the integers is set like the primal,
; the shadow of the doubles is zeroed in the reverse pass.

declare void @llvm.memset.p0.i64(ptr nocapture writeonly, i8, i64, i1)

define void @f(ptr %dst) {
entry:
  call void @llvm.memset.p0.i64(ptr %dst, i8 0, i64 48, i1 false), !enzyme_truetype !0
  ret void
}

declare void @__enzyme_autodiff(...)

define void @d(ptr %dst, ptr %ddst) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f, ptr %dst, ptr %ddst)
  ret void
}

!0 = !{!"Float@double", i64 0, !"Integer", i64 16, !"Float@double", i64 32}

; CHECK: define internal void @diffef(
; CHECK-NEXT: entry:
; CHECK-NEXT:   call void @llvm.memset.p0.i64(ptr %dst, i8 0, i64 48, i1 false)
; CHECK-NEXT:   %[[i:.+]] = getelementptr inbounds i8, ptr %"dst'", i32 16
; CHECK-NEXT:   call void @llvm.memset.p0.i64(ptr %[[i]], i8 0, i64 16, i1 false)
; CHECK-NEXT:   br label %invertentry

; CHECK: invertentry:
; CHECK-NEXT:   call void @llvm.memset.p0.i64(ptr %"dst'", i8 0, i64 16, i1 false)
; CHECK-NEXT:   %[[f:.+]] = getelementptr inbounds i8, ptr %"dst'", i32 32
; CHECK-NEXT:   call void @llvm.memset.p0.i64(ptr %[[f]], i8 0, i64 16, i1 false)
; CHECK-NEXT:   ret void
