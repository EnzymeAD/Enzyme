; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -enzyme-max-type-offset=4 -S | FileCheck %s; fi

; A copy of unknown length: the last type enzyme_truetype gives applies to all of
; the bytes from its offset on.

declare void @llvm.memcpy.p0.p0.i64(ptr nocapture writeonly, ptr nocapture readonly, i64, i1)

define void @f(ptr %dst, ptr %src, i64 %n) {
entry:
  call void @llvm.memcpy.p0.p0.i64(ptr %dst, ptr %src, i64 %n, i1 false), !enzyme_truetype !0
  ret void
}

declare void @__enzyme_fwddiff(...)

define void @d(ptr %dst, ptr %ddst, ptr %src, i64 %n) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f, ptr %dst, ptr %ddst, metadata !"enzyme_const", ptr %src, i64 %n)
  ret void
}

!0 = !{!"Integer", i64 0, !"Float@double", i64 16}

; CHECK: define internal void @fwddiffef(
; CHECK-NEXT: entry:
; CHECK-NEXT:   call void @llvm.memcpy.p0.p0.i64(ptr %"dst'", ptr %src, i64 16, i1 false)
; CHECK-NEXT:   %[[n:.+]] = sub i64 %n, 16
; CHECK-NEXT:   %[[f:.+]] = getelementptr inbounds i8, ptr %"dst'", i64 16
; CHECK-NEXT:   call void @llvm.memset.p0.i64(ptr align 1 %[[f]], i8 0, i64 %[[n]], i1 false)
; CHECK-NEXT:   call void @llvm.memcpy.p0.p0.i64(ptr %dst, ptr %src, i64 %n, i1 false)
; CHECK-NEXT:   ret void
