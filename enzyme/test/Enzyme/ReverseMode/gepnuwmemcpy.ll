; RUN: if [ %llvmver -ge 19 ]; then %opt < %s %newLoadEnzyme -passes="enzyme" -S | FileCheck %s; fi

; The memcpy operands are GEPs without inbounds whose index derives Integer
; through normal TypeAnalysis propagation; the type of the copied data comes
; from their pointer operands.

declare void @llvm.memcpy.p0.p0.i64(ptr noalias writeonly, ptr noalias readonly, i64, i1)
declare void @__enzyme_autodiff(...)

define void @copy(ptr noalias "enzyme_type"="{[-1]:Pointer, [-1,-1]:Float@double}" %dst, ptr noalias "enzyme_type"="{[-1]:Pointer, [-1,-1]:Float@double}" %src, i1 %c, i64 %len) {
entry:
  %sel = select i1 %c, i64 1, i64 -1
  %shl = shl nsw i64 %sel, 3
  %off = add nsw i64 %shl, 48
  %d = getelementptr nuw i8, ptr %dst, i64 %off
  %s = getelementptr nuw i8, ptr %src, i64 %off
  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %d, ptr align 8 %s, i64 %len, i1 false)
  ret void
}

define void @caller(ptr %dst, ptr %ddst, ptr %src, ptr %dsrc, i1 %c, i64 %len) {
entry:
  call void (...) @__enzyme_autodiff(ptr @copy, metadata !"enzyme_dup", ptr %dst, ptr %ddst, metadata !"enzyme_dup", ptr %src, ptr %dsrc, i1 %c, i64 %len)
  ret void
}

define void @copy_deep(ptr noalias "enzyme_type"="{[-1]:Pointer, [-1,-1]:Float@double}" %dst, ptr noalias "enzyme_type"="{[-1]:Pointer, [-1,-1]:Float@double}" %src, i1 %c, i64 %len) {
entry:
  %sel = select i1 %c, i64 1, i64 -1
  %s1 = add nsw i64 %sel, 1
  %s2 = shl nsw i64 %s1, 1
  %s3 = add nsw i64 %s2, -2
  %s4 = mul nsw i64 %s3, 2
  %s5 = add nsw i64 %s4, 16
  %s6 = shl nsw i64 %s5, 1
  %off = add nsw i64 %s6, 32
  %d = getelementptr nuw i8, ptr %dst, i64 %off
  %s = getelementptr nuw i8, ptr %src, i64 %off
  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %d, ptr align 8 %s, i64 %len, i1 false)
  ret void
}

define void @caller_deep(ptr %dst, ptr %ddst, ptr %src, ptr %dsrc, i1 %c, i64 %len) {
entry:
  call void (...) @__enzyme_autodiff(ptr @copy_deep, metadata !"enzyme_dup", ptr %dst, ptr %ddst, metadata !"enzyme_dup", ptr %src, ptr %dsrc, i1 %c, i64 %len)
  ret void
}

; CHECK: define internal void @diffecopy(
; CHECK: invertentry:
; CHECK: %[[dst:.+]] = load double, ptr %[[dstptr:.+]], align 8
; CHECK-NEXT: store double 0.000000e+00, ptr %[[dstptr]], align 8
; CHECK: %[[sum:.+]] = fadd fast double %{{.+}}, %[[dst]]
; CHECK-NEXT: store double %[[sum]], ptr %{{.+}}, align 8

; CHECK: define internal void @diffecopy_deep(
; CHECK: invertentry:
; CHECK: %[[dst2:.+]] = load double, ptr %[[dstptr2:.+]], align 8
; CHECK-NEXT: store double 0.000000e+00, ptr %[[dstptr2]], align 8
; CHECK: %[[sum2:.+]] = fadd fast double %{{.+}}, %[[dst2]]
; CHECK-NEXT: store double %[[sum2]], ptr %{{.+}}, align 8
