; RUN: if [ %llvmver -ge 19 ]; then %opt < %s %newLoadEnzyme -passes="enzyme" -S | FileCheck %s; fi

; The memcpy operands are GEPs without inbounds whose index is untyped; the
; type of the copied data comes from their pointer operands.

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

; CHECK: define internal void @diffecopy(
; CHECK: invertentry:
; CHECK: %[[dst:.+]] = load double, ptr %[[dstptr:.+]], align 8
; CHECK-NEXT: store double 0.000000e+00, ptr %[[dstptr]], align 8
; CHECK: %[[sum:.+]] = fadd fast double %{{.+}}, %[[dst]]
; CHECK-NEXT: store double %[[sum]], ptr %{{.+}}, align 8
