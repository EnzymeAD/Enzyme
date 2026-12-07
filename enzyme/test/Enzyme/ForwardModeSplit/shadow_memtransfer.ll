; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -enzyme-preopt=false -S | FileCheck %s; fi

; The forward derivative of a memcpy of floating point data copies the shadows
; in the split forward derivative only. The shadow of the local array %b is
; therefore allocated there and not in the augmented primal.

declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)
declare void @__enzyme_fwdsplit(...)

define void @copyfloat(ptr noalias nocapture readonly %in, ptr noalias nocapture %out) noinline {
entry:
  %b = alloca [2 x double], align 8
  %x = load double, ptr %in, align 8
  %sq = fmul double %x, %x
  store double %sq, ptr %b, align 8
  %in1 = getelementptr inbounds double, ptr %in, i64 1
  %y = load double, ptr %in1, align 8
  %b1 = getelementptr inbounds double, ptr %b, i64 1
  store double %y, ptr %b1, align 8
  call void @llvm.memcpy.p0.p0.i64(ptr %out, ptr %b, i64 16, i1 false)
  ret void
}

define void @test(ptr %in, ptr %din, ptr %out, ptr %dout, ptr %tape) {
entry:
  call void (...) @__enzyme_fwdsplit(ptr @copyfloat, ptr %in, ptr %din, ptr %out, ptr %dout, ptr %tape)
  ret void
}

; CHECK: define internal ptr @augmented_copyfloat(
; CHECK-NOT: memset
; CHECK: call void @llvm.memcpy.p0.p0.i64(ptr %out, ptr %[[B:.+]], i64 16, i1 false)
; CHECK-NEXT: ret ptr

; CHECK: define internal void @fwddiffecopyfloat(ptr noalias nocapture readonly %in, ptr nocapture %"in'", ptr noalias nocapture writeonly %out, ptr nocapture %"out'", ptr %tapeArg)
; CHECK: %[[DB:.+]] = alloca [2 x double], i64 1, align 8
; CHECK-NEXT: call void @llvm.memset.p0.i64(ptr nonnull dereferenceable(16) dereferenceable_or_null(16) %[[DB]], i8 0, i64 16, i1 false)
; CHECK: store double %{{.+}}, ptr %[[DB]], align 8
; CHECK: %[[DB1:.+]] = getelementptr inbounds double, ptr %[[DB]], i64 1
; CHECK-NEXT: store double %"y'ipl", ptr %[[DB1]], align 8
; CHECK-NEXT: call void @llvm.memcpy.p0.p0.i64(ptr align 1 %"out'", ptr align 1 %[[DB]], i64 16, i1 false)
; CHECK-NEXT: ret void
