; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -enzyme-preopt=false -S | FileCheck %s; fi

; A copy of a { i32, double }: the 4 bytes between the i32 and the double are
; untyped, but shorter than the double after them, so they may be padding and
; the copy keeps them with the i32.

declare void @__enzyme_autodiff(...)

declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)

define double @f(ptr %src) {
entry:
  %b = alloca [16 x i8], align 8
  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %b, ptr align 8 %src, i64 16, i1 false)
  %n = load i32, ptr %b, align 8
  %nf = sitofp i32 %n to double
  %vp = getelementptr inbounds i8, ptr %b, i64 8
  %v = load double, ptr %vp, align 8
  %r = fmul double %v, %nf
  ret double %r
}

define void @d(ptr %src, ptr %dsrc) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f, ptr %src, ptr %dsrc)
  ret void
}

; CHECK: define internal void @diffef(
; CHECK: %[[d:.+]] = getelementptr inbounds i8, ptr %"src'", i64 8
; CHECK: fadd fast double
