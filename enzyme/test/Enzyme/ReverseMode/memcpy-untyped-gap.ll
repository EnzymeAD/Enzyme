; RUN: if [ %llvmver -ge 16 ]; then not %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -disable-output 2>&1 | FileCheck %s; fi

; A copy of a { [4 x double], i32 } whose doubles are only read at a variable
; index: type analysis types only the i32. The 32 bytes before it are too many
; to be padding, so the copy cannot take them for integer data, which would
; drop their derivative.

declare void @__enzyme_autodiff(...)

declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)

define double @f(ptr %src, i64 %i) {
entry:
  %b = alloca [40 x i8], align 8
  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %b, ptr align 8 %src, i64 40, i1 false)
  %np = getelementptr inbounds i8, ptr %b, i64 32
  %n = load i32, ptr %np, align 8
  %nf = sitofp i32 %n to double
  %vp = getelementptr inbounds double, ptr %b, i64 %i
  %v = load double, ptr %vp, align 8
  %r = fmul double %v, %nf
  ret double %r
}

define void @d(ptr %src, ptr %dsrc, i64 %i) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f, ptr %src, ptr %dsrc, i64 %i)
  ret void
}

; CHECK: Cannot deduce type of copy {{.*}}: bytes [0, 32) are untyped, before typed bytes
