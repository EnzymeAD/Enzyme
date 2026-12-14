; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S | FileCheck %s; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S | %lli - | FileCheck %s --check-prefix=EXEC; fi

; A Fortran implicit interface lets @f call @sub with an extra trailing
; argument (here a hidden character length), so the call's function type is not
; @sub's. Enzyme runs InstCombine on a function with such a call, which rewrites
; the call to @sub's type, instead of asserting that the call has as many
; operands as @sub has parameters.

@.fmt = private unnamed_addr constant [7 x i8] c"dx=%f\0A\00"

define void @sub(ptr %a) noinline {
entry:
  %v = load double, ptr %a
  %m = fmul double %v, %v
  store double %m, ptr %a
  ret void
}

define void @f(ptr %x) {
entry:
  call void @sub(ptr %x, i64 8)
  ret void
}

declare void @__enzyme_autodiff(...)

declare i32 @printf(ptr, ...)

define i32 @main() {
entry:
  %x = alloca double
  %dx = alloca double
  store double 3.000000e+00, ptr %x
  store double 1.000000e+00, ptr %dx
  call void (...) @__enzyme_autodiff(ptr @f, ptr %x, ptr %dx)
  %r = load double, ptr %dx
  %c = call i32 (ptr, ...) @printf(ptr @.fmt, double %r)
  ret i32 0
}

; EXEC: dx=6.000000

; CHECK: define internal void @diffef(ptr {{.*}}%x, ptr {{.*}}%"x'")
; CHECK: call void @diffesub(ptr %x, ptr %"x'")

; CHECK: define internal void @diffesub(ptr {{.*}}%a, ptr {{.*}}%"a'")
