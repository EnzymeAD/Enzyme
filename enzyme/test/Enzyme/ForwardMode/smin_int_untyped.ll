; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme" -S | FileCheck %s; fi

; An i32 smin whose operands have no type information (loaded through an
; untyped pointer, as flang emits for MIN on integer arrays) is an integer:
; it is narrower than a pointer, so it cannot carry a derivative.

define void @f(ptr %x, ptr %k, ptr %y) noinline {
  %kv = load i32, ptr %k
  %m = call i32 @llvm.smin.i32(i32 %kv, i32 10)
  %u = call i32 @llvm.umin.i32(i32 %m, i32 7)
  store i32 %u, ptr %k
  %xv = load double, ptr %x
  %xx = fmul double %xv, %xv
  store double %xx, ptr %y
  ret void
}

declare i32 @llvm.smin.i32(i32, i32)
declare i32 @llvm.umin.i32(i32, i32)
declare void @__enzyme_fwddiff(...)
@enzyme_dup = external global i32

define void @test(ptr %x, ptr %dx, ptr %k, ptr %dk, ptr %y, ptr %dy) {
  call void (...) @__enzyme_fwddiff(ptr @f, ptr @enzyme_dup, ptr %x, ptr %dx, ptr @enzyme_dup, ptr %k, ptr %dk, ptr @enzyme_dup, ptr %y, ptr %dy)
  ret void
}

; CHECK: define internal void @fwddiffef(ptr {{.*}}%x, ptr {{.*}}%"x'", ptr {{.*}}%k, ptr {{.*}}%"k'", ptr {{.*}}%y, ptr {{.*}}%"y'")
; CHECK-NEXT:   %kv = load i32, ptr %k
; CHECK-NEXT:   %m = call i32 @llvm.smin.i32(i32 %kv, i32 10)
; CHECK-NEXT:   %u = call i32 @llvm.umin.i32(i32 %m, i32 7)
; CHECK-NEXT:   store i32 %u, ptr %"k'"
; CHECK-NEXT:   store i32 %u, ptr %k
; CHECK-NEXT:   %"xv'ipl" = load double, ptr %"x'"
; CHECK-NEXT:   %xv = load double, ptr %x
; CHECK-NEXT:   %xx = fmul double %xv, %xv
; CHECK-NEXT:   %[[a:.+]] = fmul fast double %"xv'ipl", %xv
; CHECK-NEXT:   %[[b:.+]] = fmul fast double %"xv'ipl", %xv
; CHECK-NEXT:   %[[c:.+]] = fadd fast double %[[a]], %[[b]]
; CHECK-NEXT:   store double %[[c]], ptr %"y'"
; CHECK-NEXT:   store double %xx, ptr %y
; CHECK-NEXT:   ret void
