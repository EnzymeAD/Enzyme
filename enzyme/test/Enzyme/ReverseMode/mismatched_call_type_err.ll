; RUN: if [ %llvmver -ge 16 ]; then not %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S 2>&1 | FileCheck %s; fi

; @sync is only declared, as void(), while the call passes an active pointer
; and uses an i32 result. Neither its derivative nor a call through its shadow
; would see the operands where it expects them, so Enzyme reports the call
; instead of asserting that it has as many operands as @sync has parameters.

declare void @sync()

define void @square(ptr %x) {
entry:
  %v = load double, ptr %x
  %m = fmul double %v, %v
  store double %m, ptr %x
  %r = call i32 @sync(ptr %x)
  ret void
}

define void @dsquare(ptr %x, ptr %dx) {
entry:
  call void (...) @__enzyme_autodiff(ptr @square, ptr %x, ptr %dx)
  ret void
}

declare void @__enzyme_autodiff(...)

; CHECK: Cannot differentiate a call whose function type i32 (ptr) differs from that of its callee sync, void ()
