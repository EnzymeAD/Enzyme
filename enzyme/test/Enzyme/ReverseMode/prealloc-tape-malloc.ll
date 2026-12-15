; RUN: if [ %llvmver -ge 17 ]; then not %opt < %s %OPnewLoadEnzyme -passes="enzyme" -S 2>&1 | FileCheck %s; fi

; With a preallocated tape, it is an error if the derivative needs an
; allocation of its own that does not come out of the buffer. Here the forward
; pass of split mode has to keep a stack allocation alive for the reverse pass.

define void @use(ptr %p) noinline {
entry:
  %v = load double, ptr %p, align 8
  %m = fmul double %v, %v
  store double %m, ptr %p, align 8
  ret void
}

define double @f(double %x) {
entry:
  %a = alloca [4 x double], align 8
  store double %x, ptr %a, align 8
  call void @use(ptr %a)
  %v = load double, ptr %a, align 8
  %r = fmul double %v, %v
  ret double %r
}

define ptr @fwd(double %x, ptr %buf) {
entry:
  %0 = call ptr (...) @__enzyme_augmentfwd(ptr @f, metadata !"enzyme_tapebuffer", ptr %buf, double %x)
  ret ptr %0
}

declare ptr @__enzyme_augmentfwd(...)

; CHECK: the derivative allocates memory dynamically
